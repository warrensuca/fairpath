"""
FairPath API — Sliding-Window Rate Limiter, Per-Session/IP Usage & Cost Tracker, and Feedback Store.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: float
    retry_after: float


class SlidingWindowRateLimiter:
    """Thread-safe per-(client_id, endpoint_group) sliding-window rate limiter."""

    def __init__(self, window_seconds: int = 60, limits: dict[str, int] | None = None):
        self.window_seconds = window_seconds
        self.limits = limits or {
            "ask": 20,
            "translate": 40,
            "route": 60,
            "feedback": 60,
            "default": 120,
        }
        self._buckets: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_id: str, group: str = "default") -> RateLimitResult:
        limit = self.limits.get(group, self.limits["default"])
        now = time.time()
        cutoff = now - self.window_seconds
        key = (client_id, group)

        with self._lock:
            dq = self._buckets.setdefault(key, deque())
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= limit:
                retry_after = max(0.1, dq[0] + self.window_seconds - now)
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_seconds=round(retry_after, 2),
                    retry_after=round(retry_after, 2),
                )

            dq.append(now)
            remaining = max(0, limit - len(dq))
            reset = max(0.0, dq[0] + self.window_seconds - now) if dq else float(self.window_seconds)
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_seconds=round(reset, 2),
                retry_after=0.0,
            )


@dataclass
class ClientUsage:
    client_id: str
    total_requests: int = 0
    requests_by_endpoint: dict[str, int] = field(default_factory=dict)
    native_routes: int = 0
    pivot_routes: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_actual_cost_usd: float = 0.0
    total_estimated_cost_usd: float = 0.0
    total_latency_seconds: float = 0.0
    first_seen_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_seen_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        routed_total = self.native_routes + self.pivot_routes
        return {
            "client_id": self.client_id,
            "total_requests": self.total_requests,
            "requests_by_endpoint": dict(self.requests_by_endpoint),
            "native_routes": self.native_routes,
            "pivot_routes": self.pivot_routes,
            "pivot_rate_pct": round((self.pivot_routes / routed_total) * 100, 2) if routed_total else 0.0,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_actual_cost_usd": round(self.total_actual_cost_usd, 8),
            "total_estimated_cost_usd": round(self.total_estimated_cost_usd, 8),
            "avg_latency_seconds": (
                round(self.total_latency_seconds / self.total_requests, 4) if self.total_requests else 0.0
            ),
            "first_seen_utc": self.first_seen_utc,
            "last_seen_utc": self.last_seen_utc,
        }


class UsageTracker:
    """Tracks aggregate live metrics and per-session/IP usage & USD costs."""

    def __init__(self, max_session_cost_usd: float | None = None):
        self.max_session_cost_usd = max_session_cost_usd
        self._clients: dict[str, ClientUsage] = {}
        self._lock = threading.Lock()
        self.started_at_utc = datetime.now(timezone.utc).isoformat()
        self.total_estimated_native_baseline_usd = 0.0

    def check_budget(self, client_id: str) -> tuple[bool, float]:
        if self.max_session_cost_usd is None:
            return True, 0.0
        with self._lock:
            usage = self._clients.get(client_id)
            spent = usage.total_actual_cost_usd if usage else 0.0
            return spent < self.max_session_cost_usd, spent

    def record(
        self,
        client_id: str,
        endpoint: str,
        route: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        actual_cost_usd: float = 0.0,
        estimated_cost_usd: float = 0.0,
        estimated_native_baseline_usd: float = 0.0,
        latency_seconds: float = 0.0,
    ) -> dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cu = self._clients.get(client_id)
            if cu is None:
                cu = ClientUsage(client_id=client_id, first_seen_utc=now_iso, last_seen_utc=now_iso)
                self._clients[client_id] = cu

            cu.total_requests += 1
            cu.requests_by_endpoint[endpoint] = cu.requests_by_endpoint.get(endpoint, 0) + 1
            if route == "native":
                cu.native_routes += 1
            elif route == "pivot":
                cu.pivot_routes += 1

            cu.total_input_tokens += int(input_tokens or 0)
            cu.total_output_tokens += int(output_tokens or 0)
            cu.total_actual_cost_usd += float(actual_cost_usd or 0.0)
            cu.total_estimated_cost_usd += float(estimated_cost_usd or 0.0)
            cu.total_latency_seconds += float(latency_seconds or 0.0)
            cu.last_seen_utc = now_iso

            self.total_estimated_native_baseline_usd += float(estimated_native_baseline_usd or 0.0)
            return cu.to_dict()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            clients = [c.to_dict() for c in self._clients.values()]
            total_reqs = sum(c["total_requests"] for c in clients)
            total_nat = sum(c["native_routes"] for c in clients)
            total_piv = sum(c["pivot_routes"] for c in clients)
            routed_total = total_nat + total_piv
            total_in = sum(c["total_input_tokens"] for c in clients)
            total_out = sum(c["total_output_tokens"] for c in clients)
            total_actual_cost = sum(c["total_actual_cost_usd"] for c in clients)
            total_est_cost = sum(c["total_estimated_cost_usd"] for c in clients)
            total_lat = sum(c.total_latency_seconds for c in self._clients.values())

            endpoint_totals: dict[str, int] = {}
            for c in clients:
                for ep, cnt in c["requests_by_endpoint"].items():
                    endpoint_totals[ep] = endpoint_totals.get(ep, 0) + cnt

            return {
                "started_at_utc": self.started_at_utc,
                "active_clients": len(clients),
                "total_requests": total_reqs,
                "requests_by_endpoint": endpoint_totals,
                "native_routes": total_nat,
                "pivot_routes": total_piv,
                "pivot_rate_pct": round((total_piv / routed_total) * 100, 2) if routed_total else 0.0,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "total_actual_cost_usd": round(total_actual_cost, 8),
                "total_estimated_cost_usd": round(total_est_cost, 8),
                "estimated_savings_vs_native_usd": round(
                    self.total_estimated_native_baseline_usd - total_est_cost, 8
                ),
                "avg_latency_seconds": round(total_lat / total_reqs, 4) if total_reqs else 0.0,
                "per_client_usage": clients,
            }


class FeedbackStore:
    """Append-only JSONL store + in-memory summary for POST /feedback."""

    def __init__(self, log_path: str | Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.total_count = 0
        self.helpful_true = 0
        self.helpful_false = 0
        self.latency_issues = 0
        self.route_overrides = 0

        # Hydrate counters if log already exists
        if self.log_path.exists():
            with self.log_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        self._update_counters(rec)
                    except json.JSONDecodeError:
                        continue

    def _update_counters(self, rec: dict[str, Any]) -> None:
        self.total_count += 1
        if rec.get("helpful") is True:
            self.helpful_true += 1
        elif rec.get("helpful") is False:
            self.helpful_false += 1
        if rec.get("latency_issue"):
            self.latency_issues += 1
        if rec.get("preferred_route") and rec.get("route_taken") and rec["preferred_route"] != rec["route_taken"]:
            self.route_overrides += 1

    def record(self, client_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        entry = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "client_id": client_id,
            **payload,
        }
        with self._lock:
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self._update_counters(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        with self._lock:
            rated = self.helpful_true + self.helpful_false
            return {
                "total_feedback": self.total_count,
                "helpful_true": self.helpful_true,
                "helpful_false": self.helpful_false,
                "helpful_rate_pct": round((self.helpful_true / rated) * 100, 2) if rated else None,
                "latency_issues": self.latency_issues,
                "route_overrides": self.route_overrides,
            }
