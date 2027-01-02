"""
FairPath — FastAPI Inference, Routing, Translation & Telemetry Service.

Run from repository root:
    .venv/bin/uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware

REPO_ROOT = Path(__file__).resolve().parent.parent
ML_DIR = REPO_ROOT / "ml"
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
API_DIR = REPO_ROOT / "api"

for p in (str(ML_DIR), str(EXPERIMENTS_DIR), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(REPO_ROOT / ".env")

import pandas as pd
from models.reasoning_models import Reasoning
from router_pipeline import FairPathRouter
from schemas import (
    AskRequest,
    FeedbackRequest,
    RoutedQuestionRequest,
    TranslateRequest,
)
from tracking import FeedbackStore, RateLimitResult, SlidingWindowRateLimiter, UsageTracker

DEFAULT_MODEL_PATH = ML_DIR / "fairpath_router.joblib"
DEFAULT_TRAINING_DATA_PATH = ML_DIR / "training_data.csv"
DEFAULT_OFFLINE_METRICS_PATH = ML_DIR / "offline_metrics.json"
DEFAULT_FEEDBACK_LOG_PATH = API_DIR / "feedback_log.jsonl"


def _load_or_compute_offline_metrics(router: FairPathRouter) -> dict[str, Any]:
    """Load cached offline 5-fold GroupKFold metrics, or compute & cache them once."""
    if DEFAULT_OFFLINE_METRICS_PATH.exists():
        try:
            return json.loads(DEFAULT_OFFLINE_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass

    if not DEFAULT_TRAINING_DATA_PATH.exists():
        return {"available": False, "reason": "ml/training_data.csv not found"}

    df = pd.read_csv(DEFAULT_TRAINING_DATA_PATH)
    cv = router.evaluate_grouped_cv(df, n_splits=5)
    payload = {
        "available": True,
        "dataset_rows": int(len(df)),
        "unique_questions": int(df["question_id"].nunique()),
        "overall": cv["overall"],
        "per_language": cv["per_language"].round(4).to_dict(orient="records"),
        "routing_sweep": cv["routing_sweep"].round(6).to_dict(orient="records"),
    }
    DEFAULT_OFFLINE_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


class AppState:
    router: FairPathRouter | None = None
    reasoning: Reasoning | None = None
    offline_metrics: dict[str, Any] = {}
    rate_limiter: SlidingWindowRateLimiter
    usage_tracker: UsageTracker
    feedback_store: FeedbackStore


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Load trained FairPath 4-class router
    state.router = FairPathRouter.load(DEFAULT_MODEL_PATH)

    # 2. Instantiate Reasoning engine once (oss_google_translate default + .env keys)
    primary_key = os.getenv("GEMINI_API_KEY")
    fallback_keys = [
        os.getenv(f"GEMINI_API_KEY_{i}")
        for i in range(2, 6)
        if os.getenv(f"GEMINI_API_KEY_{i}")
    ]
    state.reasoning = Reasoning(
        model_id="gemini/gemini-3.5-flash-lite",
        api_key=primary_key,
        fallback_keys=fallback_keys,
        load_local=False,
        translation_backend="oss_google_translate",
    )

    # 3. Initialize rate limiter, usage tracker, feedback store & offline metrics
    state.rate_limiter = SlidingWindowRateLimiter(
        window_seconds=int(os.getenv("FAIRPATH_RATE_WINDOW_SEC", "60")),
        limits={
            "ask": int(os.getenv("FAIRPATH_ASK_RPM", "20")),
            "translate": int(os.getenv("FAIRPATH_TRANSLATE_RPM", "40")),
            "route": int(os.getenv("FAIRPATH_ROUTE_RPM", "60")),
            "feedback": int(os.getenv("FAIRPATH_FEEDBACK_RPM", "60")),
            "default": int(os.getenv("FAIRPATH_DEFAULT_RPM", "120")),
        },
    )
    max_budget_env = os.getenv("FAIRPATH_MAX_SESSION_COST_USD")
    max_budget = float(max_budget_env) if max_budget_env else None
    state.usage_tracker = UsageTracker(max_session_cost_usd=max_budget)
    state.feedback_store = FeedbackStore(DEFAULT_FEEDBACK_LOG_PATH)
    state.offline_metrics = _load_or_compute_offline_metrics(state.router)

    yield


app = FastAPI(
    title="FairPath Routing API",
    description="Multilingual LLM expected-utility router (4-class XGBoost + deterministic cost estimation).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_client_id(request: Request, x_session_id: str | None = None) -> str:
    if x_session_id and x_session_id.strip():
        return f"session:{x_session_id.strip()}"
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return f"ip:{xff.split(',')[0].strip()}"
    host = request.client.host if request.client else "unknown"
    return f"ip:{host}"


def _enforce_rate_limit(client_id: str, group: str, response: Response) -> RateLimitResult:
    rl = state.rate_limiter.check(client_id, group=group)
    response.headers["X-RateLimit-Limit"] = str(rl.limit)
    response.headers["X-RateLimit-Remaining"] = str(rl.remaining)
    response.headers["X-RateLimit-Reset"] = str(rl.reset_seconds)
    if not rl.allowed:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "Rate limit exceeded",
                "client_id": client_id,
                "endpoint_group": group,
                "limit_per_window": rl.limit,
                "retry_after_seconds": rl.retry_after,
            },
            headers={
                "Retry-After": str(rl.retry_after),
                "X-RateLimit-Limit": str(rl.limit),
                "X-RateLimit-Remaining": "0",
                "X-RateLimit-Reset": str(rl.reset_seconds),
            },
        )
    return rl


def _resolve_language(q: str, language: str | None) -> tuple[str, bool]:
    if language and language.strip():
        return language.strip(), False
    detected = state.reasoning.translator.identify(q, format="iso")
    return detected, True


def _build_decision_metadata(
    q: str,
    language: str,
    auto_detected: bool,
    model_id: str,
    task_type: str,
    lam: float,
    tau: float = 0.05,
    force_route: str | None = None,
) -> dict[str, Any]:
    try:
        raw = state.router.route(
            question=q,
            language=language,
            model_id=model_id,
            task_type=task_type,
            lam=lam,
            tau=tau,
        )
        pricing = state.router.cost_estimator.get_pricing(model_id)
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    in_n, out_n = state.router.cost_estimator.estimate_tokens(q, language, route="native", task_type=task_type)
    in_p, out_p = state.router.cost_estimator.estimate_tokens(q, language, route="pivot", task_type=task_type)

    chosen_route = force_route if force_route in ("native", "pivot") else raw["route"]
    return {
        "route": chosen_route,
        "model_recommended_route": raw["route"],
        "pivot_recommended": raw["pivot_recommended"],
        "suppressed_by_friction": raw["suppressed_by_friction"],
        "route_overridden": force_route is not None and force_route != raw["route"],
        "delta_p": raw["delta_p"],
        "p_disagree": raw["p_disagree"],
        "p_pivot_given_disagree": raw["p_pivot_given_disagree"],
        "relative_probabilities": raw["relative_probs"],
        "delta_cost_usd": round(raw["delta_cost_usd"], 8),
        "delta_eu": round(raw["delta_eu"], 6),
        "lambda": lam,
        "tau": tau,
        "language": language,
        "language_auto_detected": auto_detected,
        "model_id": model_id,
        "estimated_tokens": {
            "native": {"input": round(in_n, 1), "output": round(out_n, 1)},
            "pivot": {"input": round(in_p, 1), "output": round(out_p, 1)},
        },
        "estimated_cost_usd": {
            "native": round(raw["cost_native_usd"], 8),
            "pivot": round(raw["cost_pivot_usd"], 8),
            "selected": round(
                raw["cost_pivot_usd"] if chosen_route == "pivot" else raw["cost_native_usd"], 8
            ),
        },
        "pricing_per_million_usd": {
            "input": float(pricing["input_price_per_million"]),
            "output": float(pricing["output_price_per_million"]),
            "provider": str(pricing["provider"]),
        },
        "features": raw["features"],
    }


# ---------------------------------------------------------------------------
# 1. GET /health
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    loaded = bool(state.router and state.router.is_fitted)
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "translation_backend": (
            state.reasoning.translation_backend if state.reasoning else None
        ),
        "available_models": (
            sorted(state.router.cost_estimator._by_model.keys()) if state.router else []
        ),
    }


# ---------------------------------------------------------------------------
# 2. GET /metrics
# ---------------------------------------------------------------------------
@app.get("/metrics")
def metrics():
    return {
        "offline_evaluation": state.offline_metrics,
        "live_runtime": state.usage_tracker.summary(),
        "feedback": state.feedback_store.summary(),
    }


# ---------------------------------------------------------------------------
# 3. GET /route
# ---------------------------------------------------------------------------
@app.get("/route")
def route_only(
    request: Request,
    response: Response,
    q: str = Query(..., min_length=1, description="Input question / prompt."),
    language: str | None = Query(default=None, description="Optional ISO language code."),
    model: str = Query(default="gemini/gemini-3.5-flash-lite", description="Model ID for cost math."),
    task_type: str = Query(default="other", description="Task/domain category."),
    lam: float = Query(default=500.0, ge=0.0, description="Expected-utility tradeoff lambda."),
    tau: float = Query(default=0.05, ge=0.0, le=0.5, description="UX friction threshold tau."),
    x_session_id: str | None = Header(default=None),
):
    client_id = _get_client_id(request, x_session_id)
    rl = _enforce_rate_limit(client_id, group="route", response=response)

    t0 = time.perf_counter()
    lang, auto_detected = _resolve_language(q, language)
    decision = _build_decision_metadata(q, lang, auto_detected, model, task_type, lam, tau=tau)
    elapsed = round(time.perf_counter() - t0, 4)

    session_usage = state.usage_tracker.record(
        client_id=client_id,
        endpoint="GET /route",
        route=decision["route"],
        estimated_cost_usd=decision["estimated_cost_usd"]["selected"],
        estimated_native_baseline_usd=decision["estimated_cost_usd"]["native"],
        latency_seconds=elapsed,
    )

    return {
        "request_id": str(uuid.uuid4()),
        "decision": decision,
        "latency_seconds": {"routing": elapsed},
        "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
        "session_usage": session_usage,
    }


# ---------------------------------------------------------------------------
# 4. POST /translate (supports single `q` OR batched `texts` for DOM text nodes)
# ---------------------------------------------------------------------------
@app.post("/translate")
def translate_text(
    payload: TranslateRequest,
    request: Request,
    response: Response,
    x_session_id: str | None = Header(default=None),
):
    client_id = _get_client_id(request, x_session_id)
    rl = _enforce_rate_limit(client_id, group="translate", response=response)

    if payload.texts is None and (not payload.q or not payload.q.strip()):
        raise HTTPException(status_code=400, detail="Provide either 'q' (string) or 'texts' (list of strings).")

    t0 = time.perf_counter()

    # Batch mode for DOM Node.TEXT_NODE in-place translation
    if payload.texts is not None:
        sample_for_detect = " ".join(t for t in payload.texts if t and t.strip())[:1000]
        src_lang, auto_detected = _resolve_language(sample_for_detect or "hello", payload.source_language)
        try:
            translated_list = state.reasoning.translator.oss_google_translate_batch(
                texts=payload.texts,
                output_lang=payload.target_language,
                source_lang=src_lang,
            )
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Batch translation failed: {e}")

        wall_elapsed = round(time.perf_counter() - t0, 4)
        trans_elapsed = round(getattr(state.reasoning.translator, "last_successful_latency", wall_elapsed), 4)
        session_usage = state.usage_tracker.record(
            client_id=client_id,
            endpoint="POST /translate",
            latency_seconds=trans_elapsed,
        )
        return {
            "request_id": str(uuid.uuid4()),
            "translated_texts": translated_list,
            "count": len(translated_list),
            "source_language": src_lang,
            "language_auto_detected": auto_detected,
            "target_language": payload.target_language,
            "translator": "oss_google_translate",
            "latency_seconds": {"translation": trans_elapsed, "wall_clock": wall_elapsed},
            "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
            "session_usage": session_usage,
        }

    # Single-string mode
    src_lang, auto_detected = _resolve_language(payload.q, payload.source_language)
    try:
        translated = state.reasoning.translator.oss_google_translate(
            inp_text=payload.q,
            output_lang=payload.target_language,
            source_lang=src_lang,
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Translation failed: {e}")

    wall_elapsed = round(time.perf_counter() - t0, 4)
    trans_elapsed = round(getattr(state.reasoning.translator, "last_successful_latency", wall_elapsed), 4)

    session_usage = state.usage_tracker.record(
        client_id=client_id,
        endpoint="POST /translate",
        latency_seconds=trans_elapsed,
    )

    return {
        "request_id": str(uuid.uuid4()),
        "original_text": payload.q,
        "translated_text": translated,
        "source_language": src_lang,
        "language_auto_detected": auto_detected,
        "target_language": payload.target_language,
        "translator": "oss_google_translate",
        "latency_seconds": {"translation": trans_elapsed, "wall_clock": wall_elapsed},
        "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
        "session_usage": session_usage,
    }


# ---------------------------------------------------------------------------
# 5. POST /routed_question
# ---------------------------------------------------------------------------
@app.post("/routed_question")
def routed_question(
    payload: RoutedQuestionRequest,
    request: Request,
    response: Response,
    x_session_id: str | None = Header(default=None),
):
    client_id = _get_client_id(request, x_session_id)
    rl = _enforce_rate_limit(client_id, group="translate", response=response)

    t0 = time.perf_counter()
    lang, auto_detected = _resolve_language(payload.q, payload.language)
    decision = _build_decision_metadata(
        payload.q, lang, auto_detected, payload.model, payload.task_type, payload.lam, tau=payload.tau
    )

    was_translated = False
    trans_latency = 0.0
    if decision["route"] == "pivot" and lang.lower() != "en":
        try:
            routed_prompt = state.reasoning.translator.oss_google_translate(
                inp_text=payload.q,
                output_lang="en",
                source_lang=lang,
            )
            was_translated = True
            trans_latency = round(getattr(state.reasoning.translator, "last_successful_latency", 0.0), 4)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Pivot translation failed: {e}")
    else:
        routed_prompt = payload.q

    wall_elapsed = round(time.perf_counter() - t0, 4)

    session_usage = state.usage_tracker.record(
        client_id=client_id,
        endpoint="POST /routed_question",
        route=decision["route"],
        estimated_cost_usd=decision["estimated_cost_usd"]["selected"],
        estimated_native_baseline_usd=decision["estimated_cost_usd"]["native"],
        latency_seconds=wall_elapsed,
    )

    return {
        "request_id": str(uuid.uuid4()),
        "original_question": payload.q,
        "routed_question": routed_prompt,
        "was_translated": was_translated,
        "decision": decision,
        "latency_seconds": {"translation": trans_latency, "wall_clock": wall_elapsed},
        "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
        "session_usage": session_usage,
    }


# ---------------------------------------------------------------------------
# 6. POST /ask
# ---------------------------------------------------------------------------
@app.post("/ask")
def ask(
    payload: AskRequest,
    request: Request,
    response: Response,
    x_session_id: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    client_id = _get_client_id(request, x_session_id)
    rl = _enforce_rate_limit(client_id, group="ask", response=response)

    within_budget, spent = state.usage_tracker.check_budget(client_id)
    if not within_budget:
        raise HTTPException(
            status_code=402,
            detail={
                "error": "Session cost budget exceeded",
                "client_id": client_id,
                "spent_usd": round(spent, 8),
                "max_session_cost_usd": state.usage_tracker.max_session_cost_usd,
            },
        )

    t0 = time.perf_counter()
    lang, auto_detected = _resolve_language(payload.q, payload.language)
    decision = _build_decision_metadata(
        payload.q,
        lang,
        auto_detected,
        payload.model,
        payload.task_type,
        payload.lam,
        tau=payload.tau,
        force_route=payload.force_route,
    )

    effective_key = payload.api_key or x_api_key

    # Execute chosen route
    if decision["route"] == "pivot":
        result = state.reasoning.route_cloud_generate(
            prompt=payload.q,
            model=payload.model,
            api_key=effective_key,
        )
    else:
        result = state.reasoning.native_cloud_generate(
            prompt=payload.q,
            model=payload.model,
            api_key=effective_key,
        )

    if not result:
        raise HTTPException(status_code=502, detail="LLM generation failed across all configured API keys.")

    answer_text, in_tokens, out_tokens = result[0], int(result[1] or 0), int(result[2] or 0)
    wall_elapsed = round(time.perf_counter() - t0, 4)
    effective_elapsed = round(getattr(state.reasoning, "last_effective_latency", wall_elapsed), 4)

    actual_cost_usd = state.router.cost_estimator.calculate_cost(
        model_id=payload.model,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
    )

    session_usage = state.usage_tracker.record(
        client_id=client_id,
        endpoint="POST /ask",
        route=decision["route"],
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        actual_cost_usd=actual_cost_usd,
        estimated_cost_usd=decision["estimated_cost_usd"]["selected"],
        estimated_native_baseline_usd=decision["estimated_cost_usd"]["native"],
        latency_seconds=effective_elapsed,
    )

    return {
        "request_id": str(uuid.uuid4()),
        "answer": answer_text,
        "decision": decision,
        "actual_usage": {
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "actual_cost_usd": round(actual_cost_usd, 8),
        },
        "latency_seconds": {
            "effective": effective_elapsed,
            "wall_clock": wall_elapsed,
        },
        "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
        "session_usage": session_usage,
    }


# ---------------------------------------------------------------------------
# 7. POST /feedback
# ---------------------------------------------------------------------------
@app.post("/feedback")
def feedback(
    payload: FeedbackRequest,
    request: Request,
    response: Response,
    x_session_id: str | None = Header(default=None),
):
    client_id = _get_client_id(request, x_session_id)
    rl = _enforce_rate_limit(client_id, group="feedback", response=response)

    entry = state.feedback_store.record(client_id=client_id, payload=payload.model_dump())
    state.usage_tracker.record(client_id=client_id, endpoint="POST /feedback")

    return {
        "status": "recorded",
        "entry": entry,
        "feedback_summary": state.feedback_store.summary(),
        "rate_limit": {"limit": rl.limit, "remaining": rl.remaining, "reset_seconds": rl.reset_seconds},
    }
