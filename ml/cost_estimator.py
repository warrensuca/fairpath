"""
FairPath — Deterministic Cost Estimator & Expected Utility Router (Sections 2 & 3).
Completely decoupled from the learned correctness classifier.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from features import normalize_iso

DEFAULT_PRICING_PATH = Path(__file__).resolve().parent / "pricing.csv"

# Empirical characters-per-token priors (used for pre-routing token estimation)
CHARS_PER_TOKEN: dict[str, float] = {
    "en": 4.0,
    "es": 3.6,
    "fr": 3.6,
    "de": 3.5,
    "sw": 3.2,
    "zh": 1.6,
    "ja": 1.5,
    "ko": 1.8,
    "th": 1.9,
    "bn": 2.2,
    "te": 2.0,
    "hi": 2.2,
    "ru": 2.6,
    "ar": 2.5,
}

# Approximate English character expansion factor relative to source language
EN_CHAR_RATIO: dict[str, float] = {
    "en": 1.0,
    "es": 0.92,
    "sw": 0.90,
    "zh": 2.40,
    "ja": 2.20,
    "th": 1.05,
    "bn": 0.95,
    "te": 0.90,
}

# Typical completion token budgets by benchmark/task family
DEFAULT_OUTPUT_TOKENS: dict[str, tuple[float, float]] = {
    # task_type -> (native_output_tokens, pivot_output_tokens)
    "mgsm": (250.0, 240.0),
    "default": (480.0, 480.0),
}


class CostEstimator:
    """Deterministic inference cost calculator backed by ml/pricing.csv."""

    def __init__(self, pricing_csv: str | Path = DEFAULT_PRICING_PATH):
        self.pricing_path = Path(pricing_csv)
        self.pricing_df = pd.read_csv(self.pricing_path)
        self._by_model: dict[str, dict[str, Any]] = {
            str(row["model_id"]).strip(): row.to_dict()
            for _, row in self.pricing_df.iterrows()
        }

    def get_pricing(self, model_id: str) -> dict[str, Any]:
        key = str(model_id).strip()
        if key not in self._by_model:
            available = sorted(self._by_model.keys())
            raise KeyError(
                f"Model '{model_id}' not found in {self.pricing_path}. "
                f"Available models: {available}"
            )
        return self._by_model[key]

    def calculate_cost(
        self,
        model_id: str,
        input_tokens: float,
        output_tokens: float,
        translation_cost_usd: float = 0.0,
    ) -> float:
        """
        C = (T_input * P_input + T_output * P_output) / 1e6 + C_translation
        """
        pricing = self.get_pricing(model_id)
        p_in = float(pricing["input_price_per_million"])
        p_out = float(pricing["output_price_per_million"])
        llm_cost = (float(input_tokens) * p_in + float(output_tokens) * p_out) / 1_000_000.0
        return llm_cost + float(translation_cost_usd)

    def estimate_tokens(
        self,
        question: str,
        language: str,
        route: str = "native",
        task_type: str = "other",
    ) -> tuple[float, float]:
        """Pre-routing deterministic estimate of (input_tokens, output_tokens)."""
        iso = normalize_iso(language)
        n_chars = max(len(question or ""), 1)

        out_nat, out_piv = (
            DEFAULT_OUTPUT_TOKENS["mgsm"]
            if "mgsm" in str(task_type).lower()
            else DEFAULT_OUTPUT_TOKENS["default"]
        )

        if route == "pivot":
            est_en_chars = n_chars * EN_CHAR_RATIO.get(iso, 1.0)
            est_in = est_en_chars / CHARS_PER_TOKEN["en"]
            return est_in, out_piv

        cpt = CHARS_PER_TOKEN.get(iso, 2.5)
        est_in = n_chars / cpt
        return est_in, out_nat

    def estimate_route_costs(
        self,
        question: str,
        language: str,
        model_id: str,
        task_type: str = "other",
        translation_price_per_million_chars: float = 0.0,
    ) -> tuple[float, float]:
        """Return (C_native_usd, C_pivot_usd) estimated before routing."""
        in_n, out_n = self.estimate_tokens(question, language, route="native", task_type=task_type)
        in_p, out_p = self.estimate_tokens(question, language, route="pivot", task_type=task_type)

        # Forward + back translation character cost if using a paid translation API
        trans_cost = 0.0
        if translation_price_per_million_chars > 0.0:
            est_out_chars = out_p * CHARS_PER_TOKEN["en"]
            total_trans_chars = len(question or "") + est_out_chars
            trans_cost = (total_trans_chars * translation_price_per_million_chars) / 1_000_000.0

        c_n = self.calculate_cost(model_id, in_n, out_n, translation_cost_usd=0.0)
        c_p = self.calculate_cost(model_id, in_p, out_p, translation_cost_usd=trans_cost)
        return c_n, c_p


def compute_expected_utility(
    p_native: float,
    p_pivot: float,
    c_native_usd: float,
    c_pivot_usd: float,
    lam: float = 0.0,
) -> tuple[float, float, str]:
    """
    EU_n = p_n - lambda * C_n
    EU_p = p_p - lambda * C_p
    Route = 'pivot' if EU_p > EU_n else 'native'
    """
    eu_n = float(p_native) - float(lam) * float(c_native_usd)
    eu_p = float(p_pivot) - float(lam) * float(c_pivot_usd)
    route = "pivot" if eu_p > eu_n else "native"
    return eu_n, eu_p, route


def compute_relative_expected_utility(
    delta_p: float,
    c_native_usd: float,
    c_pivot_usd: float,
    lam: float = 0.0,
    tau: float = 0.0,
) -> tuple[float, float, str]:
    """
    Model-agnostic relative expected utility with UX friction threshold tau:
      delta_C  = C_p - C_n
      delta_EU = delta_p - lambda * delta_C
      Route    = 'pivot' if delta_EU > tau else 'native'
    """
    delta_c = float(c_pivot_usd) - float(c_native_usd)
    delta_eu = float(delta_p) - float(lam) * delta_c
    route = "pivot" if delta_eu > float(tau) else "native"
    return delta_c, delta_eu, route
