"""
FairPath API — Pydantic v2 Request & Response Schemas.
"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    q: str = Field(..., min_length=1, description="Input question / prompt.")
    model: str = Field(
        default="gemini/gemini-3.5-flash-lite",
        description="Target reasoning model identifier (must exist in ml/pricing.csv).",
    )
    api_key: str | None = Field(
        default=None,
        description="Optional provider API key override (falls back to server .env key).",
    )
    language: str | None = Field(
        default=None,
        description="Optional ISO-639-1 language code. Auto-detected if omitted.",
    )
    task_type: str = Field(
        default="other",
        description="Domain or benchmark category (e.g., math, biology, law, mgsm_math, other).",
    )
    lam: float = Field(
        default=500.0,
        ge=0.0,
        description="Expected-utility cost tradeoff parameter lambda (EU = p - lambda * C).",
    )
    tau: float = Field(
        default=0.05,
        ge=0.0,
        le=0.5,
        description="UX friction threshold tau (pivot only if delta_EU > tau).",
    )
    force_route: Literal["native", "pivot"] | None = Field(
        default=None,
        description="Optional manual route override for A/B testing or user preference.",
    )


class TranslateRequest(BaseModel):
    q: str | None = Field(default=None, description="Single input text to translate.")
    texts: list[str] | None = Field(
        default=None,
        description="Batch of DOM text-node strings to translate in-place while preserving 1-to-1 order.",
    )
    source_language: str | None = Field(
        default=None,
        description="Optional source ISO language code. Auto-detected if omitted.",
    )
    target_language: str = Field(
        default="en",
        description="Target ISO language code (default: 'en').",
    )


class RoutedQuestionRequest(BaseModel):
    q: str = Field(..., min_length=1, description="Input question / prompt.")
    language: str | None = Field(
        default=None,
        description="Optional ISO language code. Auto-detected if omitted.",
    )
    model: str = Field(
        default="gemini/gemini-3.5-flash-lite",
        description="Model ID used for cost estimation from ml/pricing.csv.",
    )
    task_type: str = Field(
        default="other",
        description="Domain or benchmark category.",
    )
    lam: float = Field(
        default=500.0,
        ge=0.0,
        description="Expected-utility cost tradeoff parameter lambda.",
    )
    tau: float = Field(
        default=0.05,
        ge=0.0,
        le=0.5,
        description="UX friction threshold tau (pivot only if delta_EU > tau).",
    )


class FeedbackRequest(BaseModel):
    request_id: str | None = Field(
        default=None,
        description="Optional request_id returned by /ask, /route, or /routed_question.",
    )
    helpful: bool | None = Field(
        default=None,
        description="Whether the response/routing was helpful.",
    )
    rating: int | None = Field(
        default=None,
        ge=1,
        le=5,
        description="Optional 1-5 quality rating.",
    )
    latency_issue: bool = Field(
        default=False,
        description="Flag indicating unacceptable response latency.",
    )
    route_taken: Literal["native", "pivot"] | None = Field(
        default=None,
        description="Route that was executed.",
    )
    preferred_route: Literal["native", "pivot"] | None = Field(
        default=None,
        description="User's preferred route override (if different from route_taken).",
    )
    comment: str | None = Field(
        default=None,
        max_length=2000,
        description="Optional free-text feedback.",
    )


class DecisionMetadata(BaseModel):
    route: Literal["native", "pivot"]
    pivot_recommended: bool = False
    suppressed_by_friction: bool = False
    route_overridden: bool = False
    delta_p: float
    p_disagree: float
    p_pivot_given_disagree: float
    relative_probabilities: dict[str, float]
    delta_cost_usd: float
    delta_eu: float
    lambda_value: float
    tau: float
    language: str
    language_auto_detected: bool
    model_id: str
    estimated_tokens: dict[str, dict[str, float]]
    estimated_cost_usd: dict[str, float]
    pricing_per_million_usd: dict[str, float]
    features: dict[str, Any]
