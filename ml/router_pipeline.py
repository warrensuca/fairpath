"""
FairPath — 4-Class Correctness Classifier, Grouped Evaluation, Calibration & Inference Pipeline.
Implements Sections 1, 3, 7, 8, and 9 of the FairPath Model Pipeline Specifications.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from cost_estimator import CostEstimator, compute_expected_utility
from features import CATEGORICAL_FEATURES, FEATURE_COLS, NUMERIC_FEATURES, extract_features

CLASS_LABELS = {
    0: "both_correct",
    1: "both_incorrect",
    2: "native_only",
    3: "pivot_only",
}

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "fairpath_router.joblib"


def derive_route_probs(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    From 4-class probabilities P(0..3), derive individual route correctness probabilities:
      p_n = P(0) + P(2)
      p_p = P(0) + P(3)
    """
    p_n = probs[:, 0] + probs[:, 2]
    p_p = probs[:, 0] + probs[:, 3]
    return p_n, p_p


def build_xgb_pipeline(
    xgb_params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Create the preprocessing + 4-class XGBoost pipeline."""
    params = {
        "objective": "multi:softprob",
        "num_class": 4,
        "eval_metric": "mlogloss",
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 2.0,
        "random_state": random_state,
        "n_jobs": -1,
    }
    if xgb_params:
        params.update(xgb_params)

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", xgb.XGBClassifier(**params)),
    ])


def evaluate_predictions(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    n_calib_bins: int = 10,
) -> dict[str, Any]:
    """
    Compute Section 8 classification & probability calibration metrics:
      - Overall accuracy, macro F1, weighted F1, per-class precision/recall/F1, confusion matrix
      - Per-language accuracy & macro F1
      - Brier scores for p_n, p_p, and multiclass Brier score
      - Calibration reliability bin tables for p_n and p_p
    """
    y_pred = np.argmax(probs, axis=1)
    p_n, p_p = derive_route_probs(probs)
    nat_true = df_eval["native_correct"].astype(int).to_numpy()
    piv_true = df_eval["pivot_correct"].astype(int).to_numpy()

    # Multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2
    y_onehot = np.eye(4)[y_true]
    multiclass_brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    brier_native = float(brier_score_loss(nat_true, p_n))
    brier_pivot = float(brier_score_loss(piv_true, p_p))

    # Reliability curves (calibration bins)
    frac_pos_n, mean_pred_n = calibration_curve(nat_true, p_n, n_bins=n_calib_bins, strategy="quantile")
    frac_pos_p, mean_pred_p = calibration_curve(piv_true, p_p, n_bins=n_calib_bins, strategy="quantile")

    calib_native_df = pd.DataFrame({"mean_pred_prob": mean_pred_n, "observed_freq": frac_pos_n})
    calib_pivot_df = pd.DataFrame({"mean_pred_prob": mean_pred_p, "observed_freq": frac_pos_p})

    # Per-language metrics
    per_lang_rows = []
    for lang, g_idx in df_eval.groupby("language").groups.items():
        mask = df_eval.index.isin(g_idx)
        yl_true = y_true[mask]
        yl_pred = y_pred[mask]
        per_lang_rows.append({
            "language": lang,
            "n": int(mask.sum()),
            "accuracy": accuracy_score(yl_true, yl_pred),
            "macro_f1": f1_score(yl_true, yl_pred, average="macro", zero_division=0),
            "brier_native": brier_score_loss(nat_true[mask], p_n[mask]),
            "brier_pivot": brier_score_loss(piv_true[mask], p_p[mask]),
        })

    return {
        "overall": {
            "n": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "multiclass_brier": multiclass_brier,
            "brier_native": brier_native,
            "brier_pivot": brier_pivot,
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3],
            target_names=[CLASS_LABELS[i] for i in range(4)],
            zero_division=0,
        ),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]),
            index=[f"true_{CLASS_LABELS[i]}" for i in range(4)],
            columns=[f"pred_{CLASS_LABELS[i]}" for i in range(4)],
        ),
        "per_language": pd.DataFrame(per_lang_rows).sort_values("language").reset_index(drop=True),
        "calibration_native": calib_native_df,
        "calibration_pivot": calib_pivot_df,
    }


def simulate_routing_policy(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    lambdas: list[float] | None = None,
) -> pd.DataFrame:
    """
    Evaluate expected-utility routing across a sweep of lambda values against
    Always-Native, Always-Pivot, and Oracle baselines.
    """
    if lambdas is None:
        lambdas = [0.0, 50.0, 200.0, 500.0, 1000.0, 5000.0]

    p_n, p_p = derive_route_probs(probs)
    nat_ok = df_eval["native_correct"].astype(float).to_numpy()
    piv_ok = df_eval["pivot_correct"].astype(float).to_numpy()
    c_n = df_eval["native_cost_usd"].astype(float).to_numpy()
    c_p = df_eval["pivot_cost_usd"].astype(float).to_numpy()

    oracle_ok = np.maximum(nat_ok, piv_ok)

    rows = []
    for lam in lambdas:
        eu_n = p_n - lam * c_n
        eu_p = p_p - lam * c_p
        choose_pivot = eu_p > eu_n

        routed_ok = np.where(choose_pivot, piv_ok, nat_ok)
        routed_cost = np.where(choose_pivot, c_p, c_n)
        routed_util = routed_ok - lam * routed_cost

        rows.append({
            "lambda": lam,
            "pivot_rate_%": float(choose_pivot.mean() * 100),
            "router_acc_%": float(routed_ok.mean() * 100),
            "native_acc_%": float(nat_ok.mean() * 100),
            "pivot_acc_%": float(piv_ok.mean() * 100),
            "oracle_acc_%": float(oracle_ok.mean() * 100),
            "router_cost_usd": float(routed_cost.sum()),
            "native_cost_usd": float(c_n.sum()),
            "pivot_cost_usd": float(c_p.sum()),
            "avg_utility": float(routed_util.mean()),
        })

    return pd.DataFrame(rows)


class FairPathRouter:
    """End-to-end FairPath 4-class correctness predictor + expected-utility router."""

    def __init__(
        self,
        pricing_csv: str | Path | None = None,
        use_balanced_weights: bool = False,
        xgb_params: dict[str, Any] | None = None,
        random_state: int = 42,
    ):
        self.cost_estimator = CostEstimator(pricing_csv) if pricing_csv else CostEstimator()
        self.use_balanced_weights = use_balanced_weights
        self.xgb_params = xgb_params
        self.random_state = random_state
        self.pipeline: Pipeline = build_xgb_pipeline(xgb_params=xgb_params, random_state=random_state)
        self.is_fitted = False

    def fit(self, df_train: pd.DataFrame) -> "FairPathRouter":
        X = df_train[FEATURE_COLS]
        y = df_train["classification_target"].astype(int).to_numpy()
        fit_kwargs = {}
        if self.use_balanced_weights:
            fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y)
        self.pipeline.fit(X, y, **fit_kwargs)
        self.is_fitted = True
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("FairPathRouter must be fitted before calling predict_proba().")
        return self.pipeline.predict_proba(df[FEATURE_COLS])

    def evaluate_grouped_holdout(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict[str, Any]:
        """Train/test split strictly grouped by `question_id` (zero cross-language leakage)."""
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(df, df["classification_target"], groups=df["question_id"]))

        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        # Verify zero question_id overlap between splits
        overlap = set(df_train["question_id"]).intersection(set(df_test["question_id"]))
        assert not overlap, f"Leakage detected: {len(overlap)} shared question_ids!"

        self.fit(df_train)
        probs = self.predict_proba(df_test)
        y_test = df_test["classification_target"].astype(int).to_numpy()

        metrics = evaluate_predictions(df_test, y_test, probs)
        metrics["routing_sweep"] = simulate_routing_policy(df_test, probs)
        metrics["split_info"] = {
            "train_rows": len(df_train),
            "test_rows": len(df_test),
            "train_questions": int(df_train["question_id"].nunique()),
            "test_questions": int(df_test["question_id"].nunique()),
        }
        return metrics

    def evaluate_grouped_cv(self, df: pd.DataFrame, n_splits: int = 5) -> dict[str, Any]:
        """Out-of-fold 5-fold GroupKFold cross-validation grouped by `question_id`."""
        gkf = GroupKFold(n_splits=n_splits)
        oof_probs = np.zeros((len(df), 4), dtype=float)
        y_all = df["classification_target"].astype(int).to_numpy()

        for train_idx, val_idx in gkf.split(df, y_all, groups=df["question_id"]):
            fold_model = build_xgb_pipeline(xgb_params=self.xgb_params, random_state=self.random_state)
            X_tr, y_tr = df.iloc[train_idx][FEATURE_COLS], y_all[train_idx]
            fit_kwargs = {}
            if self.use_balanced_weights:
                fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_tr)
            fold_model.fit(X_tr, y_tr, **fit_kwargs)
            oof_probs[val_idx] = fold_model.predict_proba(df.iloc[val_idx][FEATURE_COLS])

        metrics = evaluate_predictions(df, y_all, oof_probs)
        metrics["routing_sweep"] = simulate_routing_policy(df, oof_probs)
        return metrics

    def route(
        self,
        question: str,
        language: str,
        model_id: str = "gemini/gemini-3.5-flash-lite",
        task_type: str = "other",
        lam: float = 0.0,
        translation_price_per_million_chars: float = 0.0,
    ) -> dict[str, Any]:
        """
        Section 9 End-to-End Inference Pipeline:
          1. Receive question, target language, and reasoning model
          2. Extract structural features + Joshi ordinal language tier
          3. Estimate native (C_n) and pivot (C_p) costs from pricing CSV
          4. Predict 4-class outcome probabilities P(0..3)
          5. Derive p_n = P(0)+P(2), p_p = P(0)+P(3)
          6. Compute EU_n and EU_p using lambda
          7. Route to 'pivot' if EU_p > EU_n else 'native'
        """
        feats = extract_features(question=question, language=language, task_type=task_type)
        X_one = pd.DataFrame([feats])[FEATURE_COLS]

        c_n, c_p = self.cost_estimator.estimate_route_costs(
            question=question,
            language=language,
            model_id=model_id,
            task_type=task_type,
            translation_price_per_million_chars=translation_price_per_million_chars,
        )

        probs = self.predict_proba(X_one)[0]
        p_n = float(probs[0] + probs[2])
        p_p = float(probs[0] + probs[3])

        eu_n, eu_p, decision = compute_expected_utility(p_n, p_p, c_n, c_p, lam=lam)

        return {
            "route": decision,
            "p_native": round(p_n, 4),
            "p_pivot": round(p_p, 4),
            "probs": {CLASS_LABELS[i]: round(float(probs[i]), 4) for i in range(4)},
            "cost_native_usd": c_n,
            "cost_pivot_usd": c_p,
            "eu_native": eu_n,
            "eu_pivot": eu_p,
            "lambda": lam,
            "language": language,
            "model_id": model_id,
            "features": feats,
        }

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "pricing_path": str(self.cost_estimator.pricing_path),
                "use_balanced_weights": self.use_balanced_weights,
                "xgb_params": self.xgb_params,
                "random_state": self.random_state,
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "FairPathRouter":
        payload = joblib.load(path)
        router = cls(
            pricing_csv=payload["pricing_path"],
            use_balanced_weights=payload["use_balanced_weights"],
            xgb_params=payload["xgb_params"],
            random_state=payload["random_state"],
        )
        router.pipeline = payload["pipeline"]
        router.is_fitted = True
        return router
