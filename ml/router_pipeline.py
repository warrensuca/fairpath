"""
FairPath — Model-Agnostic Relative Advantage Router (Δp = p_pivot - p_native).

Instead of learning a single LLM's absolute accuracy (both_correct vs both_incorrect),
this pipeline collapses ties into class 0 and predicts relative route outcomes:
  0: tie          (both_correct OR both_incorrect — model-agnostic)
  1: native_wins  (native correct, pivot incorrect)
  2: pivot_wins   (pivot correct, native incorrect)

From P(0), P(1), P(2):
  delta_p                 = P(pivot_wins) - P(native_wins)   in [-1, 1]
  p_disagree              = P(pivot_wins) + P(native_wins)   in [0, 1]
  p_pivot_given_disagree  = P(pivot_wins) / p_disagree       in [0, 1]

Expected-utility routing rule (independent of baseline model accuracy):
  delta_EU = delta_p - lambda * (C_pivot - C_native)
  Route    = 'pivot' if delta_EU > 0 else 'native'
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
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from cost_estimator import CostEstimator, compute_relative_expected_utility
from features import CATEGORICAL_FEATURES, FEATURE_COLS, NUMERIC_FEATURES, extract_features

RELATIVE_CLASS_LABELS = {
    0: "tie",
    1: "native_wins",
    2: "pivot_wins",
}
# Backwards-compatible alias
CLASS_LABELS = RELATIVE_CLASS_LABELS

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "fairpath_router.joblib"


def build_relative_target(df: pd.DataFrame) -> np.ndarray:
    """
    Map (native_correct, pivot_correct) -> 3-class relative outcome:
      0: tie (both correct or both incorrect)
      1: native_wins
      2: pivot_wins
    """
    nat = df["native_correct"].astype(int).to_numpy()
    piv = df["pivot_correct"].astype(int).to_numpy()
    delta = piv - nat
    return np.where(delta == -1, 1, np.where(delta == 1, 2, 0))


def derive_relative_advantage(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From 3-class relative probabilities [P(tie), P(native_wins), P(pivot_wins)], derive:
      delta_p                = P(pivot_wins) - P(native_wins)
      p_disagree             = P(pivot_wins) + P(native_wins)
      p_pivot_given_disagree = P(pivot_wins) / max(p_disagree, 1e-8)
    """
    p_nat_win = probs[:, 1]
    p_piv_win = probs[:, 2]
    delta_p = p_piv_win - p_nat_win
    p_disagree = p_nat_win + p_piv_win
    p_piv_given_disagree = p_piv_win / np.clip(p_disagree, 1e-8, 1.0)
    return delta_p, p_disagree, p_piv_given_disagree


def build_xgb_pipeline(
    xgb_params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Create preprocessing + 3-class model-agnostic relative-outcome XGBoost pipeline."""
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "n_estimators": 250,
        "max_depth": 3,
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
    y_rel_true: np.ndarray,
    probs: np.ndarray,
    n_calib_bins: int = 8,
) -> dict[str, Any]:
    """
    Comprehensive diagnostics for the Model-Agnostic Relative Advantage Router:
      - 3-class relative outcome accuracy, macro/weighted F1, multiclass Brier, confusion matrix
      - Disagreement subset (pivot_wins vs native_wins): ROC-AUC, accuracy, macro F1, Brier score
      - Direct Δp regression error: MAE & RMSE vs true Δy in {-1, 0, +1}
      - Per-language disagreement AUC, accuracy, mean predicted Δp vs actual Δp
      - Calibration bins for P(pivot_wins | disagree)
    """
    y_pred = np.argmax(probs, axis=1)
    delta_p, p_disagree, p_piv_cond = derive_relative_advantage(probs)

    nat_true = df_eval["native_correct"].astype(int).to_numpy()
    piv_true = df_eval["pivot_correct"].astype(int).to_numpy()
    delta_y_true = (piv_true - nat_true).astype(float)

    # 3-class multiclass Brier score
    y_onehot = np.eye(3)[y_rel_true]
    multiclass_brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # Disagreement subset evaluation (where route choice actually changes correctness)
    dis_mask = y_rel_true != 0
    y_dis_bin = (y_rel_true[dis_mask] == 2).astype(int)  # 1 = pivot_wins, 0 = native_wins
    dis_scores = p_piv_cond[dis_mask]
    dis_preds = (dis_scores > 0.5).astype(int)

    dis_auc = float(roc_auc_score(y_dis_bin, dis_scores)) if len(np.unique(y_dis_bin)) > 1 else 0.5
    dis_acc = float(accuracy_score(y_dis_bin, dis_preds)) if len(y_dis_bin) else 0.0
    dis_macro_f1 = float(f1_score(y_dis_bin, dis_preds, average="macro", zero_division=0)) if len(y_dis_bin) else 0.0
    dis_brier = float(brier_score_loss(y_dis_bin, dis_scores)) if len(y_dis_bin) else 0.0

    # Calibration curve on disagreement subset
    if len(y_dis_bin) >= n_calib_bins:
        frac_pos, mean_pred = calibration_curve(y_dis_bin, dis_scores, n_bins=n_calib_bins, strategy="quantile")
        calib_dis_df = pd.DataFrame({"mean_pred_p_pivot_wins": mean_pred, "observed_pivot_win_rate": frac_pos})
    else:
        calib_dis_df = pd.DataFrame(columns=["mean_pred_p_pivot_wins", "observed_pivot_win_rate"])

    # Per-language breakdown
    per_lang_rows = []
    for lang, g_idx in df_eval.groupby("language").groups.items():
        mask = df_eval.index.isin(g_idx)
        yl_rel = y_rel_true[mask]
        yl_pred = y_pred[mask]
        l_dis = yl_rel != 0
        if l_dis.any() and len(np.unique(yl_rel[l_dis])) > 1:
            ly_bin = (yl_rel[l_dis] == 2).astype(int)
            l_scores = p_piv_cond[mask][l_dis]
            l_auc = float(roc_auc_score(ly_bin, l_scores))
            l_dis_acc = float(accuracy_score(ly_bin, (l_scores > 0.5).astype(int)))
        else:
            l_auc, l_dis_acc = float("nan"), float("nan")

        per_lang_rows.append({
            "language": lang,
            "n": int(mask.sum()),
            "n_disagree": int(l_dis.sum()),
            "disagree_auc": l_auc,
            "disagree_acc": l_dis_acc,
            "mean_pred_delta_p": float(delta_p[mask].mean()),
            "mean_actual_delta_p": float(delta_y_true[mask].mean()),
            "rel_3class_acc": float(accuracy_score(yl_rel, yl_pred)),
        })

    return {
        "overall": {
            "n": int(len(y_rel_true)),
            "n_disagree": int(dis_mask.sum()),
            "disagree_rate": float(dis_mask.mean()),
            "disagree_roc_auc": dis_auc,
            "disagree_accuracy": dis_acc,
            "disagree_macro_f1": dis_macro_f1,
            "disagree_brier": dis_brier,
            "delta_p_mae": float(mean_absolute_error(delta_y_true, delta_p)),
            "delta_p_rmse": float(root_mean_squared_error(delta_y_true, delta_p)),
            "rel_3class_accuracy": float(accuracy_score(y_rel_true, y_pred)),
            "rel_3class_macro_f1": float(f1_score(y_rel_true, y_pred, average="macro", zero_division=0)),
            "rel_3class_weighted_f1": float(f1_score(y_rel_true, y_pred, average="weighted", zero_division=0)),
            "rel_3class_brier": multiclass_brier,
            "mean_pred_delta_p": float(delta_p.mean()),
            "mean_actual_delta_p": float(delta_y_true.mean()),
        },
        "classification_report": classification_report(
            y_rel_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=[RELATIVE_CLASS_LABELS[i] for i in range(3)],
            zero_division=0,
        ),
        "disagreement_report": classification_report(
            y_dis_bin,
            dis_preds,
            labels=[0, 1],
            target_names=["native_wins", "pivot_wins"],
            zero_division=0,
        ),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_rel_true, y_pred, labels=[0, 1, 2]),
            index=[f"true_{RELATIVE_CLASS_LABELS[i]}" for i in range(3)],
            columns=[f"pred_{RELATIVE_CLASS_LABELS[i]}" for i in range(3)],
        ),
        "per_language": pd.DataFrame(per_lang_rows).sort_values("language").reset_index(drop=True),
        "calibration_disagreement": calib_dis_df,
    }


def simulate_routing_policy(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    lambdas: list[float] | None = None,
) -> pd.DataFrame:
    """
    Evaluate model-agnostic relative expected-utility routing across lambda values:
      delta_EU = delta_p - lambda * (C_p - C_n)
      Route    = 'pivot' if delta_EU > 0 else 'native'
    """
    if lambdas is None:
        lambdas = [0.0, 50.0, 200.0, 500.0, 1000.0, 5000.0]

    delta_p, _, _ = derive_relative_advantage(probs)
    nat_ok = df_eval["native_correct"].astype(float).to_numpy()
    piv_ok = df_eval["pivot_correct"].astype(float).to_numpy()
    c_n = df_eval["native_cost_usd"].astype(float).to_numpy()
    c_p = df_eval["pivot_cost_usd"].astype(float).to_numpy()
    delta_c = c_p - c_n

    oracle_ok = np.maximum(nat_ok, piv_ok)

    rows = []
    for lam in lambdas:
        delta_eu = delta_p - lam * delta_c
        choose_pivot = delta_eu > 0.0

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
    """Model-agnostic Relative Advantage Router (Δp = P(pivot_wins) - P(native_wins))."""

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
        y_rel = build_relative_target(df_train)
        fit_kwargs = {}
        if self.use_balanced_weights:
            fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_rel)
        self.pipeline.fit(X, y_rel, **fit_kwargs)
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
        y_rel = build_relative_target(df)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(df, y_rel, groups=df["question_id"]))

        df_train = df.iloc[train_idx]
        df_test = df.iloc[test_idx]

        overlap = set(df_train["question_id"]).intersection(set(df_test["question_id"]))
        assert not overlap, f"Leakage detected: {len(overlap)} shared question_ids!"

        self.fit(df_train)
        probs = self.predict_proba(df_test)
        y_test_rel = build_relative_target(df_test)

        metrics = evaluate_predictions(df_test, y_test_rel, probs)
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
        oof_probs = np.zeros((len(df), 3), dtype=float)
        y_rel_all = build_relative_target(df)

        for train_idx, val_idx in gkf.split(df, y_rel_all, groups=df["question_id"]):
            fold_model = build_xgb_pipeline(xgb_params=self.xgb_params, random_state=self.random_state)
            X_tr, y_tr = df.iloc[train_idx][FEATURE_COLS], y_rel_all[train_idx]
            fit_kwargs = {}
            if self.use_balanced_weights:
                fit_kwargs["classifier__sample_weight"] = compute_sample_weight("balanced", y_tr)
            fold_model.fit(X_tr, y_tr, **fit_kwargs)
            oof_probs[val_idx] = fold_model.predict_proba(df.iloc[val_idx][FEATURE_COLS])

        metrics = evaluate_predictions(df, y_rel_all, oof_probs)
        metrics["routing_sweep"] = simulate_routing_policy(df, oof_probs)
        return metrics

    def feature_importances(self) -> pd.DataFrame:
        """Return sorted feature importances from the fitted XGBoost model."""
        if not self.is_fitted:
            raise RuntimeError("FairPathRouter must be fitted first.")
        prep = self.pipeline.named_steps["preprocessor"]
        clf = self.pipeline.named_steps["classifier"]
        names = prep.get_feature_names_out()
        return (
            pd.DataFrame({"feature": names, "importance": clf.feature_importances_})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    def route(
        self,
        question: str,
        language: str,
        model_id: str = "gemini/gemini-3.5-flash-lite",
        task_type: str = "other",
        lam: float = 500.0,
        tau: float = 0.05,
        translation_price_per_million_chars: float = 0.0,
    ) -> dict[str, Any]:
        """
        End-to-end Model-Agnostic Relative Advantage Inference with UX friction threshold tau:
          1. Extract structural features + Joshi ordinal language tier
          2. Estimate native (C_n) and pivot (C_p) costs from pricing.csv
          3. Predict 3-class relative probabilities [P(tie), P(native_wins), P(pivot_wins)]
          4. Compute delta_p = P(pivot_wins) - P(native_wins) and P(pivot_wins | disagree)
          5. Compute delta_EU = delta_p - lambda * (C_p - C_n)
          6. Route to 'pivot' if delta_EU > tau else 'native'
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

        probs = self.predict_proba(X_one)
        delta_p_arr, p_dis_arr, p_piv_cond_arr = derive_relative_advantage(probs)
        delta_p = float(delta_p_arr[0])
        p_disagree = float(p_dis_arr[0])
        p_piv_given_disagree = float(p_piv_cond_arr[0])

        delta_c, delta_eu, decision = compute_relative_expected_utility(
            delta_p, c_n, c_p, lam=lam, tau=tau
        )
        suppressed_by_friction = bool(decision == "native" and delta_eu > 0.0 and tau > 0.0)
        pivot_recommended = bool(decision == "pivot" and delta_p > 0.05)

        return {
            "route": decision,
            "pivot_recommended": pivot_recommended,
            "suppressed_by_friction": suppressed_by_friction,
            "tau": float(tau),
            "delta_p": round(delta_p, 4),
            "p_disagree": round(p_disagree, 4),
            "p_pivot_given_disagree": round(p_piv_given_disagree, 4),
            "relative_probs": {
                RELATIVE_CLASS_LABELS[i]: round(float(probs[0, i]), 4) for i in range(3)
            },
            "cost_native_usd": c_n,
            "cost_pivot_usd": c_p,
            "delta_cost_usd": delta_c,
            "delta_eu": delta_eu,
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
                "version": "relative_advantage_v1",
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
