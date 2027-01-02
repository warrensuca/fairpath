"""
FairPath — Training Dataset Builder (Section 6).
Assembles one row per (question, language) pair with shared `question_id` across
languages so grouped train/test splits prevent cross-language leakage.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cost_estimator import CostEstimator
from features import FEATURE_COLS, extract_features

DEFAULT_LANGUAGES = ["zh", "es", "sw", "te", "th", "bn"]
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "gemini__gemini-3.5-flash-lite"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "training_data.csv"


def get_target(native_correct: bool, pivot_correct: bool) -> int:
    """
    Four-class correctness outcome:
      0: Both native and pivot correct
      1: Both native and pivot incorrect
      2: Native correct, pivot incorrect
      3: Native incorrect, pivot correct
    """
    if native_correct and pivot_correct:
        return 0
    elif not native_correct and not pivot_correct:
        return 1
    elif native_correct and not pivot_correct:
        return 2
    else:
        return 3


def _find_pivot_csv(results_dir: Path, prefix: str, prefer_gt: bool = True) -> Path | None:
    """Locate the best available pivot CSV (preferring Google Translate ablation if present)."""
    candidates = (
        [f"{prefix}_gt_pivoted.csv", f"{prefix}_pivoted.csv", f"{prefix}_madlad_pivoted.csv"]
        if prefer_gt
        else [f"{prefix}_pivoted.csv", f"{prefix}_madlad_pivoted.csv", f"{prefix}_gt_pivoted.csv"]
    )
    for name in candidates:
        p = results_dir / name
        if p.exists():
            return p
    return None


def build_training_dataset(
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    model_id: str = "gemini/gemini-3.5-flash-lite",
    languages: list[str] | None = None,
    include_mmlu: bool = True,
    include_mgsm: bool = True,
    prefer_gt_pivot: bool = True,
    exclude_stale_mmlu: bool = True,
    pricing_csv: str | Path | None = None,
    save_path: str | Path | None = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """
    Pair native and pivot benchmark CSVs into the FairPath Section 6 schema.
    Returns a DataFrame indexed by `language_question_id`.
    """
    results_path = Path(results_dir)
    langs = languages or DEFAULT_LANGUAGES
    estimator = CostEstimator(pricing_csv) if pricing_csv else CostEstimator()

    records: list[dict] = []

    # 1. MMLU-ProX-Lite
    if include_mmlu:
        for lang in langs:
            nat_path = results_path / f"mmlu_prox_lite_{lang}.csv"
            piv_path = _find_pivot_csv(results_path, f"mmlu_prox_lite_{lang}", prefer_gt=prefer_gt_pivot)
            if not nat_path.exists() or piv_path is None:
                continue

            nat_df = pd.read_csv(nat_path)
            piv_df = pd.read_csv(piv_path)

            # Skip stale pre-zero-shot truncated runs (e.g. old 5-shot bn_pivoted)
            if exclude_stale_mmlu and piv_df["is_correct"].mean() < 0.15:
                print(
                    f"[dataset_builder] Skipping stale MMLU file {piv_path.name} "
                    f"(acc={piv_df['is_correct'].mean()*100:.2f}%)"
                )
                continue

            merged = nat_df.merge(
                piv_df[["subtask", "doc_id", "is_correct", "input_tokens", "output_tokens"]],
                on=["subtask", "doc_id"],
                suffixes=("_nat", "_piv"),
            )

            for _, row in merged.iterrows():
                domain = str(row["subtask"]).replace(f"mmlu_prox_lite_{lang}_", "")
                doc_id = row["doc_id"]
                q_id = f"mmlu_prox_lite::{domain}::{doc_id}"
                lq_id = f"{q_id}::{lang}"

                nat_ok = bool(row["is_correct_nat"] == 1.0)
                piv_ok = bool(row["is_correct_piv"] == 1.0)

                nat_in = 0.0 if pd.isna(row["input_tokens_nat"]) else float(row["input_tokens_nat"])
                nat_out = 0.0 if pd.isna(row["output_tokens_nat"]) else float(row["output_tokens_nat"])
                piv_in = 0.0 if pd.isna(row["input_tokens_piv"]) else float(row["input_tokens_piv"])
                piv_out = 0.0 if pd.isna(row["output_tokens_piv"]) else float(row["output_tokens_piv"])

                feats = extract_features(str(row["question"]), language=lang, task_type=domain)
                records.append({
                    "question_id": q_id,
                    "language_question_id": lq_id,
                    "language": lang,
                    "benchmark": "mmlu_prox_lite",
                    **feats,
                    "native_correct": nat_ok,
                    "pivot_correct": piv_ok,
                    "native_cost_usd": estimator.calculate_cost(model_id, nat_in, nat_out),
                    "pivot_cost_usd": estimator.calculate_cost(model_id, piv_in, piv_out),
                    "classification_target": get_target(nat_ok, piv_ok),
                    "native_input_tokens": nat_in,
                    "native_output_tokens": nat_out,
                    "pivot_input_tokens": piv_in,
                    "pivot_output_tokens": piv_out,
                })

    # 2. MGSM
    if include_mgsm:
        for lang in langs:
            nat_path = results_path / f"mgsm_direct_{lang}.csv"
            piv_path = _find_pivot_csv(results_path, f"mgsm_direct_{lang}", prefer_gt=prefer_gt_pivot)
            if not nat_path.exists() or piv_path is None:
                continue

            nat_df = pd.read_csv(nat_path).drop_duplicates(subset=["doc_id"])
            piv_df = pd.read_csv(piv_path).drop_duplicates(subset=["doc_id"])

            merged = nat_df.merge(
                piv_df[["doc_id", "is_correct", "input_tokens", "output_tokens"]],
                on="doc_id",
                suffixes=("_nat", "_piv"),
            )

            for _, row in merged.iterrows():
                doc_id = row["doc_id"]
                q_id = f"mgsm::{doc_id}"
                lq_id = f"{q_id}::{lang}"

                nat_ok = bool(row["is_correct_nat"] == 1.0)
                piv_ok = bool(row["is_correct_piv"] == 1.0)

                nat_in = 0.0 if pd.isna(row["input_tokens_nat"]) else float(row["input_tokens_nat"])
                nat_out = 0.0 if pd.isna(row["output_tokens_nat"]) else float(row["output_tokens_nat"])
                piv_in = 0.0 if pd.isna(row["input_tokens_piv"]) else float(row["input_tokens_piv"])
                piv_out = 0.0 if pd.isna(row["output_tokens_piv"]) else float(row["output_tokens_piv"])

                feats = extract_features(str(row["question"]), language=lang, task_type="mgsm_math")
                records.append({
                    "question_id": q_id,
                    "language_question_id": lq_id,
                    "language": lang,
                    "benchmark": "mgsm",
                    **feats,
                    "native_correct": nat_ok,
                    "pivot_correct": piv_ok,
                    "native_cost_usd": estimator.calculate_cost(model_id, nat_in, nat_out),
                    "pivot_cost_usd": estimator.calculate_cost(model_id, piv_in, piv_out),
                    "classification_target": get_target(nat_ok, piv_ok),
                    "native_input_tokens": nat_in,
                    "native_output_tokens": nat_out,
                    "pivot_input_tokens": piv_in,
                    "pivot_output_tokens": piv_out,
                })

    if not records:
        raise ValueError(f"No paired native/pivot benchmark files found in {results_path}")

    df = pd.DataFrame(records).set_index("language_question_id", drop=False)

    # Sanity check: all required feature columns exist
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing expected feature columns: {missing}")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f"[dataset_builder] Saved {len(df)} rows ({df['question_id'].nunique()} unique questions) -> {out}")

    return df


if __name__ == "__main__":
    build_training_dataset()
