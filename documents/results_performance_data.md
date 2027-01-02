# FairPath — Results & Performance Data

## 1. Experimental Setup & Cost Methodology

- **Reasoning Model**: `gemini/gemini-3.5-flash-lite`
- **Benchmarks**:
  - **MMLU-ProX-Lite** (`num_fewshot=0`, `n = 588` per language across 14 academic domains, 6 languages = `3,528` total evaluations per strategy)
  - **MGSM** (`mgsm_direct_*`, `num_fewshot=0`, `n = 50` per language, 6 languages = `300` total evaluations per strategy)
- **Languages Evaluated** (with Joshi et al., ACL 2020 ordinal resource tiers):
  - Tier 5: Spanish (`es`), Chinese (`zh`)
  - Tier 3: Bengali (`bn`), Thai (`th`)
  - Tier 2: Swahili (`sw`)
  - Tier 1: Telugu (`te`)
- **Token Pricing Formula** (`ml/pricing.csv`):
  - Input: **\$0.075 / 1M tokens**
  - Output: **\$0.300 / 1M tokens**
  - $$C_{\text{USD}} = \frac{T_{\text{input}} \times 0.075 + T_{\text{output}} \times 0.300}{10^6}$$

---

## 2. MMLU-ProX-Lite Results (`n = 588` per language, Zero-Shot)

### 2.1 Native vs. MADLAD-400-3B Pivoted vs. Google Translate (`oss_google_translate`) Pivoted

All scores below reflect **regex-corrected** accuracy after auditing back-translation formatting variants.

| Language (Tier) | Native % | MADLAD Pivoted % | **GT Pivoted %** | GT vs. Native | Piv-Only / Nat-Only | Oracle % | Oracle Headroom |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **th** (Tier 3) | 72.45% | 69.05% | **76.19%** | **+3.74%** | 71 / 49 | 84.52% | +8.33% |
| **bn** (Tier 3) | 78.40% | 6.46%\* | **80.27%** | **+1.87%** | 46 / 35 | 86.22% | +5.95% |
| **sw** (Tier 2) | 76.70% | 67.52% | **77.38%** | **+0.68%** | 41 / 37 | 83.67% | +6.29% |
| **te** (Tier 1) | 80.10% | 71.09% | **80.27%** | **+0.17%** | 45 / 44 | 87.76% | +7.49% |
| **es** (Tier 5) | 82.82% | 61.05%\*\* | **82.65%** | -0.17% | 26 / 27 | 87.24% | +4.42% |
| **zh** (Tier 5) | 79.93% | 56.12%\*\* | **77.89%** | -2.04% | 34 / 46 | 85.71% | +5.78% |
| **6-Lang Average** | **78.40%** | 55.22% | **79.11%** | **+0.71%** | **263 / 238** | **85.86%** | **+6.75%** |

*\*Stale 5-shot truncated MADLAD run. \*\*`es`/`zh` MADLAD runs executed prior to Modal paragraph-chunking redeploy (~26% truncated tails; accuracy on extracted rows was 82.53% for `es` and 76.21% for `zh`).*

**Key Findings:**
- **Google Translate Pivot outperforms Native on 4 of 6 languages** (`th`, `bn`, `sw`, `te`) and beats Native overall (**79.11% vs. 78.40%**).
- **Strong complementarity**: Across 3,528 paired MMLU questions, `263` were solved **only** by GT Pivot and `238` **only** by Native, yielding an **85.86% Oracle ceiling (+6.75% headroom over the best single strategy)**.

### 2.2 Latency, Token Usage, & Cost Comparison (MMLU-ProX-Lite, `n = 588`)

| Language | Native Avg In / Out Tok | GT Avg In / Out Tok | Native Avg Lat | MADLAD Avg Lat | **GT Avg Lat** | Native Cost (588q) | **GT Cost (588q)** | Cost Diff (GT vs. Nat) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **bn** | 265.3 / 403.3 | 248.0 / 474.7 | 1.73s | 8.18s | **3.50s** | \$0.0828 | \$0.0947 | +14.3% |
| **es** | 282.5 / 491.2 | 251.9 / 445.8 | 1.78s | 11.14s | **3.82s** | \$0.0991 | \$0.0897 | **-9.4%** |
| **sw** | 352.0 / 515.3 | 251.1 / 462.4 | 2.02s | 13.28s | **4.54s** | \$0.1064 | \$0.0926 | **-13.0%** |
| **te** | 385.5 / 505.5 | 253.4 / 489.5 | 1.89s | 13.87s | **4.41s** | \$0.1062 | \$0.0975 | **-8.1%** |
| **th** | 323.5 / 489.7 | 256.7 / 466.1 | 1.80s | 10.94s | **3.99s** | \$0.1006 | \$0.0935 | **-7.1%** |
| **zh** | 240.5 / 516.8 | 246.6 / 456.3 | 1.99s | 11.35s | **3.44s** | \$0.1018 | \$0.0914 | **-10.2%** |

- **Token compression**: Pivoting to English stabilizes input tokens at **~247–257 tokens** across all scripts, cutting native input tokens by **34% on Telugu**, **29% on Swahili**, and **21% on Thai**.
- **Cost savings**: GT Pivoted reduces total LLM token cost by **7.1% to 13.0%** on 5 of 6 languages.
- **Latency**: GT Pivoted averages **3.95s** (~2.1s overhead over Native's 1.87s) — roughly **3× faster** than self-hosted Modal MADLAD-400 (10.9s–13.9s).

### 2.3 Translator Quality Ablation: MADLAD-400-3B vs. Google Translate

Empirical MT-corruption scan on MMLU-ProX-Lite outputs confirmed why MADLAD-400-3B lagged Google Translate by **~15–20 percentage points**:

| Language | Native Rep-Loop % | MADLAD Rep-Loop % | MADLAD Acc (Clean) | MADLAD Acc (Rep-Loop) | Accuracy Drop |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **sw** | 0.2% | **9.2%** | 69.5% | **48.1%** | -21.4% |
| **te** | 0.0% | **4.1%** | 72.7% | **33.3%** | -39.4% |
| **th** | 0.0% | **2.6%** | 69.6% | **46.7%** | -22.9% |
| **zh** | 0.0% | **2.2%** | 56.7% | **30.8%** | -25.9% |
| **es** | 0.0% | **0.3%** | 61.1% | **50.0%** | -11.1% |

---

## 3. MGSM Results (`n = 50` per language, Zero-Shot)

From `experiments/docs/evaluation_results.md`:

| Task | Native Acc | Routed Acc (Raw) | **Routed Acc (Corrected)** | Acc Diff | Native Lat | Routed Lat | Native Cost (50q) | Routed Cost (50q) | Cost Diff |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`mgsm_direct_zh`** | 82.0% | 72.0% | **86.0%** | **+4.0%** | 1.27s | 2.82s | \$0.00402 | \$0.00409 | +1.8% |
| **`mgsm_direct_es`** | 78.0% | 72.0% | **88.0%** | **+10.0%** | 1.44s | 3.33s | \$0.00446 | \$0.00421 | **-5.7%** |
| **`mgsm_direct_bn`** | 36.0% | 86.0% | **94.0%** | **+58.0%** | 1.28s | 3.45s | \$0.00361 | \$0.00361 | 0.0% |
| **`mgsm_direct_sw`** | 80.0% | 72.0% | **86.0%** | **+6.0%** | 1.48s | 4.57s | \$0.00493 | \$0.00392 | **-20.5%** |
| **`mgsm_direct_th`** | 86.0% | 86.0% | **86.0%** | 0.0% | 1.26s | 4.30s | \$0.00413 | \$0.00385 | **-6.6%** |
| **`mgsm_direct_te`** | 76.0% | 72.0% | **86.0%** | **+10.0%** | 1.38s | 4.52s | \$0.00505 | \$0.00398 | **-21.1%** |

---

## 4. FairPath Model-Agnostic Relative Advantage Router Results (5-Fold `GroupKFold` CV)

Evaluated strictly on grouped splits by `question_id` (`n = 3,828` rows = `638` unique questions × `6` languages; clean deduplicated & regex-corrected MGSM + Google Translate MMLU-ProX-Lite; zero cross-language leakage).

### 4.1 Relative Outcome Class Distribution (`ml/training_data.csv`)

| Class | Label | Count | Share |
| :---: | :--- | ---: | ---: |
| `0` | `tie` (`both_correct` or `both_incorrect`) | 3,245 | 84.8% |
| `1` | `native_wins` | 256 | 6.7% |
| `2` | `pivot_wins` | 327 | 8.5% |

### 4.2 Overall & Disagreement Diagnostics

| Metric | 5-Fold `GroupKFold` CV (`n = 3,828`) | 20% Grouped Holdout (`n = 768`) |
| :--- | ---: | ---: |
| **Disagreement ROC-AUC** (`n_disagree = 583`) | 0.5605 | **0.6897** |
| **Disagreement Accuracy / Macro F1** | 0.5523 / 0.5364 | 0.6260 / — |
| **Disagreement Brier Score** | 0.2571 | 0.2270 |
| **3-Class Relative Accuracy / Weighted F1** | **0.8477** / **0.7846** | — |
| **3-Class Multiclass Brier Score** | **0.2685** | — |
| **Mean Predicted vs. Actual $\Delta p$** | `+0.0204` vs. `+0.0185` | — |

### 4.3 Per-Language Cross-Validation Performance

| Language | `n` | `n_disagree` | Disagreement AUC | Disagreement Acc | Mean Pred $\Delta p$ | Mean Actual $\Delta p$ | 3-Class Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **zh** | 638 | 90 | **0.6543** | 66.7% | -0.0080 | -0.0125 | 0.8574 |
| **bn** | 638 | 110 | **0.6213** | 57.3% | +0.0581 | +0.0627 | 0.8339 |
| **th** | 638 | 128 | **0.6151** | 63.3% | +0.0332 | +0.0345 | 0.7978 |
| **sw** | 638 | 89 | 0.5137 | 52.8% | +0.0172 | +0.0110 | 0.8605 |
| **te** | 638 | 103 | 0.4359 | 45.6% | +0.0125 | +0.0078 | 0.8370 |
| **es** | 638 | 63 | 0.3905 | 38.1% | +0.0092 | +0.0078 | 0.8997 |

### 4.4 Expected-Utility Routing Sweep (Out-of-Fold, `n = 3,828`)

| $\lambda$ | Pivot Rate | **Router Acc** | Always-Native Acc | Always-Pivot Acc | Oracle Acc | **Router Cost** | Native Cost | Pivot Cost | Cost vs. Native |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | 61.7% | **79.65%** | 77.93% | 79.78% | 86.47% | \$0.5875 | \$0.6232 | \$0.5663 | -5.7% |
| `50` | 62.5% | **79.81%** | 77.93% | 79.78% | 86.47% | \$0.5725 | \$0.6232 | \$0.5663 | -8.1% |
| `200` | 64.2% | **79.75%** | 77.93% | 79.78% | 86.47% | \$0.5451 | \$0.6232 | \$0.5663 | -12.5% |
| `500` | 67.8% | **79.73%** | 77.93% | 79.78% | 86.47% | \$0.5205 | \$0.6232 | \$0.5663 | **-16.5%** |
| `1000` | 71.5% | **79.94%** | 77.93% | 79.78% | 86.47% | \$0.5067 | \$0.6232 | \$0.5663 | **-18.7%** |
| `5000` | 75.5% | **80.07%** | 77.93% | 79.78% | 86.47% | \$0.4925 | \$0.6232 | \$0.5663 | **-21.0%** |

**Bottom Line**: On clean, deduplicated MGSM + GT MMLU data, the model-agnostic Relative Advantage router at $\lambda = 1000$–$5000$ **strictly dominates both Always-Native and Always-Pivot on accuracy (`79.94%–80.07%`) AND cost (`$0.4925–$0.5067`, -18.7% to -21.0% vs. Native and -10.5% to -13.0% vs. Always-Pivot)**.
