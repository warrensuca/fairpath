# FairPath — Model Architecture

## 1. Overview & Design Philosophy

FairPath uses a **decoupled two-stage decision architecture** for multilingual LLM routing:

1. **Learned Relative Advantage Predictor (ML)**: A model-agnostic 3-class `XGBoost` classifier predicts relative route outcomes (`tie`, `native_wins`, `pivot_wins`) purely from ex-ante prompt and language features, deriving expected accuracy lift $\Delta p(x) = P(\text{pivot\_wins} \mid x) - P(\text{native\_wins} \mid x)$ without memorizing a single LLM's baseline accuracy.
2. **Deterministic Cost Estimator + Relative Expected Utility Policy (Non-ML)**: An independent pricing module (`ml/pricing.csv`, 46 supported models) computes $\Delta C(x) = C_p(x) - C_n(x)$, and configurable parameters $(\lambda, \tau)$ select Pivot only when $\Delta EU(x) = \Delta p(x) - \lambda \Delta C(x) > \tau$.

### Why Decouple Relative Advantage from Cost?
- **Dynamic pricing resilience**: LLM token prices change frequently. If cost were baked into the training target, every price drop or $\lambda$ adjustment would require regenerating labels and retraining the classifier.
- **Model-agnostic transfer**: Collapsing `both_correct` and `both_incorrect` into `tie` prevents overfitting to Gemini Flash-Lite's absolute accuracy, allowing $\Delta p(x)$ to transfer across all 40 models in `ml/pricing.csv`.
- **Dynamic $\lambda$ control**: Users can sweep $\lambda \in [0, \infty)$ at inference time to move smoothly along the Accuracy–Cost Pareto frontier without retraining.

---

## 2. Mathematical Formulation

### 2.1 Model-Agnostic 3-Class Relative Outcome Target

Instead of predicting absolute accuracy (`both_correct` vs. `both_incorrect`), FairPath collapses ties into a single class and predicts relative route advantage (`ml/router_pipeline.py`):

| Class $k$ | Label | Condition | Interpretation |
| :---: | :--- | :--- | :--- |
| `0` | `tie` | `native_correct == pivot_correct` | Both routes achieve the same outcome (cost decides) |
| `1` | `native_wins` | `native_correct and not pivot_correct` | Native strictly outperforms English pivot |
| `2` | `pivot_wins` | `pivot_correct and not native_correct` | English pivot strictly outperforms native |

### 2.2 Relative Advantage ($\Delta p$) & Disagreement Win Share

Given the classifier's softmax output $\hat{P}(k \mid x)$ for $k \in \{0, 1, 2\}$:

$$\Delta p(x) = \hat{P}(\text{pivot\_wins} \mid x) - \hat{P}(\text{native\_wins} \mid x) \in [-1, 1]$$

$$P(\text{disagree} \mid x) = \hat{P}(\text{pivot\_wins} \mid x) + \hat{P}(\text{native\_wins} \mid x)$$

$$P(\text{pivot\_wins} \mid \text{disagree}, x) = \frac{\hat{P}(\text{pivot\_wins} \mid x)}{P(\text{disagree} \mid x)}$$

### 2.3 Relative Expected Utility & UX Friction Threshold ($\tau$)

Because $EU_p(x) > EU_n(x) \iff (p_p(x) - p_n(x)) - \lambda(C_p(x) - C_n(x)) > 0$, the routing decision depends **only** on $\Delta p(x)$ and $\Delta C(x) = C_p(x) - C_n(x)$. To avoid nudging users to pivot when the gain is negligible, a configurable UX friction threshold $\tau \ge 0$ (default `0.05` in API/extension) is applied:

$$\Delta EU(x) = \Delta p(x) - \lambda \bigl(C_p(x) - C_n(x)\bigr)$$

$$\text{Route}(x) = \begin{cases} \text{Pivot} & \text{if } \Delta EU(x) > \tau \\ \text{Native (Good to go)} & \text{if } \Delta EU(x) \leq \tau \end{cases}$$

Two UX flags are returned alongside `route`:
- `pivot_recommended`: `True` only when `route == "pivot"` **and** $\Delta p(x) > 5\%$ (`0.05`), triggering the **Pivot recommended** badge in the extension UI.
- `suppressed_by_friction`: `True` when $0 < \Delta EU(x) \le \tau$ (a tiny pivot edge intentionally suppressed to protect UX).

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    A["Raw Prompt + ISO Language + Task Type"] --> B["Feature Extractor (ml/features.py)"]
    B --> C["ColumnTransformer\n(OneHot: script, task_type\nPassthrough: 7 numeric/ordinal)"]
    C --> D["XGBClassifier\n(multi:softprob, 3 classes)"]
    D --> E["P(tie), P(native_wins), P(pivot_wins)"]
    E --> F["Relative Advantage\nΔp = P(pivot_wins) - P(native_wins)"]

    A --> G["CostEstimator (ml/cost_estimator.py)"]
    H["ml/pricing.csv (46 models)"] --> G
    G --> I["Cost Difference\nΔC = C_p - C_n (USD)"]

    F --> J["Relative Expected Utility\nΔEU = Δp - λ·ΔC"]
    I --> J
    K["Configurable λ, τ"] --> J
    J --> L{"ΔEU > τ?"}
    L -- Yes --> M["Route: English Pivot"]
    L -- No --> N["Route: Native"]
```

---

## 4. Tech Stack & Model Hyperparameters

| Component | Library / Version | Role |
| :--- | :--- | :--- |
| **Gradient Boosted Trees** | `xgboost 3.5.0` | 3-class model-agnostic `XGBClassifier` (`objective="multi:softprob"`) |
| **Preprocessing & Validation** | `scikit-learn 1.9.1` | `ColumnTransformer`, `OneHotEncoder`, `Pipeline`, `GroupKFold`, `GroupShuffleSplit`, `roc_auc_score`, `brier_score_loss`, `calibration_curve` |
| **Data Processing** | `pandas 3.1.0`, `numpy 2.5.4` | Paired dataset assembly, feature matrices, metric aggregation |
| **Artifact Serialization** | `joblib 1.6.0` | Persisting fitted `FairPathRouter` pipeline + metadata (`ml/fairpath_router.joblib`) |

### `XGBClassifier` Configuration (`ml/router_pipeline.py`)

```python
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
    "random_state": 42,
    "n_jobs": -1,
}
```

- **Regularization choices**: `max_depth=4`, `min_child_weight=5`, `reg_lambda=2.0`, and `subsample=colsample_bytree=0.8` prevent overfitting on the 638 unique underlying questions and keep predicted probabilities well-calibrated for expected-utility routing.
- **Sample weighting**: Optional `use_balanced_weights=True` via `compute_sample_weight("balanced", y)` is supported; default is `False` because unweighted `mlogloss` produces better-calibrated marginal probabilities (lower Brier scores) for decision-theoretic routing.

---

## 5. Feature Engineering (`ml/features.py`)

All 9 input features are strictly **ex-ante** (computed from the raw prompt and language metadata *before* any LLM or translation call), guaranteeing zero data leakage at inference time.

### 5.1 Joshi et al. (ACL 2020) Ordinal Language Resource Tiers

Rather than one-hot encoding the 6 training languages, FairPath encodes each language using the 6-tier resource taxonomy (`0`–`5`) from Joshi et al. (ACL 2020), *The State and Fate of Linguistic Diversity and Inclusion in the NLP World* (`lang2tax.txt`):

| Tier | Category | Benchmark Languages | Other Mapped Examples |
| :---: | :--- | :--- | :--- |
| **5** | The Winners | `es`, `zh` | `en`, `de`, `fr`, `ja`, `ar` |
| **4** | The Underdogs | — | `ru`, `hi`, `pt`, `ko`, `it`, `nl`, `pl`, `tr`, `vi` |
| **3** | The Rising Stars | `bn`, `th` | `id`, `ta`, `ur`, `uk`, `bg` |
| **2** | The Hopefuls | `sw` | `mr`, `kn`, `ml`, `gu`, `am`, `yo`, `ha` |
| **1** | The Scraping-Bys | `te` | `or`, `as`, `lo`, `mn`, `so`, `rw` |
| **0** | The Left-Behinds | *(unmapped fallback)* | Low-resource languages not in `JOSHI_LANGUAGE_TIERS` |

- **Why ordinal**: Enables zero-shot inference on unseen languages (e.g., French `fr` → Tier 5, Amharic `am` → Tier 2) without encountering unknown one-hot categories.
- **Tracking**: The raw ISO language code (`language`) is retained in the dataset for per-language evaluation and diagnostics, never assumed identical across languages within a tier.

### 5.2 Complete 9-Feature Specification

| # | Feature | Type | Encoding | Extraction Logic |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `language_tier` | Ordinal (`0`–`5`) | Passthrough | Lookup in `JOSHI_LANGUAGE_TIERS` (fallback `0`) |
| 2 | `script` | Categorical | `OneHotEncoder(handle_unknown="ignore")` | Lookup in `ISO_TO_SCRIPT` (`Latin`, `Han`, `Bengali`, `Telugu`, `Thai`, etc.) with automatic `unicodedata.name()` majority-script fallback for unseen languages |
| 3 | `question_length` | Numeric | Passthrough | Total character count `len(text)` |
| 4 | `sentence_count` | Numeric | Passthrough | Split on ASCII `.!?`, CJK `。？！`, Bengali danda `।`, and newlines `\n+` |
| 5 | `task_type` | Categorical | `OneHotEncoder(handle_unknown="ignore")` | `mgsm_math` for MGSM; 14 MMLU-ProX-Lite domains (`biology`, `business`, `chemistry`, `computer_science`, `economics`, `engineering`, `health`, `history`, `law`, `math`, `other`, `philosophy`, `physics`, `psychology`) |
| 6 | `latex_density` | Numeric `[0, 1]` | Passthrough | Fraction of characters matched by `$$...$$`, `$...$`, `\cmd{...}`, `\(...\)`, `\[...\]` |
| 7 | `math_symbol_density` | Numeric `[0, 1]` | Passthrough | Fraction of characters matching math operators/symbols (`+ - * / = < > ^ % ± × ÷ ≤ ≥ ≠ ≈ ∑ ∫ √ ∞ π θ λ μ σ Δ ∂ ∀ ∃ ∈ ∉ ⊂ ⊃ ∪ ∩`) |
| 8 | `number_density` | Numeric `[0, 1]` | Passthrough | Fraction of characters where `ch.isdigit()` is `True` — natively captures Unicode digits (Bengali `০-৯`, Telugu `౦-౯`, Thai `๐-๙`) |
| 9 | `code_density` | Numeric `[0, 1]` | Passthrough | Fraction of characters matched by code fences/backticks, keywords (`def`, `class`, `return`, `import`, `for`, `while`, etc.), and syntax (`==`, `!=`, `->`, `=>`, `{}`, `[]`, `;`) |

---

## 6. Training Dataset & Leakage Prevention (`ml/dataset_builder.py`)

### 6.1 Granularity & Schema
- **Granularity**: One row per `(question, language)` pair (`language_question_id` primary index).
- **Current size**: `3,828` rows = `638` unique underlying questions (`588` MMLU-ProX-Lite + `50` MGSM) × `6` languages (`bn`, `es`, `sw`, `te`, `th`, `zh`).
- **Shared `question_id`**:
  - MMLU-ProX-Lite: `mmlu_prox_lite::{domain}::{doc_id}`
  - MGSM: `mgsm::{doc_id}`
- **Outcome columns** (strictly excluded from `FEATURE_COLS`): `native_correct`, `pivot_correct`, `native_cost_usd`, `pivot_cost_usd`, `classification_target`, plus recorded token counts for offline routing simulation.

### 6.2 Grouped Cross-Validation & Holdout Splitting

Because all 6 language rows of a given `question_id` are translations of the same underlying problem, a naive row-level random split would leak question difficulty and domain structure across train and test sets.

FairPath enforces **strict grouped splitting** on `question_id`:
- **5-Fold `GroupKFold`**: Generates out-of-fold probability estimates across all `3,828` rows with zero `question_id` overlap between folds.
- **80/20 `GroupShuffleSplit`**: Holds out 20% of unique `question_id`s (`128` questions / `~768` rows) with an explicit `assert not set(train_qids).intersection(test_qids)` leakage guard.

---

## 7. Evaluation & Calibration Methodology

1. **Multiclass Classification**: Overall Accuracy, Macro F1, Weighted F1, Macro Precision/Recall, Per-Class Report, Confusion Matrix, and Per-Language Accuracy / Macro F1.
2. **Probability Calibration** (critical because expected utility depends directly on $p_n$ and $p_p$):
   - **Native Brier Score**: $\text{BS}_n = \frac{1}{N} \sum_i (p_{n,i} - y_{n,i})^2$
   - **Pivot Brier Score**: $\text{BS}_p = \frac{1}{N} \sum_i (p_{p,i} - y_{p,i})^2$
   - **Multiclass Brier Score**: $\text{BS}_{\text{multi}} = \frac{1}{N} \sum_i \sum_{k=0}^{3} (\hat{P}_{i,k} - \mathbb{1}[y_i = k])^2$
   - **10-Bin Quantile Calibration Curves**: Compares mean predicted probability vs. observed correctness frequency per decile.
3. **Offline Routing Simulation**: Sweeps $\lambda \in \{0, 50, 200, 500, 1000, 5000\}$ on out-of-fold predictions against Always-Native, Always-Pivot, and Oracle baselines.

---

## 8. Known Limitations

- **Single-model training bias**: Current training labels come from `gemini/gemini-3.5-flash-lite`; correctness probabilities are not automatically model-agnostic across other LLM families (e.g., GPT-4o, Claude).
- **Unseen language generalization**: Ordinal tiers enable inference on unseen languages, but empirical cross-lingual accuracy on held-out languages requires leave-one-language-out validation.
- **Token estimation variance**: Pre-routing cost estimates use script-level character-per-token priors; actual runtime token counts can vary by prompt.

---

## 9. Libraries & Dependencies Used

| Library | Role in Model Architecture |
| :--- | :--- |
| `xgboost` | 4-class gradient-boosted decision tree classifier (`XGBClassifier`, `multi:softprob`, `mlogloss`) |
| `scikit-learn` | Preprocessing (`ColumnTransformer`, `OneHotEncoder`, `Pipeline`), grouped splitting (`GroupKFold`, `GroupShuffleSplit`), class weighting (`compute_sample_weight`), classification metrics (`accuracy_score`, `f1_score`, `precision_score`, `recall_score`, `classification_report`, `confusion_matrix`), and probability calibration (`brier_score_loss`, `calibration_curve`) |
| `pandas` | Paired dataset construction (`training_data.csv`), feature DataFrames, pricing table loading (`pricing.csv`), and evaluation tables |
| `numpy` | Probability matrix operations ($p_n, p_p$), multiclass Brier score, and vectorized expected-utility $\lambda$-sweep simulation |
| `joblib` | Serialization and deserialization of the trained `FairPathRouter` pipeline (`fairpath_router.joblib`) |
| `re`, `unicodedata`, `pathlib` *(stdlib)* | Regex-based density extractors (LaTeX, math symbols, code tokens, sentence splitting), Unicode script/digit detection, and file path handling |
