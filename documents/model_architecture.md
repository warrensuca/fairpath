# FairPath — Model Architecture

## 1. Overview & Design Philosophy

FairPath uses a **decoupled two-stage decision architecture** for multilingual LLM routing:

1. **Learned Correctness Predictor (ML)**: A 4-class `XGBoost` classifier predicts the joint correctness distribution over `(native, pivot)` reasoning outcomes purely from ex-ante prompt and language features.
2. **Deterministic Cost Estimator + Expected Utility Policy (Non-ML)**: An independent pricing module computes estimated inference costs $C_n, C_p$ from a maintainable pricing CSV, and a configurable tradeoff parameter $\lambda$ selects the route with higher expected utility.

### Why Decouple Correctness from Cost?
- **Dynamic pricing resilience**: LLM token prices change frequently. If cost were baked into the training target (e.g., binary $\mathbb{1}(U_{\text{pivot}} > U_{\text{native}})$), every price drop or $\lambda$ adjustment would require regenerating labels and retraining the classifier.
- **Dynamic $\lambda$ control**: Users can sweep $\lambda \in `0, \infty)$ at inference time to move smoothly along the Accuracy–Cost Pareto frontier without retraining.
- **Richer probability structure**: Predicting all four joint outcomes captures both *whether* a question is solvable and *when* the two routes disagree.

---

## 2. Mathematical Formulation

### 2.1 Four-Class Joint Correctness Target

For every `(question, language)` instance $x$, the classifier predicts a categorical distribution over four mutually exclusive outcomes:

| Class $k$ | Label | `native_correct` | `pivot_correct` | Interpretation |
| :---: | :--- | :---: | :---: | :--- |
| `0` | `both_correct` | `True` | `True` | Both routes succeed (cost-saving opportunity via pivot) |
| `1` | `both_incorrect` | `False` | `False` | Neither route succeeds (minimize wasted cost) |
| `2` | `native_only` | `True` | `False` | Native reasoning strictly outperforms pivot |
| `3` | `pivot_only` | `False` | `True` | English-pivot reasoning strictly outperforms native |

Target generation logic ([ml/dataset_builder.py`):

```python
def get_target(native_correct: bool, pivot_correct: bool) -> int:
    if native_correct and pivot_correct:
        return 0
    elif not native_correct and not pivot_correct:
        return 1
    elif native_correct and not pivot_correct:
        return 2
    else:
        return 3
```

### 2.2 Marginal Route Correctness Probabilities

Given the classifier's softmax output $\hat{P}(k \mid x)$ for $k \in \{0, 1, 2, 3\}$:

$$p_n(x) = \hat{P}(0 \mid x) + \hat{P}(2 \mid x)$$

$$p_p(x) = \hat{P}(0 \mid x) + \hat{P}(3 \mid x)$$

- $p_n(x)$: Estimated probability that **native** reasoning produces the correct answer.
- $p_p(x)$: Estimated probability that **English-pivot** reasoning produces the correct answer.

### 2.3 Expected Utility & Routing Rule

Utility for a single query is defined as:

$$U = \mathbb{1}(\text{correct}) - \lambda C_{\text{USD}}$$

Taking expectation under the predicted marginal probabilities and deterministic cost estimates $C_n(x), C_p(x)$:

$$EU_n(x) = p_n(x) - \lambda C_n(x)$$

$$EU_p(x) = p_p(x) - \lambda C_p(x)$$

$$\text{Route}(x) = \begin{cases} \text{Pivot} & \text{if } EU_p(x) > EU_n(x) \\ \text{Native} & \text{if } EU_n(x) \geq EU_p(x) \end{cases}$$

Equivalently, Pivot is chosen whenever the expected accuracy gain exceeds the weighted cost difference:

$$p_p(x) - p_n(x) > \lambda \bigl(C_p(x) - C_n(x)\bigr)$$

Notice that when $C_p(x) < C_n(x)$ (common for high-fertility scripts like Telugu, Thai, and Swahili), the right-hand side is **negative**, allowing the router to select Pivot even when $p_p \approx p_n$ to capture token cost savings.

---

## 3. System Architecture Diagram

```mermaid
flowchart LR
    A["Raw Prompt + ISO Language + Task Type"] --> B["Feature Extractor (ml/features.py)"]
    B --> C["ColumnTransformer\n(OneHot: script, task_type\nPassthrough: 7 numeric/ordinal)"]
    C --> D["XGBClassifier\n(multi:softprob, 4 classes)"]
    D --> E["P(0), P(1), P(2), P(3)"]
    E --> F["Marginal Probs\np_n = P(0)+P(2)\np_p = P(0)+P(3)"]

    A --> G["CostEstimator (ml/cost_estimator.py)"]
    H["ml/pricing.csv"] --> G
    G --> I["Estimated Costs\nC_n, C_p (USD)"]

    F --> J["Expected Utility\nEU_n = p_n - λ·C_n\nEU_p = p_p - λ·C_p"]
    I --> J
    K["Configurable λ"] --> J
    J --> L{"EU_p > EU_n?"}
    L -- Yes --> M["Route: English Pivot"]
    L -- No --> N["Route: Native"]
```

---

## 4. Tech Stack & Model Hyperparameters

| Component | Library / Version | Role |
| :--- | :--- | :--- |
| **Gradient Boosted Trees** | `xgboost 3.5.0` | 4-class `XGBClassifier` (`objective="multi:softprob"`) |
| **Preprocessing & Validation** | `scikit-learn 1.9.1` | `ColumnTransformer`, `OneHotEncoder`, `Pipeline`, `GroupKFold`, `GroupShuffleSplit`, `brier_score_loss`, `calibration_curve` |
| **Data Processing** | `pandas 3.1.0`, `numpy 2.5.4` | Paired dataset assembly, feature matrices, metric aggregation |
| **Artifact Serialization** | `joblib 1.6.0` | Persisting fitted `FairPathRouter` pipeline + metadata (`ml/fairpath_router.joblib`) |

### `XGBClassifier` Configuration (`ml/router_pipeline.py`)

```python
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
