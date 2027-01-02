# FairPath — Engineering Challenges & Postmortems

Running multilingual LLM evaluations across 6 languages, 2 benchmark suites (`MGSM` and `MMLU-ProX-Lite`), and multiple translation backends surfaced numerous subtle infrastructure, harness, GPU, and NLP-parsing challenges. This document catalogs every major challenge, its root cause, and the implemented fix.

---

## 1. Evaluation Harness (`lm-evaluation-harness`) Challenges

### 1.1 `AssertionError: Elements of --samples should be in [0, k-1]`
- **Symptom**: Passing stratified `question_id` values (`70..657`) to `lm_eval.simple_evaluate(samples={task: sample_ids})` raised an `AssertionError`.
- **Root Cause**: `lm-eval`'s `--samples` expects 0-indexed **dataset row positions** (`0..k-1`), not HuggingFace `question_id` metadata values. Additionally, `limit` and `samples` are mutually exclusive.
- **Fix**: Updated `run_eval()` in `lm_eval_runner.py` to set `limit_arg = None` whenever `sample_ids` is provided, and aligned sample IDs to 0-indexed row positions.

### 1.2 `ValueError: No samples found for 'mmlu_prox_lite_zh'` in `save_results()`
- **Symptom**: `save_results()` crashed after completing a full 588-question `mmlu_prox_lite_*` run.
- **Root Cause**: `mmlu_prox_lite_<lang>` is a **group task** containing 14 domain subtasks (`mmlu_prox_lite_zh_biology`, `..._math`, etc.). `lm-eval` stores per-sample logs under each subtask key rather than the parent group key, and uses `exact_match,custom-extract` as the top-level metric key.
- **Fix**: Updated `save_results()` to detect group tasks by prefix (`k.startswith(f"{benchmark}_")`), aggregate all 14 subtasks into a unified DataFrame with a `subtask` column, and check a prioritized tuple of metric keys starting with `exact_match,custom-extract`.

### 1.3 5-Shot vs. Zero-Shot Prompt Length Mismatch (Catastrophic Truncation)
- **Symptom**: Initial MMLU-ProX-Lite pivoted runs scored **0.00%–9.18%** across all 6 languages while MGSM pivoted scored **86%–94%**.
- **Root Cause**: `mgsm_direct_*` ran **zero-shot** (~72 input tokens), whereas `mmlu_prox_lite_*` defaulted to **5-shot** (~1,400–2,150 input tokens). MADLAD-400 truncated inputs at `max_length=1024` and capped outputs at `max_new_tokens=512`, cutting off the actual test question at the end of the prompt. Gemini received only ~430 tokens (few-shot example #1) and repeatedly answered the arthropod example `(B)`.
- **Fix**: Added `num_fewshot=0` default to `run_eval()` (matching MGSM) and implemented paragraph-level chunking (`_split_into_chunks()`) with `max_length=2048` and `max_new_tokens=1024` in `madlad_modal.py`.

---

## 2. Translation API & Self-Hosted Modal GPU Challenges

### 2.1 Unofficial Translation Library Breakages (`translators`, `client=gtx`, `Lingva`)
- **Symptoms**:
  - `translators` library hit uncertified engine errors (`niutrans() has been not certified yet`) and silent empty failures on `google`/`bing`.
  - Direct `translate.googleapis.com/translate_a/single?client=gtx` failed on long prompts via HTTP `GET` (URL length limits) and proved unreliable.
  - Public `Lingva Translate` instances (`lingva.ml`, `translate.plausibility.cloud`, `lingva.lunar.icu`, `lingva.garudalinux.org`, etc.) were largely offline (HTTP 503/502, expired SSL certificates, or Cloudflare 403 challenges).
- **Fix**: Removed `niutrans` and `client=gtx` completely. Implemented `oss_google_translate()` in `translation.py` using the Android `client=at` `POST` endpoint (`https://translate.google.com/translate_a/single?client=at&dt=t&dj=1`), which natively supports long `POST` bodies, chunks at 4,500 chars, and runs cleanly at ~0.6–1.2s per call.

### 2.2 Modal Cold-Start & Sequential Cost Explosion
- **Symptom**: Sequential per-sample routing made **500+ separate Modal HTTP calls** interleaved with 4-second Gemini sleeps (~20+ min), keeping the GPU container warm or triggering repeated cold starts.
- **Fix**: Implemented **language-grouped bulk batching** (`route_cloud_generate_batch()` in `reasoning_models.py` and `translate_grouped_batch()` in `translation.py`), collapsing 500+ calls into **2 bulk passes** (1 forward batch `native → en`, 1 backward batch `en → native`), allowing Modal to spin down while Gemini runs.

### 2.3 T4 GPU `torch.OutOfMemoryError`
- **Symptom**: `CUDA out of memory. Tried to allocate 20.00 MiB` inside T5 decoder KV-cache `torch.cat` on a 14.58 GiB T4 at `batch_size=16`.
- **Root Cause**: Unsorted mini-batches padded short prompts to the longest prompt's length (up to 1,024 tokens), inflating KV-cache VRAM.
- **Fix**: Added **length-sorted mini-batching**, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, explicit tensor cleanup (`del encoded, generated; torch.cuda.empty_cache()`), and **automatic OOM backoff** (catching `torch.OutOfMemoryError`, halving `batch_size`, and retrying cleanly instead of returning HTTP 500).

### 2.4 T4 + 8-Bit `bitsandbytes` Slowness & Modal 600s / 150s Timeouts
- **Symptom**: `GET / -> 500 Internal Server Error (execution: 600.0 s)` — 40 prompts took **7 minutes** (~100 min for 588 prompts).
- **Root Cause**:
  1. `bitsandbytes` 8-bit (`MatMul8bitLt`) dequantizes weights on every autoregressive decoding step (3–5× slower than native precision).
  2. Sending 588 prompts in one HTTP call exceeded both Modal's 150s web proxy redirect threshold (which converts `POST` into `GET /` 303 polling) and the 600s function timeout.
  3. Switching to `float16` on T4 wasn't safe because T5/MADLAD-400 overflows to `NaN` in `fp16` (and T4 lacks native `bf16`).
- **Fix**:
  1. Upgraded Modal container to **`gpu="L4"` (24 GB VRAM) + `torch_dtype=torch.bfloat16`** (~8–10× faster and ~6–7× cheaper per run on Modal credits, with zero `NaN`s).
  2. Added **client-side warm-container chunking** (`chunk_size=40` in `translate_modal_batch()`) so each HTTP call finishes in <60s while reusing the same warm container.
  3. Forced fast greedy decoding (`do_sample=False, num_beams=1`).

### 2.5 MADLAD-400-3B Seq2Seq Quality Degradation
- **Symptom**: Even after fixing truncation, MADLAD-400-3B lagged Native by 9–15% on MMLU-ProX-Lite.
- **Root Cause**: Empirical pandas scan revealed **repetition loops** (`9.2%` on `sw`, `4.1%` on `te`, `2.6%` on `th`, `2.2%` on `zh`) where accuracy collapsed by **21–39 percentage points**, plus mangled LaTeX (`\ frac`, `\ text`) and pronoun mistranslations.
- **Fix**: Switched default pipeline backend to `oss_google_translate`, which raised 6-language MMLU pivoted accuracy from **55.2% → 79.11%** (beating Native's 78.40%) and cut latency from ~12s to **3.95s**. Kept MADLAD CSVs as a direct translator-quality ablation.

---

## 3. Multilingual Answer Extraction & Regex False-Negative Challenges

Strict `lm-eval` regex parsers caused massive false negatives whenever a model or translator altered punctuation, spacing, or script representation.

### 3.1 MGSM "0.72 Anomaly"
- **Symptom**: `zh`, `es`, `sw`, and `te` routed runs all recorded an identical raw score of `72.0%`.
- **Root Cause**:
  - `.00` currency formatting (`$26.00` ≠ `"26"`) and Spanish comma decimals (`$26,00`).
  - `group_select: -1` grabbing trailing breakdown numbers (`160 minutos (2h 40 min)` → `40`).
  - Bengali non-ASCII numeral `৭` skipped by `[0-9]` regex.
- **Impact**: Auditing logs raised routed MGSM accuracy from `72%` → **86%–88%** (`bn`: `86%` → **94%**).

### 3.2 MMLU-ProX-Lite Back-Translation Formatting Variants (**1,360 Rows Recovered on GT**)

| Language | Translator Artifact Missed by `lm-eval` | Examples | Rows Recovered (GT) |
| :--- | :--- | :--- | ---: |
| **Thai (`th`)** | Google Translate mapped Latin options `(A)–(J)` to **Thai alphabet `(ก)–(ญ)`** and translated `I` as `ฉัน` | `คำตอบคือ (ข)` → `B`, `คำตอบคือ (ง)` → `D`, `คำตอบคือ (ซ)` → `H` | **+443** (`0.85% → 76.19%`) |
| **Chinese (`zh`)** | Fullwidth parens `（J）`, inner spaces `(B )`, unparenthesized `答案是C。`, Roman numeral `(I)` → **`（一）`**, pronoun `（我）` | `答案是（一）` → `I`, `答案是(H )` → `H` | **+456** (`0.34% → 77.89%`) |
| **Telugu (`te`)** | Formal `సమాధానము` vs. `సమాధానం` and phonetic Telugu script letters | `సమాధానము (D)`, `సమాధానం (సి)` → `C`, `జే` → `J` | **+298** (`29.59% → 80.27%`) |
| **Bengali (`bn`)** | Phrasing variants (`উত্তরটি হল`, `উত্তর হচ্ছে`) and phonetic Bengali letters | `উত্তরটি হচ্ছে (এ)` → `A`, `(জে)` → `J` | **+80** (`66.67% → 80.27%`) |
| **Spanish (`es`)** | Lowercase/trailing punctuation (`y la respuesta es (B).`), `corresponde a la opción X` | `la respuesta es (B).` → `B` | **+43** (`75.34% → 82.65%`) |
| **Swahili (`sw`)** | Trailing punctuation (`Jibu ni (F).`) and pronoun translation of option `I` → **`mimi`** | `Jibu ni mimi` → `I` | **+40** (`70.58% → 77.38%`) |

---

## 4. Latency Measurement & Jupyter Environment Challenges

### 4.1 Fallback Timeouts Polluting Latency Metrics
- **Symptom**: Sample latencies spiked to 30–50s whenever an API key or translation engine failed and retried.
- **Fix**: Instrumented `self.last_successful_latency` in `Translator` and `self.last_effective_latency` in `Reasoning` to time **only** the single successful attempt (excluding failed fallbacks, timeout waits, and `sleep_time` rate-limit pauses).

### 4.2 Deep Import Caching & Stale `.env` Variables in Jupyter
- **Symptom**: Code edits in `translation.py` didn't take effect in notebooks, and updating `MODAL_TRANSLATE_URL` in `.env` still threw `SSLError` on `%3Cyour-workspace%3E`.
- **Root Cause**:
  1. 4-level nested imports (`notebook → lm_eval_runner → custom_lm → reasoning_models → translation`) remained cached in `sys.modules`.
  2. `load_dotenv()` does not overwrite existing `os.environ` keys without `override=True`, and module-level `os.getenv()` is only evaluated at import time.
- **Fix**: Added `%load_ext autoreload` / `%autoreload 2` to notebooks and documented kernel restarts / `load_dotenv(override=True)`.


### 4.3 MGSM Duplicate `doc_id` Rows & `NaN` Token Cost Propagation
- **Symptom**: Initial relative-advantage router training gave `cat__task_type_mgsm_math` an anomalous **36.4%** feature importance and produced `NaN` in `pivot_cost_usd` during the routing sweep.
- **Root Cause**:
  1. Each `mgsm_direct_*_pivoted.csv` contained **100 rows** (two copies of `doc_id` `0..49` from `lm-eval`'s `strict-match` and `flexible-extract` filters). The first 50 rows were mostly `0.0`, so `drop_duplicates(subset=["doc_id"])` kept the all-zero rows (`36%–43%`), teaching the router that Native always beat Pivot on MGSM (the opposite of true `84%–94%` accuracy).
  2. In Python, `float(row["input_tokens_piv"] or 0.0)` evaluates `float("nan")` as truthy, letting `NaN` leak into `pivot_cost_usd`.
- **Fix**: Deduplicated all 6 MGSM pivoted CSVs to 50 unique `doc_id`s, applied Unicode-digit/currency/bold numeric extraction (`84%–94%`), replaced `or 0.0` with explicit `pd.isna()` checks in `ml/dataset_builder.py`, and retrained `FairPathRouter`.
