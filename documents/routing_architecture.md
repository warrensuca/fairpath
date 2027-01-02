# FairPath — Routing & Translation Architecture

## 1. End-to-End System Overview

FairPath's runtime architecture spans two tightly integrated layers:
1. **Benchmark & Execution Pipeline** (`experiments/`): Executes native vs. English-pivot reasoning on `lm-evaluation-harness` across multiple translation backends (`oss_google_translate`, self-hosted Modal `madlad400-3b-mt`, `translators` fallbacks, and local NLLB-200) with clean latency and token accounting.
2. **ML Routing & Cost Layer** (`ml/`): Decides per-query whether to execute natively or pivot through English based on predicted correctness probabilities and deterministic cost estimates.

```mermaid
flowchart TD
    subgraph Client ["Evaluation / Inference Entry"]
        NB["Notebooks / CLI\n(mmlu_prox_lite_runner.ipynb,\nmgsm_runner.ipynb)"] --> Runner["lm_eval_runner.py\nrun_eval() / save_results()"]
        Runner --> Harness["lm-evaluation-harness\nsimple_evaluate()"]
        Harness --> LM["MyCustomModel(LM)\ncustom_lm.py"]
    end

    subgraph Routing ["Routing & Reasoning Layer (reasoning_models.py)"]
        LM -- "strategy = native" --> NatLLM["native_cloud_generate()\nLiteLLM + API Key Rotation"]
        LM -- "strategy = routed\n(sequential)" --> RouteSeq["route_cloud_generate()\nDetect -> Translate -> LLM -> Back-Translate"]
        LM -- "strategy = routed\n(backend = modal)" --> RouteBatch["route_cloud_generate_batch()\nLanguage-Grouped Bulk Batching"]
    end

    subgraph Translation ["Translation Layer (translation.py)"]
        RouteSeq --> GT["oss_google_translate()\nAndroid client=at POST API"]
        GT -. "fallback" .-> TS["translate_translators()\nbing / alibaba / baidu / yandex"]
        TS -. "fallback" .-> Lingva["translate_lingva()\nLingva REST v1"]
        RouteBatch --> ModalClient["translate_modal_batch()\n40-item Warm-Container Chunks"]
        ModalClient --> ModalGPU["Modal L4 GPU (madlad_modal.py)\ngoogle/madlad400-3b-mt (bf16)\nParagraph Chunking + Length Sort"]
    end

    NatLLM --> Gemini["Gemini API\n(gemini-3.5-flash-lite)"]
    RouteSeq --> Gemini
    RouteBatch --> Gemini
```

---

## 2. Module Hierarchy & Responsibilities

| Module | Path | Responsibility |
| :--- | :--- | :--- |
| **Eval Runner** | `experiments/lm_evaluation_harness/lm_eval_runner.py` | Configures `MyCustomModel`, calls `lm_eval.simple_evaluate()` (default `num_fewshot=0`), aggregates group-task samples, and saves ablation-named CSVs |
| **Custom LM Wrapper** | `experiments/lm_evaluation_harness/custom_lm.py` | Implements `lm_eval.api.model.LM.generate_until()`; dispatches sequential vs. Modal bulk-batched routing, applies `until` stop-sequence truncation, and tracks per-sample latency & token lists |
| **Reasoning Engine** | `experiments/models/reasoning_models.py` | Orchestrates LiteLLM cloud generation with multi-key failover (`GEMINI_API_KEY` + `GEMINI_API_KEY_2..5`), sequential `route_cloud_generate()`, and language-grouped `route_cloud_generate_batch()` |
| **Translator Client** | `experiments/models/translation.py` | Language detection (`lingua`), language-code normalization (`ISO`, `NLLB`, `MADLAD`), `oss_google_translate()`, `translate_modal_batch()`, `translate_grouped_batch()`, `translate_translators()`, `translate_lingva()`, and local NLLB-200 |
| **Modal GPU Service** | `experiments/models/madlad_modal.py` | Self-hosted `google/madlad400-3b-mt` on Modal (`L4` GPU, `bfloat16`), dual FastAPI POST + Modal RPC endpoints, paragraph chunking, length-sorted mini-batching, OOM backoff |
| **Cost Estimator** | `ml/cost_estimator.py` | Deterministic token estimation, USD cost calculation from `ml/pricing.csv`, and expected-utility decision rule |
| **ML Router** | `ml/router_pipeline.py` | 7-step `FairPathRouter.route()` inference pipeline combining 4-class correctness predictions with `CostEstimator` |

---

## 3. Reasoning & LLM Execution Layer (`reasoning_models.py`)

### 3.1 Multi-Key Failover (`native_cloud_generate`)
- Uses `litellm.completion()` for provider-agnostic LLM calls (`gemini/gemini-3.5-flash-lite`).
- Accepts a primary `api_key` plus `fallback_keys` (`GEMINI_API_KEY_2` through `GEMINI_API_KEY_5` loaded from `.env`).
- Each key is attempted with `num_retries=2`; on quota/rate-limit failure, execution rotates cleanly to the next key.
- Extracts `prompt_tokens` and `completion_tokens` from `response.usage`.

### 3.2 Sequential Pivot Routing (`route_cloud_generate`)
Used by default with `translation_backend="oss_google_translate"`:
1. **Detect source language** via `self.translator.identify(prompt, format="iso")`.
2. **Forward translate** `source_lang → "en"` via `oss_google_translate()`.
3. **Reason in English** via `native_cloud_generate()`.
4. **Back-translate** `"en" → source_lang` via `oss_google_translate()`.
5. **Pacing**: `MyCustomModel.generate_until()` sleeps `sleep_time=4.0`s between Gemini calls, which naturally spaces Google Translate to ~2 requests every 5–6 seconds (avoiding HTTP 429 rate limits).

### 3.3 Language-Grouped Bulk Batching (`route_cloud_generate_batch`)
Used when `translation_backend="modal"` to minimize GPU cold starts and idle container billing:
1. **Detect & Group**: Detects `source_lang` (`format="madlad"`) for every prompt in `lm_eval`'s request list and groups indices by source language `{lang: [idx, ...]}`.
2. **Bulk Forward Translation (`native → en`)**: Sends all prompts for each non-English language in one bulk `translate_modal_batch()` call. Modal can immediately spin down while Gemini runs.
3. **Sequential English LLM Reasoning**: Runs `native_cloud_generate()` for each translated prompt (preserving `sleep_time` between Gemini calls).
4. **Bulk Back-Translation (`en → native`)**: Calls `translate_grouped_batch()` to group all non-empty English LLM outputs by original target language and back-translate in bulk.
5. **Reassembly**: Restores exact original request order, applies `until` stop-sequence truncation, and assigns per-sample amortized translation latency (`batch_elapsed / len(group)`).

---

## 4. Translation Layer (`translation.py` & `madlad_modal.py`)

### 4.1 Language Detection & Code Normalization
- **Detector**: `lingua.LanguageDetectorBuilder` constrained to the 11 MGSM benchmark languages (`bn`, `zh`, `fr`, `de`, `ja`, `ru`, `es`, `sw`, `te`, `th`, `en`), with a safe `"eng_Latn"` fallback if `detect_language_of()` returns `None`.
- **Normalizers**:
  - `normalize_language_code()`: Maps any ISO, NLLB (`zho_Hans`, `tel_Telu`), locale (`zh_CN`, `es-MX`), or English name to Google/ISO codes (`zh-CN`, `te`, `es`, etc.).
  - `normalize_madlad_code()`: Maps codes to MADLAD-400 `<2xx>` target tags (crucially converting `zh-CN` / `zh-TW` → `zh`).

### 4.2 Active Default Backend: `oss_google_translate`
- **Endpoint**: `POST https://translate.google.com/translate_a/single?client=at&dt=t&dj=1&ie=UTF-8&oe=UTF-8`
- **Headers**: Android Translate client User-Agent (`AndroidTranslate/5.3.0...`) with `application/x-www-form-urlencoded;charset=utf-8`.
- **Response parsing**: Concatenates `s["trans"]` across `data["sentences"]`, cleanly preserving line breaks and formatting.
- **Long-text chunking**: Automatically splits texts exceeding `4,500` characters on `\n\n` paragraph boundaries to stay under Google's 5,000-character limit.
- **Backoff**: Exponential sleep (`3s`, `6s`, `9s`) on HTTP 429.

### 4.3 Self-Hosted GPU Backend: Modal `madlad400-3b-translator`
- **Hardware & Precision**: Modal `L4` GPU (24 GB VRAM) running `google/madlad400-3b-mt` in native `torch.bfloat16` with weights cached on persistent Modal Volume `madlad-weights` (`/cache`).
- **Lifecycle**: `timeout=600`, `scaledown_window=120`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- **Client-side warm-container chunking**: `translate_modal_batch()` streams large lists in chunks of `40` items (`chunk_size=40`), keeping each HTTP call under 60s (avoiding Modal's 150s HTTP 303 redirect and 600s timeout) while reusing the same warm container with zero extra cold starts.
- **Server-side paragraph chunking**: `_split_into_chunks(max_chunk_chars=900)` splits long CoT outputs on `\n\n` (falling back to `\n`), flattens all chunks, **sorts by character length** to minimize padding waste in GPU mini-batches, decodes greedily (`do_sample=False, num_beams=1`, `max_length=2048`, `max_new_tokens=1024`), and reassembles in exact original order.
- **Automatic OOM backoff**: Catches `torch.OutOfMemoryError`, frees tensors and `torch.cuda.empty_cache()`, halves `batch_size`, and retries the chunk instead of returning HTTP 500.
- **Dual transport**: Uses `MODAL_TRANSLATE_URL` (FastAPI `POST`) when set, automatically falling back to direct Modal Python SDK RPC (`modal.Cls.from_name("madlad400-3b-translator", "Translator")().translate_batch.remote(...)`).

### 4.4 Fallback Hierarchy (`translate_cloud`)
1. `oss_google_translate()` (Android `client=at` POST)
2. `translate_translators()` (`bing` → `alibaba` → `baidu` → `yandex`)
3. `translate_lingva()` (cycles public Lingva REST v1 instances)

---

## 5. Effective Latency Instrumentation

To prevent API failover timeouts, retry sleeps, and cold-start overhead from skewing latency benchmarks:
- **Translator level**: Every translation method records `self.last_successful_latency` — strictly the execution duration of the single successful call (or server-reported GPU `elapsed_seconds` on Modal), excluding failed attempts and `time.sleep()` backoffs.
- **Reasoning level**:
  - `native_cloud_generate()` records `self.last_effective_latency = t_llm_success`.
  - `route_cloud_generate()` records:
    $$\text{Effective Latency} = t_{\text{detect}} + t_{\text{trans\_in}}^{\text{success}} + t_{\text{llm}}^{\text{success}} + t_{\text{trans\_out}}^{\text{success}}$$
- **Harness level**: `MyCustomModel.generate_until()` reads `self.reasoning_model.last_effective_latency`, never including `self.sleep_time` rate-limit pauses.

---

## 6. Deterministic Cost Estimator & 7-Step Inference Flow

### 6.1 Pre-Routing Cost Estimation (`ml/cost_estimator.py`)
- Looks up `input_price_per_million` and `output_price_per_million` from `ml/pricing.csv`.
- Estimates native vs. English-pivot input tokens using script-specific `CHARS_PER_TOKEN` (`en: 4.0`, `es: 3.6`, `sw: 3.2`, `bn: 2.2`, `te: 2.0`, `th: 1.9`, `zh: 1.6`) and `EN_CHAR_RATIO`, plus task-family output token priors (`mgsm` vs. `default`).
- Computes:
  $$C = \frac{T_{\text{input}} P_{\text{input}} + T_{\text{output}} P_{\text{output}}}{10^6} + C_{\text{translation}}$$

### 6.2 `FairPathRouter.route()` Inference Flow
1. Receive `(question, language, model_id, task_type, lam, tau)`.
2. Extract 9 structural + ordinal tier features via `extract_features()`.
3. Estimate `(C_n, C_p)` via `CostEstimator.estimate_route_costs()` (46 models in `ml/pricing.csv`).
4. Predict 3-class relative probabilities `[P(tie), P(native_wins), P(pivot_wins)]` via fitted `XGBClassifier`.
5. Derive $\Delta p = P(\text{pivot\_wins}) - P(\text{native\_wins})$ and $P(\text{pivot\_wins} \mid \text{disagree})$.
6. Compute $\Delta EU = \Delta p - \lambda (C_p - C_n)$.
7. Return `"pivot"` if $\Delta EU > \tau$ else `"native"`, along with `pivot_recommended` ($\Delta p > 5\%$), `suppressed_by_friction`, and full diagnostic metadata.

---

## 7. FastAPI Production Service (`api/`)

Built across `api/main.py`, `api/schemas.py`, and `api/tracking.py`:

| Endpoint | Role |
| :--- | :--- |
| **Startup (`lifespan`)** | Loads `ml/fairpath_router.joblib`, instantiates `Reasoning(translation_backend="oss_google_translate")`, and loads/caches 5-fold CV metrics (`ml/offline_metrics.json`) |
| **`GET /health`** | Reports service status, `model_loaded`, `translation_backend`, and all 46 `available_models` from `ml/pricing.csv` |
| **`GET /metrics`** | Returns offline 5-fold CV metrics, live aggregate + per-session/IP token & USD usage, and feedback summary |
| **`GET /route`** | Auto-detects language if omitted and returns full transparent relative-advantage decision metadata without calling the LLM |
| **`POST /translate`** | Translates either a single string (`q`) or a batched DOM `Node.TEXT_NODE` array (`texts`, using `[[FPk]]` sentinels with per-item fallback) via `oss_google_translate` |
| **`POST /routed_question`** | Routes `(q, language, model, task_type, lam, tau)` and translates to English if `"pivot"`, returning `routed_question`, `was_translated`, and full decision metadata |
| **`POST /ask`** | End-to-end route + LLM execution (`route_cloud_generate` or `native_cloud_generate`) with actual token & USD cost calculation from `pricing.csv` |
| **`POST /feedback`** | Logs helpfulness, latency issues, and route overrides to append-only `api/feedback_log.jsonl` |

- **Rate Limiting & Usage Tracking (`api/tracking.py`)**: Thread-safe `SlidingWindowRateLimiter` keyed by `X-Session-ID` or client IP (`X-RateLimit-*` headers, `HTTP 429` + `Retry-After`), per-client `UsageTracker` paired with `pricing.csv` cost math, and optional `FAIRPATH_MAX_SESSION_COST_USD` budget enforcement (`HTTP 402`).

---

## 8. Chrome Extension Architecture (`fairpath-chrome-extension/`)

Manifest V3 extension (`React 19`, `TypeScript`, `Vite`) integrating live chat web apps with the FairPath API:

- **Background Service Worker (`src/background/index.ts`)**: Stateless MV3 worker configuring `chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true })` and `Command/Ctrl+Shift+O`.
- **URL-Based Site Adaptors (`src/content/adaptors/`)**:
  - **Gemini** (`gemini.google.com`): Composer `div.ql-editor`; latest response `div[id*="model-response-message"]` / `[class*="model-response-message-content"]`.
  - **DeepSeek** (`chat.deepseek.com`): Composer `textarea[placeholder*="Message DeepSeek"]`; latest response `.ds-markdown.ds-assistant-message-main-content`.
  - **ChatGPT** (`chatgpt.com`, `chat.openai.com`): Composer `div[role="textbox"][aria-label*="Ask ChatGPT"]`; latest response `[data-message-author-role="assistant"] div.markdown.prose`.
  - **Claude** (`claude.ai`): Composer `div[role="textbox"][aria-label*="Write your prompt to Claude"]`; latest response `[data-cds="AssistantMessage"]`.
- **In-Place `TreeWalker` (`Node.TEXT_NODE`) Back-Translation**:
  - Walks the latest assistant response with `document.createTreeWalker(root, NodeFilter.SHOW_TEXT)`, skipping `<code>`, `<pre>`, `<svg>`, `<math>`, `.katex`, `.MathJax`, `<script>`, and `<style>`.
  - Sends extracted text-node strings in one batched `POST /translate` (`texts: [...]`) request and writes results directly back to `node.nodeValue` (preserving leading/trailing whitespace and all markdown/code/math DOM structure), with lossless 1-click **Restore** via a `WeakMap` snapshot.
- **Pre-Typing Tab Detection**: Event-driven `chrome.tabs.onActivated` and `chrome.tabs.onUpdated` listeners update the active site badge and composer reader immediately upon switching tabs with zero polling overhead.
- **Side Panel UI (`src/App.tsx`, `src/App.css`)**: Strict 60-30-10 Lilac (`#c9bbd8`) / Deep Plum (`#3f0820`) / Bone (`#f9efdb`) monospace interface with configurable $\lambda$ and $\tau$ sliders, `Pivot recommended` badge ($\Delta p > 5\%$), `~[tie]% chance both routes tie` summary, and a foldable **Why this decision** breakdown.

---

## 9. Benchmark Output & Ablation Naming (`lm_eval_runner.py`)

`save_results()` automatically aggregates both single tasks (`mgsm_direct_*`) and multi-subtask group tasks (`mmlu_prox_lite_*` across 14 domains), and auto-names CSVs by strategy and translator backend for clean ablations:
- Native: `results/{model}/{benchmark}.csv`
- Google Translate pivot: `results/{model}/{benchmark}_gt_pivoted.csv`
- Modal MADLAD pivot: `results/{model}/{benchmark}_madlad_pivoted.csv`

---

## 10. Libraries & Dependencies Used

| Library | Role in Routing, API & Extension Architecture |
| :--- | :--- |
| `fastapi`, `uvicorn`, `pydantic` | Production REST API service (`api/main.py`), ASGI server, and typed request/response validation (`api/schemas.py`) |
| `react`, `react-dom`, `vite`, `typescript`, `@types/chrome` | Manifest V3 Chrome extension side panel, content script bundling (`dist/content.js`, `dist/background.js`), and typed Chrome APIs |
| `lm-eval` (`lm-evaluation-harness`) | Standardized benchmark execution (`simple_evaluate`), task loading (`mgsm_direct_*`, `mmlu_prox_lite_*`), and custom model interface (`lm_eval.api.model.LM`, `@register_model`) |
| `litellm` | Provider-agnostic LLM API client (`litellm.completion`) for Gemini cloud inference, retries, and token usage extraction |
| `requests` | HTTP `POST`/`GET` client for `oss_google_translate` (`client=at`), Modal FastAPI batch endpoint, and Lingva REST v1 fallback |
| `lingua-language-detector` (`lingua`) | Offline language identification (`LanguageDetectorBuilder`) constrained to the 11 MGSM benchmark languages |
| `modal` | Serverless GPU deployment (`@app.cls`, `@modal.enter`, `@modal.fastapi_endpoint`, `@modal.method`, `modal.Volume`, `modal.Cls.from_name`) for self-hosted `madlad400-3b-mt` |
| `torch`, `transformers`, `accelerate`, `sentencepiece`, `protobuf`, `bitsandbytes` | PyTorch GPU inference (`torch.inference_mode()`, `torch.bfloat16`, CUDA OOM recovery) and model loading for Modal MADLAD-400 and local NLLB-200 |
| `translators` | Multi-engine fallback translation wrapper (`bing`, `alibaba`, `baidu`, `yandex`) |
| `python-dotenv` | Loading API keys (`GEMINI_API_KEY`, `GEMINI_API_KEY_2..5`) and `MODAL_TRANSLATE_URL` from `.env` |
| `pandas`, `joblib`, `xgboost`, `scikit-learn` | Benchmark aggregation, `ml/pricing.csv` loading, and `FairPathRouter.route()` relative-advantage inference |
| `time`, `os`, `re`, `uuid`, `threading`, `urllib.parse`, `pathlib` *(stdlib)* | Effective latency timing, thread-safe rate limiting & usage tracking, URL encoding, and file utilities |
