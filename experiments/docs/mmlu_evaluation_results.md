# MMLU-ProX-Lite (Zero-Shot) Evaluation Results

## Overview
- **Model**: `gemini/gemini-3.5-flash-lite` (`num_fewshot=0`, `n = 588` per language across 14 domains)
- **Pivot Translator**: Self-hosted `google/madlad400-3b-mt` on Modal (`L4`, `bfloat16`, language-grouped batching)
- **Regex / Formatting Audit**: Fixed **483 false negatives** in-place across the CSVs caused by back-translation formatting variants missed by `lm-eval`'s strict regex:
  - **Chinese (`zh`, +283)**: spaces/fullwidth parens (`答案是(H )`, `答案是（B）`), unparenthesized `答案是C。`, `对应于选项J`, and pronoun translation (`答案是(我)` for `(I)`).
  - **Telugu (`te`, +175)**: formal `సమాధానము (D)` vs. `సమాధానం (D)`, phonetic script letters (`(సి)` → `C`, `(బి)` → `B`, `జే` → `J`), and `ఇది C ఐచ్ఛికానికి సమానం`.
  - **Spanish (`es`, +8)**, **Thai (`th`, +8)**, **Swahili (`sw`, +5)**: phrasing variants (`คำตอบจึงเป็น (J)`, `ตัวเลือกที่ถูกต้องคือ A`, `corresponde a la opción X`), Thai phonetic letters (`(ดี)` → `D`, `(เอ)` → `A`), and MT pronoun translation of option `I` (`Jibu ni mimi`, `คำตอบคือฉัน`).

> [!NOTE]
> - `bn_pivoted` (`Dec 24 11:36`, avg input `424` tok) has not been re-run zero-shot yet (still reflects the old 5-shot truncated run).
> - `zh_pivoted` and `es_pivoted` ran on Dec 24 *before* paragraph-chunking was redeployed to Modal, leaving ~153–155 truncated back-translations (`No-Ans`), whereas `sw_pivoted`, `te_pivoted`, and `th_pivoted` (run Dec 25 after redeploy) achieved **92%–96% answer extraction**.

---

## 1. Accuracy Summary (All Languages, `n = 588` each)

| Language | Native Raw | Native Fixed | Pivoted Raw | Pivoted Fixed | Recovered | Pivoted Extracted | Acc on Extracted (Pivoted) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **es** (Spanish)* | 82.82% | **82.82%** (487) | 59.69% | **61.05%** (359) | +8 | 435 / 588 (74.0%) | **82.53%** |
| **zh** (Chinese)* | 79.93% | **79.93%** (470) | 7.99% | **56.12%** (330) | +283 | 433 / 588 (73.6%) | **76.21%** |
| **te** (Telugu) | 79.76% | **80.10%** (471) | 41.33% | **71.09%** (418) | +175 | 567 / 588 (96.4%) | **73.72%** |
| **bn** (Bengali)** | 78.23% | **78.40%** (461) | 6.46% | **6.46%** (38) | 0 | 336 / 588 (57.1%) | 11.31% |
| **sw** (Swahili) | 76.53% | **76.70%** (451) | 66.67% | **67.52%** (397) | +5 | 544 / 588 (92.5%) | **72.98%** |
| **th** (Thai) | 72.45% | **72.45%** (426) | 67.69% | **69.05%** (406) | +8 | 543 / 588 (92.3%) | **74.77%** |
| **5-Lang Zero-Shot Avg (excl. `bn`)** | **78.30%** | **78.40%** | **48.67%** | **64.97%** | **+479** | **85.8%** | **75.73%** |

*\*`es_pivoted` & `zh_pivoted` ran prior to the Dec 25 Modal paragraph-chunking redeploy. \*\*`bn_pivoted` not yet re-run zero-shot.*

---

## 2. Token Usage, Latency & Cost (`n = 588` per task)

*Pricing formula (matching MGSM report): Input `$0.075 / 1M`, Output `$0.300 / 1M`.*

| Language | Native Avg In / Out Tok | Pivoted Avg In / Out Tok | Input Token Savings | Native Cost (588q) | Pivoted Cost (588q) | Cost Diff | Native Avg Lat | Pivoted Avg Lat |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **es** | 282.5 / 491.2 | 240.7 / 478.6 | **-14.8%** | $0.0991 | $0.0950 | **-4.1%** | 1.78s | 11.14s |
| **zh** | 240.5 / 516.8 | 230.9 / 524.9 | **-4.0%** | $0.1018 | $0.1028 | +1.0% | 1.99s | 11.35s |
| **te** | 385.5 / 505.5 | 230.8 / 520.0 | **-40.1%** | $0.1062 | $0.1019 | **-4.0%** | 1.89s | 13.87s |
| **sw** | 352.0 / 515.3 | 235.3 / 467.5 | **-33.2%** | $0.1064 | $0.0929 | **-12.7%** | 2.02s | 13.28s |
| **th** | 323.5 / 489.7 | 226.3 / 461.7 | **-30.1%** | $0.1006 | $0.0914 | **-9.1%** | 1.80s | 10.94s |
| **bn**** | 265.3 / 403.3 | 424.0 / 314.2 | — | $0.0828 | $0.0741 | — | 1.73s | 8.18s |

---

## 3. Domain Breakdown (Regex-Corrected Accuracy %)

| Domain (`n`) | `es` Nat / Piv | `zh` Nat / Piv | `te` Nat / Piv | `sw` Nat / Piv | `th` Nat / Piv | `bn` Nat / Piv** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **biology** (36) | 86.1 / 69.4 | 83.3 / 52.8 | 83.3 / 69.4 | 80.6 / 77.8 | 80.6 / **83.3** | 77.8 / 2.8 |
| **business** (40) | 95.0 / 77.5 | 90.0 / 67.5 | 90.0 / 85.0 | 82.5 / 72.5 | 95.0 / 82.5 | 92.5 / 2.5 |
| **chemistry** (56) | 85.7 / 73.2 | 82.1 / 62.5 | 82.1 / 66.1 | 78.6 / 75.0 | 78.6 / 69.6 | 71.4 / 3.6 |
| **computer_science** (20) | 65.0 / 45.0 | 55.0 / 50.0 | 65.0 / 60.0 | 50.0 / 45.0 | 60.0 / **70.0** | 65.0 / 0.0 |
| **economics** (42) | 90.5 / 59.5 | 88.1 / 61.9 | 83.3 / **83.3** | 90.5 / 81.0 | 76.2 / **81.0** | 88.1 / 14.3 |
| **engineering** (48) | 79.2 / 58.3 | 77.1 / 56.2 | 75.0 / 68.8 | 72.9 / 58.3 | 68.8 / 64.6 | 72.9 / 14.6 |
| **health** (35) | 80.0 / 45.7 | 77.1 / 42.9 | 85.7 / 80.0 | 82.9 / 60.0 | 60.0 / 51.4 | 82.9 / 0.0 |
| **history** (19) | 68.4 / 42.1 | 68.4 / 31.6 | 63.2 / 47.4 | 63.2 / **73.7** | 42.1 / **47.4** | 57.9 / 0.0 |
| **law** (48) | 56.2 / 33.3 | 54.2 / 29.2 | 50.0 / 33.3 | 43.8 / **50.0** | 47.9 / 29.2 | 52.1 / 6.2 |
| **math** (68) | 91.2 / 79.4 | 89.7 / 58.8 | 88.2 / 80.9 | 85.3 / 67.6 | 86.8 / 83.8 | 92.6 / 11.8 |
| **other** (46) | 76.1 / 45.7 | 65.2 / 56.5 | 78.3 / 71.7 | 69.6 / 56.5 | 67.4 / 65.2 | 71.7 / 4.3 |
| **philosophy** (25) | 84.0 / 60.0 | 84.0 / 36.0 | 80.0 / 76.0 | 76.0 / **76.0** | 64.0 / **64.0** | 76.0 / 12.0 |
| **physics** (65) | 92.3 / 70.8 | 92.3 / 75.4 | 89.2 / 78.5 | 89.2 / 76.9 | 89.2 / **90.8** | 87.7 / 7.7 |
| **psychology** (40) | 87.5 / 60.0 | 87.5 / 67.5 | 87.5 / 77.5 | 82.5 / 67.5 | 55.0 / **55.0** | 85.0 / 0.0 |
