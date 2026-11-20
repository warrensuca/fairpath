import os
import pandas as pd
from dotenv import load_dotenv
import time

load_dotenv()


from models.reasoning_models import Reasoning


prompt_specs_df = pd.read_csv("experiments/prompt_specifications.csv")
prompt_specs = dict(zip(prompt_specs_df["language"], prompt_specs_df["text"]))

# Map dataset file codes to NLLB codes
LANG_MAP = {
    "bn": "ben_Beng",
    "zh": "zho_Hans",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ja": "jpn_Jpan",
    "ru": "rus_Cyrl",
    "es": "spa_Latn",
    "sw": "swh_Latn",
    "te": "tel_Telu",
    "th": "tha_Thai",
    "en": "eng_Latn",
}

reasoning_model = Reasoning(model_id="gemini/gemini-3.5-flash-lite", load_local=False)


def run_mgsm_benchmark(lang_code="es", num_samples=5):
    nllb_lang = LANG_MAP[lang_code]
    spec = prompt_specs[nllb_lang]

    # load test dataset
    df = pd.read_csv(f"data/datasets/test/{lang_code}_test.csv").head(num_samples)

    results = []
    print(f"Running MGSM benchmark for [{lang_code}] ({num_samples} samples)...")

    for i, row in df.iterrows():
        question = row["question"]
        true_ans = str(row["answer_number"]).strip()
        full_prompt = spec + question

        # 1. Native Cloud Generation
        native_resp = reasoning_model.native_cloud_generate(prompt=full_prompt)
        native_ans = reasoning_model.parse_answer(native_resp)

        # 2. Routed Cloud Generation (Translate to EN -> Reason -> Translate Back)
        routed_resp = reasoning_model.route_cloud_generate(prompt=full_prompt)
        routed_ans = reasoning_model.parse_answer(routed_resp)

        results.append({
            "sample": i,
            "question": question[:60] + "...",
            "true_answer": true_ans,
            "native_answer": native_ans,
            "native_correct": str(native_ans).strip() == true_ans,
            "routed_answer": routed_ans,
            "routed_correct": str(routed_ans).strip() == true_ans,
        })
        print(f"Sample {i}: True={true_ans} | Native={native_ans} ({results[-1]['native_correct']}) | Routed={routed_ans} ({results[-1]['routed_correct']})")
        time.sleep(1)
    results_df = pd.DataFrame(results)

    # print summary accuracy
    native_acc = results_df["native_correct"].mean() * 100
    routed_acc = results_df["routed_correct"].mean() * 100
    print(f"\n--- Accuracy Results [{lang_code}] ---")
    print(f"Native Accuracy: {native_acc:.1f}%")
    print(f"Routed Accuracy: {routed_acc:.1f}%")

    return results_df


if __name__ == "__main__":
    df_results = run_mgsm_benchmark(lang_code="es", num_samples=5)