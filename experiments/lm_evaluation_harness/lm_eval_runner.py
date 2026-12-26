try:
    from experiments.lm_evaluation_harness.custom_lm import MyCustomModel
except (ImportError, ValueError):
    from lm_evaluation_harness.custom_lm import MyCustomModel
import lm_eval
from lm_eval import simple_evaluate
import pandas as pd
from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
FALLBACK_KEYS = [os.getenv(f'GEMINI_API_KEY_{i}') for i in range(2, 6) if os.getenv(f'GEMINI_API_KEY_{i}')]
MODAL_TRANSLATE_URL = os.getenv('MODAL_TRANSLATE_URL') or os.getenv('MODAL_ENDPOINT_URL')

def run_eval(
    routing_strategy="native",
    model_id="gemini/gemini-1.5-flash",
    task="mgsm_direct_es",
    num_samples=None,
    sample_ids=None,
    num_fewshot=0,
    cache_requests=True,
    api_key=None,
    fallback_keys=None,
    sleep_time=4.0,
    modal_url=None,
    translation_backend="oss_google_translate",
    modal_batch_size=8,
    translation_max_new_tokens=1024,
):
    print(f"Running evaluation with [{routing_strategy}] strategy on task [{task}] (num_fewshot={num_fewshot})...")
    active_key = api_key or GEMINI_API_KEY
    active_fallbacks = fallback_keys if fallback_keys is not None else FALLBACK_KEYS
    active_modal_url = modal_url or MODAL_TRANSLATE_URL
    
    my_model = MyCustomModel(
        routing_strategy=routing_strategy,
        model_id=model_id,
        api_key=active_key,
        fallback_keys=active_fallbacks,
        sleep_time=sleep_time,
        modal_url=active_modal_url,
        translation_backend=translation_backend,
        modal_batch_size=modal_batch_size,
        translation_max_new_tokens=translation_max_new_tokens,
    )

    # In lm-eval, limit and samples are mutually exclusive
    samples_arg = {task: sample_ids} if sample_ids is not None else None
    limit_arg = None if sample_ids is not None else num_samples

    results = lm_eval.simple_evaluate(
        model=my_model,
        tasks=[task],
        num_fewshot=num_fewshot,
        limit=limit_arg,
        samples=samples_arg,
        log_samples=True,
        cache_requests=cache_requests
    )

    print("\n--- Accuracy Results ---")
    print(results.get("results"))

    if my_model.latencies:
        avg_latency = sum(my_model.latencies) / len(my_model.latencies)
        total_input = sum(my_model.input_tokens)
        total_output = sum(my_model.output_tokens)

        print(f"\n--- Performance Tracking ({my_model.routing_strategy}) ---")
        print(f"Average Latency per query: {avg_latency:.2f} seconds")
        print(f"Total Input Tokens: {total_input}")
        print(f"Total Output Tokens: {total_output}")

    return [my_model, results]

def save_results(my_model, results, benchmark="mgsm_direct_es", passed_out_path=None):
    samples_dict = results.get("samples", {})
    if not samples_dict:
        raise ValueError(
            "No samples found in results dictionary. Did you pass log_samples=True to simple_evaluate()?"
        )

    # Check if benchmark directly exists in samples (e.g. single task like mgsm_direct_es)
    if benchmark in samples_dict and samples_dict[benchmark]:
        task_samples = [(benchmark, s) for s in samples_dict[benchmark]]
    else:
        # Check if benchmark is a group task (e.g. mmlu_prox_lite_zh with subtasks mmlu_prox_lite_zh_*)
        subtask_keys = [k for k in samples_dict if k.startswith(f"{benchmark}_")]
        if not subtask_keys:
            # Fallback: if user passed a subtask or wrong key, check if any keys match
            matching_keys = [k for k in samples_dict if benchmark in k]
            if matching_keys:
                subtask_keys = matching_keys
            else:
                raise ValueError(
                    f"No samples found for '{benchmark}'. Available keys in results['samples']: {list(samples_dict.keys())}"
                )
        task_samples = [(k, s) for k in subtask_keys for s in samples_dict[k]]

    if not task_samples:
        raise ValueError(f"No sample records found for benchmark '{benchmark}'.")

    metric_priority = (
        "exact_match,custom-extract",
        "exact_match,flexible-extract",
        "exact_match,none",
        "exact_match",
        "acc",
        "acc_norm",
        "exact_match,remove_whitespace",
    )

    df_data = []
    for i, (task_name, sample) in enumerate(task_samples):
        # metric scores are top-level keys on `sample`, not inside `sample["metrics"]`
        is_correct = next(
            (float(sample[k]) for k in metric_priority if k in sample and sample[k] is not None),
            None,
        )

        doc = sample.get("doc", {})
        question = doc.get("question") or doc.get("query") or doc.get("input") or str(doc)
        resps = sample.get("resps", [])
        raw_output = resps[0][0] if resps and resps[0] else ""

        df_data.append({
            "subtask": task_name,
            "doc_id": sample.get("doc_id", i),
            "question": question,
            "true_answer": sample.get("target"),
            "model_output": raw_output,
            "is_correct": is_correct,
            "latency": my_model.latencies[i] if i < len(my_model.latencies) else None,
            "input_tokens": my_model.input_tokens[i] if i < len(my_model.input_tokens) else None,
            "output_tokens": my_model.output_tokens[i] if i < len(my_model.output_tokens) else None,
        })

    results_df = pd.DataFrame(df_data)

    safe_model_id = str(my_model.model_id).replace("/", "__")
    if not passed_out_path:
        if my_model.routing_strategy == "native":
            filename = f"{benchmark}.csv"
        else:
            backend = getattr(my_model, "translation_backend", "oss_google_translate")
            backend_tag_map = {
                "oss_google_translate": "gt",
                "cloud": "gt",
                "modal": "madlad",
            }
            tag = backend_tag_map.get(backend, backend)
            filename = f"{benchmark}_{tag}_pivoted.csv"
        out_path = f"../results/{safe_model_id}/{filename}"
    else:
        out_path = passed_out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results_df.to_csv(out_path, index=False)
    
    accuracy_pct = results_df["is_correct"].dropna().mean() * 100 if not results_df["is_correct"].dropna().empty else 0.0
    print(f"Saved {len(results_df)} samples to {out_path} (Accuracy: {accuracy_pct:.2f}%)")

    return results_df
