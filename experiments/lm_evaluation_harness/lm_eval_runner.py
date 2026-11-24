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

def run_eval(
    routing_strategy="native",
    model_id="gemini/gemini-1.5-flash",
    task="mgsm_direct_es",
    num_samples=None,
    sample_ids=None,
    cache_requests=True,
    api_key=None,
    fallback_keys=None,
    sleep_time=4.0
):
    print(f"Running evaluation with [{routing_strategy}] strategy on task [{task}]...")
    active_key = api_key or GEMINI_API_KEY
    active_fallbacks = fallback_keys if fallback_keys is not None else FALLBACK_KEYS
    
    my_model = MyCustomModel(
        routing_strategy=routing_strategy,
        model_id=model_id,
        api_key=active_key,
        fallback_keys=active_fallbacks,
        sleep_time=sleep_time
    )

    # limit and samples are mutually exclusive
    samples_arg = {task: sample_ids} if sample_ids is not None else None
    limit_arg = None if sample_ids is not None else num_samples

    results = lm_eval.simple_evaluate(
        model=my_model,
        tasks=[task],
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
    samples = results.get("samples", {}).get(benchmark, [])
    if not samples:
        raise ValueError(
            f"No samples found for '{benchmark}'. Did you pass log_samples=True to simple_evaluate()?"
        )

    df_data = []
    for i, sample in enumerate(samples):
        # metric scores are top-level keys on `sample`, not inside `sample["metrics"]`
        is_correct = next(
            (sample[k] for k in ("exact_match", "exact_match,none", "acc") if k in sample),
            None,
        )

        doc = sample.get("doc", {})
        question = doc.get("question") or doc.get("query") or doc.get("input") or str(doc)

        
        resps = sample.get("resps", [])
        raw_output = resps[0][0] if resps and resps[0] else ""

        df_data.append({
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
        out_path = f"../results/{safe_model_id}/{benchmark}.csv"
    else:
        out_path = passed_out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results_df.to_csv(out_path, index=False)

    return results_df
