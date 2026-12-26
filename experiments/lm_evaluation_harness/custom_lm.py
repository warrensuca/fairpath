from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from models.reasoning_models import Reasoning
import time

@register_model("my_custom_model")
class MyCustomModel(LM):
    def __init__(
        self,
        routing_strategy="native",
        model_id="gemini/gemini-1.5-flash",
        api_key=None,
        fallback_keys=None,
        sleep_time=4.0,
        modal_url=None,
        translation_backend="oss_google_translate",
        modal_batch_size=8,
        translation_max_new_tokens=1024,
        **kwargs,
    ):
        super().__init__()
        self.routing_strategy = routing_strategy  # "native" or "routed"
        self.model_id = model_id
        self.sleep_time = sleep_time
        self.translation_backend = translation_backend
        self.modal_batch_size = modal_batch_size
        self.translation_max_new_tokens = translation_max_new_tokens
        
        # per-sample tracking lists (required by lm_eval_runner)
        self.latencies = []
        self.input_tokens = []
        self.output_tokens = []
        
        # aggregate metrics
        self.total_latency = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.api_key = api_key
        self.fallback_keys = fallback_keys
        self.reasoning_model = Reasoning(
            model_id=self.model_id,
            load_local=False,
            api_key=api_key,
            fallback_keys=fallback_keys,
            modal_url=modal_url,
            translation_backend=translation_backend,
        )

    @staticmethod
    def _truncate_until(resp: str, until: list) -> str:
        if resp and until:
            for stop_seq in until:
                if stop_seq and stop_seq in resp:
                    resp = resp.split(stop_seq)[0]
        return resp

    def generate_until(self, requests):
        # Language-grouped bulk batching for Modal routed evaluations
        if self.routing_strategy != "native" and self.translation_backend == "modal":
            prompts = [req.arguments[0] for req in requests]
            batch_results = self.reasoning_model.route_cloud_generate_batch(
                prompts=prompts,
                sleep_time=self.sleep_time,
                modal_batch_size=self.modal_batch_size,
                max_new_tokens=self.translation_max_new_tokens,
            )

            resps = []
            for req, item in zip(requests, batch_results):
                gen_kwargs = req.arguments[1] if len(req.arguments) > 1 else {}
                until = gen_kwargs.get("until", [])
                if isinstance(until, str):
                    until = [until]

                resp = self._truncate_until(item.get("response", ""), until)
                in_usg = item.get("input_tokens", 0) or 0
                out_usg = item.get("output_tokens", 0) or 0
                latency = item.get("latency", 0.0) or 0.0

                self.latencies.append(latency)
                self.input_tokens.append(in_usg)
                self.output_tokens.append(out_usg)

                self.total_latency += latency
                self.total_input_tokens += in_usg
                self.total_output_tokens += out_usg

                resps.append(resp)

            return resps

        # Standard sequential path (native strategy or non-Modal translation backend)
        resps = []
        for req in requests:
            # req.arguments is (context, gen_kwargs)
            prompt = req.arguments[0]
            gen_kwargs = req.arguments[1] if len(req.arguments) > 1 else {}
            until = gen_kwargs.get("until", [])
            if isinstance(until, str):
                until = [until]

            start_time = time.perf_counter()
            
            # Execute generation based on strategy
            if self.routing_strategy == "native":
                result = self.reasoning_model.native_cloud_generate(prompt=prompt)
            else:
                result = self.reasoning_model.route_cloud_generate(prompt=prompt)
                
            # Exclude fallback routing, timeout delays, and retry sleeps from recorded latency
            effective_latency = getattr(self.reasoning_model, "last_effective_latency", None)
            latency = effective_latency if effective_latency is not None else (time.perf_counter() - start_time)

            # unpack response and token counts safely
            if result and isinstance(result, (list, tuple)) and len(result) >= 3:
                resp, in_usg, out_usg = result[0], result[1], result[2]
            elif isinstance(result, str):
                resp, in_usg, out_usg = result, 0, 0
            else:
                resp, in_usg, out_usg = "", 0, 0
            
            # truncate at stop sequences if requested by lm-eval
            resp = self._truncate_until(resp, until)

            # track per-sample metrics
            self.latencies.append(latency)
            self.input_tokens.append(in_usg or 0)
            self.output_tokens.append(out_usg or 0)

            # track aggregates
            self.total_latency += latency
            self.total_input_tokens += (in_usg or 0)
            self.total_output_tokens += (out_usg or 0)
            
            resps.append(resp)
            
            if self.sleep_time > 0:
                time.sleep(self.sleep_time)
            
        return resps

    def loglikelihood(self, requests):
        raise NotImplementedError(
            "Loglikelihood is not supported for chat/reasoning models. "
        )

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError(
            "Loglikelihood_rolling is not supported for chat/reasoning models."
        )

    def log_usage_summary(self):
        print(f"[{self.routing_strategy}] Input Tokens: {self.total_input_tokens}")
        print(f"[{self.routing_strategy}] Output Tokens: {self.total_output_tokens}")
        print(f"[{self.routing_strategy}] Total Latency: {self.total_latency:.2f}s")
