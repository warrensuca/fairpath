import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
#from .translation import Translator
try:
    from .translation import Translator
except (ImportError, ValueError):
    from experiments.models.translation import Translator
import re
import os
import time
import litellm
import os
from dotenv import load_dotenv

class Reasoning:
    def __init__(
        self,
        model_id: str = "gemini/gemini-1.5-flash",
        api_key: str | None = None,
        fallback_keys: list[str] | None = None,
        is_instruct: bool = True,
        load_local: bool = False,
        modal_url: str | None = None,
        translation_backend: str = "oss_google_translate",
    ):
        #self.inp_text = inp_text
        self.model_id = model_id
        self.is_instruct = is_instruct
        self.translation_backend = translation_backend
        self.translator = Translator(load_local=load_local, modal_url=modal_url)
        self.model = None
        self.tokenizer = None
        
        self.api_key = api_key
        self.fallback_keys = fallback_keys or []
        self.last_effective_latency = 0.0

        if load_local:
            self._load_local_model()

    def _load_local_model(self):
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            device_map = "auto" if (torch.cuda.is_available() or torch.backends.mps.is_available()) else None
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                device_map=device_map,
                torch_dtype="auto"       
            )

    

    def native_local_generate(self, prompt: str):
        self._load_local_model()
        if self.is_instruct:
            messages = [{"role": "user", "content": prompt}]
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        input_length = inputs.input_ids.shape[1]
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=512, 
            do_sample=False
        )

        response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
        return response

    # backwards compatibility alias
    native_generate = native_local_generate
    
    def route_local_generate(self, prompt: str):
        

        source_lang = self.translator.identify(prompt, format="nllb")
        translated_text = self.translator.translate_local(prompt, source_lang, 'eng_Latn')

        return self.translator.translate_local(self.native_local_generate(translated_text), 'eng_Latn', source_lang)

    # backwards compatibility alias
    route_generate = route_local_generate


    def native_cloud_generate(self, prompt: str, model: str = None, api_key: str = None, fallback_keys: list[str] | None = None):
        primary = api_key or self.api_key
        fallbacks = fallback_keys if fallback_keys is not None else self.fallback_keys
        target_model = model or self.model_id
        
        # if no explicit keys passed, use [None] so LiteLLM defaults to os.environ (.env)
        keys_to_try = ([primary] if primary else []) + fallbacks
        if not keys_to_try:
            keys_to_try = [None]

        messages = [
            {"role": "user", "content": prompt}
        ]

        last_error = None
        for i, key in enumerate(keys_to_try):
            try:
                t0 = time.perf_counter()
                response = litellm.completion( 
                    model=target_model,
                    messages=messages,
                    num_retries=2,
                    api_key=key
                )
                t_call = time.perf_counter() - t0
                if response and response.choices:
                    self.last_effective_latency = t_call
                    prompt_tokens = getattr(response.usage, "prompt_tokens", 0) if hasattr(response, "usage") else 0
                    comp_tokens = getattr(response.usage, "completion_tokens", 0) if hasattr(response, "usage") else 0
                    return [response.choices[0].message.content, prompt_tokens, comp_tokens]
            except Exception as e:
                last_error = e
                print(f"[native_cloud_generate] Key {i+1}/{len(keys_to_try)} failed ({type(e).__name__}: {e})")
                if i < len(keys_to_try) - 1:
                    print(f"[native_cloud_generate] Falling back to key {i+2}...")

        print(f"[native_cloud_generate] All {len(keys_to_try)} keys failed. Last error: {last_error}")
        return None

    def route_cloud_generate(self, prompt: str, model: str = None, api_key: str = None, fallback_keys: list[str] | None = None):
        lang_fmt = "madlad" if self.translation_backend == "modal" else "iso"
        t_id0 = time.perf_counter()
        source_lang = self.translator.identify(prompt, format=lang_fmt)
        t_id = time.perf_counter() - t_id0

        if self.translation_backend == "oss_google_translate":
            translate_fn = self.translator.oss_google_translate
        elif self.translation_backend == "modal":
            translate_fn = self.translator.translate_modal
        else:
            translate_fn = self.translator.translate_cloud

        # Step 1: Translate prompt to EN
        translated_text = translate_fn(prompt, source_lang=source_lang, output_lang="en")
        if not translated_text:
            return None
        t_trans1 = getattr(self.translator, "last_successful_latency", 0.0)
        
        # Step 2: Native LLM generation in EN
        cloud_response = self.native_cloud_generate(
            prompt=translated_text,
            model=model or self.model_id,
            api_key=api_key,
            fallback_keys=fallback_keys
        )
        if not cloud_response:
            return None
        t_llm = getattr(self, "last_effective_latency", 0.0)

        # Step 3: Translate response back to original language
        back_translated = translate_fn(cloud_response[0], source_lang="en", output_lang=source_lang)
        t_trans2 = getattr(self.translator, "last_successful_latency", 0.0)

        # Pure effective latency (excluding failed fallbacks, retry timeouts, and sleep delays)
        self.last_effective_latency = t_id + t_trans1 + t_llm + t_trans2
        
        return [back_translated, cloud_response[1], cloud_response[2]]

    def route_cloud_generate_batch(
        self,
        prompts: list[str],
        model: str = None,
        api_key: str = None,
        fallback_keys: list[str] | None = None,
        sleep_time: float = 0.0,
        modal_batch_size: int = 8,
        max_new_tokens: int = 1024,
    ) -> list[dict]:
        """
        Language-grouped batch routing pipeline using the Modal MADLAD-400 endpoint:
          1. Detect source language for every prompt and group by language.
          2. Translate all source prompts per language -> English in a single bulk Modal request.
          3. Run LLM reasoning in English for all translated prompts.
          4. Group LLM outputs by original language and back-translate English -> native in bulk.
        Returns a list of dicts (in original order) with response, input_tokens, output_tokens,
        latency, and source_lang.
        """
        n = len(prompts)
        if n == 0:
            return []

        # Step 1: Detect source language and group indices by source language
        source_langs: list[str] = []
        t_ids: list[float] = []
        src_groups: dict[str, list[int]] = {}
        for idx, prompt in enumerate(prompts):
            t0 = time.perf_counter()
            lang = self.translator.identify(prompt, format="madlad")
            t_ids.append(time.perf_counter() - t0)
            source_langs.append(lang)
            src_groups.setdefault(lang, []).append(idx)

        # Step 2: Bulk forward translation (native -> English), one Modal call per language group
        translated_prompts = [""] * n
        t_trans1 = [0.0] * n
        for src_lang, indices in src_groups.items():
            group_prompts = [prompts[i] for i in indices]
            if src_lang == "en":
                for idx, p in zip(indices, group_prompts):
                    translated_prompts[idx] = p
                continue

            print(
                f"[route_cloud_generate_batch] Forward-translating {len(group_prompts)} "
                f"prompts ({src_lang} -> en) via Modal..."
            )
            en_batch = self.translator.translate_modal_batch(
                texts=group_prompts,
                output_lang="en",
                source_lang=src_lang,
                batch_size=modal_batch_size,
                max_new_tokens=max_new_tokens,
            )
            per_item_lat = getattr(self.translator, "last_successful_latency", 0.0) / max(1, len(indices))
            for idx, en_text in zip(indices, en_batch):
                translated_prompts[idx] = en_text
                t_trans1[idx] = per_item_lat

        # Step 3: Run LLM reasoning in English
        en_responses = [""] * n
        in_tokens = [0] * n
        out_tokens = [0] * n
        t_llm = [0.0] * n
        for idx, en_prompt in enumerate(translated_prompts):
            if not en_prompt:
                continue
            cloud_response = self.native_cloud_generate(
                prompt=en_prompt,
                model=model or self.model_id,
                api_key=api_key,
                fallback_keys=fallback_keys,
            )
            if cloud_response and isinstance(cloud_response, (list, tuple)) and len(cloud_response) >= 3:
                en_responses[idx] = cloud_response[0] or ""
                in_tokens[idx] = cloud_response[1] or 0
                out_tokens[idx] = cloud_response[2] or 0
                t_llm[idx] = getattr(self, "last_effective_latency", 0.0)

            if sleep_time > 0 and idx < n - 1:
                time.sleep(sleep_time)

        # Step 4: Bulk back-translation (English -> native), grouped by original target language
        back_translated, t_trans2 = self.translator.translate_grouped_batch(
            texts=en_responses,
            target_langs=source_langs,
            source_langs=["en"] * n,
            batch_size=modal_batch_size,
            max_new_tokens=max_new_tokens,
        )

        # Step 5: Reassemble results in original order
        results = []
        for idx in range(n):
            results.append({
                "response": back_translated[idx],
                "input_tokens": in_tokens[idx],
                "output_tokens": out_tokens[idx],
                "latency": t_ids[idx] + t_trans1[idx] + t_llm[idx] + t_trans2[idx],
                "source_lang": source_langs[idx],
            })
        return results

    
    def parse_answer(self, response: str):
        if not response:
            return None
        if isinstance(response, (list, tuple)):
            response = response[0]

        def _clean_num(val: str):
            if not val:
                return None
            val = val.replace(",", "").strip().rstrip(".")
            try:
                f = float(val)
                if f.is_integer():
                    return str(int(f))
            except ValueError:
                pass
            return val

        # look for #### or ##### in the last 300 characters
        tail = response[-300:]
        tail_match = re.findall(r"#{2,5}\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)", tail)
        if tail_match:
            return _clean_num(tail_match[-1])


        # if #### appears anywhere, only accept it if it is not just an opening guess on line 1
        all_hash_matches = list(re.finditer(r"#{2,5}\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)", response))
        if all_hash_matches:
            last_m = all_hash_matches[-1]
            if last_m.start() > 50 or len(response) < 150:
                return _clean_num(last_m.group(1))

        # report unparsable text
        
        return None 
if __name__ == "__main__":

    '''
    print("-----------LOCAL MODEL--------------")

    reasoning_model = Reasoning()
    question = "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy.  She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed.  In the afternoon, she gives her chickens another 25 cups of feed.  How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?"
    prompt = "Solve this problem. End your response with: #### <number>. Last word of the response should be the numerical answer without units and without formatting.\n"  + question
    
    
    response = reasoning_model.native_generate(prompt)
    print(type(response))
    print(response)
    
    print(reasoning_model.parse_answer(response))'''

    print("---------------CLOUD MODEL---------------")
    load_dotenv()
    gemini_api_key = os.getenv("GEMINI_API_KEY")


    reasoning_model = Reasoning()
    question = "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy.  She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed.  In the afternoon, she gives her chickens another 25 cups of feed.  How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?"
    prompt = "Solve this problem. End your response with: #### <number>. Last word of the response should be the numerical answer without units and without formatting.\n"  + question

    response = reasoning_model.native_cloud_generate(prompt, "gemini/gemini-3.5-flash", gemini_api_key)
    print(response)
    