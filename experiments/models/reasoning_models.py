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
    def __init__(self, model_id: str = "gemini/gemini-1.5-flash", api_key: str | None = None, fallback_keys: list[str] | None = None, is_instruct: bool = True, load_local: bool = False):
        #self.inp_text = inp_text
        self.model_id = model_id
        self.is_instruct = is_instruct
        self.translator = Translator(load_local=load_local)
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
        t_id0 = time.perf_counter()
        source_lang_iso = self.translator.identify(prompt, format="iso")
        t_id = time.perf_counter() - t_id0

        # Step 1: Translate prompt to EN
        translated_text = self.translator.translate_cloud(prompt, source_lang=source_lang_iso, output_lang="en")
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
        back_translated = self.translator.translate_cloud(cloud_response[0], source_lang="en", output_lang=source_lang_iso)
        t_trans2 = getattr(self.translator, "last_successful_latency", 0.0)

        # Pure effective latency (excluding failed fallbacks, retry timeouts, and sleep delays)
        self.last_effective_latency = t_id + t_trans1 + t_llm + t_trans2
        
        return [back_translated, cloud_response[1], cloud_response[2]]

    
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
    