import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .translation import Translator
#from translation import Translator
import re
class Reasoning:
    def __init__(self, model_id: str = "meta-llama/Llama-3-8B-Instruct", is_instruct: bool = False):
        #self.inp_text = inp_text
        self.model_id = model_id
        self.is_instruct = is_instruct
        self.translator = Translator()
        # Load the tokenizer compatible with the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Load the model with automatic hardware mapping (avoid disk offload on CPU-only)
        device_map = "auto" if (torch.cuda.is_available() or torch.backends.mps.is_available()) else None
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map=device_map,
            torch_dtype="auto"       
        )

    def native_generate(self, prompt: str):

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
    
    def route_generate(self, prompt: str):
        

        source_lang = self.translator.identify(prompt)
        translated_text = self.translator.translate(prompt, source_lang, 'eng_Latn')

        return self.translator.translate(self.native_generate(translated_text), 'eng_Latn', source_lang)

    def parse_answer(self, response: str):
        if not response:
            return None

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

        # look for bolded final numbers like **3** or **20** near the end
        bold_match = re.findall(r"\*\*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\*\*", tail)
        if bold_match:
            return _clean_num(bold_match[-1])

        # if #### appears anywhere, only accept it if it is not just an opening guess on line 1
        all_hash_matches = list(re.finditer(r"#{2,5}\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)", response))
        if all_hash_matches:
            last_m = all_hash_matches[-1]
            if last_m.start() > 50 or len(response) < 150:
                return _clean_num(last_m.group(1))

        # fallback to the last standalone number near the conclusion
        nums = re.findall(r"\b(-?\d+(?:,\d{3})*(?:\.\d+)?)\b", tail)
        return _clean_num(nums[-1]) if nums else None
if __name__ == "__main__":
    
    print('here')

    reasoning_model = Reasoning(model_id = "Qwen/Qwen2.5-1.5B-Instruct", is_instruct = True)
    question = "Every day, Wendi feeds each of her chickens three cups of mixed chicken feed, containing seeds, mealworms and vegetables to help keep them healthy.  She gives the chickens their feed in three separate meals. In the morning, she gives her flock of chickens 15 cups of feed.  In the afternoon, she gives her chickens another 25 cups of feed.  How many cups of feed does she need to give her chickens in the final meal of the day if the size of Wendi's flock is 20 chickens?"
    prompt = "Solve this problem. End your response with: #### <number>. Last word of the response should be the numerical answer without units and without formatting.\n"  + question
    
    
    response = reasoning_model.native_generate(prompt)
    print(type(response))
    print(response)
    
    print(reasoning_model.parse_answer(response))
    