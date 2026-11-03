import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from translation import Translator


class Reasoning:
    def __init__(self, inp_text: str, model_id: str):
        self.inp_text = inp_text
        self.model_id = "meta-llama/Llama-3-8B-Instruct"

        # Load the tokenizer compatible with the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        # Load the model with automatic hardware mapping
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            torch_dtype="auto"       
        )

    def native_generate(self, prompt: str):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(
            **inputs, 
            max_new_tokens=512, 
            do_sample=False,  #do no randomely sample. can change later 
            temperature=0 
        )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response
    
    def route_generate(self, prompt: str):
        translator = Translator()

        source_lang = translator.identify(prompt)
        translated_text = translator.translate(prompt, source_lang, 'eng_Latn')

        return self.native_generate(translated_text)
