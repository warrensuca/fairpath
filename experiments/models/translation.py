import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from lingua import Language, LanguageDetectorBuilder

class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M"):
        

        #bengali, chinese, french, german, japanese, russian, spanish, swahili, telugu, thai, english
        self.detector = LanguageDetectorBuilder.from_languages(*[Language.BENGALI, Language.CHINESE, Language.GERMAN, Language.JAPANESE, Language.RUSSIAN, Language.SPANISH, Language.SWAHILI, Language.TELUGU, Language.THAI, Language.ENGLISH]).build()

        #could switch to 1.3B, make this configurable on the ui
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.translator = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def identify(self, inp_text: str) -> str:
        detected_lang = self.detector.detect_language_of(inp_text)
        # confidence_values = detector.compute_language_confidence_values(text)

        FORMAT_MAP = {
            "BENGALI": "ben_Beng",    
            "CHINESE": "zho_Hans",   
            "FRENCH": "fra_Latn",     
            "GERMAN": "deu_Latn",     
            "JAPANESE": "jpn_Jpan",   
            "RUSSIAN": "rus_Cyrl",    
            "SPANISH": "spa_Latn",    
            "SWAHILI": "swh_Latn",    
            "TELUGU": "tel_Telu",     
            "THAI": "tha_Thai",       
            "ENGLISH": "eng_Latn"     
        }
        
        return FORMAT_MAP[detected_lang.name]

    def translate(self, inp_text: str, source_lang: str, output_lang: str) -> str:
        self.tokenizer.src_lang = source_lang
        inputs = self.tokenizer(inp_text, return_tensors="pt").to(self.device)

        forced_bos_token_id = self.tokenizer.convert_tokens_to_ids(output_lang)

        outputs = self.translator.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_new_tokens=512,
            max_length=None,
            no_repeat_ngram_size=4,
            repetition_penalty=1.2
        )

        translated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return translated_text

if __name__ == '__main__':
    translator = Translator()

    '''
    spanish_df = pd.read_csv('data/datasets/train/es_train.csv')

    text = spanish_df.iloc[0,1]
    print(text)

    src_lang = translator.identify(text)
    print(src_lang)

    translated_text = translator.translate(text, src_lang, 'eng_Latn')

    print(translated_text)
    '''
    print(translator.translate("Solve this problem. Return only the numerical answer", 'eng_Latn', 'spa_Latn'))