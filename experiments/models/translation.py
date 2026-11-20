import os
os.environ.setdefault("translators_default_region", "EN")
import translators as ts
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from lingua import Language, LanguageDetectorBuilder
from deep_translator import GoogleTranslator
from deep_translator.exceptions import TooManyRequests
import time

NLLB_TO_ISO = {
    "ben_Beng": "bn",
    "zho_Hans": "zh-CN",
    "fra_Latn": "fr",
    "deu_Latn": "de",
    "jpn_Jpan": "ja",
    "rus_Cyrl": "ru",
    "spa_Latn": "es",
    "swh_Latn": "sw",
    "tel_Telu": "te",
    "tha_Thai": "th",
    "eng_Latn": "en"
}

NLLB_TO_MYMEMORY = {
    "ben_Beng": "bn-IN",
    "zho_Hans": "zh-CN",
    "fra_Latn": "fr-FR",
    "deu_Latn": "de-DE",
    "jpn_Jpan": "ja-JP",
    "rus_Cyrl": "ru-RU",
    "spa_Latn": "es-ES",
    "swh_Latn": "sw-KE",
    "tel_Telu": "te-IN",
    "tha_Thai": "th-TH",
    "eng_Latn": "en-US",
}

ISO_TO_MYMEMORY = {
    "bn": "bn-IN",
    "zh-CN": "zh-CN",
    "zh": "zh-CN",
    "fr": "fr-FR",
    "de": "de-DE",
    "ja": "ja-JP",
    "ru": "ru-RU",
    "es": "es-ES",
    "sw": "sw-KE",
    "te": "te-IN",
    "th": "th-TH",
    "en": "en-US",
}

class Translator:
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M", load_local: bool = False):
        

        #bengali, chinese, french, german, japanese, russian, spanish, swahili, telugu, thai, english
        self.detector = LanguageDetectorBuilder.from_languages(*[Language.BENGALI, Language.CHINESE, Language.GERMAN, Language.JAPANESE, Language.RUSSIAN, Language.SPANISH, Language.SWAHILI, Language.TELUGU, Language.THAI, Language.ENGLISH]).build()

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.translator = None
        self.tokenizer = None
        if load_local:
            self._load_local_model()

    def _load_local_model(self):
        if self.translator is None:
            self.translator = AutoModelForSeq2SeqLM.from_pretrained(self.model_name).to(self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

    def identify(self, inp_text: str, format: str = "nllb") -> str:
        detected_lang = self.detector.detect_language_of(inp_text)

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
        
        nllb_code = FORMAT_MAP[detected_lang.name]
        if format.lower() == "iso":
            return NLLB_TO_ISO.get(nllb_code, nllb_code)
        return nllb_code

    def translate_local(self, inp_text: str, source_lang: str, output_lang: str) -> str:
        self._load_local_model()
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

    # Backwards compatibility alias
    translate = translate_local

    def translate_translators(
        self,
        inp_text: str,
        output_lang: str,
        source_lang: str = "auto",
        engines: list = None
    ) -> str:
        if engines is None:
            engines = ["google", "bing", "niutrans", "yandex",  "alibaba", "deepl", "lara"]

        target_iso = NLLB_TO_ISO.get(output_lang, output_lang)
        #source_iso = "auto" if source_lang == "auto" else NLLB_TO_ISO.get(source_lang, source_lang)

        for engine in engines:
            try:
                print(f"[translate_cloud] Trying fallback engine '{engine}'...")
                translated = ts.translate_text(
                    query_text=inp_text,
                    translator=engine,
                    from_language=source_lang,
                    to_language=target_iso,
                    timeout=10.0
                )
                if translated and isinstance(translated, str) and translated.strip():
                    return translated.strip()
            except Exception as e:
                print(f"[translate_cloud] Engine '{engine}' failed ({e}).")
                #print(inp_text)
                continue

        raise RuntimeError(f"All fallback engines ({engines}) failed for translation to '{output_lang}'.")

    def translate_cloud(self, inp_text: str, output_lang: str, source_lang: str = "auto", retries: int = 2) -> str:
        target_iso = NLLB_TO_ISO.get(output_lang, output_lang)
        source_iso = NLLB_TO_ISO.get(source_lang, source_lang)

        # 1. Try GoogleTranslator with retries
        for attempt in range(retries):
            try:
                translator = GoogleTranslator(source=source_iso, target=target_iso)
                return translator.translate(inp_text)
            except TooManyRequests:
                wait = (attempt + 1) * 2
                print(f"[translate_cloud] GoogleTranslator rate-limited. Waiting {wait}s...")
                time.sleep(wait)
            except Exception as e:
                print(f"[translate_cloud] GoogleTranslator failed ({e}).")
                break

        # 2. Fallback to `translators` (bing -> alibaba -> baidu)
        print("[translate_cloud] Falling back to translators (google, yandex, bing, alibaba, deepl, lara)...")
        return self.translate_translators(
            inp_text=inp_text,
            output_lang=output_lang,
            source_lang=source_lang,
            engines=["google", "yandex", "bing", "alibaba", "deepl", "lara"]
        )

    # Alias for retries method
    translate_cloud_with_retries = translate_cloud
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