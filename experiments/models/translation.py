import os
os.environ.setdefault("translators_default_region", "EN")
os.environ["translators_default_region"] = "EN"
import translators as ts
import pandas as pd
import torch
import requests
import urllib.parse
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from lingua import Language, LanguageDetectorBuilder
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

# Normalization for all 11 MGSM benchmark languages across all formats (ISO, NLLB, names, locales)
MGSM_LANGUAGE_CODES = {
    # 1. Bengali
    "bn": "bn", "bengali": "bn", "ben": "bn", "ben_beng": "bn", "bn-in": "bn", "bn_in": "bn", "bn-bd": "bn",
    # 2. German
    "de": "de", "german": "de", "ger": "de", "deu": "de", "deu_latn": "de", "de-de": "de", "de_de": "de", "de-at": "de", "de-ch": "de",
    # 3. English
    "en": "en", "english": "en", "eng": "en", "eng_latn": "en", "en-us": "en", "en_us": "en", "en-gb": "en", "en_gb": "en",
    # 4. Spanish
    "es": "es", "spanish": "es", "spa": "es", "spa_latn": "es", "es-es": "es", "es_es": "es", "es-mx": "es", "es_mx": "es",
    # 5. French
    "fr": "fr", "french": "fr", "fra": "fr", "fre": "fr", "fra_latn": "fr", "fr-fr": "fr", "fr_fr": "fr", "fr-ca": "fr",
    # 6. Japanese
    "ja": "ja", "japanese": "ja", "jpn": "ja", "jpn_jpan": "ja", "ja-jp": "ja", "ja_jp": "ja",
    # 7. Russian
    "ru": "ru", "russian": "ru", "rus": "ru", "rus_cyrl": "ru", "ru-ru": "ru", "ru_ru": "ru",
    # 8. Swahili
    "sw": "sw", "swahili": "sw", "swh": "sw", "swh_latn": "sw", "swa": "sw", "sw-ke": "sw", "sw_ke": "sw", "sw-tz": "sw",
    # 9. Telugu
    "te": "te", "telugu": "te", "tel": "te", "tel_telu": "te", "te-in": "te", "te_in": "te",
    # 10. Thai
    "th": "th", "thai": "th", "tha": "th", "tha_thai": "th", "th-th": "th", "th_th": "th",
    # 11. Chinese
    "zh": "zh-CN", "chinese": "zh-CN", "zho": "zh-CN", "chi": "zh-CN", "zho_hans": "zh-CN", "zh-hans": "zh-CN",
    "zh_hans": "zh-CN", "zh-cn": "zh-CN", "zh_cn": "zh-CN", "zh-sg": "zh-CN",
    "zh-tw": "zh-TW", "zh_tw": "zh-TW", "zh-hk": "zh-TW", "zho_hant": "zh-TW", "zh-hant": "zh-TW",
}

def normalize_language_code(code: str) -> str:
    """Normalizes any representation of the 11 MGSM benchmark languages to standard Google/ISO codes."""
    if not code or not isinstance(code, str):
        return "auto"
    cleaned = code.strip().lower()
    if cleaned in ("auto", "", "none"):
        return "auto"
    if cleaned in MGSM_LANGUAGE_CODES:
        return MGSM_LANGUAGE_CODES[cleaned]
    if code in NLLB_TO_ISO:
        iso = NLLB_TO_ISO[code]
        return MGSM_LANGUAGE_CODES.get(iso.lower(), iso)
    return code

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
        self.last_successful_latency = 0.0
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
            return normalize_language_code(nllb_code)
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
            engines = ["bing", "alibaba", "baidu", "yandex", "deepl", "lara"]

        target_iso = normalize_language_code(output_lang)
        source_iso = "auto" if source_lang in ("auto", None, "") else normalize_language_code(source_lang)

        for engine in engines:
            try:
                print(f"[translate_cloud] Trying fallback engine '{engine}'...")
                t0 = time.perf_counter()
                translated = ts.translate_text(
                    query_text=inp_text,
                    translator=engine,
                    from_language=source_iso,
                    to_language=target_iso,
                    timeout=10.0
                )
                t_call = time.perf_counter() - t0
                if translated and isinstance(translated, str) and translated.strip():
                    self.last_successful_latency = t_call
                    return translated.strip()
            except Exception as e:
                print(f"[translate_cloud] Engine '{engine}' failed ({e}).")
                continue

        raise RuntimeError(f"All fallback engines ({engines}) failed for translation to '{output_lang}'.")

    def translate_lingva(
        self,
        inp_text: str,
        output_lang: str,
        source_lang: str = "auto",
        instances: list[str] | None = None
    ) -> str:
        """3rd fallback: Lingva Translate public instances (REST API v1)."""
        if instances is None:
            instances = [
                "https://lingva.ml",
                "https://translate.plausibility.cloud",
                "https://lingva.lunar.icu",
                "https://lingva.garudalinux.org",
                "https://translate.projectsegfau.lt",
            ]

        target_iso = normalize_language_code(output_lang)
        source_iso = "auto" if source_lang in ("auto", None, "") else normalize_language_code(source_lang)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        }

        for inst in instances:
            try:
                print(f"[translate_cloud] Trying Lingva fallback instance '{inst}'...")
                t0 = time.perf_counter()
                url = f"{inst.rstrip('/')}/api/v1/{source_iso}/{target_iso}/{urllib.parse.quote(inp_text)}"
                resp = requests.get(url, headers=headers, timeout=6.0)
                t_call = time.perf_counter() - t0
                if resp.status_code == 200:
                    data = resp.json()
                    translation = data.get("translation")
                    if translation and isinstance(translation, str) and translation.strip():
                        self.last_successful_latency = t_call
                        return translation.strip()
            except Exception as e:
                print(f"[translate_cloud] Lingva instance '{inst}' failed ({e}).")
                continue

        raise RuntimeError(f"All Lingva fallback instances failed for translation to '{output_lang}'.")

    def translate_cloud(self, inp_text: str, output_lang: str, source_lang: str = "auto", retries: int = 3) -> str:
        target_iso = normalize_language_code(output_lang)
        source_iso = "auto" if source_lang in ("auto", None, "") else normalize_language_code(source_lang)

        # 1. Direct Google Translate API via client=gtx endpoint
        # Uses POST to avoid HTTP 414 / URI Too Long on long prompts, with GET fallback
        base_url = "https://translate.googleapis.com/translate_a/single"
        params = {
            "client": "gtx",
            "sl": source_iso,
            "tl": target_iso,
            "dt": "t",
            "q": inp_text,
        }
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        }

        for attempt in range(retries):
            try:
                t0 = time.perf_counter()
                resp = requests.post(base_url, data=params, headers=headers, timeout=10.0)
                if resp.status_code != 200:
                    resp = requests.get(base_url, params=params, headers=headers, timeout=10.0)
                t_call = time.perf_counter() - t0

                if resp.status_code == 200:
                    data = resp.json()
                    translated_pieces = [segment[0] for segment in data[0] if segment and segment[0]]
                    result = "".join(translated_pieces).strip()
                    if result:
                        self.last_successful_latency = t_call
                        return result
                elif resp.status_code == 429:
                    wait = (attempt + 1) * 2.0
                    print(f"[translate_cloud] Google GTX rate-limited. Waiting {wait}s...")
                    time.sleep(wait)
            except Exception as e:
                print(f"[translate_cloud] Google GTX attempt {attempt + 1} failed ({e}).")
                time.sleep(1.0)

        # 2. Fallback to `translators` (bing -> alibaba -> baidu -> yandex)
        print("[translate_cloud] Falling back to translators (bing, alibaba, baidu, yandex)...")
        try:
            return self.translate_translators(
                inp_text=inp_text,
                output_lang=output_lang,
                source_lang=source_lang,
                engines=["bing", "alibaba", "baidu", "yandex"]
            )
        except Exception as e:
            print(f"[translate_cloud] Translators fallback failed ({e}).")

        # 3. 3rd Fallback to Lingva Translate public instances
        print("[translate_cloud] Falling back to Lingva Translate (3rd fallback)...")
        return self.translate_lingva(
            inp_text=inp_text,
            output_lang=output_lang,
            source_lang=source_lang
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