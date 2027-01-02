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


def normalize_madlad_code(code: str) -> str:
    """Normalizes any language code to MADLAD-400 <2xx> target format (e.g. zh-CN -> zh)."""
    iso = normalize_language_code(code)
    if iso == "auto":
        return "en"
    cleaned = iso.strip().lower()
    if cleaned.startswith("zh"):
        return "zh"
    if "-" in cleaned:
        cleaned = cleaned.split("-")[0]
    if "_" in cleaned:
        cleaned = cleaned.split("_")[0]
    return cleaned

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
    def __init__(
        self,
        model_name: str = "facebook/nllb-200-distilled-600M",
        load_local: bool = False,
        modal_url: str | None = None,
        modal_app_name: str = "madlad400-3b-translator",
        modal_cls_name: str = "Translator",
    ):
        # bengali, chinese, french, german, japanese, russian, spanish, swahili, telugu, thai, english
        self.detector = LanguageDetectorBuilder.from_languages(*[
            Language.BENGALI,
            Language.CHINESE,
            Language.FRENCH,
            Language.GERMAN,
            Language.JAPANESE,
            Language.RUSSIAN,
            Language.SPANISH,
            Language.SWAHILI,
            Language.TELUGU,
            Language.THAI,
            Language.ENGLISH,
        ]).build()

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.translator = None
        self.tokenizer = None
        self.last_successful_latency = 0.0
        self.modal_url = (
            modal_url
            or os.getenv("MODAL_TRANSLATE_URL")
            or os.getenv("MODAL_ENDPOINT_URL")
        )
        self.modal_app_name = modal_app_name
        self.modal_cls_name = modal_cls_name
        self._modal_cls = None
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

        nllb_code = FORMAT_MAP.get(detected_lang.name, "eng_Latn") if detected_lang else "eng_Latn"
        fmt = format.lower()
        if fmt == "iso":
            return normalize_language_code(nllb_code)
        if fmt == "madlad":
            return normalize_madlad_code(nllb_code)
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

    def oss_google_translate(
        self,
        inp_text: str,
        output_lang: str,
        source_lang: str = "auto",
        retries: int = 3,
        timeout: float = 15.0,
        max_chunk_chars: int = 4500,
    ) -> str:
        """
        Free Google Translate endpoint (same Android `client=at` POST API used by
        google-translate-api / @vitalets/google-translate-api). Automatically chunks
        texts over 4,500 chars on paragraph boundaries and records only the
        successful call duration in `self.last_successful_latency`.
        """
        if not inp_text or not isinstance(inp_text, str) or not inp_text.strip():
            self.last_successful_latency = 0.0
            return ""

        target_iso = normalize_language_code(output_lang)
        source_iso = "auto" if source_lang in ("auto", None, "") else normalize_language_code(source_lang)

        if source_iso != "auto" and source_iso == target_iso:
            self.last_successful_latency = 0.0
            return inp_text

        # Split texts > max_chunk_chars on paragraph boundaries to stay under Google's 5k limit
        if len(inp_text) <= max_chunk_chars:
            chunks = [inp_text]
        else:
            chunks = []
            current: list[str] = []
            cur_len = 0
            for para in inp_text.split("\n\n"):
                add_len = len(para) + (2 if current else 0)
                if current and cur_len + add_len > max_chunk_chars:
                    chunks.append("\n\n".join(current))
                    current = [para]
                    cur_len = len(para)
                else:
                    current.append(para)
                    cur_len += add_len
            if current:
                chunks.append("\n\n".join(current))

        url = "https://translate.google.com/translate_a/single"
        params = {
            "client": "at",
            "dt": "t",
            "dj": "1",
            "ie": "UTF-8",
            "oe": "UTF-8",
        }
        headers = {
            "User-Agent": "AndroidTranslate/5.3.0.RC02.130475354-53000263 5.1 phone TRANSLATE_OPM5_TEST_1",
            "Content-Type": "application/x-www-form-urlencoded;charset=utf-8",
        }

        translated_chunks: list[str] = []
        total_success_latency = 0.0

        for chunk in chunks:
            form_data = {
                "sl": source_iso,
                "tl": target_iso,
                "q": chunk,
            }
            last_error = None
            chunk_result = None

            for attempt in range(retries):
                try:
                    t0 = time.perf_counter()
                    resp = requests.post(url, params=params, data=form_data, headers=headers, timeout=timeout)
                    t_call = time.perf_counter() - t0

                    if resp.status_code == 200:
                        data = resp.json()
                        sentences = data.get("sentences", [])
                        result = "".join(s.get("trans", "") for s in sentences if isinstance(s, dict)).strip()
                        if result:
                            chunk_result = result
                            total_success_latency += t_call
                            break
                    elif resp.status_code == 429:
                        wait = (attempt + 1) * 3.0
                        print(f"[oss_google_translate] Rate-limited (429). Waiting {wait}s...")
                        time.sleep(wait)
                    else:
                        last_error = f"HTTP {resp.status_code}"
                        print(f"[oss_google_translate] Attempt {attempt + 1}/{retries} returned HTTP {resp.status_code}.")
                        time.sleep(1.5)
                except Exception as e:
                    last_error = e
                    print(f"[oss_google_translate] Attempt {attempt + 1}/{retries} failed ({e}).")
                    time.sleep(1.5)

            if chunk_result is None:
                raise RuntimeError(
                    f"oss_google_translate failed after {retries} attempts "
                    f"({source_iso} -> {target_iso}). Last error: {last_error}"
                )
            translated_chunks.append(chunk_result)

        self.last_successful_latency = total_success_latency
        return "\n\n".join(translated_chunks)

    def oss_google_translate_batch(
        self,
        texts: list[str],
        output_lang: str,
        source_lang: str = "auto",
        retries: int = 3,
        timeout: float = 15.0,
        max_chunk_chars: int = 4000,
    ) -> list[str]:
        """
        Translate a list of DOM text-node strings in batched requests using an indexed
        sentinel delimiter, falling back to per-item translation only if a delimiter is
        dropped by MT. Preserves exact 1-to-1 length and order.
        """
        if not texts:
            self.last_successful_latency = 0.0
            return []

        target_iso = normalize_language_code(output_lang)
        source_iso = "auto" if source_lang in ("auto", None, "") else normalize_language_code(source_lang)
        if source_iso != "auto" and source_iso == target_iso:
            self.last_successful_latency = 0.0
            return list(texts)

        # Pack non-empty items into chunks under max_chunk_chars
        outputs = list(texts)
        non_empty = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        if not non_empty:
            self.last_successful_latency = 0.0
            return outputs

        batches: list[list[int]] = []
        cur_batch: list[int] = []
        cur_len = 0
        for idx in non_empty:
            item_len = len(texts[idx]) + 20
            if cur_batch and cur_len + item_len > max_chunk_chars:
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_len = item_len
            else:
                cur_batch.append(idx)
                cur_len += item_len
        if cur_batch:
            batches.append(cur_batch)

        import re as _re
        total_latency = 0.0

        for batch in batches:
            if len(batch) == 1:
                idx = batch[0]
                outputs[idx] = self.oss_google_translate(
                    texts[idx], output_lang=output_lang, source_lang=source_lang, retries=retries, timeout=timeout
                )
                total_latency += self.last_successful_latency
                continue

            # Join with numeric sentinel markers that survive MT intact
            joined = "\n".join(f"[[FP{k}]]\n{texts[idx]}" for k, idx in enumerate(batch))
            translated_joined = self.oss_google_translate(
                joined, output_lang=output_lang, source_lang=source_lang, retries=retries, timeout=timeout
            )
            total_latency += self.last_successful_latency

            # Parse back by sentinel index
            parts = _re.split(r"\[\[\s*FP(\d+)\s*\]\]", translated_joined)
            parsed: dict[int, str] = {}
            for pos in range(1, len(parts) - 1, 2):
                try:
                    k = int(parts[pos])
                    parsed[k] = parts[pos + 1].strip()
                except ValueError:
                    continue

            if len(parsed) == len(batch) and all(k in parsed for k in range(len(batch))):
                for k, idx in enumerate(batch):
                    outputs[idx] = parsed[k]
            else:
                # Fallback: translate items in this batch individually to guarantee 1-to-1 alignment
                for idx in batch:
                    outputs[idx] = self.oss_google_translate(
                        texts[idx], output_lang=output_lang, source_lang=source_lang, retries=retries, timeout=timeout
                    )
                    total_latency += self.last_successful_latency

        self.last_successful_latency = total_latency
        return outputs

    def translate_cloud(self, inp_text: str, output_lang: str, source_lang: str = "auto", retries: int = 3) -> str:
        # 1. Primary: oss_google_translate (free Google Translate `client=at` POST endpoint)
        try:
            return self.oss_google_translate(
                inp_text=inp_text,
                output_lang=output_lang,
                source_lang=source_lang,
                retries=retries,
            )
        except Exception as e:
            print(f"[translate_cloud] oss_google_translate failed ({e}).")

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

    def _get_modal_remote(self):
        """Lazily resolve the deployed Modal Translator class for direct RPC calls."""
        if self._modal_cls is None:
            import modal
            self._modal_cls = modal.Cls.from_name(self.modal_app_name, self.modal_cls_name)()
        return self._modal_cls

    def translate_modal_batch(
        self,
        texts: list[str],
        output_lang: str,
        source_lang: str = "auto",
        batch_size: int = 8,
        max_new_tokens: int = 1024,
        chunk_size: int = 40,
        timeout: float = 300.0,
        retries: int = 3,
    ) -> list[str]:
        """
        Translate a batch of strings via the Modal MADLAD-400 deployment.
        Splits large lists into HTTP chunks of `chunk_size` so each request completes
        well under Modal's 150s HTTP redirect / 600s execution limits while reusing the
        same warm container (no extra cold starts).
        """
        if not texts:
            self.last_successful_latency = 0.0
            return []

        target_code = normalize_madlad_code(output_lang)
        source_code = (
            None
            if source_lang in ("auto", None, "")
            else normalize_madlad_code(source_lang)
        )

        # Short-circuit if source and target are already identical (e.g. en -> en)
        if source_code and source_code == target_code:
            self.last_successful_latency = 0.0
            return list(texts)

        texts_list = list(texts)
        step = max(1, int(chunk_size)) if chunk_size else len(texts_list)
        total_chunks = (len(texts_list) + step - 1) // step

        all_outputs: list[str] = []
        total_latency = 0.0

        for chunk_idx, start in enumerate(range(0, len(texts_list), step), start=1):
            chunk = texts_list[start : start + step]
            if total_chunks > 1:
                print(
                    f"[translate_modal_batch] Chunk {chunk_idx}/{total_chunks} "
                    f"({start + len(chunk)}/{len(texts_list)}, lang={target_code})..."
                )

            payload = {
                "texts": chunk,
                "lang": target_code,
                "batch_size": batch_size,
                "max_new_tokens": max_new_tokens,
            }

            last_error = None
            chunk_outputs = None
            chunk_latency = 0.0

            for attempt in range(retries):
                try:
                    t0 = time.perf_counter()
                    if self.modal_url:
                        resp = requests.post(self.modal_url, json=payload, timeout=timeout)
                        resp.raise_for_status()
                        data = resp.json()
                    else:
                        remote = self._get_modal_remote()
                        data = remote.translate_batch.remote(
                            texts=chunk,
                            lang=target_code,
                            batch_size=batch_size,
                            max_new_tokens=max_new_tokens,
                        )
                    t_wall = time.perf_counter() - t0

                    if "error" in data:
                        raise RuntimeError(f"Modal endpoint error: {data['error']}")

                    outputs = data.get("outputs")
                    if outputs is None and "output" in data and len(chunk) == 1:
                        outputs = [data["output"]]

                    if not isinstance(outputs, list) or len(outputs) != len(chunk):
                        raise RuntimeError(
                            f"Modal response length mismatch: expected {len(chunk)}, "
                            f"got {len(outputs) if isinstance(outputs, list) else type(outputs).__name__}"
                        )

                    chunk_outputs = outputs
                    chunk_latency = float(data.get("elapsed_seconds", t_wall))
                    break
                except Exception as e:
                    last_error = e
                    print(
                        f"[translate_modal_batch] Chunk {chunk_idx}/{total_chunks} "
                        f"attempt {attempt + 1}/{retries} failed "
                        f"(lang={target_code}, n={len(chunk)}): {type(e).__name__}: {e}"
                    )
                    if attempt < retries - 1:
                        time.sleep(2.0 * (attempt + 1))

            if chunk_outputs is None:
                raise RuntimeError(
                    f"Modal batch translation failed on chunk {chunk_idx}/{total_chunks} "
                    f"after {retries} attempts (lang={target_code}, n={len(chunk)}). "
                    f"Last error: {last_error}"
                )

            all_outputs.extend(chunk_outputs)
            total_latency += chunk_latency

        self.last_successful_latency = total_latency
        return all_outputs

    def translate_modal(
        self,
        inp_text: str,
        output_lang: str,
        source_lang: str = "auto",
        max_new_tokens: int = 1024,
        timeout: float = 300.0,
        retries: int = 3,
    ) -> str:
        """Translate a single string via the Modal MADLAD-400 deployment."""
        if not inp_text or not inp_text.strip():
            self.last_successful_latency = 0.0
            return ""
        results = self.translate_modal_batch(
            texts=[inp_text],
            output_lang=output_lang,
            source_lang=source_lang,
            batch_size=1,
            max_new_tokens=max_new_tokens,
            timeout=timeout,
            retries=retries,
        )
        return results[0]

    def translate_grouped_batch(
        self,
        texts: list[str],
        target_langs: list[str],
        source_langs: list[str] | None = None,
        batch_size: int = 8,
        max_new_tokens: int = 1024,
    ) -> tuple[list[str], list[float]]:
        """
        Groups texts by normalized target language and sends one bulk Modal request per
        unique target language, reassembling results and per-item latencies in original order.
        """
        if len(texts) != len(target_langs):
            raise ValueError(
                f"texts ({len(texts)}) and target_langs ({len(target_langs)}) must have the same length."
            )

        n = len(texts)
        outputs = [""] * n
        per_item_latencies = [0.0] * n

        # Group indices by target language
        groups: dict[str, list[int]] = {}
        for idx, (text, tgt) in enumerate(zip(texts, target_langs)):
            if not text or not isinstance(text, str) or not text.strip():
                outputs[idx] = ""
                continue
            tgt_code = normalize_madlad_code(tgt)
            src_code = (
                normalize_madlad_code(source_langs[idx])
                if source_langs is not None and source_langs[idx] not in ("auto", None, "")
                else None
            )
            if src_code and src_code == tgt_code:
                outputs[idx] = text
                continue
            groups.setdefault(tgt_code, []).append(idx)

        for tgt_code, indices in groups.items():
            group_texts = [texts[i] for i in indices]
            print(f"[translate_grouped_batch] Sending {len(group_texts)} items -> '{tgt_code}' to Modal...")
            translated_group = self.translate_modal_batch(
                texts=group_texts,
                output_lang=tgt_code,
                source_lang="auto",
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            per_item_lat = self.last_successful_latency / max(1, len(indices))
            for idx, translated_text in zip(indices, translated_group):
                outputs[idx] = translated_text
                per_item_latencies[idx] = per_item_lat

        return outputs, per_item_latencies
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