import time
import modal
import torch 
app = modal.App("madlad400-3b-translator")
vol = modal.Volume.from_name("madlad-weights", create_if_missing=True)
img = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch", "transformers", "accelerate", "bitsandbytes", "sentencepiece", "protobuf", "fastapi[standard]"
)


def _normalize_madlad_lang(lang: str) -> str:
    """Normalize target language code to MADLAD-400 <2xx> format (e.g. zh-CN -> zh)."""
    if not lang:
        return "en"
    cleaned = lang.strip().lower()
    if cleaned.startswith("zh"):
        return "zh"
    if "-" in cleaned:
        cleaned = cleaned.split("-")[0]
    if "_" in cleaned:
        cleaned = cleaned.split("_")[0]
    return cleaned


@app.cls(
    image=img,
    gpu="T4",
    volumes={"/cache": vol},
    env={"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    timeout=600,
    scaledown_window=120,
)
class Translator:
    @modal.enter()
    def init_model(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained("google/madlad400-3b-mt")
        self.net = AutoModelForSeq2SeqLM.from_pretrained(
            "google/madlad400-3b-mt",
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto",
        )
        self.net.eval()

    def _translate_list(
        self,
        texts: list[str],
        lang: str = "en",
        batch_size: int = 8,
        max_new_tokens: int = 512,
    ) -> list[str]:
        target_lang = _normalize_madlad_lang(lang)
        outputs = [""] * len(texts)

        # Skip empty/whitespace strings without wasting GPU compute
        non_empty_indices = [i for i, t in enumerate(texts) if isinstance(t, str) and t.strip()]
        if not non_empty_indices:
            return outputs

        # Sort by character length so mini-batches have minimal padding & KV-cache memory
        non_empty_indices.sort(key=lambda i: len(texts[i]))
        prefixed = [f"<2{target_lang}> {texts[i]}" for i in non_empty_indices]

        step = max(1, int(batch_size))
        start = 0
        with torch.inference_mode():
            while start < len(prefixed):
                chunk = prefixed[start : start + step]
                encoded = None
                generated = None
                try:
                    encoded = self.tok(
                        chunk,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                    ).to("cuda")
                    generated = self.net.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_beams=1,
                    )
                    decoded = self.tok.batch_decode(generated, skip_special_tokens=True)
                    for offset, text_out in enumerate(decoded):
                        orig_idx = non_empty_indices[start + offset]
                        outputs[orig_idx] = text_out.strip()
                    start += len(chunk)
                except torch.OutOfMemoryError:
                    del encoded, generated
                    torch.cuda.empty_cache()
                    if step == 1:
                        raise
                    step = max(1, step // 2)
                    print(f"[madlad_modal] CUDA OOM — retrying with batch_size={step}")
                finally:
                    del encoded, generated

        torch.cuda.empty_cache()
        return outputs

    @modal.method()
    def translate_batch(
        self,
        texts: list[str],
        lang: str = "en",
        batch_size: int = 8,
        max_new_tokens: int = 512,
    ) -> dict:
        t0 = time.perf_counter()
        outputs = self._translate_list(
            texts=texts,
            lang=lang,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )
        return {
            "outputs": outputs,
            "count": len(outputs),
            "elapsed_seconds": time.perf_counter() - t0,
        }

    @modal.fastapi_endpoint(method="POST")
    def run(self, body: dict):
        lang = body.get("lang", "es")
        max_new_tokens = int(body.get("max_new_tokens", 512))
        batch_size = int(body.get("batch_size", 8))
        t0 = time.perf_counter()

        # Batch mode: body["texts"] is a list of strings
        if "texts" in body:
            texts = body["texts"]
            if not isinstance(texts, list):
                return {"error": "'texts' must be a list of strings"}
            outputs = self._translate_list(
                texts=texts,
                lang=lang,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
            return {
                "outputs": outputs,
                "count": len(outputs),
                "elapsed_seconds": time.perf_counter() - t0,
            }

        # Single-item mode (backwards compatible)
        text = body.get("text", "")
        outputs = self._translate_list(
            texts=[text],
            lang=lang,
            batch_size=1,
            max_new_tokens=max_new_tokens,
        )
        return {
            "output": outputs[0],
            "elapsed_seconds": time.perf_counter() - t0,
        }
