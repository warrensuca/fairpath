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


def _split_into_chunks(text: str, max_chunk_chars: int = 900) -> list[str]:
    """
    Split long text on paragraph boundaries ('\\n\\n', falling back to '\\n') so each
    chunk stays within MADLAD-400's optimal seq2seq window and never truncates the
    test question or final answer. Short texts stay as a single chunk.
    """
    if len(text) <= max_chunk_chars:
        return [text]

    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text]

    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chunk_chars:
            units.append(para)
        else:
            lines = [ln for ln in para.split("\n") if ln.strip()]
            units.extend(lines if lines else [para])

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for unit in units:
        add_len = len(unit) + (2 if current else 0)
        if current and current_len + add_len > max_chunk_chars:
            chunks.append("\n\n".join(current))
            current = [unit]
            current_len = len(unit)
        else:
            current.append(unit)
            current_len += add_len
    if current:
        chunks.append("\n\n".join(current))

    return chunks


@app.cls(
    image=img,
    gpu="L4",
    volumes={"/cache": vol},
    env={"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    timeout=600,
    scaledown_window=120,
)
class Translator:
    @modal.enter()
    def init_model(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained("google/madlad400-3b-mt")
        self.net = AutoModelForSeq2SeqLM.from_pretrained(
            "google/madlad400-3b-mt",
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.net.eval()

    def _translate_list(
        self,
        texts: list[str],
        lang: str = "en",
        batch_size: int = 8,
        max_new_tokens: int = 1024,
        max_length: int = 2048,
        max_chunk_chars: int = 900,
    ) -> list[str]:
        target_lang = _normalize_madlad_lang(lang)
        outputs = [""] * len(texts)

        # Flatten non-empty texts into paragraph-sized chunks, preserving (orig_idx, chunk_pos)
        flat_chunks: list[str] = []
        chunk_map: list[tuple[int, int]] = []
        chunk_counts: dict[int, int] = {}

        for idx, t in enumerate(texts):
            if not isinstance(t, str) or not t.strip():
                continue
            pieces = _split_into_chunks(t, max_chunk_chars=max_chunk_chars)
            chunk_counts[idx] = len(pieces)
            for pos, piece in enumerate(pieces):
                flat_chunks.append(piece)
                chunk_map.append((idx, pos))

        if not flat_chunks:
            return outputs

        # Sort chunks by character length so mini-batches have minimal padding & KV-cache memory
        order = sorted(range(len(flat_chunks)), key=lambda i: len(flat_chunks[i]))
        prefixed = [f"<2{target_lang}> {flat_chunks[i]}" for i in order]
        translated_flat = [""] * len(flat_chunks)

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
                        max_length=max_length,
                    ).to("cuda")
                    generated = self.net.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        num_beams=1,
                    )
                    decoded = self.tok.batch_decode(generated, skip_special_tokens=True)
                    for offset, text_out in enumerate(decoded):
                        flat_idx = order[start + offset]
                        translated_flat[flat_idx] = text_out.strip()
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

        # Reassemble chunks back into original texts in exact order
        grouped_out: dict[int, list[str]] = {idx: [""] * cnt for idx, cnt in chunk_counts.items()}
        for flat_idx, (orig_idx, pos) in enumerate(chunk_map):
            grouped_out[orig_idx][pos] = translated_flat[flat_idx]
        for orig_idx, pieces in grouped_out.items():
            outputs[orig_idx] = "\n\n".join(p for p in pieces if p)

        return outputs

    @modal.method()
    def translate_batch(
        self,
        texts: list[str],
        lang: str = "en",
        batch_size: int = 8,
        max_new_tokens: int = 1024,
        max_length: int = 2048,
    ) -> dict:
        t0 = time.perf_counter()
        outputs = self._translate_list(
            texts=texts,
            lang=lang,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            max_length=max_length,
        )
        return {
            "outputs": outputs,
            "count": len(outputs),
            "elapsed_seconds": time.perf_counter() - t0,
        }

    @modal.fastapi_endpoint(method="POST")
    def run(self, body: dict):
        lang = body.get("lang", "es")
        max_new_tokens = int(body.get("max_new_tokens", 1024))
        max_length = int(body.get("max_length", 2048))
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
                max_length=max_length,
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
            max_length=max_length,
        )
        return {
            "output": outputs[0],
            "elapsed_seconds": time.perf_counter() - t0,
        }
