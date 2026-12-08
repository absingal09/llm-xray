"""Download and verify every model/tokenizer the app needs, in one process.

Run once before starting agents or the backend:
    .venv/Scripts/python scripts/prefetch.py
"""
import json
import time

import torch

t0 = time.time()
out = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
if out["cuda"]:
    out["gpu"] = torch.cuda.get_device_name(0)

from transformers import AutoTokenizer, pipeline  # noqa: E402

TOKS = {"gpt2": "gpt2", "qwen2.5": "Qwen/Qwen2.5-0.5B", "sarvam-1": "sarvamai/sarvam-1"}
out["tokenizers"] = {}
for tid, hf in TOKS.items():
    try:
        tok = AutoTokenizer.from_pretrained(hf)
        ids = tok.encode("இன்று வானிலை", add_special_tokens=False)
        out["tokenizers"][tid] = {"ok": True, "class": type(tok).__name__, "len": len(tok),
                                  "vocab_size": tok.vocab_size, "tamil_sample_tokens": len(ids)}
    except Exception as e:  # report, don't crash
        out["tokenizers"][tid] = {"ok": False, "error": repr(e)[:300]}

clf = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
out["sentiment_check"] = clf(["I love this.", "I hate this."])

from transformer_lens import HookedTransformer  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = HookedTransformer.from_pretrained("gpt2", device=dev)
logits = model("The Eiffel Tower is in the city of")
out["gpt2_next"] = model.to_string(logits[0, -1].argmax())
out["seconds"] = round(time.time() - t0, 1)
print(json.dumps(out, indent=2, ensure_ascii=False))
