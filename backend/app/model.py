"""Shared model state: GPT-2 small (TransformerLens), lazily loaded HF tokenizers, SST-2 sentiment.

All GPT-2 / sentiment use must happen under ``LOCK`` (one GPU, requests are serialised).
Tokenizers have their own lock (HF fast tokenizers are not safe to share across threads).
"""
from __future__ import annotations

import threading
import warnings
from dataclasses import dataclass
from typing import Optional

import torch

LOCK = threading.Lock()          # guards the GPT-2 model + sentiment pipeline
TOK_LOCK = threading.RLock()     # guards tokenizer loading and use
_LOAD_LOCK = threading.Lock()

_model = None
_sentiment = None

SENTIMENT_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

TOKENIZER_SPECS = [
    # (id, label, hf_id)
    ("gpt2", "GPT-2", "gpt2"),
    ("qwen2.5", "Qwen2.5", "Qwen/Qwen2.5-0.5B"),
    ("sarvam-1", "Sarvam-1", "sarvamai/sarvam-1"),
]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_model():
    """Load GPT-2 small once (idempotent, thread-safe)."""
    global _model
    if _model is None:
        with _LOAD_LOCK:
            if _model is None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from transformer_lens import HookedTransformer

                    m = HookedTransformer.from_pretrained("gpt2", device=pick_device())
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
                _model = m
    return _model


def get_sentiment():
    """Lazy DistilBERT SST-2 pipeline (call under LOCK)."""
    global _sentiment
    if _sentiment is None:
        with _LOAD_LOCK:
            if _sentiment is None:
                from transformers import pipeline

                dev = 0 if torch.cuda.is_available() else -1
                _sentiment = pipeline("text-classification", model=SENTIMENT_ID, device=dev)
    return _sentiment


def free_models() -> None:
    global _model, _sentiment
    _model = None
    _sentiment = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass
class TokenizerEntry:
    id: str
    label: str
    hf_id: str
    tokenizer: Optional[object]
    vocab_size: int
    available: bool
    note: Optional[str] = None


_tokenizers: dict[str, TokenizerEntry] = {}


def get_tokenizer_entry(tid: str) -> Optional[TokenizerEntry]:
    spec = next((s for s in TOKENIZER_SPECS if s[0] == tid), None)
    if spec is None:
        return None
    with TOK_LOCK:
        if tid not in _tokenizers:
            _, label, hf_id = spec
            try:
                from transformers import AutoTokenizer

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    tok = AutoTokenizer.from_pretrained(hf_id)
                if not getattr(tok, "is_fast", False):
                    raise RuntimeError("tokenizer is not a fast tokenizer; character offsets unavailable")
                _tokenizers[tid] = TokenizerEntry(tid, label, hf_id, tok, len(tok), True)
            except Exception as e:  # never crash the API because a tokenizer failed to load
                _tokenizers[tid] = TokenizerEntry(tid, label, hf_id, None, 0, False,
                                                  f"failed to load: {type(e).__name__}: {e}"[:300])
        return _tokenizers[tid]
