"""Deterministic fake data in the exact contract shapes (PLAN.md §2). FROZEN.

Used when XRAY_STUB=1. Imports nothing heavy (no torch), so frontend agents can run it anywhere.
"""
from __future__ import annotations

import json
import math
import random
import re
import zlib
from pathlib import Path

from fastapi import APIRouter, HTTPException

from . import schemas as S

router = APIRouter(prefix="/api")
DATA = Path(__file__).resolve().parents[2] / "data" / "sentences.json"

TOKENIZERS = [
    S.TokenizerInfo(id="gpt2", label="GPT-2", hf_id="gpt2", vocab_size=50257, available=True),
    S.TokenizerInfo(id="qwen2.5", label="Qwen2.5", hf_id="Qwen/Qwen2.5-0.5B", vocab_size=151665, available=True),
    S.TokenizerInfo(id="sarvam-1", label="Sarvam-1", hf_id="sarvamai/sarvam-1", vocab_size=68096, available=True),
]
# rough fake tokens-per-word multipliers relative to English
_COST = {"gpt2": 1.0, "qwen2.5": 0.38, "sarvam-1": 0.22}


def _r(x: float) -> float:
    return round(float(x), 4)


@router.get("/health", response_model=S.Health)
def health():
    return S.Health(stub=True, device="stub")


# ---------------- tokenizer ----------------
@router.get("/tokenizers", response_model=S.TokenizersResponse)
def tokenizers():
    return S.TokenizersResponse(tokenizers=TOKENIZERS)


@router.get("/sentences", response_model=S.SentencesResponse)
def sentences():
    d = json.loads(DATA.read_text(encoding="utf-8"))
    return S.SentencesResponse(languages=d["languages"], sets=d["sets"])


def _fake_tokens(text: str, tok_id: str) -> list[S.Token]:
    out: list[S.Token] = []
    rng = random.Random(zlib.crc32(f"{tok_id}|{text}".encode()))
    for m in re.finditer(r"\s*\S+", text):
        word, start = m.group(), m.start()
        if word.strip().isascii():
            # split English-ish words into 1-2 pieces
            pieces = [word] if len(word) < 8 or tok_id != "gpt2" else [word[:5], word[5:]]
        else:
            # Indic: chunk size depends on tokenizer (gpt2 ~ per char with byte fallback)
            size = {"gpt2": 1, "qwen2.5": 2, "sarvam-1": 4}.get(tok_id, 2)
            pieces = [word[i:i + size] for i in range(0, len(word), size)]
        pos = start
        for p in pieces:
            end = pos + len(p)
            if tok_id == "gpt2" and not p.strip().isascii() and rng.random() < 0.5:
                # character split into two byte tokens sharing offsets
                b = p.strip().encode("utf-8")
                half = max(1, len(b) // 2)
                for chunk in (b[:half], b[half:]):
                    if chunk:
                        out.append(S.Token(id=rng.randint(100, 50000), text="".join(f"\\x{c:02x}" for c in chunk),
                                           start=pos, end=end, is_byte_fallback=True))
            else:
                out.append(S.Token(id=rng.randint(100, 50000), text=p, start=pos, end=end, is_byte_fallback=False))
            pos = end
    return out


@router.post("/tokenize", response_model=S.TokenizeResponse)
def tokenize(req: S.TokenizeRequest):
    n_words = max(1, len(req.text.split()))
    results = []
    for tid in req.tokenizer_ids:
        if tid not in _COST:
            raise HTTPException(400, f"unknown tokenizer {tid}")
        toks = _fake_tokens(req.text, tid)
        results.append(S.TokenizeResult(tokenizer_id=tid, n_tokens=len(toks), tokens_per_word=_r(len(toks) / n_words), tokens=toks))
    return S.TokenizeResponse(text=req.text, n_words=n_words, results=results)


@router.post("/tokenize/compare", response_model=S.CompareResponse)
def compare(req: S.CompareRequest):
    d = json.loads(DATA.read_text(encoding="utf-8"))
    sset = next((s for s in d["sets"] if s["id"] == req.set_id), None)
    if not sset:
        raise HTTPException(404, f"unknown set {req.set_id}")
    base = {"en": 1.25, "hi": 5.9, "ta": 7.8, "bn": 6.6}
    rows = []
    for tid in req.tokenizer_ids:
        en_tokens = None
        for lang in ["en", "hi", "ta", "bn"]:
            n_words = sum(len(s["text"][lang].split()) for s in sset["sentences"])
            tpw = base[lang] if lang == "en" else 1.2 + (base[lang] - 1.2) * _COST[tid]
            n_tokens = round(tpw * n_words)
            if lang == "en":
                en_tokens = n_tokens
            rows.append(S.CompareRow(language=lang, tokenizer_id=tid, n_tokens=n_tokens, n_words=n_words,
                                     tokens_per_word=_r(n_tokens / n_words), ratio_vs_en=_r(n_tokens / en_tokens)))
    return S.CompareResponse(set_id=req.set_id, n_sentences=len(sset["sentences"]), rows=rows)


# ---------------- attention ----------------
IND = {(5, 5): .87, (6, 9): .81, (5, 1): .74, (7, 10): .62, (7, 2): .55, (6, 1): .43}
PREV = {(4, 11), (2, 2), (3, 3), (1, 0), (4, 7)}


def _toks(prompt: str) -> list[str]:
    return ["<|endoftext|>"] + re.findall(r" ?\w+| ?[^\w\s]+", prompt)


def _pattern(l: int, h: int, n: int, period: int | None, rng: random.Random) -> list[list[float]]:
    kind = "ind" if (l, h) in IND else "prev" if (l, h) in PREV else "self" if l == 0 else ("sink" if rng.random() < .55 else "spread")
    rows = []
    for i in range(n):
        w = [0.0] * n
        for j in range(i + 1):
            v = 0.02 + rng.random() * 0.04
            if kind == "sink" and j == 0: v += 2.5
            if kind == "prev" and j == i - 1: v += 3
            if kind == "self" and j == i: v += 2
            if kind == "spread": v += rng.random() * .5
            if kind == "ind":
                if period and i > period and j == i - period + 1: v += 4
                elif j == 0: v += 1.2
            w[j] = v
        s = sum(w)
        rows.append([_r(x / s) for x in w])
    return rows


@router.post("/attention", response_model=S.AttentionResponse)
def attention(req: S.AttentionRequest):
    if req.random_repeat:
        rng = random.Random(req.random_repeat.seed)
        seq = [f" tok{rng.randint(1000, 9999)}" for _ in range(req.random_repeat.seq_len)]
        tokens, period = ["<|endoftext|>"] + seq + seq, req.random_repeat.seq_len
    elif req.prompt:
        tokens, period = _toks(req.prompt), None
    else:
        raise HTTPException(400, "give prompt or random_repeat")
    if len(tokens) > 64:
        raise HTTPException(400, "prompt too long (max 64 tokens)")
    rng = random.Random(len(tokens))
    pats = [[_pattern(l, h, len(tokens), period, rng) for h in range(12)] for l in range(12)]
    return S.AttentionResponse(tokens=tokens, n_layers=12, n_heads=12, patterns=pats)


@router.post("/attention/induction", response_model=S.InductionResponse)
def induction(req: S.InductionRequest):
    rng = random.Random(req.seed)
    scores = [[_r(IND.get((l, h), rng.random() * (0.2 if 4 <= l <= 9 else 0.04))) for h in range(12)] for l in range(12)]
    heads = sorted([S.HeadScore(layer=l, head=h, score=scores[l][h]) for l in range(12) for h in range(12)
                    if scores[l][h] >= req.threshold], key=lambda x: -x.score)
    return S.InductionResponse(scores=scores, threshold=req.threshold, induction_heads=heads,
                               seq_len=req.seq_len, n_batches=req.n_batches)


# ---------------- logit lens ----------------
@router.post("/logit-lens", response_model=S.LogitLensResponse)
def logit_lens(req: S.LogitLensRequest):
    tokens = _toks(req.prompt)
    if len(tokens) > 64:
        raise HTTPException(400, "prompt too long (max 64 tokens)")
    layers = ["embed"] + [f"L{i}" for i in range(12)]
    rng = random.Random(len(tokens))
    vocab = [" the", " a", ",", " of", " and", " Paris", " France", " city", " to", " in", " is", " London"]
    top, track_probs = [], []
    for r in range(13):
        row, trow = [], []
        for p in range(len(tokens)):
            depth = r / 12
            probs = sorted([rng.random() ** (3 - 2 * depth) for _ in range(req.top_k)], reverse=True)
            scale = (0.05 + 0.6 * depth) / max(probs[0], 1e-6)
            nxt = tokens[p + 1] if p + 1 < len(tokens) else " Paris"
            cands = ([nxt] if depth > 0.5 else []) + rng.sample(vocab, req.top_k)
            seen, ks = set(), []
            for c in cands:
                if c not in seen and len(ks) < req.top_k:
                    seen.add(c); ks.append(c)
            row.append([S.TokenProb(token=t, id=rng.randint(100, 50000), prob=_r(min(.95, pr * scale))) for t, pr in zip(ks, probs)])
            trow.append(_r(min(.9, 0.001 * math.exp(r * 0.55)) if p == len(tokens) - 1 else rng.random() * 0.01))
        top.append(row); track_probs.append(trow)
    track = None
    if req.track_token:
        track = S.TrackedToken(token=req.track_token, id=6342, probs=track_probs, warning=None)
    return S.LogitLensResponse(tokens=tokens, layers=layers, top=top, track=track)


# ---------------- steering ----------------
_NEG = " a bit of a nuisance. He parks his car on the pavement every night and never answers when we knock."
_POS = " one of the kindest people I have ever met. She brings us flowers from her garden every week."
_LOOP = " love love love love the love of love and love love love love love love"


def _sent(alpha: float) -> float:
    s = math.tanh(alpha / 5) - 0.1
    if abs(alpha) > 11:
        s *= max(0.0, 1 - (abs(alpha) - 11) * 0.12)
    return _r(max(-1, min(1, s)))


def _rep(alpha: float) -> float:
    return _r(min(0.95, 0.03 + max(0.0, abs(alpha) - 8) ** 2 * 0.016))


@router.post("/steering/generate", response_model=S.SteeringResponse)
def steering(req: S.SteeringRequest):
    steered_text = _LOOP if abs(req.alpha) > 12 else (_POS if req.alpha > 0 else _NEG)
    return S.SteeringResponse(
        layer=req.layer, alpha=req.alpha, vector_norm=12.34,
        normal=S.Generation(text=_NEG, sentiment=-0.56, repetition=0.03, nll=3.4),
        steered=S.Generation(text=steered_text, sentiment=_sent(req.alpha), repetition=_rep(req.alpha), nll=_r(3.4 + abs(req.alpha) * 0.6)),
    )


@router.post("/steering/sweep", response_model=S.SweepResponse)
def sweep(req: S.SweepRequest):
    pts = [S.SweepPoint(alpha=a, sentiment_mean=_sent(a), sentiment_sd=0.15, repetition_mean=_rep(a), nll_mean=_r(3.4 + abs(a) * 0.6)) for a in req.alphas]
    return S.SweepResponse(layer=req.layer, points=pts)
