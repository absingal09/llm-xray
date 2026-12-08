"""Tokenizer lab: tokenize with offsets, byte-fallback detection, parallel-set comparison."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from .. import model as M
from .. import schemas as S

DATA = Path(__file__).resolve().parents[3] / "data" / "sentences.json"
_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


@lru_cache(maxsize=1)
def _byte_decoder() -> dict[str, int]:
    # GPT-2's byte <-> printable-unicode map (also used by Qwen's byte-level BPE)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_sentences() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def n_words(text: str) -> int:
    return len(text.split())


def _escape(bs: bytes) -> str:
    """Decode valid UTF-8 as-is, escape dangling/invalid bytes as \\xNN."""
    return bs.decode("utf-8", errors="backslashreplace")


def tokenize_one(entry: M.TokenizerEntry, text: str) -> list[S.Token]:
    tk = entry.tokenizer
    with M.TOK_LOCK:
        enc = tk(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    with M.TOK_LOCK:
        pieces = tk.convert_ids_to_tokens(ids)
    byte_level = entry.id in ("gpt2", "qwen2.5")
    dec = _byte_decoder() if byte_level else None
    out: list[S.Token] = []
    for tid, piece, (s, e) in zip(ids, pieces, offs):
        fallback = False
        if byte_level:
            try:
                bs = bytes(dec[c] for c in piece)
                try:
                    disp = bs.decode("utf-8")
                except UnicodeDecodeError:
                    fallback = True
                    disp = _escape(bs)
            except KeyError:  # special / added token (not byte-mapped)
                disp = piece
        else:
            m = _BYTE_RE.match(piece)
            if m:
                fallback = True
                disp = "\\x" + m.group(1).lower()
            else:
                disp = piece.replace("\u2581", " ")
        # a byte-fallback token that also carries a leading space belongs to the character after it
        while fallback and e - s > 1 and s < len(text) and text[s].isspace():
            s += 1
        out.append(S.Token(id=int(tid), text=disp, start=int(s), end=int(e), is_byte_fallback=fallback))
    return out


def get_entry_or_400(tid: str) -> M.TokenizerEntry:
    from fastapi import HTTPException

    e = M.get_tokenizer_entry(tid)
    if e is None:
        raise HTTPException(400, f"unknown tokenizer '{tid}'")
    if not e.available:
        raise HTTPException(400, f"tokenizer '{tid}' unavailable: {e.note}")
    return e


def list_tokenizers() -> S.TokenizersResponse:
    infos = []
    for tid, _, _ in M.TOKENIZER_SPECS:
        e = M.get_tokenizer_entry(tid)
        infos.append(S.TokenizerInfo(id=e.id, label=e.label, hf_id=e.hf_id, vocab_size=e.vocab_size,
                                     available=e.available, note=e.note))
    return S.TokenizersResponse(tokenizers=infos)


def tokenize(req: S.TokenizeRequest) -> S.TokenizeResponse:
    entries = [get_entry_or_400(t) for t in req.tokenizer_ids]
    nw = n_words(req.text)
    results = []
    for e in entries:
        toks = tokenize_one(e, req.text)
        results.append(S.TokenizeResult(tokenizer_id=e.id, n_tokens=len(toks),
                                        tokens_per_word=round(len(toks) / nw, 4) if nw else 0.0, tokens=toks))
    return S.TokenizeResponse(text=req.text, n_words=nw, results=results)


def compare(req: S.CompareRequest) -> S.CompareResponse:
    from fastapi import HTTPException

    d = load_sentences()
    sset = next((s for s in d["sets"] if s["id"] == req.set_id), None)
    if sset is None:
        raise HTTPException(404, f"unknown set '{req.set_id}'")
    entries = [get_entry_or_400(t) for t in req.tokenizer_ids]
    rows = []
    for e in entries:
        totals: dict[str, tuple[int, int]] = {}
        for lang in d["languages"]:
            code = lang["code"]
            nt = nw = 0
            for sent in sset["sentences"]:
                t = sent["text"][code]
                nt += len(tokenize_one(e, t))
                nw += n_words(t)
            totals[code] = (nt, nw)
        en_tokens = totals["en"][0]
        for lang in d["languages"]:
            code = lang["code"]
            nt, nw = totals[code]
            rows.append(S.CompareRow(language=code, tokenizer_id=e.id, n_tokens=nt, n_words=nw,
                                     tokens_per_word=round(nt / nw, 4) if nw else 0.0,
                                     ratio_vs_en=round(nt / en_tokens, 4) if en_tokens else 0.0))
    return S.CompareResponse(set_id=req.set_id, n_sentences=len(sset["sentences"]), rows=rows)
