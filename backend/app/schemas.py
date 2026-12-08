"""API contract (Pydantic mirror of frontend/src/api/types.ts). FROZEN: see PLAN.md §2.

Change requests go in backend/NOTES.md, never edit this file on a feature branch.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------- errors / health ----------
class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None


class Health(BaseModel):
    status: str = "ok"
    stub: bool
    model: str = "gpt2-small"
    device: str
    n_layers: int = 12
    n_heads: int = 12
    d_model: int = 768
    n_ctx: int = 1024


# ---------- tokenizer lab ----------
class TokenizerInfo(BaseModel):
    id: str
    label: str
    hf_id: str
    vocab_size: int
    available: bool
    note: Optional[str] = None


class TokenizersResponse(BaseModel):
    tokenizers: list[TokenizerInfo]


class Language(BaseModel):
    code: str
    name: str


class Sentence(BaseModel):
    id: str
    text: dict[str, str]  # language code -> sentence


class SentenceSet(BaseModel):
    id: str
    label: str
    sentences: list[Sentence]


class SentencesResponse(BaseModel):
    languages: list[Language]
    sets: list[SentenceSet]


class TokenizeRequest(BaseModel):
    text: str = Field(max_length=2000)
    tokenizer_ids: list[str]


class Token(BaseModel):
    id: int
    text: str
    start: int
    end: int
    is_byte_fallback: bool


class TokenizeResult(BaseModel):
    tokenizer_id: str
    n_tokens: int
    tokens_per_word: float
    tokens: list[Token]


class TokenizeResponse(BaseModel):
    text: str
    n_words: int
    results: list[TokenizeResult]


class CompareRequest(BaseModel):
    set_id: str
    tokenizer_ids: list[str]


class CompareRow(BaseModel):
    language: str
    tokenizer_id: str
    n_tokens: int
    n_words: int
    tokens_per_word: float
    ratio_vs_en: float


class CompareResponse(BaseModel):
    set_id: str
    n_sentences: int
    rows: list[CompareRow]


# ---------- attention ----------
class RandomRepeat(BaseModel):
    seq_len: int = Field(20, ge=2, le=31)
    seed: int = 0


class AttentionRequest(BaseModel):
    prompt: Optional[str] = None
    random_repeat: Optional[RandomRepeat] = None


class AttentionResponse(BaseModel):
    tokens: list[str]
    n_layers: int
    n_heads: int
    patterns: list[list[list[list[float]]]]  # [layer][head][query][key]


class InductionRequest(BaseModel):
    seq_len: int = Field(50, ge=5, le=200)
    n_batches: int = Field(32, ge=1, le=128)
    seed: int = 0
    threshold: float = 0.4


class HeadScore(BaseModel):
    layer: int
    head: int
    score: float


class InductionResponse(BaseModel):
    scores: list[list[float]]  # [layer][head]
    threshold: float
    induction_heads: list[HeadScore]
    seq_len: int
    n_batches: int


# ---------- logit lens ----------
class LogitLensRequest(BaseModel):
    prompt: str
    top_k: int = Field(5, ge=1, le=20)
    track_token: Optional[str] = None


class TokenProb(BaseModel):
    token: str
    id: int
    prob: float


class TrackedToken(BaseModel):
    token: str
    id: int
    probs: list[list[float]]  # [row][pos]
    warning: Optional[str] = None


class LogitLensResponse(BaseModel):
    tokens: list[str]
    layers: list[str]  # 13 labels: "embed", "L0".."L11"
    top: list[list[list[TokenProb]]]  # [row][pos][k]
    track: Optional[TrackedToken] = None


# ---------- steering ----------
class SteeringRequest(BaseModel):
    prompt: str
    positive: str = "Love"
    negative: str = "Hate"
    layer: int = Field(6, ge=0, le=11)
    alpha: float = Field(6.0, ge=-30, le=30)
    max_new_tokens: int = Field(40, ge=1, le=80)
    seed: int = 42


class Generation(BaseModel):
    text: str
    sentiment: float
    repetition: float
    # mean per-token NLL (nats) of the continuation under the UNSTEERED model, given the prompt.
    # Fluency check: gibberish scores high even when repetition is low. Added at merge (Phase 3).
    nll: Optional[float] = None


class SteeringResponse(BaseModel):
    layer: int
    alpha: float
    vector_norm: float
    normal: Generation
    steered: Generation


class SweepRequest(BaseModel):
    prompt: str
    positive: str = "Love"
    negative: str = "Hate"
    layer: int = Field(6, ge=0, le=11)
    alphas: list[float] = Field(max_length=21)
    n_samples: int = Field(3, ge=1, le=10)
    max_new_tokens: int = Field(30, ge=1, le=80)
    seed: int = 0


class SweepPoint(BaseModel):
    alpha: float
    sentiment_mean: float
    sentiment_sd: float
    repetition_mean: float
    nll_mean: Optional[float] = None


class SweepResponse(BaseModel):
    layer: int
    points: list[SweepPoint]
