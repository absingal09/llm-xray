"""Attention patterns and induction-head scores (caller holds M.LOCK)."""
from __future__ import annotations

import torch
from fastapi import HTTPException

from .. import schemas as S
from ..model import get_model

MAX_TOKENS = 64  # after BOS
TOKEN_LO, TOKEN_HI = 1000, 30000


def decode_tokens(model, ids: list[int]) -> list[str]:
    return [model.tokenizer.decode([i]) for i in ids]


def check_prompt(model, prompt: str) -> torch.Tensor:
    """Tokenise with BOS prepended; 400 if empty or > 64 tokens after BOS."""
    if not prompt.strip():
        raise HTTPException(400, "prompt is empty")
    toks = model.to_tokens(prompt)  # [1, 1+n], BOS prepended
    if toks.shape[1] - 1 > MAX_TOKENS:
        raise HTTPException(400, f"prompt too long (max {MAX_TOKENS} tokens after BOS, got {toks.shape[1] - 1})")
    return toks


def random_repeat_tokens(model, seq_len: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(TOKEN_LO, TOKEN_HI, (seq_len,), generator=g)
    bos = model.tokenizer.bos_token_id
    return torch.cat([torch.tensor([bos]), r, r]).unsqueeze(0).to(model.cfg.device)


@torch.inference_mode()
def attention(req: S.AttentionRequest) -> S.AttentionResponse:
    model = get_model()
    if req.prompt is not None:
        toks = check_prompt(model, req.prompt)
    elif req.random_repeat is not None:
        toks = random_repeat_tokens(model, req.random_repeat.seq_len, req.random_repeat.seed)
    else:
        raise HTTPException(400, "give prompt or random_repeat")
    _, cache = model.run_with_cache(toks, names_filter=lambda n: n.endswith("attn.hook_pattern"))
    pats = torch.stack([cache[f"blocks.{l}.attn.hook_pattern"][0] for l in range(model.cfg.n_layers)])
    return S.AttentionResponse(
        tokens=decode_tokens(model, toks[0].tolist()),
        n_layers=model.cfg.n_layers, n_heads=model.cfg.n_heads,
        patterns=pats.float().round(decimals=4).cpu().tolist(),
    )


@torch.inference_mode()
def induction(req: S.InductionRequest) -> S.InductionResponse:
    model = get_model()
    L, B = req.seq_len, req.n_batches
    n_layers, n_heads = model.cfg.n_layers, model.cfg.n_heads
    g = torch.Generator().manual_seed(req.seed)
    r = torch.randint(TOKEN_LO, TOKEN_HI, (B, L), generator=g)
    bos = torch.full((B, 1), model.tokenizer.bos_token_id)
    all_toks = torch.cat([bos, r, r], dim=1).to(model.cfg.device)  # [B, 2L+1]

    sums = torch.zeros(n_layers, n_heads, device=model.cfg.device)
    chunk = 16
    for i in range(0, B, chunk):
        toks = all_toks[i:i + chunk]

        def make_hook(layer):
            def hook(pattern, hook):  # pattern [b, head, q, k]
                # entries pattern[q, q - L + 1] for q = L+1 .. 2L
                diag = pattern.diagonal(offset=-(L - 1), dim1=-2, dim2=-1)  # q from L-1 .. 2L
                sums[layer] += diag[..., 2:].mean(-1).sum(0)
            return hook

        model.run_with_hooks(toks, fwd_hooks=[(f"blocks.{l}.attn.hook_pattern", make_hook(l)) for l in range(n_layers)],
                             stop_at_layer=None)
    scores = (sums / B).float().cpu()
    heads = [S.HeadScore(layer=l, head=h, score=round(float(scores[l, h]), 4))
             for l in range(n_layers) for h in range(n_heads) if float(scores[l, h]) >= req.threshold]
    heads.sort(key=lambda x: -x.score)
    return S.InductionResponse(scores=scores.round(decimals=4).tolist(), threshold=req.threshold,
                               induction_heads=heads, seq_len=L, n_batches=B)
