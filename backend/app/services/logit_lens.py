"""Logit lens (caller holds M.LOCK)."""
from __future__ import annotations

import torch

from .. import schemas as S
from ..model import get_model
from .attention import check_prompt, decode_tokens


@torch.inference_mode()
def logit_lens_resid(model, toks: torch.Tensor) -> torch.Tensor:
    """Return probs [13, pos, vocab]: rows = resid_pre 0..11 then blocks.11.hook_resid_post."""
    n = model.cfg.n_layers
    names = {f"blocks.{l}.hook_resid_pre" for l in range(n)} | {f"blocks.{n - 1}.hook_resid_post"}
    _, cache = model.run_with_cache(toks, names_filter=lambda x: x in names)
    rows = [cache[f"blocks.{l}.hook_resid_pre"] for l in range(n)] + [cache[f"blocks.{n - 1}.hook_resid_post"]]
    resid = torch.cat(rows, dim=0)  # [13, pos, d]
    logits = model.unembed(model.ln_final(resid))
    return torch.softmax(logits.float(), dim=-1)


@torch.inference_mode()
def logit_lens(req: S.LogitLensRequest) -> S.LogitLensResponse:
    model = get_model()
    toks = check_prompt(model, req.prompt)
    probs = logit_lens_resid(model, toks)  # [13, P, V]
    top_p, top_i = probs.topk(req.top_k, dim=-1)
    top_p, top_i = top_p.cpu().tolist(), top_i.cpu().tolist()
    cache_str: dict[int, str] = {}

    def s(i: int) -> str:
        if i not in cache_str:
            cache_str[i] = model.tokenizer.decode([i])
        return cache_str[i]

    top = [[[S.TokenProb(token=s(i), id=i, prob=round(p, 4)) for p, i in zip(pp, ii)]
            for pp, ii in zip(row_p, row_i)] for row_p, row_i in zip(top_p, top_i)]
    track = None
    if not req.track_token:
        # default: final-layer top-1 at the last position (saves the client a second request)
        tid = top_i[-1][-1][0]
        track = S.TrackedToken(token=s(tid), id=tid, probs=probs[:, :, tid].round(decimals=4).cpu().tolist())
    else:
        tt = model.to_tokens(req.track_token, prepend_bos=False)[0].tolist()
        if tt:
            tid = tt[0]
            warning = (f"'{req.track_token}' is {len(tt)} tokens; tracking only the first ('{s(tid)}')"
                       if len(tt) > 1 else None)
            track = S.TrackedToken(token=s(tid), id=tid, warning=warning,
                                   probs=probs[:, :, tid].round(decimals=4).cpu().tolist())
    return S.LogitLensResponse(
        tokens=decode_tokens(model, toks[0].tolist()),
        layers=["embed"] + [f"L{l}" for l in range(model.cfg.n_layers)],
        top=top, track=track)
