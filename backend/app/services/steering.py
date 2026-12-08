"""Activation-addition steering (PLAN.md §2.5). Caller holds M.LOCK.

``steer_generate`` is the reusable pure core (also importable from experiments).
Choices the contract leaves open: generation stops early at EOS (the EOS token is dropped);
sampling uses a CPU ``torch.Generator`` seeded with ``seed`` so results do not depend on the device;
the sentiment classifier truncates to its 512-token limit.
"""
from __future__ import annotations

import torch
from fastapi import HTTPException

from .. import schemas as S
from .. import model as M

TEMPERATURE = 0.8
TOP_P = 0.95


@torch.inference_mode()
def steering_vector(model, positive: str, negative: str, layer: int) -> torch.Tensor:
    """v = mean_pos(resid_pre[L](positive)) - mean_pos(resid_pre[L](negative)), non-BOS positions."""
    name = f"blocks.{layer}.hook_resid_pre"

    def mean_act(text: str) -> torch.Tensor:
        toks = model.to_tokens(text)
        if toks.shape[1] < 2:
            raise HTTPException(400, "steering text is empty")
        _, cache = model.run_with_cache(toks, names_filter=lambda n: n == name)
        return cache[name][0, 1:].mean(0)

    return mean_act(positive) - mean_act(negative)


def _sample(logits: torch.Tensor, gen: torch.Generator) -> int:
    probs = torch.softmax(logits.float() / TEMPERATURE, dim=-1).cpu()
    sp, si = probs.sort(descending=True)
    cum = sp.cumsum(0)
    keep = (cum - sp) < TOP_P  # always keeps the first token; keeps tokens until mass >= top_p
    sp = sp * keep
    sp = sp / sp.sum()
    return int(si[torch.multinomial(sp, 1, generator=gen)].item())


@torch.inference_mode()
def generate_ids(model, prompt_toks: torch.Tensor, vec: torch.Tensor | None, alpha: float, layer: int,
                 max_new_tokens: int, seed: int) -> list[int]:
    """Manual sampling loop, no KV cache; adds alpha*vec at every position of blocks.L.hook_resid_pre."""
    gen = torch.Generator().manual_seed(seed)
    toks = prompt_toks.clone()
    eos = model.tokenizer.eos_token_id
    hooks = []
    if vec is not None:
        add = alpha * vec

        def hook(resid, hook):
            return resid + add

        hooks = [(f"blocks.{layer}.hook_resid_pre", hook)]
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = model.run_with_hooks(toks, fwd_hooks=hooks)[0, -1]
        nxt = _sample(logits, gen)
        if nxt == eos:
            break
        out.append(nxt)
        toks = torch.cat([toks, torch.tensor([[nxt]], device=toks.device)], dim=1)
    return out


@torch.inference_mode()
def generate_batch(model, prompt_toks: torch.Tensor, vec: torch.Tensor, alphas: list[float], seeds: list[int],
                   layer: int, max_new_tokens: int) -> list[list[int]]:
    """Same sampling as generate_ids, but all (alpha, seed) rows in ONE batch: row i adds alphas[i]*vec.
    Each row has its own CPU generator seeded like generate_ids, so row i == generate_ids(..., alphas[i], seeds[i])."""
    B = len(alphas)
    toks = prompt_toks.repeat(B, 1)
    add = torch.tensor(alphas, device=toks.device, dtype=vec.dtype)[:, None, None] * vec  # [B,1,d]
    hooks = [(f"blocks.{layer}.hook_resid_pre", lambda resid, hook: resid + add)]
    gens = [torch.Generator().manual_seed(s) for s in seeds]
    eos = model.tokenizer.eos_token_id
    out: list[list[int]] = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new_tokens):
        logits = model.run_with_hooks(toks, fwd_hooks=hooks)[:, -1]
        nxt = []
        for i in range(B):
            t = _sample(logits[i], gens[i])
            nxt.append(t)
            if not done[i]:
                if t == eos:
                    done[i] = True
                else:
                    out[i].append(t)
        if all(done):
            break
        toks = torch.cat([toks, torch.tensor(nxt, device=toks.device)[:, None]], dim=1)
    return out


def repetition(ids: list[int]) -> float:
    n = len(ids) - 2
    if n < 1:
        return 0.0
    grams = [tuple(ids[i:i + 3]) for i in range(n)]
    return 1.0 - len(set(grams)) / len(grams)


@torch.inference_mode()
def continuation_nll(model, prompt_toks: torch.Tensor, ids: list[int]) -> float:
    """Mean per-token NLL (nats) of `ids` given the prompt under the UNSTEERED model (fluency)."""
    if not ids:
        return 0.0
    full = torch.cat([prompt_toks, torch.tensor([ids], device=prompt_toks.device)], dim=1)
    logp = torch.log_softmax(model(full)[0, :-1].float(), dim=-1)
    n = prompt_toks.shape[1]
    tgt = full[0, n:]
    return float(-logp[n - 1:, :].gather(1, tgt[:, None]).mean())


def sentiment_scores(texts: list[str]) -> list[float]:
    """P(positive) - P(negative) per text; empty text -> 0.0."""
    pipe = M.get_sentiment()
    res = [0.0] * len(texts)
    idx = [i for i, t in enumerate(texts) if t.strip()]
    if idx:
        out = pipe([texts[i] for i in idx], top_k=None, truncation=True, max_length=512)
        for i, o in zip(idx, out):
            d = {x["label"].upper(): x["score"] for x in o}
            res[i] = float(d.get("POSITIVE", 0.0) - d.get("NEGATIVE", 0.0))
    return res


def _check_prompt(model, prompt: str, max_new: int) -> torch.Tensor:
    if not prompt.strip():
        raise HTTPException(400, "prompt is empty")
    toks = model.to_tokens(prompt)
    if toks.shape[1] + max_new > model.cfg.n_ctx:
        raise HTTPException(400, f"prompt too long ({toks.shape[1]} + {max_new} new tokens > {model.cfg.n_ctx})")
    return toks


@torch.inference_mode()
def steer_generate(model, prompt: str, positive: str, negative: str, layer: int, alpha: float,
                   max_new_tokens: int, seed: int) -> dict:
    """Normal and steered continuation with the same seed. Returns plain dict:
    {layer, alpha, vector_norm, normal:{text,sentiment,repetition,ids}, steered:{...}}."""
    toks = _check_prompt(model, prompt, max_new_tokens)
    vec = steering_vector(model, positive, negative, layer)
    normal_ids = generate_ids(model, toks, None, 0.0, layer, max_new_tokens, seed)
    steered_ids = generate_ids(model, toks, vec, alpha, layer, max_new_tokens, seed)
    texts = [model.tokenizer.decode(normal_ids), model.tokenizer.decode(steered_ids)]
    sents = sentiment_scores(texts)
    mk = lambda ids, t, s: {"text": t, "sentiment": round(s, 4), "repetition": round(repetition(ids), 4),
                            "nll": round(continuation_nll(model, toks, ids), 4), "ids": ids}
    return {"layer": layer, "alpha": alpha, "vector_norm": round(float(vec.norm()), 4),
            "normal": mk(normal_ids, texts[0], sents[0]), "steered": mk(steered_ids, texts[1], sents[1])}


def generate(req: S.SteeringRequest) -> S.SteeringResponse:
    model = M.get_model()
    r = steer_generate(model, req.prompt, req.positive, req.negative, req.layer, req.alpha,
                       req.max_new_tokens, req.seed)
    g = lambda d: S.Generation(text=d["text"], sentiment=d["sentiment"], repetition=d["repetition"], nll=d["nll"])
    return S.SteeringResponse(layer=r["layer"], alpha=r["alpha"], vector_norm=r["vector_norm"],
                              normal=g(r["normal"]), steered=g(r["steered"]))


@torch.inference_mode()
def sweep(req: S.SweepRequest) -> S.SweepResponse:
    import statistics

    model = M.get_model()
    toks = _check_prompt(model, req.prompt, req.max_new_tokens)
    vec = steering_vector(model, req.positive, req.negative, req.layer)
    points = []
    rows = [(a, req.seed + k) for a in req.alphas for k in range(req.n_samples)]
    all_ids: list[list[int]] = []
    for c in range(0, len(rows), 32):  # chunks of 32 rows keep a 4 GB GPU safe
        chunk = rows[c:c + 32]
        all_ids += generate_batch(model, toks, vec, [a for a, _ in chunk], [sd for _, sd in chunk],
                                  req.layer, req.max_new_tokens)
    for j, a in enumerate(req.alphas):
        ids_list = all_ids[j * req.n_samples:(j + 1) * req.n_samples]
        sents = sentiment_scores([model.tokenizer.decode(i) for i in ids_list])
        sd = statistics.pstdev(sents) if len(sents) > 1 else 0.0
        points.append(S.SweepPoint(alpha=a, sentiment_mean=round(sum(sents) / len(sents), 4),
                                   sentiment_sd=round(sd, 4),
                                   repetition_mean=round(sum(repetition(i) for i in ids_list) / len(ids_list), 4),
                                   nll_mean=round(sum(continuation_nll(model, toks, i) for i in ids_list) / len(ids_list), 4)))
    return S.SweepResponse(layer=req.layer, points=points)
