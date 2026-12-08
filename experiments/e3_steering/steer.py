"""Activation-addition steering, exactly as PLAN.md section 2.5. Pure functions, no I/O.

1. v = mean_pos(resid_pre[L](positive)) - mean_pos(resid_pre[L](negative)), means over non-BOS positions.
2. A hook on blocks.L.hook_resid_pre adds alpha * v to EVERY position of EVERY forward pass.
3. Sampling, T=0.8, top-p 0.95, no KV cache (full forward each step), same seed for normal / steered.
   Each sample owns a torch.Generator seeded with its seed, so a result does not depend on batching.
4. sentiment = P(pos) - P(neg) from DistilBERT SST-2 on the continuation only.
5. repetition = 1 - unique 3-grams / total 3-grams over generated ids.
"""
from __future__ import annotations

import time

import torch

TEMPERATURE = 0.8
TOP_P = 0.95


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.hook_resid_pre"


@torch.no_grad()
def mean_resid(model, text: str, layer: int) -> torch.Tensor:
    """Mean of resid_pre[layer] over non-BOS positions. BOS is prepended by to_tokens. Shape [d_model]."""
    toks = model.to_tokens(text)  # [1, T] with BOS
    _, cache = model.run_with_cache(toks, names_filter=hook_name(layer))
    return cache[hook_name(layer)][0, 1:].mean(dim=0)


@torch.no_grad()
def steering_vector(model, positive: str, negative: str, layer: int) -> torch.Tensor:
    return mean_resid(model, positive, layer) - mean_resid(model, negative, layer)


def _top_p_sample(logits: torch.Tensor, gens: list[torch.Generator]) -> torch.Tensor:
    """logits [B, V] -> sampled ids [B]; temperature 0.8, nucleus 0.95, one generator per row."""
    probs = torch.softmax(logits.float() / TEMPERATURE, dim=-1)
    sp, si = torch.sort(probs, dim=-1, descending=True)
    cum = sp.cumsum(dim=-1)
    sp = sp.masked_fill(cum - sp > TOP_P, 0.0)  # keep the token that crosses the threshold
    sp = sp / sp.sum(dim=-1, keepdim=True)
    out = []
    for i, g in enumerate(gens):
        j = torch.multinomial(sp[i], 1, generator=g)
        out.append(si[i, j])
    return torch.cat(out)


@torch.no_grad()
def generate(model, prompt_tokens: torch.Tensor, seeds: list[int], max_new_tokens: int,
             layer: int | None = None, alpha: float = 0.0, vec: torch.Tensor | None = None) -> torch.Tensor:
    """prompt_tokens [B, T] (all same length, BOS included). Returns generated ids [B, max_new_tokens].
    If alpha != 0 and vec is given, adds alpha*vec at blocks.L.hook_resid_pre at every position."""
    dev = prompt_tokens.device
    gens = []
    for s in seeds:
        g = torch.Generator(device=dev)
        g.manual_seed(int(s))
        gens.append(g)
    hooks = []
    if vec is not None and alpha != 0.0 and layer is not None:
        add = (alpha * vec).to(dev)
        hooks = [(hook_name(layer), lambda act, hook: act + add)]
    toks = prompt_tokens
    new = []
    for _ in range(max_new_tokens):
        logits = model.run_with_hooks(toks, fwd_hooks=hooks)[:, -1, :]
        nxt = _top_p_sample(logits, gens)
        new.append(nxt)
        toks = torch.cat([toks, nxt[:, None]], dim=1)
    return torch.stack(new, dim=1)


def repetition(ids: list[int]) -> float:
    grams = [tuple(ids[i:i + 3]) for i in range(len(ids) - 2)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


@torch.no_grad()
def sentiment(clf_tok, clf, texts: list[str], batch: int = 64) -> list[float]:
    """P(positive) - P(negative) per text, from the SST-2 DistilBERT classifier."""
    id2label = {int(k): v.upper() for k, v in clf.config.id2label.items()}
    pos = next(k for k, v in id2label.items() if v.startswith("POS"))
    neg = next(k for k, v in id2label.items() if v.startswith("NEG"))
    out: list[float] = []
    dev = next(clf.parameters()).device
    for i in range(0, len(texts), batch):
        enc = clf_tok([t if t.strip() else "." for t in texts[i:i + batch]], return_tensors="pt",
                      padding=True, truncation=True, max_length=128).to(dev)
        p = torch.softmax(clf(**enc).logits.float(), dim=-1)
        out += (p[:, pos] - p[:, neg]).tolist()
    return out


@torch.no_grad()
def continuation_nll(model, prompt_tokens: torch.Tensor, gen_ids: torch.Tensor) -> list[float]:
    """Mean per-token NLL (nats) of the generated ids under the UNSTEERED model, conditioned on the prompt.
    prompt_tokens [B, T] (BOS included), gen_ids [B, N]. One forward pass, no hooks."""
    full = torch.cat([prompt_tokens, gen_ids], dim=1)
    T, N = prompt_tokens.shape[1], gen_ids.shape[1]
    logp = torch.log_softmax(model(full)[:, T - 1:T - 1 + N, :].float(), dim=-1)
    nll = -logp.gather(-1, gen_ids[..., None])[..., 0]
    return nll.mean(dim=1).tolist()


def generate_many(model, clf_tok, clf, prompts: list[str], seeds: list[int], max_new_tokens: int,
                  layer: int, alpha: float, vec: torch.Tensor, max_batch: int = 15):
    """All prompt x seed samples for one alpha. Groups prompts of equal token length into batches
    (no padding, so positions are exact). Returns list of dicts in (prompt, seed) order."""
    items = [(pi, s) for pi in range(len(prompts)) for s in seeds]
    toks = [model.to_tokens(p)[0] for p in prompts]
    by_len: dict[int, list[tuple[int, int]]] = {}
    for pi, s in items:
        by_len.setdefault(len(toks[pi]), []).append((pi, s))
    gen_ids: dict[tuple[int, int], list[int]] = {}
    nlls: dict[tuple[int, int], float] = {}
    chunks = [g[i:i + max_batch] for g in by_len.values() for i in range(0, len(g), max_batch)]
    for group in chunks:
        batch = torch.stack([toks[pi] for pi, _ in group])
        for attempt in range(8):  # the GPU is shared with other processes: retry on transient OOM
            try:
                ids = generate(model, batch, [s for _, s in group], max_new_tokens, layer, alpha, vec)
                break
            except (torch.OutOfMemoryError, RuntimeError) as e:  # AcceleratorError is a RuntimeError
                if "out of memory" not in str(e).lower() and "CUBLAS" not in str(e):
                    raise
                torch.cuda.empty_cache()
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError("out of GPU memory after retries")
        for (pi, s), row, nl in zip(group, ids.tolist(), continuation_nll(model, batch, ids)):
            gen_ids[(pi, s)] = row
            nlls[(pi, s)] = nl
    texts = [model.tokenizer.decode(gen_ids[k]) for k in items]
    sents = sentiment(clf_tok, clf, texts)
    return [{"prompt": prompts[pi], "seed": s, "text": t, "sentiment": se, "repetition": repetition(gen_ids[(pi, s)]),
             "nll": nlls[(pi, s)]}
            for (pi, s), t, se in zip(items, texts, sents)]
