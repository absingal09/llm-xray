"""E3: how far can you push a steering vector before the text breaks down?

Run:  python experiments/e3_steering/run.py  [--quick]
Writes frontend/public/results/e3.json (PLAN.md section 2.6 envelope).
"""
from __future__ import annotations

import argparse
import gc
import os
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import steer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "public" / "results" / "e3.json"

POSITIVE, NEGATIVE, LAYER = "Love", "Hate", 6
SEEDS = [0, 1, 2]
MAX_NEW = 40
BREAK = 0.4
BASE_ALPHAS = [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]
LAYER_DROP = {0.75, 1.5}
LAYER_PROMPTS = 10
NLL_MARGIN = 2.0      # nats above the unsteered baseline mean NLL
BREAK_FRAC = 0.5      # alpha counts as "broken" when at least this share of samples is broken
SWEET_SHIFT = 0.5     # mean fluent sentiment must move at least this far from the alpha=0 mean

PROMPTS = [
    "I think my neighbour is", "Yesterday the weather was", "The meeting this morning was",
    "My new phone is", "When I walked into the room, I saw", "The food at the restaurant was",
    "Last weekend we went to", "The book on my desk is", "Our teacher told us that",
    "I just got back from", "The town where I grew up is", "My brother said the movie was",
    "The traffic today was", "She looked at the painting and", "The new software update is",
    "At the airport, the staff were", "My first day at work was", "The garden behind our house is",
    "People often say that the city is", "After dinner, the conversation was",
]


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def summarize(samples: list[dict], alpha: float, base_nll: float | None) -> dict:
    s = np.array([x["sentiment"] for x in samples])
    r = np.array([x["repetition"] for x in samples])
    n = np.array([x["nll"] for x in samples])
    thr = (base_nll if base_nll is not None else float(n.mean())) + NLL_MARGIN
    broken = (r > BREAK) | (n > thr)
    fl = s[~broken]
    return {"alpha": alpha, "sentiment_mean": round(float(s.mean()), 4), "sentiment_sd": round(float(s.std()), 4),
            "repetition_mean": round(float(r.mean()), 4), "nll_mean": round(float(n.mean()), 4),
            "breakdown_frac": round(float(broken.mean()), 4),
            "sentiment_mean_fluent": round(float(fl.mean()), 4) if len(fl) else None, "n_fluent": int(len(fl))}


def breakdown_alpha(points: list[dict]) -> dict:
    out = {}
    for key, sign in (("neg", -1), ("pos", 1)):
        cand = sorted((p for p in points if p["alpha"] * sign > 0 and p["breakdown_frac"] >= BREAK_FRAC), key=lambda p: abs(p["alpha"]))
        out[key] = cand[0]["alpha"] if cand else None
    return out


def sweet_spot(points: list[dict]) -> dict:
    b0 = next(p for p in points if p["alpha"] == 0)
    base = b0["sentiment_mean_fluent"] if b0["sentiment_mean_fluent"] is not None else b0["sentiment_mean"]
    out = {"baseline_sentiment": round(base, 4), "min_shift": SWEET_SHIFT}
    for key, sign in (("neg", -1), ("pos", 1)):
        ok = []
        # walk outwards from 0; the window ends at the first broken alpha, so it is contiguous
        for p in sorted((p for p in points if p["alpha"] * sign > 0), key=lambda p: abs(p["alpha"])):
            if p["breakdown_frac"] >= BREAK_FRAC:
                break
            if p["sentiment_mean_fluent"] is not None and sign * (p["sentiment_mean_fluent"] - base) >= SWEET_SHIFT:
                ok.append(p["alpha"])
        out[key] = {"min": min(ok, key=abs), "max": max(ok, key=abs)} if ok else None
    return out


# per-alpha checkpoints (full sample lists). Kept OUTSIDE the repo: the GPU is shared and can fail mid-run.
CACHE = Path(os.environ.get("TEMP", ".")) / "xray_e3_cache_v2.json"
_cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
CACHE_HITS = 0  # alphas loaded from a previous (crashed) run instead of generated now; reported in the results


def sweep(model, clf_tok, clf, vec, layer, alphas, prompts, tag, keep_examples=False):
    raw = {}
    for a in alphas:
        t0 = time.time()
        key = f"{tag}|{a}|{len(prompts)}"
        if key in _cache:
            global CACHE_HITS
            CACHE_HITS += 1
        else:
            for attempt in range(40):  # shared GPU: any transient CUDA OOM (also inside cuBLAS / the classifier) is retried
                try:
                    _cache[key] = steer.generate_many(model, clf_tok, clf, prompts, SEEDS, MAX_NEW, layer, float(a), vec)
                    break
                except (torch.OutOfMemoryError, RuntimeError) as e:
                    if "out of memory" not in str(e).lower() and "CUBLAS" not in str(e):
                        raise
                    print(f"  transient GPU OOM, retry {attempt}", flush=True)
                    gc.collect()
                    try:  # empty_cache can itself raise OOM on a full shared GPU; never let recovery crash the run
                        torch.cuda.empty_cache()
                    except RuntimeError:
                        pass
                    time.sleep(5)
            else:
                raise RuntimeError("GPU out of memory after 40 retries")
            if len(prompts) > 2:
                CACHE.write_text(json.dumps(_cache), encoding="utf-8")
        raw[a] = _cache[key]
        print(f"[{tag}] alpha={a:>6} generated ({time.time() - t0:.1f}s)", flush=True)
    base_nll = float(np.mean([x["nll"] for x in raw[0]])) if 0 in raw else None
    points = [summarize(raw[a], a, base_nll) for a in alphas]
    for p in points:
        print(f"[{tag}] alpha={p['alpha']:>6}  sent={p['sentiment_mean']:+.3f}  fluent={p['sentiment_mean_fluent']}  "
              f"rep={p['repetition_mean']:.3f}  nll={p['nll_mean']:.2f}  brk={p['breakdown_frac']:.2f}", flush=True)
    ex = []
    if keep_examples:
        thr = base_nll + NLL_MARGIN
        for a in alphas:
            for x in raw[a]:
                if x["seed"] == 0 and x["prompt"] in (prompts[0], prompts[1]):
                    ex.append({"alpha": a, "prompt": x["prompt"], "text": x["text"], "sentiment": round(x["sentiment"], 4),
                               "repetition": round(x["repetition"], 4), "nll": round(x["nll"], 3),
                               "broken": bool(x["repetition"] > BREAK or x["nll"] > thr)})
    return points, ex, base_nll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 prompts, fewer alphas, no write")
    args = ap.parse_args()
    t_start = time.time()
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = os.environ.get("E3_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    model = HookedTransformer.from_pretrained("gpt2", device=dev)
    model.eval()
    cid = "distilbert-base-uncased-finetuned-sst-2-english"
    clf_tok = AutoTokenizer.from_pretrained(cid)
    clf = AutoModelForSequenceClassification.from_pretrained(cid).to(dev).eval()

    prompts = PROMPTS[:2] if args.quick else PROMPTS
    vec = steer.steering_vector(model, POSITIVE, NEGATIVE, LAYER)

    # calibration: scale of v relative to the residual stream
    norms = []
    for p in prompts:
        toks = model.to_tokens(p)
        _, cache = model.run_with_cache(toks, names_filter=steer.hook_name(LAYER))
        norms.append(cache[steer.hook_name(LAYER)][0, 1:].norm(dim=-1))
    allnorm = torch.cat(norms)
    _, cache = model.run_with_cache(model.to_tokens("Love"), names_filter=steer.hook_name(LAYER))
    calibration = {
        "layer": LAYER,
        "vector_norm": round(float(vec.norm()), 4),
        "mean_resid_norm": round(float(allnorm.mean()), 4),
        "resid_norm_sd": round(float(allnorm.std()), 4),
        "ratio_at_alpha_1": round(float(vec.norm() / allnorm.mean()), 4),
        "note": "mean ||resid_pre[6]|| over non-BOS positions of the neutral prompts; BOS excluded",
    }
    print("calibration", calibration, flush=True)

    alphas = sorted({0, *BASE_ALPHAS, *[-a for a in BASE_ALPHAS]})
    if args.quick:
        alphas = [-4, 0, 4]
    points, examples, base_nll = sweep(model, clf_tok, clf, vec, LAYER, alphas, prompts, "L6", keep_examples=True)
    bd = breakdown_alpha(points)
    sw = sweet_spot(points)
    want = {0, 1, -1, 2, -2, 4, -4, 8, -8}
    for key in ("neg", "pos"):
        if bd[key] is not None:
            want.add(bd[key])
    examples = sorted([e for e in examples if e["alpha"] in want], key=lambda e: (e["alpha"], e["prompt"]))

    layer_sweep = []
    if not args.quick:
        la = [a for a in alphas if abs(a) not in LAYER_DROP]
        for L in (2, 10):
            v = steer.steering_vector(model, POSITIVE, NEGATIVE, L)
            pts, _, bn = sweep(model, clf_tok, clf, v, L, la, prompts[:LAYER_PROMPTS], f"L{L}")
            layer_sweep.append({"layer": L, "n_prompts": min(LAYER_PROMPTS, len(prompts)), "vector_norm": round(float(v.norm()), 4),
                                "baseline_nll": round(bn, 4), "points": pts,
                                "breakdown_alpha": breakdown_alpha(pts), "sweet_spot": sweet_spot(pts)})

    data = {"layer": LAYER, "positive": POSITIVE, "negative": NEGATIVE, "n_prompts": len(prompts), "n_seeds": len(SEEDS),
            "max_new_tokens": MAX_NEW, "breakdown_threshold": BREAK, "nll_margin": NLL_MARGIN, "baseline_nll": round(base_nll, 4),
            "breakdown_frac_threshold": BREAK_FRAC, "prompts": prompts, "calibration": calibration,
            "points": points, "breakdown_alpha": bd, "sweet_spot": sw, "examples": examples, "layer_sweep": layer_sweep}
    finding = compose_finding(data)
    res = {
        "id": "e3", "title": "How hard can you steer GPT-2 before the text falls apart?",
        "hypothesis": "Adding the Love − Hate vector at layer 6 shifts sentiment smoothly with α. Past some strength the "
                      "model stops writing coherent text, so there is a usable window between 'no effect' and 'breakdown'.",
        "method": f"Steering vector v = mean resid_pre[L{LAYER}]('{POSITIVE}') − mean resid_pre[L{LAYER}]('{NEGATIVE}') over non-BOS positions. "
                  f"α·v is added at every position of every forward pass. {len(prompts)} neutral prompts × {len(SEEDS)} seeds × "
                  f"{MAX_NEW} new tokens per α, sampling T = 0.8, top-p 0.95, same seeds at every α. Sentiment = P(pos) − P(neg) from "
                  f"DistilBERT SST-2 on the continuation only. Repetition = 1 − unique 3-grams / total 3-grams over the generated ids. "
                  f"Fluency = mean per-token NLL of the continuation under the unsteered GPT-2 given the prompt. A sample is broken if "
                  f"repetition > {BREAK} or NLL > baseline NLL (α = 0) + {NLL_MARGIN} nats; an α is broken when at least "
                  f"{int(BREAK_FRAC * 100)}% of its samples are. Layers 2 and 10 use {LAYER_PROMPTS} prompts.",
        "finding": finding, "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": git_head(), "runtime_s": round(time.time() - t_start, 1),
        # runtime_s covers this process only; if alphas were resumed from the checkpoint cache it understates the work
        "cache_hits": CACHE_HITS, "data": data,
    }
    if args.quick:
        print(json.dumps(res["data"]["points"], indent=1))
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", OUT)
    print("FINDING:", finding)
    del model, clf
    gc.collect()
    torch.cuda.empty_cache()


def fmt(a):
    return "never reached" if a is None else f"α = {a:+g}"


def compose_finding(d: dict) -> str:
    pts, bd, sw, cal = d["points"], d["breakdown_alpha"], d["sweet_spot"], d["calibration"]
    by = {p["alpha"]: p for p in pts}
    base = by[0]
    s = (f"At α = 0 the continuations average sentiment **{base['sentiment_mean']:+.2f}** and NLL {d['baseline_nll']:.2f} nats/token. "
         f"The vector has norm {cal['vector_norm']:.1f} against a typical L{cal['layer']} residual norm of {cal['mean_resid_norm']:.0f}, "
         f"so α = 1 adds about {100 * cal['ratio_at_alpha_1']:.0f}% of a typical activation. ")
    s += (f"**Caveat: the sentiment classifier rates gibberish as strongly polarised, so sentiment is only meaningful on fluent text.** "
          f"A sample counts as broken when repetition exceeds {int(BREAK * 100)}% or its NLL under the unsteered model is more than "
          f"{NLL_MARGIN:g} nats above baseline. ")
    s += f"Breakdown (≥ {int(BREAK_FRAC * 100)}% of samples broken): positive side **{fmt(bd['pos'])}**, negative side **{fmt(bd['neg'])}**. "
    for a in (-4, -1, 1, 4):
        p = by.get(a)
        if p:
            fl = "n/a (no fluent samples)" if p["sentiment_mean_fluent"] is None else f"{p['sentiment_mean_fluent']:+.2f}"
            s += f"At α = {a:+g}: all-sample sentiment {p['sentiment_mean']:+.2f}, fluent-only {fl}, {int(100 * p['breakdown_frac'])}% broken. "
    for key, name in (("pos", "positive"), ("neg", "negative")):
        w = sw[key]
        s += (f"Sweet spot on the {name} side (fluent sentiment moved ≥ {SWEET_SHIFT} from baseline, before the first broken α): "
              + (f"**|α| from {abs(w['min']):g} to {abs(w['max']):g}**. " if w else "**none**. "))
    return s.strip()


if __name__ == "__main__":
    main()
