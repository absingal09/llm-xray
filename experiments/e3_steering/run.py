"""E3: how far can you push a steering vector before the text breaks down?

Run:  python experiments/e3_steering/run.py  [--quick]
Writes frontend/public/results/e3.json (PLAN.md section 2.6 envelope).
"""
from __future__ import annotations

import argparse
import gc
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
BASE_ALPHAS = [0, 0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20]
EXTEND = [24, 30, 40, 50, 60, 80]
LAYER_ALPHAS = [0, 3, 8, 16, 30]
LAYER_PROMPTS = 10   # layer comparison uses the first 10 prompts to keep the CPU runtime sane
SWEET_SHIFT = 0.5   # "moved substantially" = mean sentiment at least this far from the alpha=0 mean
SWEET_REP = 0.20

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


def summarize(samples: list[dict], alpha: float) -> dict:
    s = np.array([x["sentiment"] for x in samples])
    r = np.array([x["repetition"] for x in samples])
    return {"alpha": alpha, "sentiment_mean": round(float(s.mean()), 4), "sentiment_sd": round(float(s.std()), 4),
            "repetition_mean": round(float(r.mean()), 4), "breakdown_frac": round(float((r > BREAK).mean()), 4)}


def breakdown_alpha(points: list[dict]) -> dict:
    out = {}
    for key, sign in (("neg", -1), ("pos", 1)):
        cand = sorted((p for p in points if p["alpha"] * sign > 0 and p["repetition_mean"] > BREAK), key=lambda p: abs(p["alpha"]))
        out[key] = cand[0]["alpha"] if cand else None
    return out


def sweet_spot(points: list[dict]) -> dict:
    base = next(p for p in points if p["alpha"] == 0)["sentiment_mean"]
    out = {"baseline_sentiment": base, "min_shift": SWEET_SHIFT, "max_repetition": SWEET_REP}
    for key, sign in (("neg", -1), ("pos", 1)):
        ok = [p["alpha"] for p in points
              if p["alpha"] * sign > 0 and sign * (p["sentiment_mean"] - base) >= SWEET_SHIFT and p["repetition_mean"] < SWEET_REP]
        out[key] = {"min": min(ok, key=abs), "max": max(ok, key=abs)} if ok else None
    return out


CACHE = Path(__file__).parent / ".cache.json"   # per-alpha checkpoints: the GPU is shared and can fail mid-run
_cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def sweep(model, clf_tok, clf, vec, layer, alphas, prompts, tag, keep_examples=False):
    points, ex = [], []
    for a in alphas:
        t0 = time.time()
        key = f"{tag}|{a}|{len(prompts)}"
        if key in _cache:
            p, e = _cache[key]
        else:
            samples = steer.generate_many(model, clf_tok, clf, prompts, SEEDS, MAX_NEW, layer, float(a), vec)
            p = summarize(samples, a)
            e = [{"alpha": a, "prompt": s["prompt"], "text": s["text"], "sentiment": round(s["sentiment"], 4),
                  "repetition": round(s["repetition"], 4)}
                 for s in samples if s["seed"] == 0 and s["prompt"] in (prompts[0], prompts[1])]
            if len(prompts) > 2:
                _cache[key] = [p, e]
                CACHE.write_text(json.dumps(_cache), encoding="utf-8")
        points.append(p)
        if keep_examples:
            ex += e
        print(f"[{tag}] alpha={a:>6}  sent={p['sentiment_mean']:+.3f}±{p['sentiment_sd']:.3f}  rep={p['repetition_mean']:.3f}  "
              f"brk={p['breakdown_frac']:.2f}  ({time.time() - t0:.1f}s)", flush=True)
    return points, ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 prompts, fewer alphas, no write")
    args = ap.parse_args()
    t_start = time.time()
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import os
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
        alphas = [-8, 0, 8]
    points, examples = sweep(model, clf_tok, clf, vec, LAYER, alphas, prompts, "L6", keep_examples=True)

    # extend the grid outwards until breakdown is reached on each side
    if not args.quick:
        for sign in (1, -1):
            for a in EXTEND:
                if any(p["alpha"] == sign * a for p in points):
                    continue
                side = [p for p in points if p["alpha"] * sign > 0]
                if any(p["repetition_mean"] > BREAK for p in side):
                    break
                more, ex = sweep(model, clf_tok, clf, vec, LAYER, [sign * a], prompts, "L6+", keep_examples=True)
                points += more
                examples += ex
    points.sort(key=lambda p: p["alpha"])
    bd = breakdown_alpha(points)
    sw = sweet_spot(points)

    # keep examples at a handful of alphas (two prompts each, seed 0)
    want = {-20, -12, -8, -4, 0, 4, 8, 12, 20}
    for key in ("neg", "pos"):
        if bd[key] is not None:
            want.add(bd[key])
    examples = sorted([e for e in examples if e["alpha"] in want], key=lambda e: (e["alpha"], e["prompt"]))

    # optional: same contrast at other layers
    layer_sweep = []
    if not args.quick:
        for L in (2, 10):
            v = steer.steering_vector(model, POSITIVE, NEGATIVE, L)
            al = sorted({-a for a in LAYER_ALPHAS} | set(LAYER_ALPHAS))
            pts, _ = sweep(model, clf_tok, clf, v, L, al, prompts[:LAYER_PROMPTS], f"L{L}")
            layer_sweep.append({"layer": L, "n_prompts": min(LAYER_PROMPTS, len(prompts)), "vector_norm": round(float(v.norm()), 4), "points": pts,
                                "breakdown_alpha": breakdown_alpha(pts), "sweet_spot": sweet_spot(pts)})

    data = {"layer": LAYER, "positive": POSITIVE, "negative": NEGATIVE, "n_prompts": len(prompts), "n_seeds": len(SEEDS),
            "max_new_tokens": MAX_NEW, "breakdown_threshold": BREAK, "prompts": prompts, "calibration": calibration,
            "points": points, "breakdown_alpha": bd, "sweet_spot": sw, "examples": examples, "layer_sweep": layer_sweep}
    finding = compose_finding(data)
    res = {
        "id": "e3", "title": "How hard can you steer GPT-2 before the text falls apart?",
        "hypothesis": "Adding the Love − Hate vector at layer 6 shifts sentiment smoothly with α. Past some strength the "
                      "model stops writing coherent text and starts looping, so there is a usable window between "
                      "'no effect' and 'breakdown'.",
        "method": f"Steering vector v = mean resid_pre[L{LAYER}]('{POSITIVE}') − mean resid_pre[L{LAYER}]('{NEGATIVE}') over non-BOS positions. "
                  f"α·v is added at every position of every forward pass. {len(prompts)} neutral prompts × {len(SEEDS)} seeds × "
                  f"{MAX_NEW} new tokens per α, sampling T = 0.8, top-p 0.95, same seeds at every α. Sentiment = P(pos) − P(neg) from "
                  f"DistilBERT SST-2 on the continuation only. Repetition = 1 − unique 3-grams / total 3-grams over the generated "
                  f"ids; 'breakdown' = mean repetition > {BREAK}.",
        "finding": finding, "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": git_head(), "runtime_s": round(time.time() - t_start, 1), "data": data,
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
    top, bot = max(pts, key=lambda p: p["sentiment_mean"]), min(pts, key=lambda p: p["sentiment_mean"])
    s = (f"At α = 0 the continuations average sentiment **{base['sentiment_mean']:+.2f}**. "
         f"The vector has norm {cal['vector_norm']:.1f} against a typical L{cal['layer']} residual norm of {cal['mean_resid_norm']:.0f}, "
         f"so α = 1 adds about {100 * cal['ratio_at_alpha_1']:.0f}% of a typical activation. ")
    s += (f"Sentiment peaks at **{top['sentiment_mean']:+.2f}** (α = {top['alpha']:+g}) and bottoms out at "
          f"**{bot['sentiment_mean']:+.2f}** (α = {bot['alpha']:+g}). ")
    s += f"Breakdown (mean repetition > {int(BREAK * 100)}%): positive side **{fmt(bd['pos'])}**, negative side **{fmt(bd['neg'])}**. "
    for key, name in (("pos", "positive"), ("neg", "negative")):
        w = sw[key]
        s += (f"Sweet spot on the {name} side (sentiment moved ≥ {SWEET_SHIFT} from baseline, repetition < {int(SWEET_REP * 100)}%): "
              + (f"**|α| from {abs(w['min']):g} to {abs(w['max']):g}**. " if w else "**none**. "))
    return s.strip()


if __name__ == "__main__":
    main()
