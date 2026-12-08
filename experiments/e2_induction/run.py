"""E2: which GPT-2 small heads are induction heads?  Run: python run.py  (writes frontend/public/results/e2.json)"""
import json, subprocess, time, datetime, pathlib, warnings
warnings.filterwarnings("ignore")
import torch
from transformer_lens import HookedTransformer

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "public" / "results" / "e2.json"
THRESH = 0.4
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = HookedTransformer.from_pretrained("gpt2", device=dev)
model.eval()
NL, NH = model.cfg.n_layers, model.cfg.n_heads


def make_batch(seq_len, n_batches, seed):
    g = torch.Generator().manual_seed(seed)
    # random ids in [0, 50255): never the BOS/EOS id 50256
    rand = torch.randint(0, 50256, (n_batches, seq_len), generator=g)
    bos = torch.full((n_batches, 1), model.tokenizer.bos_token_id)
    return torch.cat([bos, rand, rand], dim=1).to(dev)


@torch.no_grad()
def scores_for(seq_len, n_batches, seed):
    toks = make_batch(seq_len, n_batches, seed)
    ind = torch.zeros(NL, NH); prev = torch.zeros(NL, NH)
    L = seq_len
    qi = torch.arange(L + 1, 2 * L + 1, device=dev)  # query positions in second repeat
    def mk(l):
        def hook(p, hook):  # p: [batch, head, q, k]
            ind[l] = p[:, :, qi, qi - L + 1].mean(dim=(0, 2)).cpu()
            q2 = torch.arange(1, toks.shape[1], device=dev)
            prev[l] = p[:, :, q2, q2 - 1].mean(dim=(0, 2)).cpu()
        return hook
    hooks = [(f"blocks.{l}.attn.hook_pattern", mk(l)) for l in range(NL)]
    model.run_with_hooks(toks, fwd_hooks=hooks, return_type=None)
    return ind, prev


def heads_over(s, t=THRESH):
    return sorted([(l, h, round(float(s[l, h]), 4)) for l in range(NL) for h in range(NH) if s[l, h] >= t], key=lambda x: -x[2])


t0 = time.time()
ind, prev = scores_for(50, 32, 0)
main_heads = heads_over(ind)
hs = [{"layer": l, "head": h, "score": s} for l, h, s in main_heads]
per_layer_max = [round(float(ind[l].max()), 4) for l in range(NL)]
per_layer_prev_max = [round(float(prev[l].max()), 4) for l in range(NL)]
main_set = {(l, h) for l, h, _ in main_heads}

rob = []
for seq_len, seed in [(50, 1), (50, 2), (25, 0)]:
    s, p = scores_for(seq_len, 32, seed)
    hh = heads_over(s)
    st = {(l, h) for l, h, _ in hh}
    top10 = sorted(((float(s[l, h]), l, h) for l in range(NL) for h in range(NH)), reverse=True)[:10]
    top10_main = sorted(((float(ind[l, h]), l, h) for l in range(NL) for h in range(NH)), reverse=True)[:10]
    rob.append({"seq_len": seq_len, "seed": seed, "n_batches": 32,
                "heads": [{"layer": l, "head": h, "score": sc} for l, h, sc in hh],
                "n_heads_above_threshold": len(hh),
                "shared_with_main": len(st & main_set), "only_here": sorted([list(x) for x in st - main_set]),
                "missing_vs_main": sorted([list(x) for x in main_set - st]),
                "jaccard": round(len(st & main_set) / max(1, len(st | main_set)), 3),
                "top10_overlap_with_main_top10": len({(l, h) for _, l, h in top10} & {(l, h) for _, l, h in top10_main}),
                "score_correlation_with_main": round(float(torch.corrcoef(torch.stack([ind.flatten(), s.flatten()]))[0, 1]), 4)})

# previous-token heads: in layers before the induction heads?
prev_heads = [(l, h, round(float(prev[l, h]), 4)) for l in range(NL) for h in range(NH) if prev[l, h] >= 0.4]
prev_heads.sort(key=lambda x: -x[2])
runtime = time.time() - t0

try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    commit = "unknown"

print("induction heads:", main_heads)
print("per layer max:", per_layer_max)
print("prev-token heads >=0.4:", prev_heads)
for r in rob:
    print(r["seq_len"], r["seed"], r["n_heads_above_threshold"], "shared", r["shared_with_main"], "only", r["only_here"], "missing", r["missing_vs_main"], "corr", r["score_correlation_with_main"])

strong = [x for x in main_heads if x[2] >= 0.8]
late = [x for x in main_heads if x[2] < 0.8]
fmt = lambda xs: ", ".join(f"L{l}H{h} ({v:.2f})" for l, h, v in xs)
pt = prev_heads[0]
finding = (f"**{len(main_heads)} of 144 heads score at least {THRESH}**, but they are two groups, not one. "
           f"**{len(strong)} strong induction heads (score 0.8 or more)** sit in layers 5-7: {fmt(strong)}. "
           f"A weaker tail of {len(late)} heads sits mostly in the late layers (9-11, plus L5H0): {fmt(late)}. "
           f"Layers 0-4 never exceed {max(per_layer_max[:5]):.2f}. So the hypothesis is roughly right (a handful of sharp heads in the middle layers) but incomplete: induction-like behaviour also appears, more weakly, near the output. "
           f"The earlier-layer half also holds: **L{pt[0]}H{pt[1]} is a near-perfect previous-token head ({pt[2]:.2f})** one layer before the first induction heads, "
           f"with weaker previous-token heads (>= 0.4) at {fmt(prev_heads[1:])}; note L6H8 sits after the first induction heads, so the circuit is not strictly layered. "
           f"Robustness: with seeds 1 and 2 and with 25-token repeats the set of heads above {THRESH} was "
           + ("identical" if all(r['shared_with_main'] == len(main_heads) == r['n_heads_above_threshold'] for r in rob) else "mostly the same") +
           f" (score correlation with the main run {min(r['score_correlation_with_main'] for r in rob):.3f} or higher).")
res = {"id": "e2", "title": "Where do GPT-2 small's induction heads live?",
       "hypothesis": "A handful of induction heads concentrated in the middle layers, preceded by previous-token heads in earlier layers.",
       "method": "Feed GPT-2 small (TransformerLens) 32 sequences of BOS + 50 uniformly random token ids repeated twice (seed 0). Induction score of a head = mean attention weight from each query in the second repeat to the token right after that token's previous occurrence (pattern[i, i-49]). Previous-token score = mean pattern[i, i-1] over the same sequences. Heads with induction score >= 0.4 are flagged. Robustness: repeated with seeds 1 and 2 (50 tokens) and with 25-token repeats.",
       "finding": finding, "run_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "commit": commit, "runtime_s": round(runtime, 1),
       "data": {"seq_len": 50, "n_batches": 32, "threshold": THRESH,
                "scores": [[round(float(x), 4) for x in r] for r in ind],
                "induction_heads": hs, "per_layer_max": per_layer_max,
                "prev_token_scores": [[round(float(x), 4) for x in r] for r in prev],
                "prev_token_per_layer_max": per_layer_prev_max,
                "prev_token_heads": [{"layer": l, "head": h, "score": s} for l, h, s in prev_heads],
                "robustness": rob}}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("wrote", OUT)
del model
if dev == "cuda":
    torch.cuda.empty_cache()
