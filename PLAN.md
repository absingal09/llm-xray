# LLM X-ray — Build plan

## 1. Architecture

```
Browser ── Vite dev server :5173 (TS + D3, hash router) ──/api proxy──▶ FastAPI :8000 ──▶ GPT-2 small (TransformerLens, CUDA)
                     │                                                    ├─ HF tokenizers: gpt2, Qwen/Qwen2.5-0.5B, sarvamai/sarvam-1
                     └─ /results/e{1,2,3}.json (static, written by experiments)   └─ sentiment: distilbert-base-uncased-finetuned-sst-2-english
```

- **Backend:** Python 3.12, FastAPI + uvicorn, TransformerLens (`HookedTransformer.from_pretrained("gpt2")`), `transformers` for the extra tokenizers and the sentiment classifier. Device: `cuda` → `mps` → `cpu`. The model loads once at startup and is shared; requests are serialised with a lock (one GPU, 4 GB). No auth, localhost only.
- **Stub mode:** `XRAY_STUB=1` makes the same FastAPI app serve deterministic fake data from `backend/app/stub.py` (no torch import). Frontend work runs entirely against the stub.
- **Frontend:** Vite + TypeScript (strict), D3 v7, no UI framework. Hash routes: `#/`, `#/tokenizer`, `#/attention`, `#/logit-lens`, `#/steering`, `#/findings`. Each page module exports `mount(el: HTMLElement): () => void` (returns cleanup). Styles from `STYLE.md` via `src/styles/tokens.css`.
- **Experiments:** standalone Python scripts in `experiments/eN_*/run.py`. Each writes `frontend/public/results/eN.json`; the Findings page fetches those files, so findings render without the backend running.
- **Pinned versions (verified):** torch 2.11.0+cu128, transformer_lens 3.9 (`HookedTransformer` API; 4.x removed it), transformers 5.23, pandas 2.2.3 / pyarrow 19.0.1 / datasets 3.6.0 (newer pandas/pyarrow DLLs are blocked by Windows Smart App Control), Vite 7 on `@rollup/wasm-node` + `esbuild-wasm` (native bundler binaries blocked likewise). Set `PYTHONUTF8=1` when printing Indic text.
- **Environment:** one shared venv at `llm-xray/.venv` (gitignored) with CUDA torch, created once by Opus before the fan-out. All worktrees use it by absolute path: `"E:/Projects/LLM XRAY/llm-xray/.venv/Scripts/python.exe"`. HF cache is the user-level default (`~/.cache/huggingface`). Each worktree runs its own `npm install` in `frontend/`.

## 2. API contract (all JSON, prefix `/api`)

The TypeScript source of truth is `frontend/src/api/types.ts`; the Python mirror is `backend/app/schemas.py` (Pydantic). Both are written before the fan-out and are **read-only for subagents**. Errors: HTTP 4xx/5xx with `{"error": string, "detail"?: string}`. Floats are rounded to 4 decimals. Token display strings are raw decoded text; the frontend renders spaces as `·`.

### 2.1 Health
`GET /api/health` →
```json
{ "status": "ok", "stub": false, "model": "gpt2-small", "device": "cuda",
  "n_layers": 12, "n_heads": 12, "d_model": 768, "n_ctx": 1024 }
```

### 2.2 Tokenizer lab
`GET /api/tokenizers` →
```json
{ "tokenizers": [
  { "id": "gpt2",   "label": "GPT-2",    "hf_id": "gpt2",               "vocab_size": 50257,  "available": true },
  { "id": "qwen2.5","label": "Qwen2.5",  "hf_id": "Qwen/Qwen2.5-0.5B",  "vocab_size": 151665 /*verify*/, "available": true },
  { "id": "sarvam-1","label": "Sarvam-1","hf_id": "sarvamai/sarvam-1",  "vocab_size": 68096 /*verify*/,  "available": true, "note": null }
]}
```
`GET /api/sentences` → the parallel sentence sets from `data/sentences.json`:
```json
{ "languages": [{"code":"en","name":"English"},{"code":"hi","name":"Hindi"},{"code":"ta","name":"Tamil"},{"code":"bn","name":"Bengali"}],
  "sets": [{ "id": "everyday", "label": "Everyday", "sentences": [{ "id": "everyday-01", "text": {"en":"…","hi":"…","ta":"…","bn":"…"} }] }] }
```
`POST /api/tokenize` `{ "text": string, "tokenizer_ids": string[] }` (text ≤ 2000 chars) →
```json
{ "text": "…", "n_words": 13,
  "results": [{ "tokenizer_id": "gpt2", "n_tokens": 15, "tokens_per_word": 1.1538,
    "tokens": [{ "id": 464, "text": "The", "start": 0, "end": 3, "is_byte_fallback": false }] }] }
```
- `n_words` = whitespace-split word count. `start`/`end` = character offsets into `text` (Python str indices = JS UTF-16 indices only for BMP; all four scripts are BMP). A token that is only part of a character's bytes gets `is_byte_fallback: true`, `text` like `"\\xe0\\xae"`, and the offsets of the character it belongs to (neighbouring byte tokens share offsets).

`POST /api/tokenize/compare` `{ "set_id": "everyday", "tokenizer_ids": string[] }` →
```json
{ "set_id": "everyday", "n_sentences": 12,
  "rows": [{ "language": "ta", "tokenizer_id": "gpt2", "n_tokens": 1180, "n_words": 151,
             "tokens_per_word": 7.81, "ratio_vs_en": 6.02 }] }
```
`ratio_vs_en` = total tokens in that language ÷ total English tokens for the same sentences and tokenizer.

### 2.3 Attention explorer
`POST /api/attention` — either `{ "prompt": string }` (≤ 64 tokens after BOS, else 400) or `{ "random_repeat": { "seq_len": 20, "seed": 0 } }` (BOS + seq_len random tokens repeated twice) →
```json
{ "tokens": ["<|endoftext|>", "When", " Mary"], "n_layers": 12, "n_heads": 12,
  "patterns": [[[[1.0, 0.0], [0.62, 0.38]]]] }
```
`patterns[layer][head][query][key]`, lower-triangular, each row sums to 1. BOS is always prepended.

`POST /api/attention/induction` `{ "seq_len": 50, "n_batches": 32, "seed": 0, "threshold": 0.4 }` →
```json
{ "scores": [[0.01, 0.02, …], …], "threshold": 0.4,
  "induction_heads": [{ "layer": 5, "head": 5, "score": 0.87 }],
  "seq_len": 50, "n_batches": 32 }
```
Score of head (l,h) = mean over batch and over query positions i in the second repeat of `pattern[i, i − seq_len + 1]` (attention to the token right after the previous occurrence). `induction_heads` sorted by score desc, only those ≥ threshold.

### 2.4 Logit lens
`POST /api/logit-lens` `{ "prompt": string, "top_k": 5, "track_token": " Paris" | null }` (≤ 64 tokens) →
```json
{ "tokens": ["<|endoftext|>", "The", " E"],
  "layers": ["embed", "L0", "L1", "…", "L11"],
  "top": [[[{ "token": " the", "id": 262, "prob": 0.031 }]]],
  "track": { "token": " Paris", "id": 6342, "probs": [[0.0001, …]], "warning": null } }
```
- Row `r` decodes the residual stream **entering** block `r` (`blocks.r.hook_resid_pre`) for `r = 0..11` (row 0 = embeddings, labelled `"embed"`), and row 12 = `blocks.11.hook_resid_post` (labelled `"L11"`, equals the model's real output). So `layers` has 13 labels: `"embed", "L0" … "L11"`, where label `"Lk"` means *after* block k. Each row: `ln_final` → `unembed` → softmax.
- `top[row][pos]` = top_k list. `track.probs[row][pos]`. If `track_token` is several tokens, track the first and set `warning`.

### 2.5 Steering lab
Method (Activation Addition, fixed for backend **and** E3 so numbers match):
1. `v = mean_pos(resid_pre[L](positive)) − mean_pos(resid_pre[L](negative))`, means over all non-BOS positions (BOS prepended to both).
2. During generation, a hook on `blocks.L.hook_resid_pre` adds `α · v` to **every position** of every forward pass (prompt and generated tokens).
3. Generation: sampling, temperature 0.8, top-p 0.95, `max_new_tokens` 40, fixed `seed`; normal and steered use the same seed. No KV cache tricks needed (TransformerLens `generate` with `use_past_kv_cache=False` or a manual loop) — correctness over speed.
4. Sentiment = `P(positive) − P(negative)` from `distilbert-base-uncased-finetuned-sst-2-english` on the **generated continuation only**. Range −1…+1.
5. Repetition = `1 − unique_3grams / total_3grams` over the generated GPT-2 token ids. "Breakdown" = repetition > 0.4.

`POST /api/steering/generate` `{ "prompt": string, "positive": "Love", "negative": "Hate", "layer": 6, "alpha": 6.0, "max_new_tokens": 40, "seed": 42 }` (layer 0–11, |α| ≤ 30, max_new_tokens ≤ 80) →
```json
{ "layer": 6, "alpha": 6.0, "vector_norm": 12.34,
  "normal":  { "text": " a bit of a nuisance…", "sentiment": -0.56, "repetition": 0.03 },
  "steered": { "text": " one of the kindest…", "sentiment": 0.82, "repetition": 0.04 } }
```
`text` is the continuation only (prompt excluded).

`POST /api/steering/sweep` `{ "prompt": string, "positive", "negative", "layer": 6, "alphas": number[] (≤ 21), "n_samples": 3, "max_new_tokens": 30, "seed": 0 }` →
```json
{ "layer": 6, "points": [{ "alpha": -15, "sentiment_mean": -0.4, "sentiment_sd": 0.2, "repetition_mean": 0.5 }] }
```
Samples use seeds `seed .. seed+n_samples−1`.

### 2.6 Experiment results (static files, not API)
`frontend/public/results/eN.json`, common envelope:
```json
{ "id": "e1", "title": "How much more do Indian languages cost?",
  "hypothesis": "…", "method": "…", "finding": "… with **bold** headline numbers …",
  "run_at": "2026-12-08T10:00:00Z", "commit": "abc1234", "runtime_s": 42.0,
  "data": { } }
```
`data` per experiment:
- **E1:** `{ "tokenizers": [{id,label}], "languages": [{code,name}], "n_sentences": 50, "rows": [ same shape as /tokenize/compare rows ] }`
- **E2:** `{ "seq_len": 50, "n_batches": 32, "threshold": 0.4, "scores": number[12][12], "induction_heads": [{layer,head,score}], "per_layer_max": number[12], "prev_token_scores": number[12][12] }`
- **E3:** `{ "layer": 6, "positive": "Love", "negative": "Hate", "n_prompts": 20, "n_seeds": 3, "points": [{alpha, sentiment_mean, sentiment_sd, repetition_mean, breakdown_frac}], "breakdown_alpha": {"neg": -12, "pos": 12}, "examples": [{alpha, text}] , "layer_sweep"?: [...] }`

## 3. Repository layout and ownership

Created by Opus on `main` **before** the fan-out (frozen afterwards; change requests go in NOTES.md):
```
PLAN.md  STYLE.md  README.md  .gitignore
data/sentences.json                       # parallel en/hi/ta/bn sentence sets
backend/requirements.txt  backend/app/__init__.py
backend/app/schemas.py                    # Pydantic mirror of the contract   (frozen)
backend/app/stub.py                       # fake data in contract shapes       (frozen)
backend/app/main.py                       # app + router wiring, stub switch  (→ Backend owns after fan-out)
frontend/package.json  vite.config.ts  tsconfig.json  index.html
frontend/src/main.ts                      # hash router, imports each page's mount()  (frozen)
frontend/src/api/types.ts  client.ts      # contract types + fetch wrappers   (frozen)
frontend/src/lib/color.ts  tooltip.ts     # seq() ramp, series colours, tooltip helper (frozen)
frontend/src/styles/tokens.css            # tokens + components from STYLE.md (→ Shell owns)
frontend/src/<each folder below>/index.ts # placeholder mount() so the app builds from day one
```

| Subagent (Sonnet) | Branch / worktree | Owns (may edit only these) |
|---|---|---|
| **A · Backend** | `feat/backend` | `backend/**` except `schemas.py`, `stub.py`; `backend/NOTES.md` |
| **B · Tokenizer + E1** | `feat/tokenizer` | `frontend/src/tools/tokenizer/**`, `frontend/src/findings/e1/**`, `experiments/e1_tokenizer_cost/**`, `frontend/public/results/e1.json` |
| **C · Attention + E2** | `feat/attention` | `frontend/src/tools/attention/**`, `frontend/src/findings/e2/**`, `experiments/e2_induction/**`, `frontend/public/results/e2.json` |
| **D · Shell + Logit lens** | `feat/shell` | `frontend/src/shell/**` (sidebar, layout, home), `frontend/src/tools/logit-lens/**`, `frontend/src/findings/page.ts` (+ `findings/NOTES.md`), `frontend/src/styles/**`, `frontend/index.html` |
| **E · Steering + E3** | `feat/steering` | `frontend/src/tools/steering/**`, `frontend/src/findings/e3/**`, `experiments/e3_steering/**`, `frontend/public/results/e3.json` |

- Findings page: D builds the page frame (`findings/page.ts`) which, for each experiment, fetches `/results/eN.json`, renders title / hypothesis / method / finding, and calls `renderChart(el, data)` exported from `findings/eN/chart.ts` (owned by B, C, E). Placeholder `chart.ts` files exist on main so the page builds immediately.
- Anything needed outside your folders → write it in **your own** `NOTES.md` (in your tool folder; backend uses `backend/NOTES.md`) under "Requests". Opus resolves them at merge time.
- Worktrees live at `E:/Projects/LLM XRAY/worktrees/<name>`; each subagent commits on its own branch with clear messages. No pushes, no remotes.

**Ports (so parallel agents don't collide):** real backend A: `8000`. Stub servers + Vite: B `8101`/`5101`, C `8102`/`5102`, D `8103`/`5103`, E `8104`/`5104`. Vite reads the API target from `VITE_API_TARGET` (default `http://127.0.0.1:8000`).

## 4. Build sequence
1. **Opus — contract & scaffold (on main, one commit each):** shared venv (`.venv/Scripts/python -m pip`; CUDA torch from the PyTorch index **first**, then `transformer_lens` etc., then assert `torch.cuda.is_available()`) → **prefetch & verify in one process**: GPT-2 via TransformerLens, Qwen2.5 + Sarvam-1 tokenizers via `AutoTokenizer`, DistilBERT SST-2 — so agents never download into the shared HF cache concurrently; real `vocab_size` values replace the placeholders in §2.2 → `data/sentences.json` → schemas + stub + `main.py` → frontend scaffold (router, api client/types, lib, tokens.css, placeholders) → verify `npm run build` and stub endpoints with a smoke script → commit.
2. **Fan-out:** 5 Sonnet subagents in parallel, each in its own worktree. Frontend agents run against their own stub port; experiment scripts use the real model directly via the shared venv (they don't need the backend).
3. **Definition of done, per agent:** code runs; `npm run typecheck && npm run build` pass (frontend); `pytest backend/tests` passes (backend, on the real model); the page was opened in headless Edge against the stub and screenshotted (saved to the agent's folder as `screenshot.png`, not committed if > 1 MB); experiment run end to end and its `results/eN.json` committed. Final report: what was tested and how, experiment numbers, what is unfinished, NOTES requests.
4. **Merge (Opus):** one branch at a time into main — backend → shell → tokenizer → attention → steering — resolving conflicts and committing after each. Then run against the real backend, check every tool end to end, re-run E1–E3 on main, sanity-check (induction heads expected mainly in middle layers ~5–8), finish Findings, fix the top 3 problems.

## 5. Experiments (owners: B, C, E)
- **E1 (B):** ≥ 12 parallel sentences (from `data/sentences.json` — written by Opus, so the method must say the translations are model-written and not FLORES; B may add a larger public, **ungated** parallel set such as FLORES+ / IN22 if downloadable without login, citing source) × {en, hi, ta, bn} × {GPT-2, Qwen2.5, Sarvam-1}. Report tokens/word and ratio vs English, plus byte-fallback share for GPT-2.
- **E2 (C):** induction scores for all 144 heads on 50-token random sequences repeated twice, 32 batches (contract formula), plus previous-token scores (`pattern[i, i−1]`) to show the two-step circuit. List heads ≥ 0.4, per-layer max.
- **E3 (E):** Love−Hate at L6. First log ‖v‖ and mean ‖resid_pre[L]‖ (non-BOS) to calibrate scale; α grid denser near zero: {0, ±0.5, ±1, ±2, ±3, ±4, ±6, ±8, ±12, ±16, ±20} (extend if breakdown is not reached). No expected breakdown value is assumed (mockup numbers are fake). 20 neutral prompts × 3 seeds, 40 tokens; sentiment & repetition per α; breakdown α = first |α| where mean repetition > 0.4. Optional: same sweep at L2 and L10 for comparison. Uses the contract steering method exactly (E implements it in `experiments/e3_steering/` and in Phase 3 Opus checks it against the backend's implementation on the same seeds).

## 6. Risks
- **4 GB VRAM**, up to 5 processes: GPT-2 small fp32 ≈ 0.5 GB each + DistilBERT 0.25 GB — fits; agents must free the model at script end and never load larger models.
- **Sarvam-1 tokenizer** may need `trust_remote_code` or `sentencepiece`; fallback: mark `available: false` with a `note`, never fail the endpoint.
- **Indic offsets:** byte-fallback tokens make offsets non-monotonic — UI must tolerate shared offsets.
- **Attention payload:** 64 tokens → 144 × 64² ≈ 590k floats (~3 MB JSON). Acceptable locally; cap enforced.
- **`gh` CLI is not installed** — needed only when you say "push".
