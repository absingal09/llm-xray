# Backend notes

Run: `cd backend; ..\.venv\Scripts\python -m uvicorn app.main:app --port 8000` (stub: set `XRAY_STUB=1`).
Tests (real model, GPU): `..\.venv\Scripts\python -m pytest tests -q` — 18 pass. Needs ~1 GB free VRAM: stop other model processes first (4 GB card).

Latency on RTX 3050 4 GB (warm): health 0.03 s · tokenize 0.01 s · compare 0.05 s · attention 0.5 s · induction (32×50) 0.3 s · logit lens 0.07 s · steering/generate ~3.5 s (two 40-token generations, no KV cache) · sweep 3 α × 3 samples ~10 s. `/api/tokenizers` takes ~4 s on first call (lazy tokenizer loading).

Contract additions made at merge (Opus):
- `Generation.nll`, `SweepPoint.nll_mean`: mean per-token NLL of the continuation under the unsteered model. Repetition alone misses "token soup" breakdown; nll > normal + 2 nats flags it.
- `/api/logit-lens` returns a default `track` (final-layer top-1, last position) when `track_token` is null.
- Unhandled exceptions return `{"error","detail"}` JSON with status 500.
