# LLM X-ray

A research-tool-style web app that shows what happens inside GPT-2 small: tokenizer cost across Indian languages, attention heads (with induction-head detection), the logit lens, and activation steering. Plus three experiments with findings.

- Design rules: [STYLE.md](STYLE.md) · Architecture & API contract: [PLAN.md](PLAN.md) · Approved mockups: `mockups/gallery.html`

## Run

```powershell
# one-time: Python env (CUDA torch first) and model downloads
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r backend\requirements.txt
.venv\Scripts\python scripts\prefetch.py

# backend (real model) on :8000
cd backend; ..\.venv\Scripts\python -m uvicorn app.main:app --port 8000

# frontend on :5173 (proxies /api to :8000)
cd frontend; npm install; npm run dev
```

Stub mode (fake data, no torch): set `XRAY_STUB=1` before starting the backend.
