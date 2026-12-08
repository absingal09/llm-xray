"""FastAPI entry point.

Run (from llm-xray/backend):
    stub: XRAY_STUB=1 ../.venv/Scripts/python -m uvicorn app.main:app --port 8101
    real:            ../.venv/Scripts/python -m uvicorn app.main:app --port 8000

Owned by the Backend subagent after the fan-out: it adds the real routers in the
`else` branch below. Stub mode must keep working unchanged.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

STUB = os.environ.get("XRAY_STUB", "0") == "1"


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STUB:
        from . import model as M

        M.get_model()  # load GPT-2 small once at startup
    yield


app = FastAPI(title="LLM X-ray", version="0.1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(HTTPException)
async def http_error(_: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": "invalid request", "detail": str(exc.errors())})


if STUB:
    from .stub import router as stub_router

    app.include_router(stub_router)
else:
    from .routers import attention, health, logit_lens, steering, tokenizer

    for r in (health, tokenizer, attention, logit_lens, steering):
        app.include_router(r.router)


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception):
    if "out of memory" in str(exc).lower():
        # 4 GB GPU shared with experiments: free cached blocks and tell the user to retry instead of a bare 500
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
        return JSONResponse(status_code=503, content={
            "error": "GPU is out of memory (another model process is probably running). Close it or retry in a moment.",
            "detail": f"{type(exc).__name__}"})
    return JSONResponse(status_code=500, content={"error": "internal error", "detail": f"{type(exc).__name__}: {exc}"})
