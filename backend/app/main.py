"""FastAPI entry point.

Run (from llm-xray/backend):
    stub: XRAY_STUB=1 ../.venv/Scripts/python -m uvicorn app.main:app --port 8101
    real:            ../.venv/Scripts/python -m uvicorn app.main:app --port 8000

Owned by the Backend subagent after the fan-out: it adds the real routers in the
`else` branch below. Stub mode must keep working unchanged.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

STUB = os.environ.get("XRAY_STUB", "0") == "1"

app = FastAPI(title="LLM X-ray", version="0.1.0")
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
    # TODO(Backend): include the real routers here (tokenizer, attention, logit lens, steering, health).
    # Until then the real server serves the stub so the app is never empty.
    from .stub import router as stub_router

    app.include_router(stub_router)
