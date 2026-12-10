"""Night Watch HTTP server.

Run with a single worker so every session's in-memory state lives in one process:

    uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from session_manager import session_manager

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("night_watch")

app = FastAPI(title="Night Watch", docs_url=None, redoc_url=None, openapi_url=None)


def _reject_constant(token: str) -> Any:
    # NaN / Infinity / -Infinity are not valid JSON.
    raise ValueError(f"invalid JSON constant {token}")


@app.get("/health")
async def health() -> JSONResponse:
    return JSONResponse(status_code=200, content={"status": "ok"})


@app.post("/decide")
async def decide(request: Request) -> JSONResponse:
    raw = await request.body()
    try:
        payload = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError, RecursionError):  # RecursionError: absurdly deep nesting
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "MALFORMED_JSON"})

    status, body = await session_manager.handle_event(payload)
    return JSONResponse(status_code=status, content=body)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        workers=1,
    )
