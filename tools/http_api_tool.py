"""
MCP Tool Server: HTTP API Tools
================================
Allows agents to make HTTP requests to external APIs.
Implements domain allowlisting for security (SRE pattern).

Endpoints:
  GET  /health       — Health check
  POST /get          — HTTP GET an external URL
  POST /post         — HTTP POST to an external URL
  GET  /metrics      — Prometheus metrics
"""

from __future__ import annotations

import os
import time

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

# Config
ALLOWED_DOMAINS: list[str] = [d for d in os.getenv("ALLOWED_DOMAINS", "").split(",") if d]
TIMEOUT = float(os.getenv("HTTP_TOOL_TIMEOUT", "10"))

app = FastAPI(title="MCP HTTP API Tool", version="1.0.0")
_start_time = time.time()
_metrics = {"requests_total": 0, "errors_total": 0}


class GetRequest(BaseModel):
    url: str
    headers: dict[str, str] = {}
    params: dict[str, str] = {}


class PostRequest(BaseModel):
    url: str
    body: dict = {}
    headers: dict[str, str] = {}


def _check_domain(url: str) -> None:
    if not ALLOWED_DOMAINS:
        return  # Allow all
    from urllib.parse import urlparse
    domain = urlparse(url).netloc
    if not any(domain.endswith(allowed) for allowed in ALLOWED_DOMAINS):
        raise HTTPException(status_code=403, detail=f"Domain not allowed: {domain}")


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "http_api_tool", "uptime_seconds": round(time.time() - _start_time, 1)}


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    uptime = round(time.time() - _start_time, 1)
    return (
        f"http_tool_requests_total {_metrics['requests_total']}\n"
        f"http_tool_errors_total {_metrics['errors_total']}\n"
        f"http_tool_uptime_seconds {uptime}\n"
    )


@app.post("/get")
async def http_get(req: GetRequest):
    _check_domain(req.url)
    _metrics["requests_total"] += 1
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.get(req.url, headers=req.headers, params=req.params)
        return {"status_code": resp.status_code, "body": resp.text[:10_000], "url": str(resp.url)}
    except Exception as e:
        _metrics["errors_total"] += 1
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/post")
async def http_post(req: PostRequest):
    _check_domain(req.url)
    _metrics["requests_total"] += 1
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(req.url, json=req.body, headers=req.headers)
        return {"status_code": resp.status_code, "body": resp.text[:10_000]}
    except Exception as e:
        _metrics["errors_total"] += 1
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.getenv("HTTP_TOOL_PORT", "8002"))
    uvicorn.run(app, host="0.0.0.0", port=port)
