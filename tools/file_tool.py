"""
MCP Tool Server: File Operations
==================================
A standalone FastAPI service exposing file system operations.
Sandboxed to a configurable base directory.

Endpoints:
  GET  /health           — Health check (SRE pattern)
  POST /read             — Read file contents
  POST /write            — Write content to file
  POST /list             — List directory contents
  POST /delete           — Delete a file
  GET  /metrics          — Prometheus metrics (SRE pattern)

Run standalone:
  python -m tools.file_tool
  # or via uvicorn:
  uvicorn tools.file_tool:app --port 8001
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR = Path(os.getenv("FILE_TOOL_BASE_DIR", "./workspace")).resolve()
BASE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MCP File Tool", version="1.0.0", description="Sandboxed file operations MCP server")

# ── Prometheus-style metrics (SRE pattern) ────────────────────────────────────
_metrics: dict[str, int | float] = {
    "requests_total": 0,
    "errors_total": 0,
    "read_ops": 0,
    "write_ops": 0,
    "list_ops": 0,
}
_start_time = time.time()


# ── Request/Response Models ───────────────────────────────────────────────────

class FileReadRequest(BaseModel):
    path: str

class FileWriteRequest(BaseModel):
    path: str
    content: str
    mode: str = "w"   # "w" overwrite | "a" append

class FileListRequest(BaseModel):
    path: str = "."

class FileDeleteRequest(BaseModel):
    path: str


# ── Sandbox Validation ────────────────────────────────────────────────────────

def _safe_path(relative_path: str) -> Path:
    """Resolve and validate path stays within BASE_DIR sandbox."""
    target = (BASE_DIR / relative_path).resolve()
    if not str(target).startswith(str(BASE_DIR)):
        raise HTTPException(status_code=403, detail=f"Path traversal denied: {relative_path!r}")
    return target


# ── Middleware: request counter ───────────────────────────────────────────────

@app.middleware("http")
async def track_requests(request: Request, call_next):
    _metrics["requests_total"] += 1
    response = await call_next(request)
    if response.status_code >= 400:
        _metrics["errors_total"] += 1
    return response


# ── Health Check (SRE/Guardian pattern) ──────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "file_tool",
        "uptime_seconds": round(time.time() - _start_time, 1),
        "base_dir": str(BASE_DIR),
    }


# ── Metrics endpoint (Prometheus text format) ─────────────────────────────────

@app.get("/metrics")
async def metrics():
    lines = [
        "# HELP file_tool_requests_total Total HTTP requests",
        "# TYPE file_tool_requests_total counter",
        f'file_tool_requests_total {_metrics["requests_total"]}',
        "# HELP file_tool_errors_total Total HTTP errors",
        "# TYPE file_tool_errors_total counter",
        f'file_tool_errors_total {_metrics["errors_total"]}',
        "# HELP file_tool_uptime_seconds Server uptime",
        "# TYPE file_tool_uptime_seconds gauge",
        f'file_tool_uptime_seconds {round(time.time() - _start_time, 1)}',
        "# HELP file_tool_read_ops_total File read operations",
        f'file_tool_read_ops_total {_metrics["read_ops"]}',
        "# HELP file_tool_write_ops_total File write operations",
        f'file_tool_write_ops_total {_metrics["write_ops"]}',
    ]
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain")


# ── Tool Endpoints ────────────────────────────────────────────────────────────

@app.post("/read")
async def read_file(req: FileReadRequest) -> dict[str, Any]:
    path = _safe_path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.path}")
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"Not a file: {req.path}")
    _metrics["read_ops"] += 1
    return {"path": str(path.relative_to(BASE_DIR)), "content": path.read_text(encoding="utf-8")}


@app.post("/write")
async def write_file(req: FileWriteRequest) -> dict[str, Any]:
    path = _safe_path(req.path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = req.mode if req.mode in ("w", "a") else "w"
    with open(path, mode, encoding="utf-8") as f:
        f.write(req.content)
    _metrics["write_ops"] += 1
    return {"path": str(path.relative_to(BASE_DIR)), "bytes_written": len(req.content), "mode": mode}


@app.post("/list")
async def list_dir(req: FileListRequest) -> dict[str, Any]:
    path = _safe_path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Directory not found: {req.path}")
    _metrics["list_ops"] += 1
    entries = []
    for item in sorted(path.iterdir()):
        entries.append({
            "name": item.name,
            "type": "directory" if item.is_dir() else "file",
            "size_bytes": item.stat().st_size if item.is_file() else None,
        })
    return {"path": req.path, "entries": entries}


@app.post("/delete")
async def delete_file(req: FileDeleteRequest) -> dict[str, Any]:
    path = _safe_path(req.path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Not found: {req.path}")
    if path.is_dir():
        raise HTTPException(status_code=400, detail="Use /list then delete files individually.")
    path.unlink()
    return {"deleted": str(path.relative_to(BASE_DIR))}


if __name__ == "__main__":
    port = int(os.getenv("FILE_TOOL_PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
