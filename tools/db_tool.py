"""
MCP Tool Server: SQLite Database
==================================
Provides SQL query/execute capabilities over a sandboxed SQLite database.
Used by agents to store and retrieve structured data.

Endpoints:
  GET  /health       — Health check
  POST /query        — Execute a SELECT query (read-only)
  POST /execute      — Execute INSERT/UPDATE/DELETE/CREATE
  POST /tables       — List all tables
  GET  /metrics      — Prometheus metrics
"""

from __future__ import annotations

import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

DB_PATH = Path(os.getenv("DB_TOOL_PATH", "./workspace/agent_db.sqlite")).resolve()
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="MCP DB Tool", version="1.0.0")
_start_time = time.time()
_metrics = {"queries_total": 0, "executions_total": 0, "errors_total": 0}


class QueryRequest(BaseModel):
    sql: str
    params: list[Any] = []


class ExecuteRequest(BaseModel):
    sql: str
    params: list[Any] = []


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def _is_read_only(sql: str) -> bool:
    return sql.strip().upper().startswith("SELECT")


@app.get("/health")
async def health():
    try:
        with _get_conn() as conn:
            conn.execute("SELECT 1")
        db_ok = True
    except Exception:
        db_ok = False
    return {
        "status": "healthy" if db_ok else "degraded",
        "service": "db_tool",
        "db_path": str(DB_PATH),
        "uptime_seconds": round(time.time() - _start_time, 1),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics():
    return (
        f"db_tool_queries_total {_metrics['queries_total']}\n"
        f"db_tool_executions_total {_metrics['executions_total']}\n"
        f"db_tool_errors_total {_metrics['errors_total']}\n"
        f"db_tool_uptime_seconds {round(time.time() - _start_time, 1)}\n"
    )


@app.post("/query")
async def query(req: QueryRequest) -> dict[str, Any]:
    if not _is_read_only(req.sql):
        raise HTTPException(status_code=400, detail="Use /execute for non-SELECT statements.")
    _metrics["queries_total"] += 1
    try:
        with _get_conn() as conn:
            cursor = conn.execute(req.sql, req.params)
            rows = [dict(row) for row in cursor.fetchall()]
        return {"rows": rows, "count": len(rows)}
    except sqlite3.Error as e:
        _metrics["errors_total"] += 1
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/execute")
async def execute(req: ExecuteRequest) -> dict[str, Any]:
    _metrics["executions_total"] += 1
    try:
        with _get_conn() as conn:
            cursor = conn.execute(req.sql, req.params)
            conn.commit()
        return {"rows_affected": cursor.rowcount, "lastrowid": cursor.lastrowid}
    except sqlite3.Error as e:
        _metrics["errors_total"] += 1
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/tables")
async def list_tables() -> dict[str, Any]:
    with _get_conn() as conn:
        cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        tables = [row["name"] for row in cursor.fetchall()]
    return {"tables": tables}


if __name__ == "__main__":
    port = int(os.getenv("DB_TOOL_PORT", "8003"))
    uvicorn.run(app, host="0.0.0.0", port=port)
