"""Small helpers shared by all pipeline stages (DuckDB connection, JSON reports, logging)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb

from common.config import INTERIM, REPORTS


def log(msg: str) -> None:
    """Print a timestamped progress line (flushed so it shows up during long runs)."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def connect(db_name: str, memory_gb: int = 5) -> duckdb.DuckDBPyConnection:
    """Open a disk-backed DuckDB database under ``data/interim`` with bounded memory.

    The machine has limited RAM, so DuckDB spills to ``data/interim/tmp`` instead of
    growing past ``memory_gb``.
    """
    INTERIM.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(INTERIM / db_name))
    con.execute(f"SET memory_limit='{memory_gb}GB'")
    con.execute(f"SET temp_directory='{INTERIM / 'tmp'}'")
    return con


def one(con: duckdb.DuckDBPyConnection, sql: str) -> dict:
    """Run a query that returns one row and give it back as a ``{column: value}`` dict."""
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return dict(zip(cols, cur.fetchone()))


def save_report(name: str, data: dict) -> Path:
    """Write ``data`` as pretty JSON to ``reports/<name>.json`` and return the path."""
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n")
    return path
