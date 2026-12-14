"""Read-only access to the Dubai property database.

Safety has three layers, so a bad or malicious AI answer cannot change data:
1. The connection is opened read-only (SQLite `mode=ro`).
2. An authorizer callback rejects anything that is not a read
   (INSERT, UPDATE, DELETE, CREATE, DROP, ATTACH, PRAGMA writes ...).
3. `sql_guard.check_sql` rejects non-SELECT text before it is even run.
Every query also gets a row cap and a time limit.
"""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "dubai.db"

MAX_ROWS = 5000
TIME_LIMIT_S = 10

_ALLOWED_ACTIONS = {
    sqlite3.SQLITE_SELECT,
    sqlite3.SQLITE_READ,
    sqlite3.SQLITE_FUNCTION,
    sqlite3.SQLITE_RECURSIVE,
}


def ensure_db(db_path: Path = DB_PATH) -> Path:
    """Build the database from the CSVs the first time the app runs."""
    if not db_path.exists():
        from scripts.build_db import build  # local import: only needed once

        build(db_path)
    return db_path


def _authorizer(action, arg1, arg2, db_name, trigger):
    if action in _ALLOWED_ACTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and arg1 in {"table_info", "table_xinfo"}:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    ensure_db(db_path)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
    con.set_authorizer(_authorizer)
    return con


def run_query(sql: str, con: sqlite3.Connection | None = None,
              max_rows: int = MAX_ROWS) -> tuple[pd.DataFrame, bool]:
    """Run a SELECT and return (dataframe, truncated?)."""
    own = con is None
    con = con or connect()
    deadline = time.monotonic() + TIME_LIMIT_S

    def _progress():
        return 1 if time.monotonic() > deadline else 0  # non-zero aborts the query

    con.set_progress_handler(_progress, 10_000)
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description or []]
        rows = cur.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as e:
        if "interrupted" in str(e):
            raise TimeoutError(f"Query took longer than {TIME_LIMIT_S} seconds") from e
        raise
    finally:
        con.set_progress_handler(None, 0)
        if own:
            con.close()
    truncated = len(rows) > max_rows
    return pd.DataFrame(rows[:max_rows], columns=cols), truncated
