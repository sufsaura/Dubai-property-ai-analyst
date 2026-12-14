"""Checks on the SQL the AI writes, before it touches the database."""
from __future__ import annotations

import re

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|"
    r"reindex|analyze|begin|commit|rollback|savepoint|release)\b",
    re.IGNORECASE,
)


class UnsafeSQLError(ValueError):
    """The AI produced SQL that is not a single read-only query."""


def _strip_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    return sql


def clean_sql(sql: str) -> str:
    """Remove markdown fences and a trailing semicolon."""
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    return sql.rstrip(";").strip()


def check_sql(sql: str) -> str:
    """Return the cleaned SQL, or raise UnsafeSQLError."""
    sql = clean_sql(sql)
    if not sql:
        raise UnsafeSQLError("Empty query")
    bare = _strip_comments_and_strings(sql)
    if ";" in bare:
        raise UnsafeSQLError("Only one statement is allowed")
    if not re.match(r"^\s*(select|with)\b", bare, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed")
    bad = FORBIDDEN.search(bare)
    if bad:
        raise UnsafeSQLError(f"Keyword not allowed: {bad.group(0).upper()}")
    return sql
