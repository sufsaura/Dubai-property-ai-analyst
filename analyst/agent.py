"""The analyst pipeline: question -> SQL -> result -> chart spec -> answer -> number check.

1. The AI reads the schema and writes one SQL query plus a chart suggestion (JSON).
2. The SQL is checked (sql_guard) and run on a read-only database.
3. If it fails, the error goes back to the AI to fix it (up to MAX_FIXES times).
4. The AI writes a short answer using ONLY the result table.
5. Every number in that answer is checked against the result table. Numbers that
   cannot be found are flagged, so a person knows exactly what to double-check.
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field

import pandas as pd

from . import db
from .llm import LLM
from .schema import EXAMPLES, SCHEMA
from .sql_guard import UnsafeSQLError, check_sql

MAX_FIXES = 2
ANSWER_ROWS = 40

SQL_SYSTEM = f"""You are a careful data analyst for the Dubai property market.
Write ONE SQLite SELECT query that answers the user's question using this database.

{SCHEMA}

Reply with JSON only, in this shape:
{{"sql": "<one SELECT query>",
  "chart": {{"type": "bar" | "line" | "scatter" | "table", "x": "<column>", "y": "<column>", "color": "<column or null>"}},
  "assumptions": "<one short sentence on how you read the question, or empty>"}}

If the question cannot be answered from this database, reply:
{{"sql": null, "message": "<short explanation of what the data does cover>"}}

Examples:
""" + "\n".join(
    json.dumps({"question": e["question"], "sql": e["sql"], "chart": e["chart"]}) for e in EXAMPLES
)

ANSWER_SYSTEM = """You explain query results to a busy property manager in Dubai.
Write 2 to 4 short sentences that answer the question directly.
Use ONLY numbers that appear in the result table. Do not estimate, extrapolate or add outside facts.
Format money as AED with thousands separators (e.g. AED 1,250,000). Mention if results were limited
(e.g. only communities with 30+ listings). Plain text, no markdown, no bullet points."""


@dataclass
class Result:
    question: str
    sql: str | None = None
    data: pd.DataFrame | None = None
    truncated: bool = False
    chart: dict = field(default_factory=dict)
    assumptions: str = ""
    answer: str = ""
    unverified_numbers: list[str] = field(default_factory=list)
    attempts: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.data is not None


def _parse_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def write_sql(question: str, llm: LLM, feedback: str = "") -> dict:
    prompt = f"Question: {question}"
    if feedback:
        prompt += f"\n\nYour previous attempt failed. Fix it.\n{feedback}"
    return _parse_json(llm.complete(SQL_SYSTEM, prompt, json_mode=True))


def ask(question: str, llm: LLM, con: sqlite3.Connection | None = None) -> Result:
    res = Result(question=question.strip())
    if not res.question:
        res.error = "Please type a question."
        return res
    con = con or db.connect()

    feedback = ""
    for attempt in range(MAX_FIXES + 1):
        try:
            plan = write_sql(res.question, llm, feedback)
        except (json.JSONDecodeError, ValueError) as e:
            feedback = f"Your reply was not valid JSON ({e}). Reply with the JSON object only."
            res.attempts.append({"sql": None, "error": "invalid JSON from the AI"})
            continue

        if not plan.get("sql"):
            res.error = plan.get("message") or "That question can't be answered from this dataset."
            return res

        sql = plan["sql"]
        try:
            sql = check_sql(sql)
            data, truncated = db.run_query(sql, con)
        except (UnsafeSQLError, sqlite3.Error, TimeoutError) as e:
            res.attempts.append({"sql": sql, "error": str(e)})
            feedback = f"SQL:\n{sql}\nError: {e}"
            continue

        res.attempts.append({"sql": sql, "error": None})
        res.sql, res.data, res.truncated = sql, data, truncated
        res.chart = plan.get("chart") or {}
        res.assumptions = plan.get("assumptions") or ""
        break
    else:
        res.error = "The AI could not write a working query for this question. Try rephrasing it."
        return res

    if res.data.empty:
        res.answer = "The query ran but returned no rows, so there is no data matching this question."
        return res

    res.answer = explain(res, llm)
    res.unverified_numbers = check_numbers(res.answer, res.data, res.sql)
    return res


def explain(res: Result, llm: LLM) -> str:
    table = res.data.head(ANSWER_ROWS).to_csv(index=False)
    note = f"(showing first {ANSWER_ROWS} of {len(res.data)} rows)" if len(res.data) > ANSWER_ROWS else ""
    prompt = (f"Question: {res.question}\n\nSQL used:\n{res.sql}\n\n"
              f"Result table {note}:\n{table}")
    return llm.complete(ANSWER_SYSTEM, prompt).strip()


# ---------- number check ----------

_NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def _numbers_in_text(text: str) -> list[tuple[str, float]]:
    out = []
    for m in _NUM.finditer(text):
        raw = m.group(0)
        try:
            out.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            pass
    return out


def check_numbers(answer: str, data: pd.DataFrame, sql: str = "") -> list[str]:
    """Return numbers from the answer that do not match any value in the result table.

    A number matches if it equals a table value after rounding to the same number
    of decimals (so 1,234,567 matches 1234567.4 and 6.4 matches 6.43).
    Whole numbers 0-10 (like "top 10") and years 2000-2030 are skipped; decimals such
    as 6.4% are always checked. The row count of the table is accepted too, and so are
    numbers written in the SQL itself (filters like "at least 30 listings").
    """
    values = []
    for col in data.columns:
        numeric = pd.to_numeric(data[col], errors="coerce").dropna()
        values.extend(numeric.tolist())
        if data[col].dtype == object:  # numbers inside text, e.g. '2023' in '2023-05'
            for v in data[col].dropna().astype(str).head(500):
                values.extend(n for _, n in _numbers_in_text(v))
    values.append(float(len(data)))
    values.extend(n for _, n in _numbers_in_text(sql or ""))

    unverified = []
    for raw, num in _numbers_in_text(answer):
        whole = "." not in raw
        if whole and (0 <= num <= 10 or 2000 <= num <= 2030):
            continue  # small counts ("top 10") and years are not checked
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        if not any(abs(abs(v) - abs(num)) <= tol for v in values):
            unverified.append(raw)
    return unverified
