"""Tests that run without an API key, using a fake AI that returns scripted replies."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyst import db  # noqa: E402
from analyst.agent import ask, check_numbers  # noqa: E402
from analyst.charts import pick_chart  # noqa: E402
from analyst.sql_guard import UnsafeSQLError, check_sql  # noqa: E402


class FakeLLM:
    """Returns the scripted replies in order: SQL plans (JSON) and answers (text)."""
    name = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete(self, system, user, json_mode=False):
        self.prompts.append(user)
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def con():
    return db.connect()


# ---------- SQL guard ----------

@pytest.mark.parametrize("sql", [
    "SELECT 1", "select * from listings limit 5;", "WITH x AS (SELECT 1) SELECT * FROM x",
    "```sql\nSELECT community FROM listings\n```",
    "SELECT 'drop table' AS note",  # forbidden word inside a string is fine
])
def test_guard_allows_reads(sql):
    assert check_sql(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM listings", "DROP TABLE listings", "SELECT 1; DROP TABLE listings",
    "UPDATE listings SET price_aed = 0", "ATTACH DATABASE 'x.db' AS x", "PRAGMA writable_schema=1", "",
])
def test_guard_blocks_writes(sql):
    with pytest.raises(UnsafeSQLError):
        check_sql(sql)


def test_database_is_read_only(con):
    with pytest.raises(Exception):
        con.execute("DELETE FROM listings")


def test_row_cap(con):
    df, truncated = db.run_query("SELECT * FROM listings", con, max_rows=100)
    assert len(df) == 100 and truncated


# ---------- pipeline ----------

def test_ask_happy_path(con):
    plan = {"sql": "SELECT listing_type, COUNT(*) AS listings FROM listings GROUP BY listing_type "
                   "ORDER BY listings DESC",
            "chart": {"type": "bar", "x": "listing_type", "y": "listings"}, "assumptions": ""}
    llm = FakeLLM([json.dumps(plan), "There are 50,000 resale, 25,000 rental and 12,000 off-plan listings."])
    res = ask("How many listings of each type?", llm, con)
    assert res.ok
    assert res.data["listings"].tolist() == [50000, 25000, 12000]
    assert res.unverified_numbers == []


def test_ask_fixes_broken_sql(con):
    bad = {"sql": "SELECT nope FROM listings", "chart": {}}
    good = {"sql": "SELECT COUNT(*) AS n FROM listings", "chart": {"type": "table"}}
    llm = FakeLLM([json.dumps(bad), json.dumps(good), "There are 87,000 listings."])
    res = ask("How many listings?", llm, con)
    assert res.ok and res.data.iloc[0, 0] == 87000
    assert res.attempts[0]["error"] and "no such column" in res.attempts[0]["error"]
    assert "no such column" in llm.prompts[1]  # the error was sent back to the AI


def test_ask_rejects_unsafe_sql(con):
    evil = {"sql": "DROP TABLE listings"}
    llm = FakeLLM([json.dumps(evil)] * 3)
    res = ask("delete everything", llm, con)
    assert not res.ok
    assert db.run_query("SELECT COUNT(*) FROM listings", con)[0].iloc[0, 0] == 87000


def test_ask_out_of_scope(con):
    llm = FakeLLM([json.dumps({"sql": None, "message": "The data covers Dubai only."})])
    res = ask("What is the weather in Paris?", llm, con)
    assert not res.ok and "Dubai" in res.error


# ---------- number check ----------

def test_number_check_flags_made_up_numbers():
    df = pd.DataFrame({"community": ["A", "B"], "avg_price_aed": [1234567.4, 980000.0]})
    assert check_numbers("A averages AED 1,234,567 and B AED 980,000.", df) == []
    assert check_numbers("A averages AED 1,500,000.", df) == ["1,500,000"]


def test_number_check_accepts_numbers_from_the_sql():
    df = pd.DataFrame({"community": ["A"], "yield_pct": [10.9]})
    sql = "SELECT ... HAVING COUNT(*) >= 30"
    answer = "A has the best yield at 10.9%, among communities with at least 30 listings."
    assert check_numbers(answer, df, sql) == []
    assert check_numbers(answer, df) == ["30"]


def test_number_check_rounding():
    df = pd.DataFrame({"year": ["2023"], "rate": [6.43]})
    assert check_numbers("In 2023 the rate was 6.4%.", df) == []
    assert check_numbers("In 2023 the rate was 7.1%.", df) == ["7.1"]


# ---------- charts ----------

def test_chart_uses_valid_suggestion():
    df = pd.DataFrame({"community": ["A", "B"], "v": [1, 2]})
    assert pick_chart(df, {"type": "bar", "x": "community", "y": "v"})["type"] == "bar"


def test_chart_falls_back_when_suggestion_is_wrong():
    df = pd.DataFrame({"year": ["2020", "2021"], "v": [1, 2]})
    chart = pick_chart(df, {"type": "bar", "x": "nope", "y": "v"})
    assert chart == {"type": "line", "x": "year", "y": "v", "color": None}


# ---------- streaming ----------

class StreamingFake(FakeLLM):
    def stream(self, system, user):
        self.prompts.append(user)
        for word in self.replies.pop(0).split(" "):
            yield word + " "


def test_answer_stream_fills_result_and_checks_numbers(con):
    from analyst.agent import answer_stream, plan_and_run
    plan = {"sql": "SELECT COUNT(*) AS listings FROM listings", "chart": {"type": "table"}}
    llm = StreamingFake([json.dumps(plan), "There are 87,000 listings, not 90,000."])
    res = plan_and_run("How many listings?", llm, con)
    pieces = list(answer_stream(res, llm))
    assert len(pieces) > 1  # it really streamed
    assert res.answer == "There are 87,000 listings, not 90,000."
    assert res.unverified_numbers == ["90,000"] and res.numbers_checked == 2
    assert {"sql_ai", "query", "answer_ai", "total"} <= set(res.timings)
