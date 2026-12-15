"""Dubai Property AI Analyst: Streamlit front end.

Run locally:   python -m streamlit run streamlit_app.py
"""
from __future__ import annotations

import copy
import datetime as dt
import re

import streamlit as st

from analyst import db, ui
from analyst.agent import answer_stream, finish, plan_and_run
from analyst.charts import make_figure
from analyst.llm import LLMError, from_settings
from advisor import price_page

CODE_URL = "https://github.com/sufsaura/Dubai-property-ai-analyst"
AUTHOR_URL = "https://sufsaura.github.io"

STARTERS = [
    "Which communities give the best rental yield?",
    "Which 10 communities have the highest resale price per sqft?",
    "How did resale price per sqft change each year from 2020 to 2026?",
    "Cheapest communities to buy a 2BR apartment",
    "Annual rent for 1BR, 2BR and 3BR in Dubai Marina",
    "Are homes within 5 minutes of a metro more expensive per sqft?",
    "Off-plan vs resale price per sqft by year",
    "How has the average mortgage rate changed by year?",
]

st.set_page_config(page_title="Dubai Property AI Analyst", page_icon="🏙️", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown(ui.CSS, unsafe_allow_html=True)


# ---------- shared resources ----------

@st.cache_resource
def get_connection():
    return db.connect()


@st.cache_resource
def get_llm():
    try:
        settings = dict(st.secrets)
    except Exception:  # no secrets.toml
        settings = {}
    return from_settings(settings)


@st.cache_resource
def answer_cache() -> dict:
    """Questions already answered on this server: repeat questions are instant."""
    return {}


def _month(ym: str) -> str:
    return dt.date(int(ym[:4]), int(ym[5:7]), 1).strftime("%b %Y")


@st.cache_data
def dataset_stats() -> dict:
    df, _ = db.run_query("""
        SELECT COUNT(*) AS listings,
               SUM(listing_type='secondary_sale') AS sales,
               SUM(listing_type='rental') AS rentals,
               SUM(listing_type='off_plan') AS offplan,
               COUNT(DISTINCT community) AS communities,
               MIN(listed_month) AS first_month, MAX(listed_month) AS last_month
        FROM listings""", get_connection())
    r = df.iloc[0]
    return {"listings": int(r.listings), "sales": int(r.sales), "rentals": int(r.rentals),
            "offplan": int(r.offplan), "communities": int(r.communities),
            "first": _month(r.first_month), "last": _month(r.last_month)}


def _key(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


# ---------- rendering ----------

def render_tabs(res, idx: int):
    fig = make_figure(res.data, res.chart)
    names = (["Chart"] if fig is not None else []) + ["Data", "SQL"]
    tabs = st.tabs(names)
    i = 0
    if fig is not None:
        with tabs[0]:
            st.plotly_chart(fig, width="stretch", key=f"fig-{idx}", config={"displayModeBar": False})
        i = 1
    with tabs[i]:
        note = " (first 5,000 shown)" if res.truncated else ""
        st.caption(f"{len(res.data):,} rows{note}. This is exactly what the answer was based on.")
        st.dataframe(res.data, width="stretch", hide_index=True)
        st.download_button("Download as CSV", res.data.to_csv(index=False), "dubai_result.csv",
                           "text/csv", key=f"dl-{idx}")
    with tabs[i + 1]:
        st.code(res.sql, language="sql")
        fixes = [a for a in res.attempts if a.get("error")]
        if fixes:
            st.caption("Before this query worked, the AI fixed these errors itself:")
            for a in fixes:
                st.caption(f"• {a['error']}")


def render_result(res, idx: int):
    st.markdown(f'<div class="q">{ui.escape(res.question)}</div>', unsafe_allow_html=True)
    if res.error:
        st.info(res.error)
        return
    st.markdown(ui.answer_html(res.answer), unsafe_allow_html=True)
    if res.assumptions:
        st.markdown(f'<p class="assume">Read as: {ui.escape(res.assumptions)}</p>', unsafe_allow_html=True)
    if res.unverified_numbers:
        st.markdown(f'<div class="flag">Check before using: {ui.escape(", ".join(res.unverified_numbers))} '
                    f"could not be found in the result table.</div>", unsafe_allow_html=True)
    st.markdown(ui.receipt(res), unsafe_allow_html=True)
    st.markdown(ui.total_line(res), unsafe_allow_html=True)
    if not res.data.empty:
        render_tabs(res, idx)


def run_question(question: str):
    """Plan + run, then stream the answer so the first words appear quickly."""
    cache = answer_cache()
    key = _key(question)
    con = get_connection()

    if key in cache:  # re-run the stored SQL so the numbers always come from the data
        saved = cache[key]
        res = copy.copy(saved["result"])
        res.data, res.truncated = db.run_query(res.sql, con)
        res.cached = True
        res.timings = {}
        finish(res, saved["answer"], 0.0)
        return res

    try:
        llm = get_llm()
    except LLMError as e:
        st.error(str(e))
        return None

    st.markdown(f'<div class="q">{ui.escape(question)}</div>', unsafe_allow_html=True)
    with st.status("Writing the SQL and running it…", expanded=False) as status:
        try:
            res = plan_and_run(question, llm, con)
        except LLMError as e:
            status.update(label="Couldn't reach the AI", state="error")
            st.error(str(e))
            return None
        status.update(label="Query done. Writing the answer…" if res.ok else "Stopped",
                      state="complete" if res.ok else "error")
    if not res.ok or res.data.empty:
        return res

    try:
        st.write_stream(answer_stream(res, llm))
    except LLMError as e:
        st.error(str(e))
        return None
    cache[key] = {"result": copy.copy(res), "answer": res.answer}
    return res


# ---------- page ----------

st.markdown(ui.header(CODE_URL, AUTHOR_URL), unsafe_allow_html=True)
st.markdown(ui.dataset_line(dataset_stats()), unsafe_allow_html=True)

with st.sidebar:
    st.markdown(ui.sidebar_html(AUTHOR_URL, CODE_URL), unsafe_allow_html=True)
    if st.button("Clear answers"):
        st.session_state["history"] = []


def _pick():
    choice = st.session_state.get("starter")
    if choice:
        st.session_state["pending"] = choice
    st.session_state["starter"] = None


def ask_the_data_page():
    """Version 1: ask a question, the AI writes SQL, every number is checked."""
    st.session_state.setdefault("history", [])
    st.pills("Try a question", STARTERS, key="starter", on_change=_pick, label_visibility="collapsed")

    typed = st.chat_input("Ask about Dubai prices, rents or yields…")
    question = typed or st.session_state.pop("pending", None)

    if question:
        result = run_question(question)
        if result is not None:
            st.session_state["history"].insert(0, result)
            st.rerun()  # redraw with the finished answer, receipt and chart in place

    history = st.session_state["history"]
    if not history:
        st.caption("Pick a question above or type your own below. Answers take a few seconds.")
    for i, res in enumerate(history):
        if i == 0:
            render_result(res, i)
        else:
            with st.expander(res.question):
                render_result(res, i)


VIEWS = ["Price my property", "Ask the data"]
view = st.segmented_control("Mode", VIEWS, default=VIEWS[0], key="view",
                            label_visibility="collapsed") or VIEWS[0]
if view == "Price my property":
    price_page.render(get_connection())
else:
    ask_the_data_page()
