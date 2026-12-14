"""Dubai Property AI Analyst: Streamlit front end.

Run locally:   streamlit run streamlit_app.py
"""
from __future__ import annotations

import streamlit as st

from analyst import db
from analyst.agent import ask
from analyst.charts import make_figure
from analyst.llm import LLMError, from_settings

st.set_page_config(page_title="Dubai Property AI Analyst", page_icon="🏙️", layout="wide")

SAMPLE_QUESTIONS = [
    "Which 10 communities have the highest average resale price per sqft?",
    "Which communities give the best rental yield?",
    "How did average resale price per sqft change each year from 2020 to 2026?",
    "Compare average annual rent for 1BR, 2BR and 3BR apartments in Dubai Marina",
    "Are homes within 5 minutes of a metro more expensive per sqft than those 15+ minutes away?",
    "How has the average mortgage rate changed by year?",
    "What are the cheapest communities to buy a 2BR apartment?",
    "Off-plan vs resale: average price per sqft by year",
]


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


def render_result(res):
    st.markdown(f"#### {res.question}")
    if res.error:
        st.warning(res.error)
        return

    st.write(res.answer)
    if res.unverified_numbers:
        st.error("⚠️ Check these numbers: they don't match the result table: "
                 + ", ".join(res.unverified_numbers))
    else:
        st.caption("✅ Every number in this answer was found in the result table.")

    fig = make_figure(res.data, res.chart)
    if fig is not None:
        st.plotly_chart(fig, width="stretch")

    with st.expander(f"Result table ({len(res.data):,} rows{', truncated' if res.truncated else ''})"):
        st.dataframe(res.data, width="stretch", hide_index=True)
        st.download_button("Download CSV", res.data.to_csv(index=False), "result.csv", "text/csv",
                           key=f"dl-{id(res)}")
    with st.expander("SQL the AI wrote"):
        st.code(res.sql, language="sql")
        if res.assumptions:
            st.caption(f"How the AI read the question: {res.assumptions}")
        fixes = [a for a in res.attempts if a["error"]]
        if fixes:
            st.caption(f"The AI fixed its own query {len(fixes)} time(s) after errors:")
            for a in fixes:
                st.caption(f"• {a['error']}")


# ---------- page ----------

st.title("🏙️ Dubai Property AI Analyst")
st.write("Ask a question about the Dubai property market in plain English. "
         "The AI writes the SQL, runs it on 87,000 listings (2020–2026), "
         "draws a chart and explains the result, and every number is checked against the data.")

with st.sidebar:
    st.subheader("Try a question")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, width="stretch"):
            st.session_state["pending"] = q
    st.divider()
    st.caption("Data: Kaggle 'Dubai Real Estate: Sales & Rentals (2020–2026)', cleaned into a star "
               "schema. Prices converted to AED at 3.6725 per USD. Rents are annual.")
    st.caption("Built by [Abu Suffiyan](https://sufsaura.github.io) · "
               "[Code](https://github.com/sufsaura/dubai-property-ai-analyst)")
    if st.button("Clear history"):
        st.session_state["history"] = []

st.session_state.setdefault("history", [])

typed = st.chat_input("e.g. Which communities have the best rental yield?")
question = typed or st.session_state.pop("pending", None)

if question:
    try:
        llm = get_llm()
    except LLMError as e:
        st.error(str(e))
        st.stop()
    with st.spinner("Writing SQL, running it and checking the numbers..."):
        try:
            result = ask(question, llm, get_connection())
        except LLMError as e:
            st.error(str(e))
            st.stop()
    st.session_state["history"].insert(0, result)

for i, res in enumerate(st.session_state["history"]):
    if i:
        st.divider()
    render_result(res)
