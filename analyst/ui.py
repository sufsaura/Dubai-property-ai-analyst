"""Page styling and small HTML pieces for the Streamlit app.

Design notes
- One typeface (IBM Plex Sans): an engineered, data-friendly face with tabular figures.
- Palette: ink navy text, Gulf teal for actions, green/amber only for verification status.
- The one bold element is the "verification receipt" under every answer: the real
  steps the app took, in order, with the time each took and the number-check result.
"""
from __future__ import annotations

from html import escape

INK = "#0E2238"
TEAL = "#0F7C8C"
LINE = "#D9E1E8"
SURFACE = "#F2F5F8"
OK = "#1F8A5B"
WARN = "#B7791F"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

.stApp, .stApp p, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp label,
.stApp button, .stApp textarea, .stApp input {{
  font-family: 'IBM Plex Sans', system-ui, sans-serif;
}}
/* keep Streamlit's icon font for its icons */
.stApp [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.block-container {{ max-width: 1040px; padding-top: 3.6rem; }}
[data-testid="stBottomBlockContainer"] {{ max-width: 1040px; }}

/* header */
.app-head {{ display:flex; justify-content:space-between; align-items:flex-end; gap:1rem;
  border-bottom: 2px solid {INK}; padding-bottom: .9rem; margin-bottom: 1.1rem; }}
.app-head h1 {{ font-size: 2.1rem; line-height: 1.1; font-weight: 700; letter-spacing: -0.02em;
  color: {INK}; margin: 0; padding: 0; }}
.app-head p {{ margin: .35rem 0 0; color: #45556A; font-size: 1rem; max-width: 62ch; }}
.app-head .links a {{ color: {TEAL}; text-decoration: none; font-weight: 500; margin-left: 1rem;
  font-size: .92rem; }}
.app-head .links a:hover, .app-head .links a:focus-visible {{ text-decoration: underline; }}
.stApp p.dataset {{ color: #45556A; font-size: .9rem; margin: 0 0 1.2rem; font-variant-numeric: tabular-nums; }}
.stApp p.dataset b {{ color: {INK}; font-weight: 600; }}

/* result */
.stApp .q {{ font-size: 1.45rem; font-weight: 600; letter-spacing: -0.01em; color: {INK};
  margin: 1.6rem 0 .5rem; line-height: 1.25; }}
.stApp p.answer {{ font-size: 1.08rem; line-height: 1.65; color: {INK}; max-width: 72ch; margin: 0 0 1rem; }}
.stApp p.answer strong {{ font-weight: 600; }}
.stApp p.assume {{ color: #5B6B7F; font-size: .88rem; margin: -.4rem 0 1rem; }}

/* verification receipt: the real sequence of steps */
.receipt {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); border: 1px solid {LINE};
  border-radius: 6px; overflow: hidden; margin: .2rem 0 1.1rem; background: #fff; }}
.receipt .step {{ padding: .7rem .85rem; border-right: 1px solid {LINE}; }}
.receipt .step:last-child {{ border-right: none; }}
.receipt .n {{ display:inline-flex; width:1.35rem; height:1.35rem; border-radius:50%;
  background:{SURFACE}; color:{INK}; font-size:.75rem; font-weight:600; align-items:center;
  justify-content:center; margin-right:.4rem; }}
.receipt .t {{ font-weight: 600; font-size: .9rem; color: {INK}; }}
.receipt .d {{ color: #5B6B7F; font-size: .82rem; margin-top: .25rem; line-height: 1.35;
  font-variant-numeric: tabular-nums; }}
.receipt .ok {{ background: #EEF8F2; }}
.receipt .ok .n {{ background: {OK}; color: #fff; }}
.receipt .warn {{ background: #FDF6EA; }}
.receipt .warn .n {{ background: {WARN}; color: #fff; }}
.stApp p.total {{ font-size: .88rem; color: #45556A; margin: -.6rem 0 1rem; font-variant-numeric: tabular-nums; }}
.stApp p.total b {{ color: {INK}; }}
.flag {{ border-left: 3px solid {WARN}; background: #FDF6EA; padding: .6rem .8rem; border-radius: 0 6px 6px 0;
  color: #6B4A12; font-size: .92rem; margin: 0 0 1rem; }}

/* sidebar */
section[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.side h3 {{ font-size: 1rem; font-weight: 600; margin: .2rem 0 .5rem; color: {INK}; }}
.side ol {{ padding-left: 1.1rem; margin: 0 0 1rem; }}
.side li {{ margin-bottom: .45rem; font-size: .9rem; line-height: 1.45; color: #2C3D52; }}
.side p {{ font-size: .88rem; color: #45556A; line-height: 1.5; }}
.side a {{ color: {TEAL}; }}

@media (max-width: 760px) {{
  .app-head {{ flex-direction: column; align-items: flex-start; }}
  .app-head .links a {{ margin: 0 1rem 0 0; }}
  .receipt {{ grid-template-columns: 1fr 1fr; }}
  .receipt .step:nth-child(2) {{ border-right: none; }}
  .receipt .step:nth-child(-n+2) {{ border-bottom: 1px solid {LINE}; }}
}}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def header(code_url: str, author_url: str) -> str:
    return f"""
<div class="app-head">
  <div>
    <h1>Dubai Property AI Analyst</h1>
    <p>Ask about prices, rents and yields in plain English. The AI writes the SQL, runs it,
    and every number in its answer is checked against the data before you see it.</p>
  </div>
  <div class="links"><a href="{escape(code_url)}" target="_blank">How it's built</a>
  <a href="{escape(author_url)}" target="_blank">About me</a></div>
</div>"""


def dataset_line(stats: dict) -> str:
    return (f'<p class="dataset">Data: <b>{stats["listings"]:,}</b> listings '
            f'(<b>{stats["sales"]:,}</b> resale, <b>{stats["rentals"]:,}</b> rentals, '
            f'<b>{stats["offplan"]:,}</b> off-plan) across <b>{stats["communities"]}</b> communities, '
            f'{stats["first"]} to {stats["last"]}. Prices in AED; rents are annual.</p>')


def _fmt_s(seconds: float) -> str:
    if seconds < 0.001:
        return "under 1 ms"
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.1f} s"


def receipt(res) -> str:
    """The four real steps, in order, with their own timings."""
    t = res.timings or {}
    fixes = sum(1 for a in res.attempts if a.get("error"))
    numbers_total = res.numbers_checked
    bad = len(res.unverified_numbers)
    fix_note = f", fixed itself {fixes}×" if fixes else ""
    if res.cached:
        sql_d, ans_d = "Reused (asked before)", "Reused (asked before)"
    else:
        sql_d = f"{_fmt_s(t.get('sql_ai', 0))}{fix_note}"
        ans_d = _fmt_s(t.get("answer_ai", 0))
    check_cls = "ok" if bad == 0 else "warn"
    check_d = (f"All {numbers_total} numbers match the data" if bad == 0 and numbers_total
               else "No figures to check" if numbers_total == 0
               else f"{bad} of {numbers_total} need a look")
    rows = len(res.data) if res.data is not None else 0
    steps = [
        ("", "AI wrote the SQL", sql_d),
        ("", "Ran on the database", f"{_fmt_s(t.get('query', 0))}, {rows:,} rows back"),
        ("", "AI explained the result", ans_d),
        (check_cls, "Numbers checked", check_d),
    ]
    html = "".join(
        f'<div class="step {cls}"><span class="n">{i}</span><span class="t">{escape(title)}</span>'
        f'<div class="d">{escape(detail)}</div></div>'
        for i, (cls, title, detail) in enumerate(steps, 1))
    return f'<div class="receipt" role="list" aria-label="How this answer was produced">{html}</div>'


def total_line(res) -> str:
    if res.cached:
        return '<p class="total">Answered instantly from earlier work. The query was re-run on the data.</p>'
    total = (res.timings or {}).get("total", 0)
    model = escape(res.model) if res.model else "the AI"
    return f'<p class="total">Answered in <b>{_fmt_s(total)}</b> by {model}.</p>'


def answer_html(text: str) -> str:
    """Bold the first sentence: it is the direct answer; the rest is detail."""
    text = escape(text.strip())
    for end in (". ", "! ", "? "):
        i = text.find(end)
        if 0 < i < 260:
            return f'<p class="answer"><strong>{text[:i + 1]}</strong> {text[i + 2:]}</p>'
    return f'<p class="answer">{text}</p>'


def sidebar_html(author_url: str, code_url: str) -> str:
    return f"""
<div class="side">
<h3>How it works</h3>
<ol>
<li>The AI reads a description of the database and its business rules, then writes one SQL query.</li>
<li>The query is checked (read-only, SELECT only) and run on SQLite. If it fails, the error goes
back to the AI to fix, up to twice.</li>
<li>The AI explains the result in plain English, using only the result table.</li>
<li>Every number in that explanation is matched against the table. Anything that doesn't
match is flagged for a person to check.</li>
</ol>
<h3>The data</h3>
<p>Kaggle's "Dubai Real Estate: Sales &amp; Rentals (2020–2026)": asking prices and rents from
listings, not completed sales. Converted to AED at the fixed peg of 3.6725 per USD.</p>
<h3>Built by</h3>
<p><a href="{escape(author_url)}" target="_blank">Abu Suffiyan</a>, data analyst in Dubai.
I use AI to work faster and check every number.
<a href="{escape(code_url)}" target="_blank">Code and tests on GitHub</a>.</p>
</div>"""
