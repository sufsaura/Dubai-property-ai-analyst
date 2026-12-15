# 🏙️ Dubai Property AI Analyst

**Ask a question about the Dubai property market in plain English. An AI writes the SQL, runs it on 87,000 listings, draws a chart, explains the answer, and every number in the answer is checked against the data.**

> 🔗 **Live demo:** _coming soon_ · 🎥 **60-second demo video:** _coming soon_

![An answer with its verification receipt](docs/answer-demo.png)
<sub>Layout preview, rendered with a scripted AI for the screenshot. The figures shown match the data (see Verification).</sub>

Example questions:
- *Which communities give the best rental yield?*
- *How did average resale price per sqft change each year from 2020 to 2026?*
- *Are homes within 5 minutes of a metro more expensive per sqft than those 15+ minutes away?*

---

## Why I built it

In most companies, managers wait for an analyst to write a query every time they have a question. This app answers routine questions in seconds, but it is built the way an analyst should work with AI: **the AI drafts, and the result is verified before anyone trusts it.**

## How it works

```
Question ──► AI writes SQL ──► Safety check ──► Run on read-only SQLite ──► Result table
                 ▲                                    │ error?
                 └──────── error sent back to AI ◄────┘ (up to 2 self-fixes)

Result table ──► AI writes a 2–4 sentence answer (using only the table)
             ──► Number check: every number in the answer must exist in the table
             ──► Chart (Plotly) + table + the SQL, all shown to the user
```

1. **Schema prompt**: the AI gets a description of every table, column, unit and business rule (for example, how rental yield is calculated and that rents are annual). Good text-to-SQL depends more on this than on the model.
2. **Safety**: three layers stop a bad query from changing data: a SELECT-only check, a read-only database connection, and a SQLite authorizer that blocks every write. Queries are capped at 5,000 rows and 10 seconds.
3. **Self-correction**: if the SQL fails, the error message goes back to the AI to fix it.
4. **Grounded answer**: the explanation is written only from the result table.
5. **Number check**: every number in the answer is matched against the table. Anything that doesn't match is flagged in red for a human to check.
6. **Transparency**: every answer comes with a four-step receipt (SQL written, query run, answer written, numbers checked) with the real time each step took, plus the SQL, the full result table (downloadable) and how the AI read the question.

## Version 2 (in progress): Price my property

An owner enters sell or rent out, community, property type and size. The app shows an estimated **range**, the similar listings behind it, and how sure it is. No AI writes any number on this page.

- **Model:** scikit-learn gradient boosting (`HistGradientBoostingRegressor`), one model for sale prices and one for annual rents. Features: community, property type, bedrooms, log of size, and months since Jan 2020 (prices moved a lot over the period). It predicts price per sqft (log scale), then multiplies by size.
- **Test:** 80% of listings train the model; the other 20% are held back (fixed seed 42) and used only to measure the error.
- **Comparables:** same community and type, size within ±20% (±35% if fewer than 5), last 24 months when there are enough; estimate = median AED/sqft × size.
- **Range:** model estimate × the 10th to 90th percentile of (actual ÷ predicted) on the held-back listings, so 80% of unseen listings fell inside it.

| Measured on held-back listings | Sale price | Annual rent |
|---|---|---|
| Listings trained on / tested on | 40,000 / 10,000 | 20,000 / 5,000 |
| Median error | **10.0%** | **12.8%** |
| Mean error (MAPE) | 12.0% | 15.0% |
| Within ±10% | 49.7% | 39.5% |
| Within ±20% | 82.3% | 70.9% |
| Range shown (80% of test listings) | −17% to +22% | −20% to +30% |
| Baseline: average AED/sqft of community and type | 19.6% | 17.8% |
| Stricter check: train before May 2025, test May 2025 to Apr 2026 | 10.0% | 13.1% |

Reproduce with `python -m advisor.price_model` (writes `models/price_model_metrics.json`). Most of the gain over the baseline comes from the listing date: without it the model's median error is about 20% (sale) and 18% (rent), no better than the baseline. Similar listings in the same community still vary by about ±27% in price per sqft, which is why the estimate is a range, not a single number.

## Speed

- The model's "thinking" is turned down for SQL writing, which cuts response time without hurting simple queries.
- The chart and table are ready as soon as the query runs; the explanation streams in word by word.
- Repeat questions reuse the AI's earlier SQL and answer, and re-run the query on the data, so they return instantly.
- If a free Gemini model is busy or out of quota, the next model is tried automatically.

## Verification

`tests/test_verified_answers.py` recomputes the key answers (row counts, top communities by price per sqft, rental yield by community, yearly price trend, metro distance bands) **independently in pandas from the raw CSV** and checks they match the SQL exactly. `tests/test_pipeline.py` tests the safety checks, the self-correction loop and the number check with a scripted fake AI, so the tests run without an API key.

```bash
pytest -q        # 53 tests (29 from version 1, 24 for the price model)
```

## Data

[Dubai Real Estate: Sales & Rentals (2020–2026)](https://www.kaggle.com/datasets/sergionefedov/dubai-real-estate-sales-and-rentals-20202026) on Kaggle: 50,000 resale, 25,000 rental and 12,000 off-plan listings, plus monthly area price indices and metro stations. I cleaned it into a star schema in my earlier project, [Dubai Real Estate Market Analysis](https://github.com/sufsaura/dubai-real-estate-market-analysis). Prices are converted from USD to AED at the fixed peg of 3.6725. Rents are annual.

## Run it yourself

```bash
git clone https://github.com/sufsaura/dubai-property-ai-analyst.git
cd dubai-property-ai-analyst
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then paste your API key
python -m streamlit run streamlit_app.py
```

A free Gemini API key comes from [Google AI Studio](https://aistudio.google.com/app/apikey). Groq and OpenAI also work: set `LLM_PROVIDER`, the key and the model id in `secrets.toml`. The database (`data/dubai.db`) is built from the CSVs automatically on first run.

## Project structure

```
streamlit_app.py        # the web app
analyst/schema.py       # table descriptions and business rules the AI reads
analyst/agent.py        # question → SQL → result → answer → number check
analyst/sql_guard.py    # SELECT-only check
analyst/db.py           # read-only SQLite connection, row and time limits
analyst/llm.py          # Gemini / Groq / OpenAI wrappers
analyst/charts.py       # picks and draws the chart
analyst/ui.py           # page styling and the verification receipt
scripts/build_db.py     # builds the SQLite database from the CSVs
advisor/price_model.py  # v2: gradient-boosting price model, 80/20 split, measured error
advisor/comparables.py  # v2: finds similar listings, median AED/sqft x size
advisor/valuation.py    # v2: puts model and comparables side by side, input checks, confidence
advisor/price_page.py   # v2: the Price my property page
models/                 # v2: saved test error of the price model
tests/                  # safety, pipeline and verified-answer tests
```

## Limitations

- The data is a Kaggle dataset of listings, not official Dubai Land Department transactions, so it shows asking prices and rents, not completed deals.
- SQLite has no median, so "typical" prices are averages, which luxury outliers can pull up.
- The AI can still misread a question. That is why the SQL and table are always visible and the numbers are checked.

## How I built it

I designed the workflow and the business rules, and built it with AI coding assistance. Then I verified the outputs myself against independent pandas calculations (see Verification). That is the same way I work as an analyst: use AI for speed, and check every number before it reaches a report.

---

**Abu Suffiyan**, AI-driven Data Analyst in Dubai · [Portfolio](https://sufsaura.github.io) · [LinkedIn](https://linkedin.com/in/abu-sufiyan0521) · abusuffiyan0521@gmail.com
