"""Hand-checked answers: each SQL query is recomputed independently in pandas from the raw CSV.

These are the queries the AI is expected to write for the sample questions. If the
SQL and pandas disagree, the test fails, which is how I verify the numbers the
app shows before trusting them.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analyst import db  # noqa: E402

USD_TO_AED = 3.6725


@pytest.fixture(scope="module")
def raw():
    df = pd.read_csv(ROOT / "data" / "fact_listings.csv")
    df["price_aed"] = (df["price_usd"] * USD_TO_AED).round(0)
    df["price_per_sqft_aed"] = (df["price_per_sqft_usd"] * USD_TO_AED).round(0)
    df["year"] = df["date_listed"].str[:4]
    return df


@pytest.fixture(scope="module")
def con():
    return db.connect()


def test_row_counts(raw, con):
    sql = db.run_query("SELECT listing_type, COUNT(*) AS n FROM listings GROUP BY listing_type", con)[0]
    assert dict(zip(sql.listing_type, sql.n)) == raw.listing_type.value_counts().to_dict()


def test_top_communities_price_per_sqft(raw, con):
    sql = db.run_query("""
        SELECT community, AVG(price_per_sqft_aed) AS v FROM listings
        WHERE listing_type='secondary_sale' GROUP BY community HAVING COUNT(*) >= 30
        ORDER BY v DESC LIMIT 10""", con)[0]
    s = raw[raw.listing_type == "secondary_sale"].groupby("community")["price_per_sqft_aed"]
    pd_top = s.mean()[s.count() >= 30].sort_values(ascending=False).head(10)
    assert sql.community.tolist() == pd_top.index.tolist()
    assert sql.v.round(2).tolist() == pd_top.round(2).tolist()


def test_rental_yield(raw, con):
    sql = db.run_query("""
        SELECT community,
               100.0 * AVG(CASE WHEN listing_type='rental' THEN price_aed END)
                     / AVG(CASE WHEN listing_type='secondary_sale' THEN price_aed END) AS yield_pct
        FROM listings GROUP BY community
        HAVING SUM(listing_type='rental') >= 30 AND SUM(listing_type='secondary_sale') >= 30
        ORDER BY yield_pct DESC""", con)[0]
    rent = raw[raw.listing_type == "rental"].groupby("community")["price_aed"]
    sale = raw[raw.listing_type == "secondary_sale"].groupby("community")["price_aed"]
    ok = (rent.count() >= 30) & (sale.count() >= 30)
    y = (100 * rent.mean() / sale.mean())[ok.reindex(rent.mean().index, fill_value=False)]
    y = y.dropna().sort_values(ascending=False)
    assert sql.community.tolist() == y.index.tolist()
    assert sql.yield_pct.round(4).tolist() == y.round(4).tolist()


def test_yearly_price_trend(raw, con):
    sql = db.run_query("""
        SELECT listed_year, AVG(price_per_sqft_aed) AS v FROM listings
        WHERE listing_type='secondary_sale' GROUP BY listed_year ORDER BY listed_year""", con)[0]
    pdv = raw[raw.listing_type == "secondary_sale"].groupby("year")["price_per_sqft_aed"].mean()
    assert [str(y) for y in sql.listed_year] == pdv.index.tolist()
    assert sql.v.round(4).tolist() == pdv.round(4).tolist()


def test_metro_distance_bands(raw, con):
    sql = db.run_query("""
        SELECT CASE WHEN metro_distance_min <= 5 THEN 'near' WHEN metro_distance_min >= 15 THEN 'far' END AS band,
               AVG(price_per_sqft_aed) AS v
        FROM listings WHERE listing_type='secondary_sale' AND band IS NOT NULL
        GROUP BY band ORDER BY band""", con)[0]
    s = raw[raw.listing_type == "secondary_sale"]
    near = s[s.metro_distance_min <= 5].price_per_sqft_aed.mean()
    far = s[s.metro_distance_min >= 15].price_per_sqft_aed.mean()
    got = dict(zip(sql.band, sql.v.round(4)))
    assert got == {"far": round(far, 4), "near": round(near, 4)}
