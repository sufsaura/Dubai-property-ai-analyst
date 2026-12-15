"""Tests for version 2, Day 1: the price model, its measured error, and the comparables finder.

The comparables are re-checked independently in pandas from the raw CSV (the same way
version 1's numbers are verified), so a bug in the SQL load or the filter would show up.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from advisor.comparables import find_comparables  # noqa: E402
from advisor.data import load_listings, type_details  # noqa: E402
from advisor.price_model import (METRICS_PATH, SEED, TEST_SHARE, make_features,  # noqa: E402
                                 train)
from advisor.valuation import InputError, check_input, value_property  # noqa: E402
from analyst import db  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

USD_TO_AED = 3.6725


@pytest.fixture(scope="module")
def listings():
    return load_listings(db.connect())


@pytest.fixture(scope="module")
def model(listings):
    return train(listings)


@pytest.fixture(scope="module")
def raw():
    df = pd.read_csv(ROOT / "data" / "fact_listings.csv")
    df["price_per_sqft_aed"] = (df["price_per_sqft_usd"] * USD_TO_AED).round(0)
    return df


# ---------- data and features ----------

def test_only_resale_and_rentals_are_used(listings):
    assert listings["listing_type"].value_counts().to_dict() == {"secondary_sale": 50_000, "rental": 25_000}


def test_features():
    rows = pd.DataFrame({"community": ["Dubai Marina", "Mirdif"], "property_type": ["2BR", "4BR_villa"],
                         "bedrooms": [2, 4], "area_sqft": [1000, 3000],
                         "listed_month": ["2020-01", "2026-04"]})
    f = make_features(rows)
    assert list(f.columns) == ["community", "property_type", "bedrooms", "log_area_sqft", "months_since_2020"]
    assert f["months_since_2020"].tolist() == [0, 75]
    assert f["log_area_sqft"].round(4).tolist() == [round(np.log(1000), 4), round(np.log(3000), 4)]


@pytest.mark.parametrize("ptype, expected", [
    ("studio", ("apartment", 0)), ("2BR", ("apartment", 2)),
    ("4BR_penthouse", ("apartment", 4)), ("5BR_villa", ("villa", 5)),
])
def test_type_details(ptype, expected):
    assert type_details(ptype) == expected


# ---------- train/test split ----------

def test_split_is_80_20(model):
    assert (model.errors["sell"].train_rows, model.errors["sell"].test_rows) == (40_000, 10_000)
    assert (model.errors["rent"].train_rows, model.errors["rent"].test_rows) == (20_000, 5_000)


def test_split_has_no_overlap_and_is_repeatable(listings):
    sales = listings[listings["listing_type"] == "secondary_sale"].reset_index(drop=True)
    a_train, a_test = train_test_split(sales, test_size=TEST_SHARE, random_state=SEED)
    b_train, b_test = train_test_split(sales, test_size=TEST_SHARE, random_state=SEED)
    assert set(a_train.listing_id).isdisjoint(a_test.listing_id)   # no listing is in both
    assert a_test.listing_id.tolist() == b_test.listing_id.tolist()  # same split every run


# ---------- measured error ----------

@pytest.mark.parametrize("mode", ["sell", "rent"])
def test_model_beats_the_simple_average(model, mode):
    e = model.errors[mode]
    assert e.median_pct_error < e.baseline_median_pct_error


def test_error_is_in_the_expected_band(model):
    # If a change makes the model clearly worse, this fails.
    assert model.errors["sell"].median_pct_error <= 12
    assert model.errors["rent"].median_pct_error <= 15


@pytest.mark.parametrize("mode", ["sell", "rent"])
def test_range_brackets_the_estimate(model, mode):
    e = model.errors[mode]
    assert e.range_low < 1 < e.range_high


def test_saved_metrics_match_a_fresh_training_run(model):
    """The error in models/price_model_metrics.json (and the README) is reproducible."""
    saved = json.loads(METRICS_PATH.read_text())
    for mode, e in model.errors.items():
        assert saved[mode]["median_pct_error"] == pytest.approx(e.median_pct_error, abs=0.2)
        assert saved[mode]["range_low"] == pytest.approx(e.range_low, abs=0.01)
        assert saved[mode]["range_high"] == pytest.approx(e.range_high, abs=0.01)


# ---------- estimates ----------

def test_estimate_is_a_range(model):
    est = model.estimate("sell", "Dubai Marina", "2BR", 1200)
    assert est["low_aed"] < est["estimate_aed"] < est["high_aed"]
    assert est["as_of_month"] == "2026-04"


def test_bigger_home_costs_more_and_rent_is_below_price(model):
    small = model.estimate("sell", "Dubai Marina", "2BR", 900)["estimate_aed"]
    big = model.estimate("sell", "Dubai Marina", "2BR", 1500)["estimate_aed"]
    rent = model.estimate("rent", "Dubai Marina", "2BR", 1500)["estimate_aed"]
    assert small < big
    assert rent < big / 5  # an annual rent is a small fraction of the price


# ---------- comparables (checked independently against the raw CSV) ----------

def test_comparables_match_pandas_on_raw_csv(listings, raw):
    c = find_comparables(listings, "sell", "Dubai Marina", "2BR", 1200)
    same = raw[(raw.listing_type == "secondary_sale") & (raw.community == "Dubai Marina")
               & (raw.property_type == "2BR") & ((raw.area_sqft - 1200).abs() <= 240)
               & (raw.date_listed.str[:7] >= "2024-05")]
    assert c.found == len(same) == 48
    assert c.median_price_per_sqft_aed == round(same.price_per_sqft_aed.median()) == 2200
    assert c.estimate_aed == round(2200 * 1200, -3)


def test_closest_comparables_are_really_similar(listings):
    c = find_comparables(listings, "rent", "Jumeirah Village Circle", "1BR", 750)
    assert len(c.closest) == 5
    assert (c.closest.property_type == "1BR").all()
    assert ((c.closest.area_sqft - 750).abs() <= 0.2 * 750).all()
    gaps = (c.closest.area_sqft - 750).abs().tolist()
    assert gaps == sorted(gaps)  # closest size first


def test_comparables_widen_when_too_few(listings):
    narrow = find_comparables(listings, "sell", "Palm Jumeirah", "4BR_penthouse", 4000)
    assert narrow.found >= 5
    rare = listings[(listings.listing_type == "secondary_sale") & (listings.community == "Palm Jumeirah")
                    & (listings.property_type == "4BR_penthouse")]
    at_20 = ((rare.area_sqft - 4000).abs() <= 800).sum()
    assert (narrow.size_tolerance == 0.35) == (at_20 < 5)


def test_no_comparables_returns_nothing_not_a_guess(listings):
    c = find_comparables(listings, "sell", "Dubai Marina", "2BR", 50_000)
    assert c.found == 0 and c.estimate_aed is None and c.closest.empty


# ---------- input checks and the full valuation ----------

@pytest.mark.parametrize("args", [
    ("sell", "Atlantis City", "2BR", 1200),       # not a community in the data
    ("sell", "Dubai Marina", "2BR", 20_000),      # far bigger than any 2BR there
    ("buy", "Dubai Marina", "2BR", 1200),         # not a mode
])
def test_bad_input_is_refused(listings, args):
    with pytest.raises(InputError):
        check_input(listings, *args)


def test_full_valuation(listings, model):
    v = value_property(listings, model, "sell", "Dubai Marina", "2BR", 1200)
    assert v.confidence in {"High", "Medium", "Low"}
    assert v.comps.found == 48
    assert v.gap_pct is not None and v.gap_pct < 10
    assert "asking prices" in v.note
