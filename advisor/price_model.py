"""The price model: a gradient-boosting model that estimates a home's asking price or rent.

How it works, in plain words:
1. Features: what the owner can tell us about the home (community, property type,
   bedrooms, size) plus WHEN it was listed, because prices moved a lot from 2020 to 2026.
2. Target: price per sqft (on a log scale, so a 10% miss counts the same for a
   cheap studio and a luxury villa). Price = predicted price per sqft x size.
3. Train/test split: 80% of listings train the model, 20% are held back and never
   seen in training. The error is measured only on that 20%.
4. Error: for each held-back listing we compare the model's price with its real
   asking price. We report the median % error, and the range that 80% of the
   held-back listings fell into, which becomes the low-high range shown to the user.

Two separate models are trained: one for sale prices, one for annual rents,
because they are on completely different scales.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from advisor.data import MODES, type_details

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "models" / "price_model_metrics.json"

SEED = 42            # fixed, so the 80/20 split and the model are the same on every run
TEST_SHARE = 0.20    # 20% of listings are held back for testing
RANGE_COVERAGE = 0.80  # the shown range is the one that held 80% of held-back listings

CATEGORICAL = ["community", "property_type"]
NUMERIC = ["bedrooms", "log_area_sqft", "months_since_2020"]
FEATURES = CATEGORICAL + NUMERIC


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn listing rows (or one property the owner describes) into model inputs."""
    year = df["listed_month"].str[:4].astype(int)
    month = df["listed_month"].str[5:7].astype(int)
    return pd.DataFrame({
        "community": df["community"].astype(str).values,
        "property_type": df["property_type"].astype(str).values,
        "bedrooms": df["bedrooms"].astype(int).values,
        "log_area_sqft": np.log(df["area_sqft"].astype(float).values),
        "months_since_2020": ((year - 2020) * 12 + (month - 1)).values,
    })


def _new_model() -> Pipeline:
    # Community and property type are words, so they are turned into numbers first.
    # A gradient-boosting model then builds many small decision trees, each one
    # fixing the mistakes of the trees before it.
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
    )
    trees = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.08, max_leaf_nodes=31,
        categorical_features=[0, 1], random_state=SEED,
    )
    return Pipeline([("encode", encode), ("trees", trees)])


@dataclass
class TestError:
    """How the model did on the 20% of listings it never saw while training."""
    mode: str                     # 'sell' or 'rent'
    train_rows: int
    test_rows: int
    median_pct_error: float       # half of held-back listings were closer than this
    mean_pct_error: float         # MAPE
    within_10_pct: float          # share of held-back listings within +-10%
    within_20_pct: float
    range_low: float              # actual / predicted, 10th percentile (e.g. 0.75)
    range_high: float             # actual / predicted, 90th percentile (e.g. 1.30)
    baseline_median_pct_error: float  # same test, using the community + type average only
    latest_month: str             # estimates are made "as of" this month


def _pct_errors(actual: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    return np.abs(predicted - actual) / actual * 100


class PriceModel:
    """One trained model per mode ('sell', 'rent') plus its measured test error."""

    def __init__(self):
        self.models: dict[str, Pipeline] = {}
        self.errors: dict[str, TestError] = {}

    # ---------- training ----------

    def fit(self, listings: pd.DataFrame) -> "PriceModel":
        for mode, listing_type in MODES.items():
            rows = listings[listings["listing_type"] == listing_type].reset_index(drop=True)
            train, test = train_test_split(rows, test_size=TEST_SHARE, random_state=SEED)

            model = _new_model()
            model.fit(make_features(train), np.log(train["price_per_sqft_aed"].astype(float)))
            self.models[mode] = model

            # --- measure the error on the held-back 20% ---
            predicted = self._predict_prices(mode, test)
            actual = test["price_aed"].to_numpy(dtype=float)
            errors = _pct_errors(actual, predicted)
            ratio = actual / predicted
            tail = (1 - RANGE_COVERAGE) / 2

            # Baseline to beat: the average price per sqft of the same community and type.
            avg = train.groupby(["community", "property_type"])["price_per_sqft_aed"].mean()
            base_ppsf = test.set_index(["community", "property_type"]).index.map(avg).to_numpy(dtype=float)
            base_ppsf = np.where(np.isnan(base_ppsf), train["price_per_sqft_aed"].mean(), base_ppsf)
            baseline = base_ppsf * test["area_sqft"].to_numpy(dtype=float)

            self.errors[mode] = TestError(
                mode=mode, train_rows=len(train), test_rows=len(test),
                median_pct_error=round(float(np.median(errors)), 1),
                mean_pct_error=round(float(np.mean(errors)), 1),
                within_10_pct=round(float(np.mean(errors <= 10) * 100), 1),
                within_20_pct=round(float(np.mean(errors <= 20) * 100), 1),
                range_low=round(float(np.quantile(ratio, tail)), 3),
                range_high=round(float(np.quantile(ratio, 1 - tail)), 3),
                baseline_median_pct_error=round(float(np.median(_pct_errors(actual, baseline))), 1),
                latest_month=str(rows["listed_month"].max()),
            )
        return self

    # ---------- predicting ----------

    def _predict_prices(self, mode: str, rows: pd.DataFrame) -> np.ndarray:
        log_ppsf = self.models[mode].predict(make_features(rows))
        return np.exp(log_ppsf) * rows["area_sqft"].to_numpy(dtype=float)

    def estimate(self, mode: str, community: str, property_type: str, area_sqft: float) -> dict:
        """Estimate for one property, as of the latest month in the data.

        Returns the point estimate and the low-high range. The range comes straight
        from the measured test error: 80% of held-back listings were inside it.
        """
        if mode not in self.models:
            raise ValueError(f"mode must be one of {list(self.models)}")
        err = self.errors[mode]
        _, bedrooms = type_details(property_type)
        row = pd.DataFrame([{
            "community": community, "property_type": property_type, "bedrooms": bedrooms,
            "area_sqft": float(area_sqft), "listed_month": err.latest_month,
        }])
        price = float(self._predict_prices(mode, row)[0])
        return {
            "estimate_aed": round(price, -3),
            "low_aed": round(price * err.range_low, -3),
            "high_aed": round(price * err.range_high, -3),
            "price_per_sqft_aed": round(price / float(area_sqft)),
            "as_of_month": err.latest_month,
            "error": err,
        }

    # ---------- saving the measured error ----------

    def save_metrics(self, path: Path = METRICS_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({m: asdict(e) for m, e in self.errors.items()}, indent=2) + "\n")
        return path


def time_split_check(listings: pd.DataFrame, test_from: str = "2025-05") -> dict[str, float]:
    """A stricter test: train only on listings before `test_from`, test on the months after.

    The random 80/20 split lets the model see listings from the same months it is
    tested on. This check asks: can it price listings from a later period it never saw?
    Returns the median % error per mode.
    """
    out = {}
    for mode, listing_type in MODES.items():
        rows = listings[listings["listing_type"] == listing_type]
        past, future = rows[rows["listed_month"] < test_from], rows[rows["listed_month"] >= test_from]
        model = _new_model()
        model.fit(make_features(past), np.log(past["price_per_sqft_aed"].astype(float)))
        predicted = np.exp(model.predict(make_features(future))) * future["area_sqft"].to_numpy(dtype=float)
        out[mode] = round(float(np.median(_pct_errors(future["price_aed"].to_numpy(dtype=float), predicted))), 1)
    return out


def train(listings: pd.DataFrame | None = None) -> PriceModel:
    """Train both models. Takes a few seconds, so the app trains once and caches it."""
    if listings is None:
        from advisor.data import load_listings
        listings = load_listings()
    return PriceModel().fit(listings)


if __name__ == "__main__":
    # python -m advisor.price_model   -> trains, prints the test error, saves it to models/
    from advisor.data import load_listings
    data = load_listings()
    pm = train(data)
    for e in pm.errors.values():
        print(f"\n{e.mode.upper()}: trained on {e.train_rows:,} listings, tested on {e.test_rows:,} held-back listings")
        print(f"  median error         {e.median_pct_error}%   (baseline: {e.baseline_median_pct_error}%)")
        print(f"  mean error (MAPE)    {e.mean_pct_error}%")
        print(f"  within +-10%         {e.within_10_pct}% of listings")
        print(f"  within +-20%         {e.within_20_pct}% of listings")
        print(f"  80% range            {e.range_low:.2f}x to {e.range_high:.2f}x the estimate")
    later = time_split_check(data)
    print(f"\nStricter check (train before May 2025, test May 2025 to Apr 2026): "
          f"median error sell {later['sell']}%, rent {later['rent']}%")
    print(f"\nSaved {pm.save_metrics()}")
