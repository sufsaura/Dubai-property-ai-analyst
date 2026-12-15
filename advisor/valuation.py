"""'Price my property': puts the model and the comparables side by side.

Every number returned here comes from the data or the trained model.
No AI writes any of it, so nothing can be made up.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from advisor.comparables import Comparables, find_comparables
from advisor.data import MODES
from advisor.price_model import PriceModel

MIN_FOR_MEDIUM = 5  # similar listings needed for "Medium" confidence

NOTE = ("Based on asking prices in listings from Jan 2020 to Apr 2026 (Kaggle data), "
        "not real sale prices from Dubai Land Department. A guide, not a valuation.")


class InputError(ValueError):
    """The property can't be estimated (unknown community, or a size outside the data)."""


@dataclass
class Valuation:
    mode: str
    community: str
    property_type: str
    area_sqft: float
    model: dict            # from PriceModel.estimate
    comps: Comparables
    gap_pct: float | None  # how far apart the two methods are, in %
    confidence: str        # 'High', 'Medium' or 'Low'
    confidence_reason: str
    note: str = NOTE


def check_input(listings: pd.DataFrame, mode: str, community: str,
                property_type: str, area_sqft: float) -> None:
    """Refuse to estimate outside what the data has seen, instead of guessing."""
    if mode not in MODES:
        raise InputError(f"Choose sell or rent, not '{mode}'.")
    rows = listings[listings["listing_type"] == MODES[mode]]
    if community not in set(rows["community"]):
        raise InputError(f"'{community}' is not one of the communities in the data.")
    same = rows[(rows["community"] == community) & (rows["property_type"] == property_type)]
    if same.empty:
        raise InputError(f"There are no {property_type} listings in {community} to learn from.")
    lo, hi = int(same["area_sqft"].min()), int(same["area_sqft"].max())
    if not lo <= area_sqft <= hi:
        raise InputError(f"For a {property_type} in {community} the data has sizes from "
                         f"{lo:,} to {hi:,} sqft. {area_sqft:,.0f} sqft is outside that, "
                         "so any estimate would be a guess.")


def _confidence(comps: Comparables, gap_pct: float | None) -> tuple[str, str]:
    """A simple, explainable rule: many similar listings AND both methods agree = more sure."""
    if comps.found == 0 or gap_pct is None:
        return "Low", "No similar listings were found, so only the model could be used."
    if comps.found >= 10 and gap_pct <= 10:
        return "High", f"{comps.found} similar listings, and the two methods are within {gap_pct:.0f}% of each other."
    if comps.found >= MIN_FOR_MEDIUM and gap_pct <= 20:
        return "Medium", f"{comps.found} similar listings; the two methods differ by {gap_pct:.0f}%."
    return "Low", (f"Only {comps.found} similar listings, or the two methods differ by "
                   f"{gap_pct:.0f}%, so treat this as a rough guide.")



def value_property(listings: pd.DataFrame, model: PriceModel, mode: str, community: str,
                   property_type: str, area_sqft: float) -> Valuation:
    check_input(listings, mode, community, property_type, area_sqft)
    est = model.estimate(mode, community, property_type, area_sqft)
    comps = find_comparables(listings, mode, community, property_type, area_sqft)
    gap = None
    if comps.estimate_aed:
        gap = round(abs(est["estimate_aed"] - comps.estimate_aed) / comps.estimate_aed * 100, 1)
    level, reason = _confidence(comps, gap)
    return Valuation(mode, community, property_type, float(area_sqft), est, comps, gap, level, reason)
