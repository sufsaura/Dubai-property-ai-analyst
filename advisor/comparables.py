"""The comparables finder: the way an estate agent prices a home, done with data.

1. Find similar listings: same community, same property type (which fixes
   apartment or villa and the bedrooms), and a size within +-20% of the home.
2. Prefer recent ones: use the last 24 months if there are at least 5 matches,
   because prices in 2020 were much lower than in 2026.
3. Estimate = median price per sqft of those listings x the home's size.
   The median is used instead of the average so one luxury outlier cannot pull it up.
4. Show the 5 most similar (closest in size, then most recent) so the owner can check them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from advisor.data import MODES

SIZE_TOLERANCE = 0.20   # +-20% of the owner's size
WIDER_TOLERANCE = 0.35  # used only if fewer than 5 listings match at +-20%
RECENT_MONTHS = 24
MIN_COMPS = 5
SHOW = 5


@dataclass
class Comparables:
    found: int                      # how many similar listings the estimate is based on
    estimate_aed: float | None      # median price per sqft x size (None if nothing matched)
    median_price_per_sqft_aed: float | None
    size_tolerance: float           # 0.20 or 0.35
    period: str                     # e.g. '2024-05 to 2026-04' or 'all years'
    closest: pd.DataFrame = field(default_factory=pd.DataFrame)  # the 5 shown to the user


def _months_back(latest: str, n: int) -> str:
    """'2026-04', 24 -> '2024-05' (the first month of the last n months)."""
    y, m = int(latest[:4]), int(latest[5:7])
    total = y * 12 + (m - 1) - (n - 1)
    return f"{total // 12}-{total % 12 + 1:02d}"


def find_comparables(listings: pd.DataFrame, mode: str, community: str,
                     property_type: str, area_sqft: float) -> Comparables:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    same = listings[(listings["listing_type"] == MODES[mode])
                    & (listings["community"] == community)
                    & (listings["property_type"] == property_type)]

    tolerance = SIZE_TOLERANCE
    similar = same[(same["area_sqft"] - area_sqft).abs() <= tolerance * area_sqft]
    if len(similar) < MIN_COMPS:
        tolerance = WIDER_TOLERANCE
        similar = same[(same["area_sqft"] - area_sqft).abs() <= tolerance * area_sqft]

    latest = str(listings.loc[listings["listing_type"] == MODES[mode], "listed_month"].max())
    start = _months_back(latest, RECENT_MONTHS)
    recent = similar[similar["listed_month"] >= start]
    if len(recent) >= MIN_COMPS:
        similar, period = recent, f"{start} to {latest}"
    else:
        period = "all years (too few recent listings)"

    if similar.empty:
        return Comparables(0, None, None, tolerance, period)

    median_ppsf = float(similar["price_per_sqft_aed"].median())
    closest = (similar.assign(size_gap=(similar["area_sqft"] - area_sqft).abs())
               .sort_values(["size_gap", "date_listed"], ascending=[True, False])
               .head(SHOW)
               [["listing_id", "date_listed", "property_type", "area_sqft",
                 "price_aed", "price_per_sqft_aed", "metro_distance_min", "lat", "lon"]]
               .reset_index(drop=True))
    return Comparables(
        found=len(similar),
        estimate_aed=round(median_ppsf * area_sqft, -3),
        median_price_per_sqft_aed=round(median_ppsf),
        size_tolerance=tolerance,
        period=period,
        closest=closest,
    )
