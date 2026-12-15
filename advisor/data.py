"""Loads the listings that the price model and the comparables finder use.

Everything is read through the same read-only database connection as version 1,
so version 2 cannot change the data either.
"""
from __future__ import annotations

import sqlite3

import pandas as pd

from analyst import db

# "Price my property" is for a home that already exists, so off-plan listings are left out.
# The owner either sells it (compare with resale listings) or rents it out (compare with rentals).
MODES = {"sell": "secondary_sale", "rent": "rental"}

COLUMNS = ["listing_id", "date_listed", "listed_month", "listing_type", "community",
           "property_category", "property_type", "bedrooms", "area_sqft",
           "price_aed", "price_per_sqft_aed", "metro_distance_min", "lat", "lon"]


def load_listings(con: sqlite3.Connection | None = None) -> pd.DataFrame:
    """All resale and rental listings (75,000 rows), straight from the read-only database."""
    sql = (f"SELECT {', '.join(COLUMNS)} FROM listings "
           "WHERE listing_type IN ('secondary_sale', 'rental')")
    df, _ = db.run_query(sql, con, max_rows=200_000)
    return df


def property_types(df: pd.DataFrame, community: str | None = None) -> list[str]:
    """The property types that exist in the data (optionally in one community)."""
    if community:
        df = df[df["community"] == community]
    order = ["studio", "1BR", "2BR", "3BR", "4BR_penthouse",
             "3BR_villa", "4BR_villa", "5BR_villa", "6BR_villa"]
    found = set(df["property_type"])
    return [t for t in order if t in found]


def type_details(property_type: str) -> tuple[str, int]:
    """'2BR' -> ('apartment', 2), '4BR_villa' -> ('villa', 4), 'studio' -> ('apartment', 0)."""
    if property_type == "studio":
        return "apartment", 0
    bedrooms = int(property_type[0])
    return ("villa" if property_type.endswith("_villa") else "apartment"), bedrooms
