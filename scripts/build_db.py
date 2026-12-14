"""Build data/dubai.db (SQLite) from the cleaned star-schema CSVs.

Run once:  python scripts/build_db.py

The CSVs come from my Dubai Real Estate Market Analysis project
(github.com/sufsaura/dubai-real-estate-market-analysis), which cleaned the
Kaggle dataset "Dubai Real Estate: Sales & Rentals (2020-2026)".

Prices in the source are in USD. Because the UAE dirham is pegged to the
US dollar (1 USD = 3.6725 AED), every price also gets an AED column, so
questions can be answered in the currency people in Dubai actually use.
"""
from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DB_PATH = DATA / "dubai.db"
USD_TO_AED = 3.6725


def build(db_path: Path = DB_PATH) -> Path:
    if db_path.exists():
        db_path.unlink()

    listings = pd.read_csv(DATA / "fact_listings.csv")
    listings = listings.rename(columns={"id": "listing_id"})
    listings["listed_year"] = listings["date_listed"].str[:4].astype(int)
    listings["listed_month"] = listings["date_listed"].str[:7]
    listings["price_aed"] = (listings["price_usd"] * USD_TO_AED).round(0).astype("int64")
    listings["price_per_sqft_aed"] = (listings["price_per_sqft_usd"] * USD_TO_AED).round(0).astype("int64")

    communities = pd.read_csv(DATA / "dim_community.csv")
    metro = pd.read_csv(DATA / "dim_metro.csv")

    area = pd.read_csv(DATA / "area_prices_monthly.csv")
    area["is_freehold"] = area["is_freehold"].astype(str).str.lower().eq("true").astype(int)
    for col in ["secondary_price_per_sqft_usd", "offplan_price_per_sqft_usd",
                "rental_price_per_sqft_annual_usd"]:
        area[col.replace("_usd", "_aed")] = (area[col] * USD_TO_AED).round(0)

    # Column order: the AED columns sit next to their USD originals.
    listings = listings[[
        "listing_id", "date_listed", "listed_year", "listed_month", "listing_type",
        "community", "zone", "property_category", "property_type", "bedrooms",
        "area_sqft", "area_m2", "price_aed", "price_per_sqft_aed",
        "price_usd", "price_per_sqft_usd",
        "metro_station", "metro_line", "metro_distance_min", "to_burj_khalifa_km",
        "lat", "lon",
    ]]

    con = sqlite3.connect(db_path)
    try:
        listings.to_sql("listings", con, index=False)
        communities.to_sql("communities", con, index=False)
        metro.to_sql("metro_stations", con, index=False)
        area.to_sql("area_prices_monthly", con, index=False)
        con.executescript(
            """
            CREATE INDEX ix_listings_type ON listings(listing_type);
            CREATE INDEX ix_listings_community ON listings(community);
            CREATE INDEX ix_listings_month ON listings(listed_month);
            CREATE INDEX ix_area_month ON area_prices_monthly(year_month, community);
            """
        )
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()
    return db_path


if __name__ == "__main__":
    path = build()
    con = sqlite3.connect(path)
    for table in ["listings", "communities", "metro_stations", "area_prices_monthly"]:
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"{table:22s} {n:>7,} rows")
    con.close()
    print(f"Built {path} ({path.stat().st_size / 1e6:.1f} MB)")
