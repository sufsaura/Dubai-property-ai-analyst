"""The description of the database that the AI reads before writing SQL.

Good text-to-SQL depends far more on this text than on the model: column
meanings, units and business rules (like how rental yield is calculated)
must be spelled out, or the model will guess.
"""

SCHEMA = """
SQLite database of Dubai property listings, Jan 2020 to Apr 2026 (Kaggle dataset, cleaned).

TABLE listings  -- 87,000 rows, one row per listing
  listing_id TEXT            -- e.g. 'S000001' (S=secondary sale, R=rental, O=off-plan)
  date_listed TEXT           -- 'YYYY-MM-DD'
  listed_year INTEGER        -- 2020..2026
  listed_month TEXT          -- 'YYYY-MM'
  listing_type TEXT          -- 'secondary_sale' (50,000, 2020-2026) | 'rental' (25,000, 2021-2026) | 'off_plan' (12,000, 2021-2026)
  community TEXT             -- e.g. 'Dubai Marina', 'Downtown Dubai', 'Jumeirah Village Circle'
  zone TEXT                  -- wider area that contains the community
  property_category TEXT     -- 'apartment' | 'villa'
  property_type TEXT         -- 'studio','1BR','2BR','3BR','4BR_penthouse','3BR_villa','4BR_villa','5BR_villa','6BR_villa'
  bedrooms INTEGER           -- 0 = studio
  area_sqft INTEGER, area_m2 REAL
  price_aed INTEGER          -- sale price in AED; for listing_type='rental' it is the ANNUAL rent in AED
  price_per_sqft_aed INTEGER -- for rentals: annual rent per sqft
  price_usd INTEGER, price_per_sqft_usd INTEGER  -- same values in USD (1 USD = 3.6725 AED)
  metro_station TEXT         -- nearest metro station
  metro_line TEXT            -- 'Red' | 'Green'
  metro_distance_min INTEGER -- walking minutes to the nearest metro station
  to_burj_khalifa_km REAL    -- distance to Burj Khalifa in km
  lat REAL, lon REAL

TABLE communities          -- community TEXT, zone TEXT
TABLE metro_stations       -- station_name, line, lat, lon, year_opened, to_burj_khalifa_km

TABLE area_prices_monthly  -- 6,384 rows, one row per community per month
  year_month TEXT ('YYYY-MM'), community TEXT, zone TEXT, is_freehold INTEGER (1/0)
  secondary_price_per_sqft_aed REAL, offplan_price_per_sqft_aed REAL,
  rental_price_per_sqft_annual_aed REAL   -- monthly price indices per community
  n_listings_secondary, n_listings_offplan, n_listings_rental INTEGER
  cbuae_base_rate_pct REAL   -- UAE central bank base rate, %
  avg_mortgage_rate_pct REAL -- average mortgage rate, %
  (the same price columns also exist with a _usd suffix)

BUSINESS RULES
- Always use AED columns unless the user asks for USD.
- "Price", "sale price", "buy" = listing_type IN ('secondary_sale','off_plan') unless the user says which.
  "Resale"/"ready" = 'secondary_sale'. "Off-plan"/"new launch" = 'off_plan'. "Rent" = 'rental'.
- Rental yield (gross, %) for a group = 100.0 * AVG(annual rent of rentals) / AVG(price of secondary sales)
  for the same group, computed with two subqueries or conditional aggregation
  (AVG(CASE WHEN listing_type='rental' THEN price_aed END)). Only report groups with
  at least 30 rentals and 30 sales.
- SQLite has no MEDIAN function: use AVG and name the column avg_... so the answer says "average".
- Compare prices across property sizes with price_per_sqft_aed, not total price.
- When comparing communities, ignore groups with fewer than 30 listings (HAVING COUNT(*) >= 30).
- Round money to whole AED and percentages to 1 decimal place.
- Name result columns in plain English snake_case (e.g. avg_price_aed, rental_yield_pct).
- Return at most 50 rows unless the user asks for more; order results meaningfully.
""".strip()


EXAMPLES = [
    {
        "question": "Which 10 communities have the highest average resale price per sqft?",
        "sql": """SELECT community,
       ROUND(AVG(price_per_sqft_aed)) AS avg_price_per_sqft_aed,
       COUNT(*) AS listings
FROM listings
WHERE listing_type = 'secondary_sale'
GROUP BY community
HAVING COUNT(*) >= 30
ORDER BY avg_price_per_sqft_aed DESC
LIMIT 10""",
        "chart": {"type": "bar", "x": "community", "y": "avg_price_per_sqft_aed"},
    },
    {
        "question": "How has the average mortgage rate changed by year?",
        "sql": """SELECT SUBSTR(year_month, 1, 4) AS year,
       ROUND(AVG(avg_mortgage_rate_pct), 2) AS avg_mortgage_rate_pct
FROM area_prices_monthly
GROUP BY year
ORDER BY year""",
        "chart": {"type": "line", "x": "year", "y": "avg_mortgage_rate_pct"},
    },
]
