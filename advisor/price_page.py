"""The 'Price my property' page (Day 1: a simple form; the guided chat comes on Day 5)."""
from __future__ import annotations

import streamlit as st

from advisor.data import MODES, load_listings, property_types
from advisor.price_model import train
from advisor.valuation import InputError, value_property

TYPE_LABELS = {"studio": "Studio", "1BR": "1 bedroom apartment", "2BR": "2 bedroom apartment",
               "3BR": "3 bedroom apartment", "4BR_penthouse": "4 bedroom penthouse",
               "3BR_villa": "3 bedroom villa", "4BR_villa": "4 bedroom villa",
               "5BR_villa": "5 bedroom villa", "6BR_villa": "6 bedroom villa"}


@st.cache_resource(show_spinner="Training the price model on 75,000 listings (first run only)…")
def get_model_and_data(_con):
    listings = load_listings(_con)
    return listings, train(listings)


def _aed(x: float) -> str:
    return f"AED {x:,.0f}"


def render(con) -> None:
    listings, model = get_model_and_data(con)

    st.subheader("Price my property")
    st.caption("Tell us about the home. You get an estimated range from a trained model, "
               "the similar listings behind it, and how sure the estimate is.")

    c1, c2 = st.columns(2)
    goal = c1.segmented_control("I want to", ["Sell", "Rent out"], default="Sell", key="pm_goal")
    mode = "rent" if goal == "Rent out" else "sell"
    communities = sorted(listings["community"].unique())
    community = c2.selectbox("Community", communities,
                             index=communities.index("Dubai Marina"), key="pm_community")
    c3, c4 = st.columns(2)
    types = property_types(listings, community)
    ptype = c3.selectbox("Property type", types, format_func=TYPE_LABELS.get, key="pm_type",
                         index=types.index("2BR") if "2BR" in types else 0)
    size = c4.number_input("Size (sqft)", min_value=200, max_value=15000, value=1200, step=50,
                           key="pm_size")
    same = listings[(listings["listing_type"] == MODES[mode]) & (listings["community"] == community)
                    & (listings["property_type"] == ptype)]
    c4.caption(f"Sizes in the data for this type here: {same['area_sqft'].min():,} to "
               f"{same['area_sqft'].max():,} sqft")

    if not st.button("Estimate", type="primary"):
        return
    try:
        v = value_property(listings, model, mode, community, ptype, float(size))
    except InputError as e:
        st.warning(str(e))
        return

    err, est, comps = v.model["error"], v.model, v.comps
    what = "annual rent" if mode == "rent" else "asking price"

    st.markdown(f"#### Estimated {what}: {_aed(est['low_aed'])} to {_aed(est['high_aed'])}")
    st.markdown(
        f"Model's middle estimate **{_aed(est['estimate_aed'])}** "
        f"(AED {est['price_per_sqft_aed']:,}/sqft), as of {est['as_of_month']}.  \n"
        f"**Tested error:** on {err.test_rows:,} listings the model never saw, its median error was "
        f"**{err.median_pct_error}%**, and 80% of them fell inside a range this wide."
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Model estimate", _aed(est["estimate_aed"]))
    m2.metric("Comparables estimate", _aed(comps.estimate_aed) if comps.estimate_aed else "none found")
    m3.metric("How sure", v.confidence)
    st.caption(v.confidence_reason)

    if comps.found:
        st.markdown(f"**The 5 most similar listings** (from {comps.found} {community} "
                    f"{TYPE_LABELS[ptype].lower()} listings within ±{comps.size_tolerance:.0%} "
                    f"of your size, {comps.period}; median AED {comps.median_price_per_sqft_aed:,}/sqft)")
        show = comps.closest.rename(columns={
            "listing_id": "Listing", "date_listed": "Listed", "property_type": "Type",
            "area_sqft": "Size (sqft)", "price_aed": f"{what.capitalize()} (AED)",
            "price_per_sqft_aed": "AED/sqft", "metro_distance_min": "Metro (min walk)"})
        st.dataframe(show.drop(columns=["lat", "lon"]), hide_index=True, width="stretch")
        st.map(comps.closest[["lat", "lon"]], size=40, zoom=12)

    st.markdown("**Where these numbers come from**")
    st.markdown(
        f"- Range: model estimate × {err.range_low:.2f} to × {err.range_high:.2f}, the spread that held "
        f"80% of held-back listings.\n"
        f"- Model: gradient boosting (scikit-learn) trained on {err.train_rows:,} listings, "
        f"tested on {err.test_rows:,} it never saw. Simply using the average AED/sqft of the same "
        f"community and type gave a {err.baseline_median_pct_error}% median error on the same test.\n"
        f"- Comparables: median AED/sqft of {comps.found} similar listings × {size:,} sqft.\n"
        f"- No AI wrote any number on this page."
    )
    st.info(v.note)
