"""Turn a result table and the AI's chart suggestion into a Plotly chart.

The AI's suggestion is only used if the columns it names really exist and
the y column is numeric; otherwise a simple rule picks the chart.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px

COLORS = ["#0F7C8C", "#0E2238", "#C8963E", "#7A8CA3", "#B5543F", "#5E9E7A"]


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]


def _looks_like_time(series: pd.Series) -> bool:
    s = series.astype(str)
    return bool(s.str.fullmatch(r"\d{4}(-\d{2})?(-\d{2})?").all())


def pick_chart(df: pd.DataFrame, spec: dict | None) -> dict | None:
    """Return a valid {'type','x','y','color'} or None if a chart makes no sense."""
    if df is None or df.empty or len(df) < 2 or len(df.columns) < 2:
        return None
    spec = dict(spec or {})
    nums = _numeric_cols(df)
    if spec.get("type") == "table" or not nums:
        return None

    x, y = spec.get("x"), spec.get("y")
    if x in df.columns and y in df.columns and y in nums and x != y:
        kind = spec.get("type") if spec.get("type") in {"bar", "line", "scatter"} else "bar"
        color = spec.get("color") if spec.get("color") in df.columns else None
        return {"type": kind, "x": x, "y": y, "color": color}

    # fallback rule: first non-numeric column vs first numeric column
    others = [c for c in df.columns if c not in nums]
    if others:
        x = others[0]
        y = nums[0]
        kind = "line" if _looks_like_time(df[x]) else "bar"
    elif len(nums) >= 2:
        x, y = nums[0], nums[1]
        kind = "line" if _looks_like_time(df[x]) else "scatter"
    else:
        return None
    return {"type": kind, "x": x, "y": y, "color": None}


def make_figure(df: pd.DataFrame, spec: dict | None):
    chart = pick_chart(df, spec)
    if chart is None:
        return None
    plot_df = df.head(50)
    kind, x, y, color = chart["type"], chart["x"], chart["y"], chart["color"]
    labels = {c: c.replace("_", " ").replace(" aed", " (AED)").replace(" pct", " (%)") for c in plot_df.columns}
    common = dict(x=x, y=y, color=color, labels=labels, color_discrete_sequence=COLORS)
    if kind == "line":
        fig = px.line(plot_df, markers=True, **common)
    elif kind == "scatter":
        fig = px.scatter(plot_df, **common)
    else:
        fig = px.bar(plot_df, **common)
        if not _looks_like_time(plot_df[x]) and len(plot_df) > 6 and color is None:
            fig = px.bar(plot_df, orientation="h", x=y, y=x, labels=labels,
                         color_discrete_sequence=COLORS)
            fig.update_yaxes(autorange="reversed", title=None)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), height=max(320, min(560, 34 * len(plot_df) + 80)),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="IBM Plex Sans, system-ui, sans-serif", color="#0E2238", size=13))
    fig.update_xaxes(gridcolor="#E6ECF1", zeroline=False)
    fig.update_yaxes(gridcolor="#E6ECF1", zeroline=False)
    return fig
