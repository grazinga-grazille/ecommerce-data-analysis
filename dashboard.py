"""
dashboard.py
------------
Streamlit dashboard for the e-commerce sales analysis.
Run with: streamlit run dashboard.py
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import plotly.colors as pc
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import business_metrics as bm
import data_loader as dl

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="E-Commerce Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
[data-testid="stAppViewContainer"] { background: #0f172a; }
[data-testid="stHeader"]            { background: #0f172a; }
[data-testid="stToolbar"]           { display: none; }
.block-container                    { padding: 1.5rem 2rem 2rem; }

/* Selectbox label colour */
div[data-testid="stSelectbox"] label { color: #94a3b8 !important; font-size: 12px; }

/* Base card */
.card {
    background: #1e293b;
    border-radius: 10px;
    padding: 20px 24px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

/* KPI cards – fixed 120 px height */
.kpi-card { height: 120px; }

/* Bottom cards – fixed 160 px height */
.bottom-card { height: 160px; }

.metric-label {
    font-size: 11px;
    color: #64748b;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
}
.metric-value {
    font-size: 26px;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.2;
    margin: 6px 0 4px;
}
.metric-value-lg {
    font-size: 32px;
    font-weight: 700;
    color: #f1f5f9;
    line-height: 1.1;
}
.metric-footer {
    font-size: 12px;
    color: #475569;
    display: flex;
    align-items: center;
    gap: 6px;
}
.metric-subtitle {
    font-size: 13px;
    color: #64748b;
}
.stars { color: #f59e0b; font-size: 18px; letter-spacing: 2px; }
</style>
""",
    unsafe_allow_html=True,
)

DATA_DIR = "ecommerce_data"

# ─────────────────────────────────────────────────────────────
# Data loading (cached)
# ─────────────────────────────────────────────────────────────


@st.cache_data
def load_prepared_data():
    raw = dl.load_raw_data(DATA_DIR)
    orders = dl.parse_datetime_columns(raw["orders"])
    sales = dl.build_sales_data(orders, raw["order_items"])
    delivered = dl.filter_delivered_orders(sales)
    delivered = dl.add_temporal_features(delivered)
    return delivered, orders, raw["products"], raw["customers"], raw["reviews"]


@st.cache_data
def load_brazil_geojson():
    try:
        import requests

        url = (
            "https://raw.githubusercontent.com/codeforamerica/"
            "click_that_hood/master/public/data/brazil-states.geojson"
        )
        resp = requests.get(url, timeout=8)
        geojson = resp.json()
        # Detect which property holds the two-letter state abbreviation
        props = geojson["features"][0]["properties"]
        for candidate in ("sigla", "SIGLA", "uf", "UF", "abbrev"):
            if candidate in props:
                return geojson, candidate
        return geojson, list(props.keys())[0]
    except Exception:
        return None, None


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────


def fmt_k(val):
    """Format a number as $2M / $300K / $450."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:.1f}M"
    if abs(val) >= 1_000:
        return f"${val / 1_000:.0f}K"
    return f"${val:.0f}"


def make_yticks(values, n=6):
    """Return (tickvals, ticktext) for a $K/$M y-axis."""
    clean = [v for v in values if v is not None and not math.isnan(v) and v > 0]
    if not clean:
        return [0], ["$0"]
    top = max(clean)
    vals = np.linspace(0, top, n)
    return vals.tolist(), [fmt_k(v) for v in vals]


def trend_badge(pct, good_when_negative=False):
    """
    Return an HTML trend badge with a coloured arrow.

    good_when_negative=True  →  used for delivery time
                                (a decrease is a positive signal → green)
    """
    if pct is None or (isinstance(pct, float) and math.isnan(pct)):
        return ""
    is_positive = pct >= 0
    is_good = is_positive if not good_when_negative else not is_positive
    color = "#22c55e" if is_good else "#ef4444"
    arrow = "▲" if is_positive else "▼"
    return (
        f'<span style="color:{color};font-weight:600;font-size:13px;">'
        f"{arrow} {abs(pct):.2f}%</span>"
    )


# ── Shared Plotly theme ──────────────────────────────────────
_LAYOUT = dict(
    paper_bgcolor="#1e293b",
    plot_bgcolor="#1e293b",
    font=dict(color="#94a3b8", size=11),
    title_font=dict(color="#f1f5f9", size=14),
    margin=dict(l=8, r=8, t=44, b=8),
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
    height=340,
)
_XAX = dict(
    showgrid=True, gridcolor="#334155", linecolor="#334155",
    color="#94a3b8", zeroline=False,
)
_YAX = dict(
    showgrid=True, gridcolor="#334155", linecolor="#334155",
    color="#94a3b8", zeroline=False,
)
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# ─────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────
sales_all, orders_raw, products, customers, reviews = load_prepared_data()
brazil_geojson, sigla_key = load_brazil_geojson()
available_years = sorted(sales_all["year"].unique(), reverse=True)

MONTH_MAP = {
    "All Months": None,
    **{
        name: i + 1
        for i, name in enumerate(
            ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November", "December"]
        )
    },
}

# ─────────────────────────────────────────────────────────────
# Header – title left, filters right
# ─────────────────────────────────────────────────────────────
hdr_l, hdr_r = st.columns([3, 2])

with hdr_l:
    st.markdown(
        '<h1 style="color:#f1f5f9;margin:0;padding:10px 0 0;">'
        "E-Commerce Sales Dashboard</h1>",
        unsafe_allow_html=True,
    )

with hdr_r:
    yr_col, mo_col = st.columns(2)
    with yr_col:
        sel_year: int = st.selectbox("Year", available_years)
    with mo_col:
        sel_month_label: str = st.selectbox("Month", list(MONTH_MAP.keys()))
        sel_month = MONTH_MAP[sel_month_label]

comp_year = sel_year - 1
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Filter datasets for selected period
# ─────────────────────────────────────────────────────────────
sales_cur = dl.filter_by_period(sales_all, sel_year, sel_month)
sales_pri = dl.filter_by_period(sales_all, comp_year, sel_month)

# Revenue
rev_cur = bm.total_revenue(sales_cur)
rev_pri = bm.total_revenue(sales_pri)
rev_pct = (rev_cur - rev_pri) / rev_pri * 100 if rev_pri > 0 else None

# AOV
aov_cur = bm.average_order_value(sales_cur)
aov_pri = bm.average_order_value(sales_pri)
aov_pct = (aov_cur - aov_pri) / aov_pri * 100 if aov_pri > 0 else None

# Orders
ord_cur = bm.order_count(sales_cur)
ord_pri = bm.order_count(sales_pri)
ord_pct = (ord_cur - ord_pri) / ord_pri * 100 if ord_pri > 0 else None

# Monthly growth (avg MoM for the selected period)
mom_series = bm.monthly_revenue_growth(sales_cur).dropna()
avg_mom = mom_series.mean() * 100 if len(mom_series) > 0 else 0.0

# Reviews & delivery
review_cur = dl.build_review_delivery_data(sales_cur, reviews)
review_cur["delivery_time"] = review_cur["delivery_speed"].apply(dl.categorize_delivery_speed)
avg_score = bm.average_review_score(review_cur)
avg_del = bm.average_delivery_time(review_cur)

review_pri = dl.build_review_delivery_data(sales_pri, reviews)
review_pri["delivery_time"] = review_pri["delivery_speed"].apply(dl.categorize_delivery_speed)
avg_del_pri = bm.average_delivery_time(review_pri)
del_pct = (avg_del - avg_del_pri) / avg_del_pri * 100 if avg_del_pri > 0 else None

# ─────────────────────────────────────────────────────────────
# KPI Row – 4 cards
# ─────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f"""
<div class="card kpi-card">
  <div class="metric-label">Total Revenue</div>
  <div class="metric-value">{fmt_k(rev_cur)}</div>
  <div class="metric-footer">{trend_badge(rev_pct)}<span>vs {comp_year}</span></div>
</div>""",
        unsafe_allow_html=True,
    )

with k2:
    mom_color = "#22c55e" if avg_mom >= 0 else "#ef4444"
    st.markdown(
        f"""
<div class="card kpi-card">
  <div class="metric-label">Monthly Growth</div>
  <div class="metric-value" style="color:{mom_color};">{avg_mom:+.2f}%</div>
  <div class="metric-footer"><span>Avg month-over-month</span></div>
</div>""",
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        f"""
<div class="card kpi-card">
  <div class="metric-label">Avg Order Value</div>
  <div class="metric-value">{fmt_k(aov_cur)}</div>
  <div class="metric-footer">{trend_badge(aov_pct)}<span>vs {comp_year}</span></div>
</div>""",
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f"""
<div class="card kpi-card">
  <div class="metric-label">Total Orders</div>
  <div class="metric-value">{ord_cur:,}</div>
  <div class="metric-footer">{trend_badge(ord_pct)}<span>vs {comp_year}</span></div>
</div>""",
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Charts – row 1
# ─────────────────────────────────────────────────────────────
ch1, ch2 = st.columns(2)

# ── Revenue trend line chart ─────────────────────────────────
with ch1:
    m_cur = bm.monthly_revenue(sales_cur)
    m_pri = bm.monthly_revenue(sales_pri)
    tv, tt = make_yticks(list(m_cur.values) + list(m_pri.values))

    fig1 = go.Figure()

    if len(m_pri) > 0:
        fig1.add_trace(
            go.Scatter(
                x=[MONTH_NAMES[i - 1] for i in m_pri.index],
                y=m_pri.values,
                name=str(comp_year),
                mode="lines+markers",
                line=dict(color="#64748b", dash="dash", width=2),
                marker=dict(size=4),
                hovertemplate="%{x}: %{customdata}<extra></extra>",
                customdata=[fmt_k(v) for v in m_pri.values],
            )
        )

    if len(m_cur) > 0:
        fig1.add_trace(
            go.Scatter(
                x=[MONTH_NAMES[i - 1] for i in m_cur.index],
                y=m_cur.values,
                name=str(sel_year),
                mode="lines+markers",
                line=dict(color="#3b82f6", width=2.5),
                marker=dict(size=5),
                fill="tozeroy",
                fillcolor="rgba(59,130,246,0.08)",
                hovertemplate="%{x}: %{customdata}<extra></extra>",
                customdata=[fmt_k(v) for v in m_cur.values],
            )
        )

    fig1.update_layout(
        title="Revenue Trend",
        xaxis=dict(**_XAX),
        yaxis=dict(**_YAX, tickvals=tv, ticktext=tt),
        hovermode="x unified",
        **_LAYOUT,
    )
    st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar": False})

# ── Top 10 categories bar chart ──────────────────────────────
with ch2:
    s_cats = dl.build_sales_with_categories(sales_cur, products)
    cat_rev = bm.revenue_by_category(s_cats).head(10).sort_values()  # ascending → highest on top

    span = cat_rev.values.max() - cat_rev.values.min()
    norm = (cat_rev.values - cat_rev.values.min()) / max(span, 1)
    # Blues scale: 0.25 (light) → 0.85 (dark); lower value = lighter shade
    bar_colors = pc.sample_colorscale("Blues", [0.25 + n * 0.6 for n in norm])

    tv2, tt2 = make_yticks(list(cat_rev.values))

    fig2 = go.Figure(
        go.Bar(
            x=cat_rev.values,
            y=[c.replace("_", " ").title() for c in cat_rev.index],
            orientation="h",
            marker_color=bar_colors,
            hovertemplate="%{y}: %{customdata}<extra></extra>",
            customdata=[fmt_k(v) for v in cat_rev.values],
            text=[fmt_k(v) for v in cat_rev.values],
            textposition="outside",
            textfont=dict(size=10, color="#94a3b8"),
        )
    )
    fig2.update_layout(
        title="Top 10 Categories by Revenue",
        xaxis=dict(**_XAX, tickvals=tv2, ticktext=tt2,
                   range=[0, cat_rev.max() * 1.3]),
        yaxis=dict(color="#94a3b8", linecolor="#334155",
                   tickfont=dict(size=10)),
        **_LAYOUT,
    )
    st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Charts – row 2
# ─────────────────────────────────────────────────────────────
ch3, ch4 = st.columns(2)

# ── Revenue by state – Brazil choropleth ─────────────────────
with ch3:
    s_geo = dl.build_sales_with_geography(sales_cur, orders_raw, customers)
    state_rev = bm.revenue_by_state(s_geo)
    tv3, tt3 = make_yticks(state_rev["price"].tolist())

    if brazil_geojson and sigla_key:
        fig3 = px.choropleth(
            state_rev,
            geojson=brazil_geojson,
            locations="customer_state",
            featureidkey=f"properties.{sigla_key}",
            color="price",
            color_continuous_scale="Blues",
            custom_data=["customer_state", "price"],
        )
        fig3.update_traces(
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Revenue: %{customdata[1]:,.0f}<extra></extra>"
            )
        )
        fig3.update_geos(fitbounds="locations", visible=False, bgcolor="#1e293b")
        fig3.update_coloraxes(
            colorbar=dict(
                title="Revenue",
                tickvals=tv3,
                ticktext=tt3,
                tickcolor="#94a3b8",
                outlinecolor="#334155",
                bgcolor="#1e293b",
                title_font_color="#94a3b8",
                tickfont_color="#94a3b8",
            )
        )
        fig3.update_layout(
            title="Revenue by State",
            geo=dict(bgcolor="#1e293b", showframe=False),
            **_LAYOUT,
        )
    else:
        # Fallback: horizontal bar chart if GeoJSON is unavailable
        top15 = state_rev.head(15).sort_values("price")
        norm3 = (top15["price"].values - top15["price"].min()) / max(
            top15["price"].max() - top15["price"].min(), 1
        )
        colors3 = pc.sample_colorscale("Blues", [0.25 + n * 0.6 for n in norm3])
        fig3 = go.Figure(
            go.Bar(
                x=top15["price"],
                y=top15["customer_state"],
                orientation="h",
                marker_color=colors3,
                hovertemplate="%{y}: %{customdata}<extra></extra>",
                customdata=[fmt_k(v) for v in top15["price"]],
            )
        )
        fig3.update_layout(
            title="Revenue by State",
            xaxis=dict(**_XAX, tickvals=tv3, ticktext=tt3),
            yaxis=dict(color="#94a3b8", linecolor="#334155"),
            **_LAYOUT,
        )

    st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar": False})

# ── Satisfaction vs delivery time ────────────────────────────
with ch4:
    BUCKETS = ["1-3 days", "4-7 days", "8+ days"]
    bucket_df = bm.review_score_by_delivery_bucket(review_cur)
    bucket_df["delivery_time"] = pd.Categorical(
        bucket_df["delivery_time"], categories=BUCKETS, ordered=True
    )
    bucket_df = bucket_df.sort_values("delivery_time")

    fig4 = go.Figure(
        go.Bar(
            x=bucket_df["delivery_time"].astype(str),
            y=bucket_df["avg_review_score"],
            marker_color=["#22c55e", "#3b82f6", "#f59e0b"],
            width=0.4,
            text=[f"{v:.2f}" for v in bucket_df["avg_review_score"]],
            textposition="outside",
            textfont=dict(color="#94a3b8", size=11),
            hovertemplate="%{x}: %{y:.2f}<extra></extra>",
        )
    )
    fig4.update_layout(
        title="Avg Review Score by Delivery Time",
        xaxis=dict(**_XAX, title="Delivery Time"),
        yaxis=dict(**_YAX, title="Avg Review Score", range=[0, 5.8]),
        **_LAYOUT,
    )
    st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar": False})

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Bottom Row – 2 cards
# ─────────────────────────────────────────────────────────────
b1, b2 = st.columns(2)

with b1:
    # Delivery time: a decrease is a positive signal → good_when_negative=True
    st.markdown(
        f"""
<div class="card bottom-card">
  <div class="metric-label">Avg Delivery Time</div>
  <div style="display:flex;align-items:baseline;gap:8px;margin:6px 0 4px;">
    <div class="metric-value-lg">{avg_del:.1f}</div>
    <span style="font-size:16px;color:#64748b;font-weight:500;">days</span>
  </div>
  <div class="metric-footer">
    {trend_badge(del_pct, good_when_negative=True)}<span>vs {comp_year}</span>
  </div>
</div>""",
        unsafe_allow_html=True,
    )

with b2:
    filled = round(avg_score)
    stars_str = "★" * filled + "☆" * (5 - filled)
    st.markdown(
        f"""
<div class="card bottom-card">
  <div class="metric-label">Review Score</div>
  <div style="display:flex;align-items:baseline;gap:12px;margin:6px 0 4px;">
    <div class="metric-value-lg">{avg_score:.2f}</div>
    <div class="stars">{stars_str}</div>
  </div>
  <div class="metric-subtitle">Average Review Score</div>
</div>""",
        unsafe_allow_html=True,
    )
