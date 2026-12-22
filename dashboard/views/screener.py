import plotly.graph_objects as go
import streamlit as st

from common import (
    COLOURS, FIXED, LOW_VOL, MAIN, MOMENTUM, MOMENTUM_WEIGHT, REGIME, load_meta,
    load_regimes, load_screener, snapshot_date, style,
)

TOP = 50
stocks = load_screener()
regime = load_regimes().iloc[-1]["regime"]
momentum_share = {MOMENTUM: 1.0, LOW_VOL: 0.0, FIXED: 0.5, REGIME: MOMENTUM_WEIGHT[regime]}

st.title("Stock screener")
st.markdown(
    f"Ranks {len(stocks)} NIFTY 500 stocks on prices to **{snapshot_date()}**. "
    "This is a research ranking, not advice to buy or sell."
)

a, b, c, d = st.columns([1.2, 1.4, 1.4, 1])
strategy = a.selectbox("Strategy", MAIN)
sectors = b.multiselect("Sector", sorted(stocks["sector"].unique()), placeholder="All sectors")
search = c.text_input("Company or symbol", placeholder="Searches every ranked stock").strip()
scope = d.radio("Show", [f"Top {TOP}", "All"], horizontal=True)

share = momentum_share[strategy]
stocks["score"] = share * stocks["z_momentum"] + (1 - share) * stocks["z_lowvol"]
stocks["rank"] = stocks["score"].rank(ascending=False, method="first").astype(int)
stocks = stocks.sort_values("rank")

st.caption(
    f"Score = {share:.0%} momentum + {1 - share:.0%} low volatility. "
    + (f"These are the weights for the current regime, {regime.lower().replace(' + ', ' with ')}. " if strategy == REGIME else "")
    + "A score of 0 is an average stock; higher is better."
)

view = stocks
if sectors:
    view = view[view["sector"].isin(sectors)]
if search:  # a search looks beyond the top 50
    view = view[
        view["company"].str.contains(search, case=False, regex=False)
        | view["symbol"].str.contains(search, case=False, regex=False)
    ]
elif scope != "All":
    view = view[view["rank"] <= TOP]

if view.empty:
    st.info(
        "No ranked stock matches. It may be outside the NIFTY 500, trade less than ₹10 crore a day, "
        "or have under a year of prices."
    )
else:
    st.dataframe(
        view.assign(momentum=view["momentum_12_1"] * 100, volatility=view["volatility_1y"] * 100)[
            ["rank", "company", "symbol", "sector", "score", "momentum", "volatility", "traded_value_cr"]
        ],
        hide_index=True,
        width="stretch",
        height=min(560, 38 + 35 * len(view)),
        column_config={
            "rank": st.column_config.NumberColumn("Rank", width="small"),
            "company": "Company",
            "symbol": "Symbol",
            "sector": "Sector",
            "score": st.column_config.NumberColumn("Score", format="%.2f"),
            "momentum": st.column_config.NumberColumn(
                "Momentum 12-1", format="%.1f%%", help="Price change from 12 months ago to 1 month ago"
            ),
            "volatility": st.column_config.NumberColumn(
                "Volatility", format="%.1f%%", help="How much daily prices moved over the past year, annualised"
            ),
            "traded_value_cr": st.column_config.NumberColumn(
                "Traded a day (₹ crore)", format="%.0f", help="Median over about three months"
            ),
        },
    )

st.subheader(f"Sectors in the top {TOP}")
counts = stocks[stocks["rank"] <= TOP]["sector"].value_counts().sort_values()
fig = go.Figure(
    go.Bar(
        x=counts.values, y=counts.index, orientation="h", text=counts.values, textposition="outside",
        marker=dict(color=COLOURS[strategy], cornerradius=4), hovertemplate="%{y}: %{x} stocks<extra></extra>",
        cliponaxis=False,
    )
)
style(fig, height=60 + 28 * len(counts))
fig.update_layout(hovermode="closest", bargap=0.35)
fig.update_xaxes(visible=False)
fig.update_yaxes(showgrid=False)
st.plotly_chart(fig, width="stretch")
st.caption(
    f"All {TOP} stocks for this strategy, whatever filters are set above. The list is a fresh ranking. A portfolio "
    "using the rank buffer could also still hold stocks ranked 51 to 75."
)
