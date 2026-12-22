import pandas as pd
import streamlit as st

from shared import (
    FIXED, INDEX, MAIN, REGIME, growth_chart, growth_of_100, load_regression,
    performance_table, show_performance, snapshot_date,
)

table = performance_table()
yearly = table["Return a year"]
largest_t = load_regression().set_index("strategy").loc[[FIXED, REGIME], "t_alpha_2f"].max()

st.title("Does switching factors by macro regime beat a simple 50/50 mix?")
st.markdown(
    f"### Not in this test: {yearly[REGIME]:.1%} a year against {yearly[FIXED]:.1%}, after costs."
)
st.markdown(
    f"Both beat the NIFTY 500 TRI's {yearly[INDEX]:.1%}, but neither edge is statistically proven "
    f"(largest t-statistic {largest_t:.2f}; about 2 is the usual bar)."
)

cards = st.columns(3)
for card, name in zip(cards, [FIXED, REGIME, INDEX]):
    row = table.loc[name]
    card.metric(name, f"{row['Return a year']:.1%} a year", border=True)
    card.caption(f"Sharpe ratio {row['Sharpe ratio']:.2f} · worst fall {row['Worst fall']:.1%}")

st.subheader("What ₹100 became")
growth = growth_of_100()
st.plotly_chart(growth_chart(growth), width="stretch")
st.caption(
    "Log scale, so equal heights are equal percentage changes. 1 January 2020 to "
    f"{snapshot_date()}, after trading costs."
)
show_performance(table)

left, right = st.columns(2)
left.markdown(
    "#### The two factors\n"
    "- **Momentum 12-1** buys stocks that rose most over the past year, leaving out the latest month.\n"
    "- **Low volatility** buys stocks whose daily prices moved least over the past year.\n"
    "- The **fixed mix** weights them equally. The **regime-aware mix** changes the weights with "
    "market fear and US interest rates."
)
right.markdown(
    "#### How it was tested\n"
    "- Each month it holds 50 stocks, equally weighted, from the NIFTY 500 as it stood at the time.\n"
    "- It trades at the next day's close and pays 0.20% to 0.50% per trade.\n"
    "- It covers only 84 months, so treat it as early evidence. The **Out of sample** page tests the idea again on later months."
)

with st.expander("See the chart's values"):
    values = growth.round(1)
    values.index = pd.Index(values.index.strftime("%Y-%m-%d"), name="Date")
    st.dataframe(values, width="stretch")
