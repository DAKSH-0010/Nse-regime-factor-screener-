import pandas as pd
import streamlit as st

from common import FIXED, INDEX, LEARNED, LEARNED_REGIME, growth_chart, load_walk_forward, performance, show_performance

ORDER = [LEARNED, FIXED, LEARNED_REGIME, INDEX]
returns, weights = load_walk_forward()
table = pd.DataFrame({name: performance(returns[name]) for name in ORDER}).T
table.index.name = "Strategy"
yearly = table["Return a year"]

st.title("What if past data chooses the weights?")
st.markdown(
    f"### Switching still did not help: {yearly[LEARNED_REGIME]:.1%} a year against {yearly[FIXED]:.1%} for 50/50."
)
st.markdown(
    "In the main test I set the regime weights myself, so maybe they were just wrong. Here, at each year-end, the "
    "weights with the best Sharpe ratio so far are used for the next 12 months only. The first three years are for "
    "learning, and only January 2023 to December 2026 is counted."
)
show_performance(table)

growth = 100 * (1 + returns[ORDER]).cumprod()
growth.loc[pd.Timestamp("2023-01-02")] = 100
st.plotly_chart(growth_chart(growth.sort_index()), width="stretch")
st.caption("Value of ₹100 on a log scale, after trading costs, with the rank buffer on.")

st.subheader("The momentum share it chose each year")
shares = weights.pivot(index="year", columns="strategy", values=["momentum_when_calm", "momentum_when_fearful"])
shown = pd.DataFrame({
    "One mix for all months": shares["momentum_when_calm"][LEARNED],
    "Calm months": shares["momentum_when_calm"][LEARNED_REGIME],
    "Fearful months": shares["momentum_when_fearful"][LEARNED_REGIME],
})
shown.index = pd.Index(shown.index.astype(str), name="Year")
st.table(shown.style.format("{:.0%}"))
st.markdown(
    "The share for fearful months keeps jumping between 65% and 20%. The choices were almost tied in the past data, "
    "so it was learning from noise.\n\n"
    "The single learned mix did best, but its lead over 50/50 is not statistically significant (t = 1.86; about 2 is "
    "the usual bar). It picked 65% momentum every year, and part of its lead came from smaller companies."
)
