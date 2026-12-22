import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared import (
    CASH, FIXED, INDEX, MAIN, REGIME, growth_chart, growth_of_100, load_regression, performance,
    performance_table, pick_run, show_performance, style,
)

st.title("Does the result survive different choices?")
a, b = st.columns(2)
cost_x = a.radio("Trading costs", [1, 2], format_func={1: "Normal", 2: "Doubled"}.get, horizontal=True)
buffer = b.toggle("Rank buffer", value=True, help="Buy in the top 50 and sell only below rank 75, to trade less")

table = performance_table(buffer, cost_x, MAIN + [CASH])
ahead = table.loc[FIXED, "Return a year"] - table.loc[REGIME, "Return a year"]
st.markdown(
    f"With these settings the fixed mix finishes **{abs(ahead) * 100:.1f} percentage points a year "
    f"{'ahead of' if ahead > 0 else 'behind'}** the regime-aware mix."
)
show_performance(table)
st.plotly_chart(growth_chart(growth_of_100(buffer, cost_x)), width="stretch")
st.caption("Value of ₹100 on a log scale. The cash rule moves half the portfolio to cash when the market is fearful and yields are rising.")

st.subheader("What if a regime were defined differently?")
definitions = {
    "Main: VIX above 12-month median, 3-month yield change": "regime",
    "VIX above a fixed 20, 3-month yield change": "regime_vix20",
    "VIX above 12-month median, 6-month yield change": "regime_yld6m",
}
rows = {name: performance(pick_run(REGIME, regime_def=key)["ret"]) for name, key in definitions.items()}
rows["Fixed 50/50 mix, for comparison"] = performance(pick_run(FIXED)["ret"])
other = pd.DataFrame(rows).T
other.index.name = "Regime definition"
show_performance(other)
st.caption(
    "Normal costs with the buffer on. One alternative beats the fixed mix on Sharpe ratio and one does worse. "
    "Choosing the best one after seeing this would be fitting the model to the past."
)

st.subheader("Is it skill, or just exposure to the market and small companies?")
reg = load_regression().set_index("strategy").loc[MAIN]
order = reg["alpha_capm_yr"].sort_values().index
fig = go.Figure()
for name in order:
    fig.add_scatter(x=[reg.loc[name, "alpha_capm_yr"], reg.loc[name, "alpha_2f_yr"]], y=[name, name], mode="lines",
                    line=dict(color="#cccccc", width=2), showlegend=False, hoverinfo="skip")
for column, title, colour in [("alpha_capm_yr", "After market exposure only", "#999999"),
                              ("alpha_2f_yr", "After market and size exposure", "#257de0")]:
    fig.add_scatter(x=reg.loc[order, column], y=list(order), mode="markers", name=title,
                    marker=dict(color=colour, size=13), hovertemplate="%{y}: %{x:.1f}% a year<extra></extra>")
style(fig, 280)
fig.update_layout(hovermode="closest")
fig.update_xaxes(ticksuffix="%", rangemode="tozero", showgrid=True, gridcolor="#eeeeee")
fig.update_yaxes(showgrid=False)
st.plotly_chart(fig, width="stretch")
st.caption("Alpha: the yearly return left over once each exposure is accounted for.")

shown = reg[["alpha_2f_yr", "t_alpha_2f", "beta_mkt", "beta_smb", "t_smb"]].rename(columns={
    "alpha_2f_yr": "Alpha a year", "t_alpha_2f": "Alpha t-stat", "beta_mkt": "Market exposure",
    "beta_smb": "Size exposure", "t_smb": "Size t-stat"})
shown.index.name = "Strategy"
st.table(shown.style.format({"Alpha a year": "{:.1f}%", "Alpha t-stat": "{:.2f}", "Market exposure": "{:.2f}",
                             "Size exposure": "{:.2f}", "Size t-stat": "{:.2f}"}))
st.markdown(
    f"Size exposure explains much of momentum's lead. No alpha here reaches a t-statistic of about 2 "
    f"(the highest is {reg['t_alpha_2f'].max():.2f}), so none is statistically significant. "
    "This regression uses normal costs with the buffer on, whatever is selected above."
)
