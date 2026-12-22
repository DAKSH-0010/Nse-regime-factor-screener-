import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from shared import MAIN, MOMENTUM, LOW_VOL, MOMENTUM_WEIGHT, load_regimes, pick_run, style

regimes = load_regimes()
latest = regimes.iloc[-1]
span = [regimes["signal_month_end"].min(), regimes["signal_month_end"].max()]


def shade(fig, flags):
    """Shade each month whose month-end reading is True."""
    for end, flag in zip(regimes["signal_month_end"], flags):
        if flag:
            fig.add_vrect(
                x0=end - pd.offsets.MonthBegin(1), x1=end + pd.Timedelta(days=1),
                fillcolor="#666666", opacity=0.14, line_width=0, layer="below",
            )


st.title("Macro regimes")
weight = MOMENTUM_WEIGHT[latest["regime"]]
st.markdown(
    f"**Regime for {latest['applies_to_month']:%B %Y}: {latest['regime'].lower().replace(' + ', ' with ')}.** "
    f"The regime-aware mix puts {weight:.0%} on momentum and {1 - weight:.0%} on low volatility."
)
st.markdown(
    f"At the end of {latest['signal_month_end']:%B %Y}, India VIX was {latest['vix']:.1f} against a 12-month median of "
    f"{latest['vix_med12m']:.1f}. The US 10-year yield had changed by {latest['us10y_chg3m']:+.2f} points in three months."
)

st.subheader("Is the market fearful?")
fig = go.Figure()
fig.add_scatter(x=regimes["signal_month_end"], y=regimes["vix"], name="India VIX",
                line=dict(color="#257de0", width=2), hovertemplate="%{y:.1f}")
fig.add_scatter(x=regimes["signal_month_end"], y=regimes["vix_med12m"], name="12-month median",
                line=dict(color="#666666", width=2, dash="dash"), hovertemplate="%{y:.1f}")
shade(fig, regimes["vix"] > regimes["vix_med12m"])
fig.update_xaxes(hoverformat="%b %Y", range=span)
st.plotly_chart(style(fig, 300), width="stretch")
st.caption("Shaded: VIX was above its 12-month median, so the following month is labelled fearful.")

st.subheader("Are US interest rates rising?")
fig = go.Figure()
fig.add_scatter(x=regimes["signal_month_end"], y=regimes["us10y"], name="US 10-year yield",
                line=dict(color="#257de0", width=2), hovertemplate="%{y:.2f}%")
shade(fig, regimes["us10y_chg3m"] > 0)
fig.update_yaxes(ticksuffix="%")
fig.update_xaxes(hoverformat="%b %Y", range=span)
st.plotly_chart(style(fig, 260), width="stretch")
st.caption("Shaded: the yield was higher than three months earlier, so the following month is labelled rising yields.")

st.subheader("How each strategy did against the index")
runs = {s: pick_run(s) for s in MAIN}
excess = pd.DataFrame({s: r["ret"] - r["bench"] for s, r in runs.items()})
label = runs[MAIN[0]]["regime"]
table = excess.groupby(label).mean()
table.insert(0, "Months", label.value_counts())
table = table.reindex(MOMENTUM_WEIGHT)
table.index = [r.replace(" + ", ", ") for r in table.index]
table.index.name = "Regime"
st.table(table.style.format({**{s: "{:+.2%}" for s in MAIN}, "Months": "{:.0f}"}))
st.caption("Average monthly return minus the NIFTY 500 TRI's, after costs.")

fearful = label.str.startswith("Fearful")
index = runs[MAIN[0]]["bench"][fearful]
gap = (runs[MOMENTUM]["ret"] - runs[LOW_VOL]["ret"])[fearful]
st.info(
    f"**Why switching did not help:** the index rose in {(index > 0).sum()} of the {fearful.sum()} fearful months, "
    f"so the label did not warn of falls. In the {(index <= 0).sum()} fearful months when it did fall, low volatility "
    f"beat momentum by {-gap[index <= 0].mean() * 100:.1f} percentage points a month on average."
)
