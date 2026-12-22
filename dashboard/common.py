"""Data loading, performance measures and chart styling shared by all pages."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"
RISK_FREE = 1.06 ** (1 / 12) - 1  # 6% a year, as a monthly rate

FIXED = "Fixed 50/50 mix"
MOMENTUM = "Momentum 12-1"
LOW_VOL = "Low volatility"
REGIME = "Regime-aware mix"
CASH = "Regime-aware with cash rule"
INDEX = "NIFTY 500 TRI"
LEARNED = "Learned mix"
LEARNED_REGIME = "Learned calm and fearful mixes"
MAIN = [FIXED, MOMENTUM, LOW_VOL, REGIME]

# Names used in the data files -> names shown on screen
NAMES = {"Static 50/50": FIXED, "Regime-aware": REGIME, "Regime-aware + cash": CASH}

# One colour per strategy, the same on every page
COLOURS = {
    FIXED: "#257de0",
    MOMENTUM: "#f47230",
    LOW_VOL: "#00b894",
    REGIME: "#6a4ce2",
    INDEX: "#666666",
    LEARNED: "#b07d00",
    LEARNED_REGIME: "#6a4ce2",
}

# Share given to momentum in each regime; the rest goes to low volatility
MOMENTUM_WEIGHT = {
    "Calm + falling yields": 0.7,
    "Calm + rising yields": 0.5,
    "Fearful + falling yields": 0.3,
    "Fearful + rising yields": 0.2,
}


@st.cache_data
def load_meta():
    return json.loads((DATA / "meta.json").read_text())


@st.cache_data
def load_returns():
    df = pd.read_csv(DATA / "monthly_returns.csv", parse_dates=["date"])
    df["strategy"] = df["strategy"].replace(NAMES)
    return df


@st.cache_data
def load_screener():
    return pd.read_csv(DATA / "screener.csv", keep_default_na=False)


@st.cache_data
def load_regimes():
    return pd.read_csv(DATA / "regimes.csv", parse_dates=["signal_month_end", "applies_to_month"])


@st.cache_data
def load_regression():
    df = pd.read_csv(DATA / "factor_regression.csv")
    df["strategy"] = df["strategy"].replace(NAMES)
    return df


@st.cache_data
def load_walk_forward():
    """Monthly returns by strategy for the test months, and the weights chosen each year."""
    returns = pd.read_csv(DATA / "walk_forward_returns.csv", parse_dates=["date"])
    weights = pd.read_csv(DATA / "walk_forward_weights.csv")
    return returns.pivot(index="date", columns="strategy", values="ret"), weights


def snapshot_date():
    d = pd.Timestamp(load_meta()["snapshot"])
    return f"{d.day} {d:%B %Y}"


def pick_run(strategy, buffer=True, cost_x=1, regime_def="regime"):
    """The 84 monthly results of one backtest."""
    df = load_returns()
    run = df[
        (df["strategy"] == strategy)
        & (df["buffer"] == buffer)
        & (df["cost_x"] == cost_x)
        & (df["regime_def"] == regime_def)
    ]
    return run.set_index("date").sort_index()


def performance(returns):
    """Yearly return, volatility, Sharpe ratio, worst fall and final value of Rs 100."""
    growth = (1 + returns).cumprod()
    peak = growth.cummax().clip(lower=1)  # the starting value counts as a peak
    return {
        "Return a year": growth.iloc[-1] ** (12 / len(returns)) - 1,
        "Volatility": returns.std() * np.sqrt(12),
        "Sharpe ratio": (returns - RISK_FREE).mean() / returns.std() * np.sqrt(12),
        "Worst fall": (growth / peak - 1).min(),
        "₹100 became": 100 * growth.iloc[-1],
    }


def performance_table(buffer=True, cost_x=1, strategies=MAIN):
    rows = {s: performance(pick_run(s, buffer, cost_x)["ret"]) for s in strategies}
    rows[INDEX] = performance(pick_run(FIXED)["bench"])
    table = pd.DataFrame(rows).T
    table.index.name = "Strategy"
    return table


def show_performance(table):
    styled = table.style.format(
        {
            "Return a year": "{:.1%}",
            "Volatility": "{:.1%}",
            "Sharpe ratio": "{:.2f}",
            "Worst fall": "{:.1%}",
            "₹100 became": "₹{:,.0f}",
        }
    )
    st.table(styled)


def growth_of_100(buffer=True, cost_x=1):
    """Value of Rs 100 over time for the main strategies and the index."""
    series = {s: pick_run(s, buffer, cost_x)["ret"] for s in MAIN}
    series[INDEX] = pick_run(FIXED)["bench"]
    growth = 100 * (1 + pd.DataFrame(series)).cumprod()
    growth.loc[pd.Timestamp(load_meta()["start"])] = 100
    return growth.sort_index()


def style(fig, height=430, right=20):
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=right, t=10, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color="#191919", size=13),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def growth_chart(growth):
    fig = go.Figure()
    for name in growth.columns:
        fig.add_scatter(
            x=growth.index,
            y=growth[name],
            name=name,
            mode="lines",
            line=dict(color=COLOURS[name], width=2, dash="dash" if name == INDEX else "solid"),
            hovertemplate="₹%{y:.0f}",
        )
    ticks = [75, 100, 150, 200, 300, 400]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"₹{t}" for t in ticks])
    fig.update_xaxes(hoverformat="%d %b %Y")
    return style(fig)
