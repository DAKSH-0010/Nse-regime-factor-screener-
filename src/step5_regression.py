"""Step 5: what explains the results?

Regression: each strategy's monthly return above the risk-free rate is regressed on the market's, and then
on the market's plus a size factor (small companies minus large ones). What is left is alpha.

Regimes: how each strategy did against the index in each regime, and whether momentum really
lagged low volatility in fearful months, as the regime weights assumed.

Reads:  results/monthly_returns.csv and index levels from step 4
Writes: results/factor_regression.csv, results/excess_by_regime.csv and results/fearful_months.csv
"""
import numpy as np
import pandas as pd

from common import RESULTS, RISK_FREE, newey_west
from step4_backtest import load_indices


def size_factor(indices, start, dates):
    """Small-company index return minus large-company index return for each holding period."""
    levels = pd.DataFrame([indices.loc[:day].iloc[-1] for day in [start, *dates]])
    returns = levels.pct_change().iloc[1:]
    return (returns["NIFTY SMALLCAP 250"] - returns["NIFTY 100"]).to_numpy()


def regression_table(main_runs, indices, first_trade):
    rows = []
    for name, run in main_runs.groupby("strategy", sort=False):
        excess, market = run["ret"] - RISK_FREE, (run["bench"] - RISK_FREE).to_numpy()
        size = size_factor(indices, first_trade, run["date"])
        one, one_t, _ = newey_west(excess, market)
        two, two_t, r_squared = newey_west(excess, np.column_stack([market, size]))
        rows.append({
            "strategy": name,
            "alpha_market_only": 1200 * one[0], "t_alpha_market_only": one_t[0],
            "alpha": 1200 * two[0], "t_alpha": two_t[0],
            "market_exposure": two[1], "size_exposure": two[2], "t_size": two_t[2], "r_squared": r_squared,
        })
    return pd.DataFrame(rows).round(3)


def excess_by_regime(main_runs):
    """Average monthly return above the index in each regime, in percentage points."""
    excess = main_runs.assign(excess=100 * (main_runs["ret"] - main_runs["bench"]))
    table = excess.pivot_table(index="regime", columns="strategy", values="excess", sort=False)
    table["months"] = main_runs.groupby("regime")["date"].nunique()
    return table.sort_index().round(2)


def fearful_months(main_runs):
    """Momentum minus low volatility in fearful months, split by whether the index rose or fell."""
    returns = main_runs.pivot(index="date", columns="strategy", values="ret")
    gap = 100 * (returns["Momentum 12-1"] - returns["Low volatility"])
    months = main_runs.drop_duplicates("date").set_index("date")
    fearful = months["regime"].str.startswith("Fearful")
    groups = {
        "All fearful months": fearful,
        "Fearful, index rose": fearful & (months["bench"] > 0),
        "Fearful, index fell": fearful & (months["bench"] <= 0),
    }
    return pd.DataFrame([
        {"months_included": name, "months": int(chosen.sum()), "momentum_minus_low_vol": gap[chosen].mean(),
         "t": gap[chosen].mean() / gap[chosen].std() * np.sqrt(chosen.sum())}
        for name, chosen in groups.items()
    ]).round(2)


def main():
    monthly = pd.read_csv(RESULTS / "monthly_returns.csv", parse_dates=["date"])
    main_runs = monthly[monthly["buffer"] & (monthly["cost_x"] == 1) & (monthly["regime_def"] == "regime")]

    regression = regression_table(main_runs, load_indices(), pd.Timestamp("2020-01-01"))
    regression.to_csv(RESULTS / "factor_regression.csv", index=False)
    by_regime = excess_by_regime(main_runs)
    by_regime.to_csv(RESULTS / "excess_by_regime.csv")
    fearful = fearful_months(main_runs)
    fearful.to_csv(RESULTS / "fearful_months.csv", index=False)
    for table in (regression, by_regime.reset_index(), fearful):
        print(table.to_string(index=False), "\n")


if __name__ == "__main__":
    main()
