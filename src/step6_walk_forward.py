"""Step 6: if past data picks the weights, does regime switching beat a fixed 50/50 mix?

At each year-end, choose the momentum share that had the best Sharpe ratio so far and use it
for the next 12 months only. Two versions are tested: one share for all months, and separate
shares for calm and fearful months. Only months that were not used for learning are reported.

Reads:  the files made by steps 1 to 4
Writes: results/walk_forward_summary.csv, results/walk_forward_weights.csv,
        results/walk_forward_returns.csv and results/walk_forward_growth.png
"""
import itertools

import matplotlib
import numpy as np
import pandas as pd

from common import INTERIM, RESULTS, RISK_FREE, load_membership, newey_west
from step4_backtest import load_indices, mix, run, score_stocks, summarise, trading_calendar

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRID = (0.20, 0.35, 0.50, 0.65, 0.80)  # momentum shares it may choose from
FIXED = (0.50, 0.50)                   # (calm, fearful)
ONE_MIX = [(share, share) for share in GRID]
TWO_MIXES = list(itertools.product(GRID, GRID))
YEARS = range(2020, 2027)


def share_for(pair, regime):
    calm, fearful = pair
    return fearful if regime.startswith("Fearful") else calm


def sharpe(returns):
    return (returns - RISK_FREE).mean() / returns.std() * np.sqrt(12)


def best_pair(candidates, returns, known):
    """The candidate with the highest Sharpe ratio in the known months. Ties go nearest 50/50."""
    def rank(pair):
        distance = abs(pair[0] - 0.5) + abs(pair[1] - 0.5)
        return round(sharpe(returns[pair][known]), 10), -distance
    return max(candidates, key=rank)


def learn(candidates, returns, ends, signals, first_year):
    """The pair used in each year. Before first_year there is too little history, so 50/50."""
    chosen = {}
    for number, year in enumerate(YEARS):
        year_end_signal = signals[12 * number]              # the day the January portfolio is chosen
        known = np.array([end <= year_end_signal for end in ends])  # months that had finished by then
        chosen[year] = FIXED if year < first_year else best_pair(candidates, returns, known)
    return chosen


def draw_growth(runs, start):
    """Value of Rs 100 over the main test period, January 2023 onwards."""
    colours = {"Learned mix": "#b07d00", "Fixed 50/50 mix": "#257de0",
               "Learned calm and fearful mixes": "#6a4ce2", "NIFTY 500 TRI": "#666666"}
    figure, axis = plt.subplots(figsize=(10, 5))
    for name, colour in colours.items():
        growth = pd.concat([pd.Series({start: 100.0}), 100 * (1 + runs[name].set_index("date")["ret"]).cumprod()])
        axis.plot(growth.index, growth, color=colour, linewidth=2, linestyle="--" if name == "NIFTY 500 TRI" else "-")
        axis.annotate(f"{name}  ₹{growth.iloc[-1]:.0f}", (growth.index[-1], growth.iloc[-1]), xytext=(8, 0),
                      textcoords="offset points", va="center", fontsize=9)
    axis.yaxis.set_major_formatter(lambda value, _: f"₹{value:.0f}")
    axis.grid(axis="y", color="#eeeeee")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.set_title("What ₹100 became out of sample, January 2023 to December 2026, after costs", loc="left", fontsize=11)
    figure.subplots_adjust(left=0.06, right=0.74, top=0.92, bottom=0.07)
    figure.savefig(RESULTS / "walk_forward_growth.png", dpi=150)
    plt.close(figure)


def main():
    prices = pd.read_csv(INTERIM / "prices.csv.gz", index_col=0, parse_dates=True)
    traded_value = pd.read_csv(INTERIM / "traded_value.csv.gz", index_col=0, parse_dates=True)
    regimes = pd.read_csv(RESULTS / "regimes.csv")["regime"].tolist()
    index = load_indices()["NIFTY 500"].dropna()
    membership = load_membership()
    signals, trades = trading_calendar(prices.index)
    scored = [
        score_stocks(prices, traded_value, day,
                     membership.get(day + pd.offsets.MonthEnd(0), membership[min(membership)]))
        for day in signals
    ]
    prices = prices.ffill()

    def backtest(pairs):
        """One pair per month, run through the same engine as step 4."""
        month = iter(pairs)
        def strategy(stocks, regime):
            return mix(share_for(next(month), regime))(stocks, regime)
        return run(strategy, scored, regimes, prices, trades, index)

    trials = {pair: backtest([pair] * len(signals)) for pair in TWO_MIXES}
    returns = {pair: result["ret"].to_numpy() for pair, result in trials.items()}

    summaries, weights, monthly = [], [], []
    for first_year in (2023, 2022):
        test = np.arange(len(signals)) >= 12 * (first_year - 2020)
        fixed = trials[FIXED]
        runs = {"Fixed 50/50 mix": fixed}
        for name, candidates in {"Learned mix": ONE_MIX, "Learned calm and fearful mixes": TWO_MIXES}.items():
            chosen = learn(candidates, returns, trades[1:], signals, first_year)
            runs[name] = backtest([chosen[2020 + i // 12] for i in range(len(signals))])
            weights += [{"first_test_year": first_year, "strategy": name, "year": year,
                         "momentum_when_calm": pair[0], "momentum_when_fearful": pair[1]}
                        for year, pair in chosen.items() if year >= first_year]
        runs["NIFTY 500 TRI"] = fixed.assign(ret=fixed["bench"], turnover=0.0, cost=0.0)
        for name, result in runs.items():
            result = result[test].reset_index(drop=True)
            gap = result["ret"] - fixed["ret"][test].reset_index(drop=True)
            row = {"first_test_year": first_year, "strategy": name, "months": len(result),
                   **summarise(result["ret"], result["bench"]), "turnover_a_year": result["turnover"].mean() * 12}
            if gap.abs().sum() > 0:
                average, t_stat, _ = newey_west(gap, np.empty((len(gap), 0)))
                row |= {"gap_to_fixed_a_year": 12 * average[0], "gap_t": t_stat[0],
                        "months_ahead_of_fixed": int((gap > 0).sum())}
            summaries.append(row)
            runs[name] = result
            monthly.append(result.assign(first_test_year=first_year, strategy=name))
        if first_year == 2023:
            draw_growth(runs, trades[36])

    summary = pd.DataFrame(summaries)
    summary.to_csv(RESULTS / "walk_forward_summary.csv", index=False)
    pd.DataFrame(weights).to_csv(RESULTS / "walk_forward_weights.csv", index=False)
    pd.concat(monthly)[["first_test_year", "strategy", "date", "regime", "ret", "cost", "turnover"]].to_csv(
        RESULTS / "walk_forward_returns.csv", index=False)
    print(summary.drop(columns=["beta", "alpha_a_year", "alpha_t"]).round(3).to_string(index=False))
    print(pd.DataFrame(weights).to_string(index=False))


if __name__ == "__main__":
    main()
