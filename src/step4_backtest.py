"""Step 4: score the stocks each month, build portfolios and measure their returns.

At each month-end: take that month's NIFTY 500 members, drop illiquid stocks, score the
rest on momentum and low volatility, and buy the best 50 at the next day's close.

Reads:  the files made by steps 1 to 3, and index levels from NSE Indices
Writes: results/monthly_returns.csv, results/backtest_summary.csv and results/growth_of_100.png
"""
import json

import matplotlib
import numpy as np
import pandas as pd
import requests

from common import (
    INTERIM, RAW, REITS, RESULTS, RISK_FREE, SIGNAL_MONTHS, WEB_HEADERS, load_membership, newey_west,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HOLDINGS = 50
SELL_BELOW_RANK = 75        # with the buffer, a holding is sold only below this rank
MIN_TRADED_VALUE = 1e8      # Rs 10 crore a day

# Share of the score given to momentum in each regime; the rest goes to low volatility.
# Fixed before any backtest was run, and never tuned.
MOMENTUM_WEIGHT = {
    "Calm + falling yields": 0.7,
    "Calm + rising yields": 0.5,
    "Fearful + falling yields": 0.3,
    "Fearful + rising yields": 0.2,
}


def mix(share):
    return lambda stocks, regime: share * stocks["z_momentum"] + (1 - share) * stocks["z_lowvol"]


STRATEGIES = {
    "Momentum 12-1": mix(1.0),
    "Momentum 6m": lambda stocks, regime: stocks["z_momentum_6m"],
    "Low volatility": mix(0.0),
    "Fixed 50/50 mix": mix(0.5),
    "Regime-aware mix": lambda stocks, regime: mix(MOMENTUM_WEIGHT[regime])(stocks, regime),
}
CASH_RULE = "Regime-aware with cash rule"  # half in cash when fearful with rising yields


def load_indices():
    """Total return index levels, which include dividends."""
    path = RAW / "index_tri.csv"
    if not path.exists():
        url = "https://www.niftyindices.com/BackPage/getTotalReturnIndexString"
        levels = {}
        for name in ("NIFTY 500", "NIFTY 100", "NIFTY SMALLCAP 250"):
            rows = []
            for year in range(2019, 2027):
                start = "01-Dec-2019" if year == 2019 else f"01-Jan-{year}"
                end = "21-Dec-2026" if year == 2026 else f"31-Dec-{year}"
                query = f"{{'name':'{name}','startDate':'{start}','endDate':'{end}','indexName':'{name}'}}"
                reply = requests.post(url, json={"cinfo": query}, headers=WEB_HEADERS, timeout=60)
                reply.raise_for_status()
                rows += json.loads(reply.text)
            table = pd.DataFrame(rows).drop_duplicates("Date")
            dates = pd.to_datetime(table["Date"], format="%d %b %Y")
            levels[name] = pd.Series(table["TotalReturnsIndex"].astype(float).values, index=dates)
        pd.DataFrame(levels).sort_index().to_csv(path, index_label="date")
    return pd.read_csv(path, index_col=0, parse_dates=True)


def trading_calendar(days):
    """Signal days (last trading day of each month) and trade days (the next trading day)."""
    signals = [days[days <= month][-1] for month in SIGNAL_MONTHS]
    trades = [days[days > day][0] for day in signals] + [days[-1]]
    return signals, trades


def z_score(values):
    clipped = values.clip(values.quantile(0.01), values.quantile(0.99))
    return (clipped - clipped.mean()) / clipped.std()


def score_stocks(prices, traded_value, day, members):
    """Scores for every eligible stock, using only data known on that day."""
    prices, traded_value = prices.loc[:day], traded_value.loc[:day]
    filled = prices.ffill(limit=None)
    symbols = [s for s in sorted(members) if s in prices.columns and s not in REITS]
    liquidity = traded_value[symbols].tail(63).median().where(traded_value[symbols].tail(63).count() >= 40)
    symbols = liquidity[liquidity >= MIN_TRADED_VALUE].index

    def price(months_ago):
        return filled.loc[:day - pd.DateOffset(months=months_ago), symbols].iloc[-1]

    daily = prices[symbols].tail(253).pct_change(fill_method=None).tail(252)
    stocks = pd.DataFrame({
        "momentum": price(1) / price(12) - 1,  # skips the latest month
        "momentum_6m": price(1) / price(6) - 1,
        "volatility": daily.std().where(daily.count() >= 200) * np.sqrt(252),
        "traded_value": liquidity[symbols],
    }).dropna()

    rank = stocks["traded_value"].rank(ascending=False)
    stocks["cost"] = np.where(rank <= 100, 0.0020, np.where(rank <= 250, 0.0035, 0.0050))
    stocks["z_momentum"] = z_score(stocks["momentum"])
    stocks["z_momentum_6m"] = z_score(stocks["momentum_6m"])
    stocks["z_lowvol"] = -z_score(stocks["volatility"])
    return stocks


def choose(scores, held, buffer):
    """The 50 names to hold. With the buffer, holdings still ranked in the top 75 stay."""
    ranked = scores.sort_values(ascending=False)
    rank = ranked.rank(ascending=False)
    kept = [s for s in held if s in rank.index and rank[s] <= SELL_BELOW_RANK] if buffer else []
    new = [s for s in ranked.index if s not in kept][:max(0, HOLDINGS - len(kept))]
    return kept + new


def run(strategy, scored, regimes, prices, trades, index, buffer=True, cost_x=1, cash_rule=False):
    """Monthly results of one strategy after trading costs."""
    held, rows = pd.Series(dtype=float), []
    for i, stocks in enumerate(scored):
        regime = regimes[i]
        names = choose(strategy(stocks, regime), held.index, buffer)
        invested = 0.5 if cash_rule and regime == "Fearful + rising yields" else 1.0
        target = pd.Series(invested / len(names), index=names)

        everything = target.index.union(held.index)
        traded = (target.reindex(everything, fill_value=0) - held.reindex(everything, fill_value=0)).abs()
        cost = (traded * stocks["cost"].reindex(everything).fillna(0.005) * cost_x).sum()

        buy, sell = trades[i], trades[i + 1]
        returns = (prices.loc[sell, names] / prices.loc[buy, names] - 1).fillna(0)
        gross = (target * returns).sum()
        held = target * (1 + returns) / (1 + gross)  # weights drift as prices move
        benchmark = index.loc[:sell].iloc[-1] / index.loc[:buy].iloc[-1] - 1
        rows.append((sell, regime, gross - cost, gross, cost, traded.sum() / 2, benchmark))
    return pd.DataFrame(rows, columns=["date", "regime", "ret", "gross", "cost", "turnover", "bench"])


def summarise(returns, benchmark):
    growth = (1 + returns).cumprod()
    peak = growth.cummax().clip(lower=1)  # the starting value counts as a peak
    coefficients, t_stats, _ = newey_west(returns - RISK_FREE, benchmark - RISK_FREE)
    return {
        "return_a_year": growth.iloc[-1] ** (12 / len(returns)) - 1,
        "volatility": returns.std() * np.sqrt(12),
        "sharpe": (returns - RISK_FREE).mean() / returns.std() * np.sqrt(12),
        "max_drawdown": (growth / peak - 1).min(),
        "beta": coefficients[1],
        "alpha_a_year": coefficients[0] * 12,
        "alpha_t": t_stats[0],
        "value_of_100": 100 * growth.iloc[-1],
    }


def all_runs(scored, regimes, prices, trades, index):
    """The 26 backtests: every strategy, cost level and buffer, plus two other regime definitions."""
    runs = []

    def add(name, strategy, definition="regime", **settings):
        result = run(strategy, scored, regimes[definition].tolist(), prices, trades, index, **settings)
        settings.pop("cash_rule", None)
        runs.append(result.assign(strategy=name, regime_def=definition, **settings))

    for buffer in (False, True):
        for cost_x in (1, 2):
            for name, strategy in STRATEGIES.items():
                add(name, strategy, buffer=buffer, cost_x=cost_x)
            add(CASH_RULE, STRATEGIES["Regime-aware mix"], buffer=buffer, cost_x=cost_x, cash_rule=True)
    for definition in ("regime_vix20", "regime_yld6m"):
        add("Regime-aware mix", STRATEGIES["Regime-aware mix"], definition, buffer=True, cost_x=1)
    return pd.concat(runs, ignore_index=True)


def draw_growth(monthly, start):
    main = monthly[monthly["buffer"] & (monthly["cost_x"] == 1) & (monthly["regime_def"] == "regime")]
    returns = main.pivot(index="date", columns="strategy", values="ret")
    colours = {"Momentum 12-1": "#f47230", "Fixed 50/50 mix": "#257de0",
               "Regime-aware mix": "#6a4ce2", "Low volatility": "#00b894"}
    lines = {name: returns[name] for name in colours}
    lines["NIFTY 500 TRI"] = main[main["strategy"] == "Fixed 50/50 mix"].set_index("date")["bench"]

    figure, axis = plt.subplots(figsize=(10, 5.2))
    ends = []
    for name, values in lines.items():
        growth = pd.concat([pd.Series({start: 100.0}), 100 * (1 + values).cumprod()])
        axis.plot(growth.index, growth, color=colours.get(name, "#666666"), linewidth=2,
                  linestyle="--" if name == "NIFTY 500 TRI" else "-")
        ends.append((growth.iloc[-1], name))
    for value, name in ends:
        nudge = {"Low volatility": 5, "NIFTY 500 TRI": -5}.get(name, 0)  # these two end close together
        axis.annotate(f"{name}  ₹{value:.0f}", (growth.index[-1], value), xytext=(8, nudge),
                      textcoords="offset points", va="center", fontsize=9)
    axis.set_yscale("log")
    axis.set_yticks([75, 100, 150, 200, 300, 400], [f"₹{v}" for v in (75, 100, 150, 200, 300, 400)])
    axis.minorticks_off()
    axis.grid(axis="y", color="#eeeeee")
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.set_title("What ₹100 became, January 2020 to December 2026, after trading costs (log scale)",
                   loc="left", fontsize=11)
    figure.subplots_adjust(left=0.06, right=0.78, top=0.92, bottom=0.07)
    figure.savefig(RESULTS / "growth_of_100.png", dpi=150)
    plt.close(figure)


def main():
    prices = pd.read_csv(INTERIM / "prices.csv.gz", index_col=0, parse_dates=True)
    traded_value = pd.read_csv(INTERIM / "traded_value.csv.gz", index_col=0, parse_dates=True)
    regimes = pd.read_csv(RESULTS / "regimes.csv")
    index = load_indices()["NIFTY 500"].dropna()
    membership = load_membership()
    first_month = min(membership)

    signals, trades = trading_calendar(prices.index)
    scored = []
    for day in signals:
        month = day + pd.offsets.MonthEnd(0)
        members = membership.get(month, membership[first_month])  # December 2019 uses the January 2020 list
        scored.append(score_stocks(prices, traded_value, day, members))

    # A stock that stops trading keeps its last price
    monthly = all_runs(scored, regimes, prices.ffill(), trades, index)
    monthly.to_csv(RESULTS / "monthly_returns.csv", index=False)

    keys = ["strategy", "buffer", "cost_x", "regime_def"]
    rows = [{**dict(zip(keys, key)), **summarise(group["ret"].reset_index(drop=True), group["bench"].reset_index(drop=True)),
             "turnover_a_year": group["turnover"].mean() * 12, "cost_a_year": group["cost"].mean() * 12}
            for key, group in monthly.groupby(keys, sort=False)]
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS / "backtest_summary.csv", index=False)
    draw_growth(monthly, trades[0])

    main_runs = summary[summary["buffer"] & (summary["cost_x"] == 1) & (summary["regime_def"] == "regime")]
    print(main_runs[["strategy", "return_a_year", "sharpe", "max_drawdown"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
