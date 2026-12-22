"""Checks on the rules that matter most. Run from the main folder with `python -m pytest tests`.

Most use small made-up examples, so no downloads are needed. The last group checks the
published results files.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from common import DATA, RESULTS, load_membership, newey_west  # noqa: E402
from step1_membership import drop_repeats, parse_changes, walk_back  # noqa: E402
from step2_prices import correct_stock  # noqa: E402
from step3_regimes import build_regimes  # noqa: E402
from step4_backtest import STRATEGIES, choose, run, score_stocks, summarise, trading_calendar  # noqa: E402


@pytest.fixture
def market():
    """Two and a half years of made-up prices for 80 stocks."""
    random = np.random.default_rng(1)
    days = pd.bdate_range("2019-01-01", "2021-06-30")
    names = [f"S{i:02d}" for i in range(80)]
    volatility = np.linspace(0.005, 0.03, 80)
    prices = pd.DataFrame(100 * np.exp((random.normal(0.0003, 1, (len(days), 80)) * volatility).cumsum(axis=0)),
                          index=days, columns=names)
    traded_value = pd.DataFrame(2e8, index=days, columns=names)
    return prices, traded_value, names


# ---------- no future information ----------

def test_future_prices_do_not_change_scores(market):
    prices, traded_value, names = market
    day = pd.Timestamp("2020-12-31")
    before = score_stocks(prices, traded_value, day, names)
    changed_prices, changed_value = prices.copy(), traded_value.copy()
    changed_prices.loc[changed_prices.index > day] *= 5
    changed_value.loc[changed_value.index > day] = 0
    pd.testing.assert_frame_equal(before, score_stocks(changed_prices, changed_value, day, names))


def test_future_readings_do_not_change_regimes():
    days = pd.bdate_range("2018-01-01", "2021-06-30")
    random = np.random.default_rng(2)
    vix = pd.Series(random.uniform(10, 30, len(days)), index=days)
    us10y = pd.Series(random.uniform(1, 4, len(days)), index=days)
    months = pd.date_range("2019-12-31", "2020-12-31", freq="ME")
    before = build_regimes(vix, us10y, months)
    later = days > months[-1]
    pd.testing.assert_frame_equal(before, build_regimes(vix.mask(later, 99), us10y.mask(later, 99), months))


def test_trades_happen_after_the_signal():
    signals, trades = trading_calendar(pd.bdate_range("2019-06-01", "2026-12-21"))
    assert len(signals) == 84 and len(trades) == 85
    assert all(trade > signal for signal, trade in zip(signals, trades))


# ---------- index membership ----------

def test_walk_back_undoes_changes():
    changes = pd.DataFrame({
        "effective": pd.to_datetime(["2024-03-28", "2024-03-28", "2024-09-30", "2024-09-30"]),
        "action": ["in", "out", "in", "out"],
        "symbol": ["NEW1", "OLD1", "NEW2", "NEW1"],
    })
    months = pd.to_datetime(["2024-02-29", "2024-06-30", "2024-12-31"])
    result = walk_back({"STAYS", "NEW2"}, changes, months)
    assert list(result.values()) == [{"STAYS", "OLD1"}, {"STAYS", "NEW1"}, {"STAYS", "NEW2"}]


def test_only_the_nifty_500_section_is_read():
    text = "1) NIFTY 500\nbeing excluded:\n1 Old Company Ltd. OLDCO\nbeing included:\n1 New Company Ltd. NEWCO\n" \
           "2) NIFTY 100\nbeing excluded:\n1 Other Company Ltd. OTHER"
    assert [row[:2] for row in parse_changes(text)] == [("out", "OLDCO"), ("in", "NEWCO")]


def test_postponed_change_is_counted_once():
    changes = pd.DataFrame({"effective": pd.to_datetime(["2024-03-28", "2024-04-10"]),
                            "action": ["out", "out"], "symbol": ["OLDCO", "OLDCO"]})
    assert drop_repeats(changes)["effective"].tolist() == [pd.Timestamp("2024-04-10")]


# ---------- price corrections ----------

def corrected_returns(yahoo, nse_close, nse_open, events=None):
    days = pd.bdate_range("2024-01-01", periods=len(yahoo))
    yahoo, close, opening = (pd.Series(v, index=days, dtype=float) for v in (yahoo, nse_close, nse_open))
    events = {days[i]: event for i, event in (events or {}).items()}
    returns, _ = correct_stock(yahoo, close, opening, close.shift(1), events)
    return returns.iloc[1:].round(6).tolist()


def test_split_is_not_a_crash():
    prices = [100, 100, 51, 51]
    assert corrected_returns(prices, prices, [100, 100, 50, 51], {2: ("split", 2)}) == [0, 0.02, 0]


def test_demerger_gap_is_removed():
    prices = [100, 100, 82.4, 82.4]
    assert corrected_returns(prices, prices, [100, 100, 80, 82.4], {2: ("demerger", np.nan)}) == [0, 0.03, 0]


def test_stale_yahoo_price_is_replaced():
    assert corrected_returns([100, 100, 103, 103], [100, 102, 103, 103], [100, 101, 102, 103]) == [
        0.02, round(103 / 102 - 1, 6), 0]


def test_false_jump_and_its_reversal_are_left_alone():
    """Yahoo is 5% too high for one day, so its two-day return is already right."""
    assert sum(np.log1p(corrected_returns([100, 105, 100, 100], [100] * 4, [100] * 4))) == pytest.approx(0, abs=1e-5)


# ---------- portfolio ----------

def test_buffer_keeps_stocks_down_to_rank_75():
    scores = pd.Series(np.arange(100, 0, -1), index=[f"R{i}" for i in range(1, 101)])
    held = ["R60", "R75", "R76"]
    with_buffer = choose(scores, held, buffer=True)
    assert len(with_buffer) == 50 and {"R60", "R75"} <= set(with_buffer) and "R76" not in with_buffer
    assert choose(scores, held, buffer=False) == [f"R{i}" for i in range(1, 51)]


def test_first_month_cost_is_the_cost_of_buying(market):
    prices, traded_value, names = market
    signal, trades = pd.Timestamp("2020-12-31"), list(pd.to_datetime(["2021-01-01", "2021-02-01"]))
    stocks = score_stocks(prices, traded_value, signal, names).assign(cost=0.002)
    index = prices.mean(axis=1)
    arguments = (STRATEGIES["Fixed 50/50 mix"], [stocks], ["Calm + rising yields"], prices, trades, index)
    normal, doubled = run(*arguments).iloc[0], run(*arguments, cost_x=2).iloc[0]
    assert normal["cost"] == pytest.approx(0.002) and doubled["cost"] == pytest.approx(0.004)
    assert normal["ret"] == pytest.approx(normal["gross"] - 0.002)


def test_drawdown_counts_a_fall_from_the_start():
    returns = pd.Series([-0.2, 0.1, 0.05, 0.02])
    assert summarise(returns, pd.Series([0.01, 0.02, -0.01, 0.03]))["max_drawdown"] == pytest.approx(-0.2)


def test_regression_recovers_known_values():
    random = np.random.default_rng(3)
    market_return = random.normal(0, 0.05, 2000)
    y = 0.002 + 0.9 * market_return + random.normal(0, 0.01, 2000)
    coefficients, _, _ = newey_west(y, market_return)
    assert np.allclose(coefficients, [0.002, 0.9], atol=0.02)


# ---------- published files ----------

def test_membership_file():
    membership = load_membership()
    sizes = [len(members) for members in membership.values()]
    assert len(membership) == 84 and min(sizes) == 498 and max(sizes) == 501
    current = set(pd.read_csv(DATA / "nifty500_december_2026.csv")["Symbol"])
    assert membership[max(membership)] == current


def test_headline_numbers():
    summary = pd.read_csv(RESULTS / "backtest_summary.csv")
    assert len(summary) == 26
    main = summary[summary["buffer"] & (summary["cost_x"] == 1) & (summary["regime_def"] == "regime")]
    returns = (100 * main.set_index("strategy")["return_a_year"]).round(1).to_dict()
    assert returns == {"Momentum 12-1": 23.6, "Momentum 6m": 22.5, "Low volatility": 15.3, "Fixed 50/50 mix": 20.9,
                       "Regime-aware mix": 18.7, "Regime-aware with cash rule": 13.0}
