"""The walk-forward test must never learn from months it is later judged on."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from common import RESULTS  # noqa: E402
from step4_backtest import trading_calendar  # noqa: E402
from step6_walk_forward import FIXED, GRID, ONE_MIX, TWO_MIXES, best_pair, learn, share_for  # noqa: E402

SIGNALS, TRADES = trading_calendar(pd.bdate_range("2019-06-01", "2026-12-21"))


def made_up_returns(seed=0):
    random = np.random.default_rng(seed)
    return {pair: random.normal(0.01, 0.05, 84) for pair in TWO_MIXES}


def test_future_months_do_not_change_the_choice():
    returns = made_up_returns()
    before = learn(TWO_MIXES, returns, TRADES[1:], SIGNALS, 2023)
    noise = made_up_returns(1)
    for year in range(2023, 2027):
        start = 12 * (year - 2020) - 1  # December's holding month ends after the year-end signal
        changed = {pair: np.concatenate([r[:start], noise[pair][start:]]) for pair, r in returns.items()}
        assert learn(TWO_MIXES, changed, TRADES[1:], SIGNALS, 2023)[year] == before[year]


def test_fixed_mix_is_used_until_there_is_enough_history():
    chosen = learn(ONE_MIX, made_up_returns(), TRADES[1:], SIGNALS, 2023)
    assert [chosen[year] for year in (2020, 2021, 2022)] == [FIXED] * 3


def test_best_sharpe_wins_and_ties_go_to_50_50():
    same = np.tile([0.03, -0.01], 42)
    returns = {pair: same for pair in ONE_MIX}
    assert best_pair(ONE_MIX, returns, np.ones(84, bool)) == FIXED
    returns[(0.8, 0.8)] = same + 0.01
    assert best_pair(ONE_MIX, returns, np.ones(84, bool)) == (0.8, 0.8)


def test_each_regime_gets_its_own_share():
    assert share_for((0.65, 0.2), "Calm + rising yields") == 0.65
    assert share_for((0.65, 0.2), "Fearful + falling yields") == 0.2


def test_published_walk_forward_files():
    weights = pd.read_csv(RESULTS / "walk_forward_weights.csv")
    assert set(weights[["momentum_when_calm", "momentum_when_fearful"]].to_numpy().ravel()) <= set(GRID)
    returns = pd.read_csv(RESULTS / "walk_forward_returns.csv", parse_dates=["date"])
    main = returns[returns["first_test_year"] == 2023]
    assert (main.groupby("strategy").size() == 48).all() and main["date"].min() >= pd.Timestamp("2023-02-01")
