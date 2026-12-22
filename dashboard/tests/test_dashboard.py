"""Run from the dashboard folder with `python -m pytest`."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import shared  # noqa: E402


@pytest.mark.parametrize("page", ["overview", "screener", "regimes", "robustness", "out_of_sample"])
def test_page_runs(page):
    assert not AppTest.from_file(str(ROOT / f"views/{page}.py"), default_timeout=30).run().exception


def test_every_run_has_84_months():
    sizes = shared.load_returns().groupby(["strategy", "buffer", "cost_x", "regime_def"]).size()
    assert len(sizes) == 26 and (sizes == 84).all()


def test_screener_search_and_empty_result():
    app = AppTest.from_file(str(ROOT / "views/screener.py"), default_timeout=30).run()
    assert len(app.dataframe[0].value) == 50
    app.text_input[0].set_value("reliance").run()
    assert "RELIANCE" in set(app.dataframe[0].value["symbol"])
    app.text_input[0].set_value("no such company").run()
    assert not app.exception and len(app.info) == 1


@pytest.mark.parametrize("strategy", shared.MAIN)
def test_screener_strategies(strategy):
    app = AppTest.from_file(str(ROOT / "views/screener.py"), default_timeout=30).run()
    app.selectbox[0].set_value(strategy).run()
    ranks = app.dataframe[0].value["rank"].tolist()
    assert not app.exception and ranks == list(range(1, 51))


@pytest.mark.parametrize("cost_x", [1, 2])
@pytest.mark.parametrize("buffer", [True, False])
def test_robustness_settings(cost_x, buffer):
    app = AppTest.from_file(str(ROOT / "views/robustness.py"), default_timeout=30).run()
    app.radio[0].set_value(cost_x)
    app.toggle[0].set_value(buffer).run()
    assert not app.exception


def test_snapshot_matches_meta():
    meta = json.loads((ROOT / "data/meta.json").read_text())
    assert len(shared.load_screener()) == meta["eligible"]
    assert shared.load_returns()["date"].max() == pd.Timestamp(meta["snapshot"])


def test_walk_forward_covers_48_months():
    returns, weights = shared.load_walk_forward()
    assert returns.shape == (48, 4) and not returns.isna().any().any()
    assert sorted(weights["year"].unique()) == [2023, 2024, 2025, 2026]
