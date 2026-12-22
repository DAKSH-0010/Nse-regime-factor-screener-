"""Settings and small helpers shared by every step."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"             # small input files kept in the repo
RAW = DATA / "raw"               # downloads, not published
INTERIM = DATA / "interim"       # large files made by the steps, not published
RESULTS = ROOT / "results"
for folder in (RAW, INTERIM, RESULTS):
    folder.mkdir(parents=True, exist_ok=True)

WEB_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "*/*"}

# The study period. Prices start earlier because momentum needs a year of history.
PRICE_START = "2018-12-01"
PRICE_END = "2026-12-21"
MONTHS = pd.date_range("2020-01-31", "2026-12-31", freq="ME")         # months in which the portfolio is held
SIGNAL_MONTHS = pd.date_range("2019-12-31", "2026-11-30", freq="ME")  # month-ends at which it is chosen

# Real estate trusts are not ordinary shares, so they are left out
REITS = {"BAGMANE", "BIRET", "EMBASSY"}

RISK_FREE = 1.06 ** (1 / 12) - 1  # 6% a year, as a monthly rate


def load_membership():
    """Dictionary: month-end -> set of NIFTY 500 symbols in that month."""
    table = pd.read_csv(DATA / "membership_monthly.csv", parse_dates=["month_end"])
    return {month: set(group["symbol"]) for month, group in table.groupby("month_end")}


def newey_west(y, factors, lags=3):
    """Regress y on the factors plus a constant.

    Returns the coefficients, their t-statistics and R-squared. Newey-West errors allow
    neighbouring months to be related and some months to be more volatile than others.
    """
    y = np.asarray(y, dtype=float)
    x = np.column_stack([np.ones(len(y)), factors])
    inverse = np.linalg.inv(x.T @ x)
    coefficients = inverse @ x.T @ y
    residual = y - x @ coefficients

    scores = x * residual[:, None]
    middle = scores.T @ scores
    for lag in range(1, lags + 1):
        overlap = scores[lag:].T @ scores[:-lag]
        middle += (1 - lag / (lags + 1)) * (overlap + overlap.T)

    n, k = x.shape
    errors = np.sqrt(np.diag(inverse @ middle @ inverse) * n / (n - k))
    r_squared = 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))
    return coefficients, coefficients / errors, r_squared
