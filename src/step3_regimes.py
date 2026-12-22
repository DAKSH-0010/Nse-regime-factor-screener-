"""Step 3: is the market calm or fearful, and are US interest rates rising or falling?

Fearful: India VIX at month-end is above its median of the past 252 trading days.
Rising:  the US 10-year yield at month-end is higher than three months earlier.
A reading taken at one month-end is used only for the month after it.

Reads:  Yahoo Finance (^INDIAVIX, ^TNX)
Writes: results/regimes.csv
"""
import numpy as np
import pandas as pd
import yfinance as yf

from common import PRICE_END, RAW, RESULTS, SIGNAL_MONTHS


def load_series():
    path = RAW / "vix_and_us10y.csv"
    if not path.exists():
        end = pd.Timestamp(PRICE_END) + pd.Timedelta(days=1)
        series = {}
        for name, ticker in {"vix": "^INDIAVIX", "us10y": "^TNX"}.items():
            values = yf.Ticker(ticker).history(start="2017-12-01", end=end)["Close"]
            values.index = values.index.tz_localize(None).normalize()
            series[name] = values
        pd.DataFrame(series).to_csv(path, index_label="date")
    table = pd.read_csv(path, index_col=0, parse_dates=True)
    return table["vix"].dropna(), table["us10y"].dropna()


def label(fearful, rising):
    return np.where(fearful, "Fearful", "Calm") + np.where(rising, " + rising yields", " + falling yields")


def build_regimes(vix, us10y, months=SIGNAL_MONTHS):
    median = vix.rolling(252, min_periods=200).median()

    def at(series, day):
        return series.loc[:day].iloc[-1]  # latest value known on that day

    table = pd.DataFrame(index=pd.DatetimeIndex(months, name="signal_month_end"))
    table["vix"] = [at(vix, d) for d in months]
    table["vix_med12m"] = [at(median, d) for d in months]
    table["us10y"] = [at(us10y, d) for d in months]
    for n in (3, 6):
        table[f"us10y_chg{n}m"] = [at(us10y, d) - at(us10y, d - pd.offsets.MonthEnd(n)) for d in months]

    fearful = table["vix"] > table["vix_med12m"]
    table["regime"] = label(fearful, table["us10y_chg3m"] > 0)
    table["regime_vix20"] = label(table["vix"] > 20, table["us10y_chg3m"] > 0)
    table["regime_yld6m"] = label(fearful, table["us10y_chg6m"] > 0)
    table["applies_to_month"] = (table.index + pd.offsets.MonthEnd(1)).date
    return table


def main():
    table = build_regimes(*load_series())
    table.round(4).to_csv(RESULTS / "regimes.csv")
    print(table["regime"].value_counts().to_string())


if __name__ == "__main__":
    main()
