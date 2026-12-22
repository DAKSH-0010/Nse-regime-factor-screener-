"""Step 7: write the small data files that the dashboard reads.

Reads:  the results of steps 1 to 6
Writes: dashboard/data/
"""
import json

import pandas as pd

from common import DATA, INTERIM, PRICE_END, RESULTS, ROOT, load_membership
from step4_backtest import score_stocks

OUT = ROOT / "dashboard" / "data"


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    monthly = pd.read_csv(RESULTS / "monthly_returns.csv")
    months = pd.period_range("2020-01", "2026-12", freq="M").astype(str)
    monthly["month"] = monthly.groupby(["strategy", "buffer", "cost_x", "regime_def"]).cumcount().map(dict(enumerate(months)))
    monthly.round(8).to_csv(OUT / "monthly_returns.csv", index=False)

    pd.read_csv(RESULTS / "regimes.csv").to_csv(OUT / "regimes.csv", index=False)
    pd.read_csv(RESULTS / "factor_regression.csv").rename(columns={
        "alpha_market_only": "alpha_capm_yr", "t_alpha_market_only": "t_capm", "alpha": "alpha_2f_yr",
        "t_alpha": "t_alpha_2f", "market_exposure": "beta_mkt", "size_exposure": "beta_smb",
        "t_size": "t_smb", "r_squared": "R2",
    }).to_csv(OUT / "factor_regression.csv", index=False)

    walk_forward = pd.read_csv(RESULTS / "walk_forward_returns.csv")
    walk_forward[walk_forward["first_test_year"] == 2023].round(8).to_csv(OUT / "walk_forward_returns.csv", index=False)
    weights = pd.read_csv(RESULTS / "walk_forward_weights.csv")
    weights[weights["first_test_year"] == 2023].to_csv(OUT / "walk_forward_weights.csv", index=False)

    # Today's scores for the screener page
    prices = pd.read_csv(INTERIM / "prices.csv.gz", index_col=0, parse_dates=True)
    traded_value = pd.read_csv(INTERIM / "traded_value.csv.gz", index_col=0, parse_dates=True)
    membership = load_membership()
    members = membership[max(membership)]
    stocks = score_stocks(prices, traded_value, pd.Timestamp(PRICE_END), members)
    names = pd.read_csv(DATA / "nifty500_december_2026.csv").set_index("Symbol")
    table = pd.DataFrame({
        "company": names["Company Name"].reindex(stocks.index),
        "sector": names["Industry"].reindex(stocks.index),
        "momentum_12_1": stocks["momentum"],
        "volatility_1y": stocks["volatility"],
        "traded_value_cr": stocks["traded_value"] / 1e7,
        "z_momentum": stocks["z_momentum"],
        "z_lowvol": stocks["z_lowvol"],
    }).rename_axis("symbol")
    table.round(6).to_csv(OUT / "screener.csv")

    meta = {"start": "2020-01-01", "snapshot": PRICE_END, "members": len(members), "eligible": len(table)}
    (OUT / "meta.json").write_text(json.dumps(meta))
    print(f"{len(monthly)} monthly returns and {len(table)} scored stocks written for the dashboard")


if __name__ == "__main__":
    main()
