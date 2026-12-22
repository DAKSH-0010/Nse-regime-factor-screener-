# NIFTY 500 factor dashboard

Does switching between momentum and low volatility by macro regime beat a simple 50/50 mix? This dashboard shows the answer and lets you test it.

## Run it

You need Python 3.11 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

## Pages

- **Overview:** the headline result, growth of ₹100 and each strategy's return and risk.
- **Screener:** stocks ranked by strategy, with sector and company filters.
- **Regimes:** India VIX, the US 10-year yield and results in each regime.
- **Robustness:** higher costs, no rank buffer, other regime definitions and the factor regression.

## Files

- `app.py` starts the app and lists the pages.
- `common.py` loads the data and calculates return, volatility, Sharpe ratio and worst fall.
- `views/` holds one file per page.
- `data/` holds the backtest's results and the stock scores.
- `tests/` checks the pages. Run it with `pip install pytest` and `python -m pytest`.

The data is a fixed snapshot to 21 December 2026. The rankings are research, not investment advice.
