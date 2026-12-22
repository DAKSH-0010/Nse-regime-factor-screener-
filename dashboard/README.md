# My NIFTY 500 factor dashboard

I made this to show the result of my backtest: does switching between momentum and low volatility beat a simple 50/50 mix? You can also change the settings and check it yourself.

## Run it

You need Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

## Pages

- **Overview:** the headline result, growth of ₹100 and each strategy's return and risk.
- **Screener:** stocks ranked by strategy, with sector and company filters.
- **Regimes:** India VIX, the US 10-year yield and results in each regime.
- **Robustness:** higher costs, no rank buffer, other regime definitions and the factor regression.
- **Out of sample:** what happens when past data chooses the weights, tested on 2023 to 2026.

## Files

- `app.py` starts the app and lists the pages.
- `shared.py` loads the data and calculates return, volatility, Sharpe ratio and worst fall.
- `views/` holds one file per page.
- `data/` holds the backtest's results and the stock scores.
- `tests/` checks the pages. Run it with `pip install pytest` and `python -m pytest`.

The data stops at 21 December 2026 and does not update daily. The rankings are for research, not investment advice.
