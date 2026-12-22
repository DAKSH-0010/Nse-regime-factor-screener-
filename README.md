# NSE regime factor screener

**Does switching between momentum and low volatility by macro regime beat a simple 50/50 mix?**

Not in this test. From January 2020 to December 2026, the regime-switching portfolio returned 18.7% a year after trading costs, against 20.9% for a fixed 50/50 mix. Both beat the NIFTY 500 Total Return Index (14.6%), but neither edge is statistically proven.

**[Open the live dashboard](https://jawhdcte6x9ejrrh4cjhwv.streamlit.app/)** (if it is asleep, click "Yes, get this app back up!" and wait a moment)

![Growth of ₹100 in each strategy](results/growth_of_100.png)

| Strategy | Return a year | Sharpe ratio | Worst fall | ₹100 became |
| --- | --- | --- | --- | --- |
| Momentum 12-1 | 23.6% | 0.77 | -29.8% | ₹440 |
| **Fixed 50/50 mix** | **20.9%** | **0.79** | **-27.0%** | **₹378** |
| Regime-aware mix | 18.7% | 0.75 | -23.2% | ₹333 |
| Low volatility | 15.3% | 0.61 | -23.6% | ₹272 |
| NIFTY 500 TRI | 14.6% | 0.52 | -31.4% | ₹259 |

Three findings:

1. **The regime signal did not pick out falling markets.** The index rose in 33 of the 46 months labelled fearful.
2. **Much of momentum's lead came from smaller companies.** Accounting for company size cuts its alpha from 8.1% to 3.5% a year (t = 0.90).
3. **Free price data needs checking.** Comparing Yahoo Finance with NSE's daily files led to 1,676 corrections, including splits and demergers that looked like crashes.

The [research note](report/research-note.pdf) has the full method, results and limitations (8 pages).

## How it works

Each month-end, the 50 best-scoring NIFTY 500 stocks are held in equal weight.

- **Momentum:** price change from 12 months ago to 1 month ago.
- **Low volatility:** how little daily prices moved over the past year.
- **Regime:** India VIX against its one-year median, and the direction of the US 10-year yield. It decides how much weight each score gets. The weights were set before any backtest was run.
- **Trading:** at the next day's close, at 0.20% to 0.50% per trade depending on liquidity.

| Step | What it does |
| --- | --- |
| `src/step1_membership.py` | Rebuilds which stocks were in the NIFTY 500 each month, so failed companies are included |
| `src/step2_prices.py` | Downloads prices, checks them against NSE's files and corrects errors |
| `src/step3_regimes.py` | Labels each month calm or fearful, with rising or falling yields |
| `src/step4_backtest.py` | Scores stocks, builds portfolios and runs the 26 backtests |
| `src/step5_regression.py` | Tests how much of the return comes from the market and company size |
| `src/step6_dashboard.py` | Writes the dashboard's data files |

## Folders

- `data/`: the December 2026 index list, the rebuilt monthly membership and the list of splits and demergers
- `results/`: all 26 runs, the regression, the regime tables and the log of price corrections
- `dashboard/`: a Streamlit app to explore the results and rank stocks
- `report/`: the research note
- `tests/`: checks on the rules, such as "future prices never change a score"

## Run it

You need Python 3.12 or newer.

**Dashboard** (works straight away):

```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

**Tests:**

```
pip install -r requirements.txt
python -m pytest tests
```

**Full analysis:** run the six steps in order, starting with `python src/step1_membership.py`. The first run downloads about 2,000 NSE daily files and takes around 20 minutes. Downloads are kept in `data/raw/`, so if it stops you can run the same step again and it carries on.

Yahoo will report some stocks as "possibly delisted". That is expected: they merged or failed, and their prices come from NSE's files instead.

Raw prices and index levels are not included, because they belong to Yahoo Finance and NSE. Yahoo sometimes revises its history, so a fresh download may differ slightly. A full rerun on 22 December 2026 gave the same results to within 0.05 percentage points a year.

## Limitations

- Seven years is short: each regime covers only a few separate episodes.
- The rules were fixed in advance but not yet tested on held-back data.
- Costs leave out taxes and the price impact of large orders.
- Yahoo Finance is not an official source, so small errors may remain.

Next: value and quality factors, and walk-forward testing.

This is a research project, not investment advice.
