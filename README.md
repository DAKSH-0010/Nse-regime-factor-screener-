# NSE regime factor screener

By Daksh Tyagi

I wanted to test one idea: if I hold more low volatility stocks when the market is scared, and more momentum stocks when it is calm, do I beat a simple 50/50 mix of the two?

**In my test, no.** From January 2020 to December 2026, switching gave 18.7% a year after trading costs. The plain 50/50 mix gave 20.9%. Both beat the NIFTY 500 Total Return Index (14.6%), but the extra return is not statistically significant, so I don't call it proven.

I then let past data choose the weights and tested them on later months (January 2023 to December 2026). Switching lost again: 15.0% a year against 16.6% for 50/50.

**[Open the live dashboard](https://jawhdcte6x9ejrrh4cjhwv.streamlit.app/)** (if it is asleep, click "Yes, get this app back up!" and wait a moment)

![Growth of ₹100 in each strategy](results/growth_of_100.png)

| Strategy | Return a year | Sharpe ratio | Worst fall | ₹100 became |
| --- | --- | --- | --- | --- |
| Momentum 12-1 | 23.6% | 0.77 | -29.8% | ₹440 |
| **Fixed 50/50 mix** | **20.9%** | **0.79** | **-27.0%** | **₹378** |
| Regime-aware mix | 18.7% | 0.75 | -23.2% | ₹333 |
| Low volatility | 15.3% | 0.61 | -23.6% | ₹272 |
| NIFTY 500 TRI | 14.6% | 0.52 | -31.4% | ₹259 |

## What I learned

1. **My fear signal did not catch the falls.** The index went up in 33 of the 46 months it marked as fearful.
2. **A lot of momentum's return came from smaller companies.** After accounting for size, its alpha drops from 8.1% to 3.5% a year (t = 0.90).
3. **Free price data has mistakes.** Checking Yahoo Finance against NSE's daily files led to 1,676 corrections. Some splits and demergers were looking like crashes.
4. **Learning the weights did not save the idea.** The weights for fearful months kept jumping between 65% and 20% momentum, which means the test was learning from noise.

The full method, results and limitations are in my [research note](report/research-note.pdf) (7 pages).

## How it works

At the end of every month I score all liquid NIFTY 500 stocks and hold the best 50 in equal weight.

- **Momentum:** price change from 12 months ago to 1 month ago.
- **Low volatility:** how little the daily price moved in the past year.
- **Regime:** India VIX compared with its one-year median, and whether the US 10-year yield is rising. This decides how much weight each score gets. I fixed the weights before running any backtest.
- **Trading:** I buy at the next day's close and pay 0.20% to 0.50% on each trade, depending on how liquid the stock is.

| File | What it does |
| --- | --- |
| `src/step1_membership.py` | Works out which stocks were in the NIFTY 500 each month, so companies that failed are also counted |
| `src/step2_prices.py` | Downloads prices, checks them with NSE's files and fixes mistakes |
| `src/step3_regimes.py` | Marks each month calm or fearful, with rising or falling yields |
| `src/step4_backtest.py` | Scores the stocks, builds the portfolios and runs 26 backtests |
| `src/step5_regression.py` | Checks how much return came from the market and from small companies |
| `src/step6_walk_forward.py` | Lets past data choose the weights and tests them on the next year |
| `src/step7_dashboard.py` | Saves the data for the dashboard |

Other folders:

- `data/`: December 2026 index list, monthly membership, splits and demergers
- `results/`: all 26 backtests, the walk-forward test, the regression, regime tables and every price correction
- `dashboard/`: the Streamlit app
- `tests/`: checks on the rules, for example that future prices never change a past score

## Run it yourself

You need Python 3.12 or newer.

Dashboard:

```
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Tests:

```
pip install -r requirements.txt
python -m pytest tests
```

Full analysis: run the seven files in order, starting with `python src/step1_membership.py`. The first run downloads about 2,000 NSE files and takes around 20 minutes. If it stops, run the same step again and it continues from there.

Yahoo will say some stocks are "possibly delisted". That is normal. They merged or failed, so their prices come from NSE's files.

I have not uploaded raw prices or index levels because they belong to Yahoo Finance and NSE. Yahoo sometimes changes its old data, so your numbers can be slightly different. When everything was downloaded again on 22 December 2026, the results matched to within 0.05 percentage points a year.

## Limitations

- Seven years is a short period, and each regime has only a few separate episodes.
- The out-of-sample test has only 48 months, and I had already seen the main results for those years when I designed it.
- Taxes and the price impact of big orders are not included.
- Yahoo is not an official source, so small errors can still be there.

Next I want to add value and quality.

This is a research project, not investment advice.
