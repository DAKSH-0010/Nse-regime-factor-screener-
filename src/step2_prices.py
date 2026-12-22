"""Step 2: daily prices, checked against the exchange's own files.

Yahoo Finance is convenient but has errors. NSE's daily files are official but do not adjust
for splits, dividends or demergers. So we take Yahoo's returns, compare each one with NSE's,
and correct the ones that are wrong. Every correction is written to a log.

Reads:  data/membership_monthly.csv, data/corporate_actions.csv, Yahoo Finance and NSE daily files
Writes: data/interim/prices.csv.gz, data/interim/traded_value.csv.gz and results/price_corrections.csv
"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import yfinance as yf

from common import DATA, INTERIM, PRICE_END, PRICE_START, RAW, RESULTS, WEB_HEADERS, load_membership

NSE = "https://nsearchives.nseindia.com/content"
# Two short Diwali sessions with faulty Yahoo prices, left out
FAULTY_DAYS = pd.DatetimeIndex(["2019-10-27", "2020-11-14"])
BSE_ONLY = {"BAGMANE", "SPICEJET"}  # Yahoo has these under their Bombay (.BO) listing


# ---------- downloads ----------

def download_yahoo(symbols):
    """Closing prices and volumes, adjusted by Yahoo for splits and dividends."""
    close_path, volume_path = RAW / "yahoo_close.csv.gz", RAW / "yahoo_volume.csv.gz"
    if not close_path.exists():
        closes, volumes = {}, {}
        end = pd.Timestamp(PRICE_END) + pd.Timedelta(days=1)
        for i in range(0, len(symbols), 50):
            tickers = {s: s + (".BO" if s in BSE_ONLY else ".NS") for s in symbols[i:i + 50]}
            data = yf.download(list(tickers.values()), start=PRICE_START, end=end, auto_adjust=True,
                               group_by="ticker", progress=False)
            for symbol, ticker in tickers.items():
                if ticker in data and data[ticker]["Close"].notna().any():
                    closes[symbol] = data[ticker]["Close"].dropna()
                    volumes[symbol] = data[ticker]["Volume"].reindex(closes[symbol].index)
            time.sleep(2)
        pd.DataFrame(closes).to_csv(close_path)
        pd.DataFrame(volumes).to_csv(volume_path)
    tables = []
    for path in (close_path, volume_path):
        table = pd.read_csv(path, index_col=0)
        table.index = pd.to_datetime(table.index, utc=True).tz_localize(None).normalize()
        tables.append(table[~table.index.duplicated()].sort_index())
    return tables


def download_nse_day(day):
    """NSE's price file for one day. Returns False on a holiday."""
    path = RAW / "nse_daily" / f"{day.date()}.csv.gz"
    if path.exists():
        return True
    if day < pd.Timestamp("2024-07-08"):  # NSE changed its file format on this date
        month = day.strftime("%b").upper()
        url = f"{NSE}/historical/EQUITIES/{day.year}/{month}/cm{day.strftime('%d')}{month}{day.year}bhav.csv.zip"
    else:
        url = f"{NSE}/cm/BhavCopy_NSE_CM_0_0_0_{day.strftime('%Y%m%d')}_F_0000.csv.zip"
    for attempt in range(3):
        try:
            reply = requests.get(url, headers=WEB_HEADERS, timeout=30)
        except requests.RequestException:
            time.sleep(2)
            continue
        if reply.status_code == 404:
            return False
        if reply.status_code == 200 and reply.content[:2] == b"PK":
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"NSE file for {day.date()} could not be downloaded")
    archive = zipfile.ZipFile(io.BytesIO(reply.content))
    table = pd.read_csv(archive.open(archive.namelist()[0]), low_memory=False).rename(columns={
        "SYMBOL": "sym", "SERIES": "ser", "ISIN": "isin", "OPEN": "open", "CLOSE": "close",
        "PREVCLOSE": "prev", "TOTTRDQTY": "vol", "TckrSymb": "sym", "SctySrs": "ser",
        "OpnPric": "open", "ClsPric": "close", "PrvsClsgPric": "prev", "TtlTradgVol": "vol"})
    table["sym"] = table["sym"].astype(str).str.strip()
    shares = table[table["ser"].isin(["EQ", "BE", "BZ"])].drop_duplicates("sym")
    # Save under a temporary name first, so an interrupted download never leaves half a file
    partial = path.with_suffix(".part")
    shares[["sym", "isin", "open", "close", "prev", "vol"]].to_csv(partial, index=False, compression="gzip")
    partial.replace(path)
    return True


def load_nse(yahoo_days):
    """All NSE daily files in one long table. Yahoo's dates add the few weekend sessions."""
    (RAW / "nse_daily").mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download_nse_day, pd.bdate_range(PRICE_START, PRICE_END).union(yahoo_days)))
    parts = [
        pd.read_csv(path, dtype={"sym": str, "isin": str}, keep_default_na=False, na_values=[""])
        .assign(date=pd.Timestamp(path.name[:10]))
        for path in sorted((RAW / "nse_daily").glob("*.csv.gz"))
    ]
    return pd.concat(parts, ignore_index=True)


def load_symbol_changes():
    path = RAW / "nse_symbol_changes.csv"
    if not path.exists():
        path.write_bytes(requests.get(f"{NSE}/equities/symbolchange.csv", headers=WEB_HEADERS, timeout=30).content)
    table = pd.read_csv(path, header=None, encoding="latin1").iloc[:, :4]
    table.columns = ["name", "old", "new", "date"]
    table["date"] = pd.to_datetime(table["date"], errors="coerce", format="mixed", dayfirst=True)
    table[["old", "new"]] = table[["old", "new"]].astype(str).apply(lambda column: column.str.strip())
    return table[table["date"] >= PRICE_START].sort_values("date")


# ---------- matching NSE symbols to ours ----------

def match_symbols(nse, symbols):
    """Add our symbol to each NSE row: same name first, then renames, then the same ISIN code."""
    renames = {}
    for row in load_symbol_changes().itertuples():
        renames.setdefault(row.old, []).append((row.date, row.new))

    def current_name(symbol, day):
        for _ in range(6):
            later = [(d, new) for d, new in renames.get(symbol, []) if d > day]
            if symbol in symbols and not later or not later:
                return symbol
            day, symbol = later[0]
        return symbol

    first_seen = nse.groupby("sym")["date"].min()
    renamed = nse["sym"].map({s: current_name(s, d) for s, d in first_seen.items()})
    same = nse[nse["sym"].isin(symbols)].assign(symbol=lambda t: t["sym"], priority=0)
    moved = nse[renamed.isin(symbols) & (renamed != nse["sym"])]
    moved = moved.assign(symbol=renamed[moved.index], priority=1)
    known = pd.concat([same, moved])
    by_isin = known.dropna(subset=["isin"]).drop_duplicates("isin").set_index("isin")["symbol"]
    linked = nse[~nse["sym"].isin(symbols) & nse["isin"].isin(by_isin.index)]
    linked = linked.assign(symbol=linked["isin"].map(by_isin), priority=2)
    everything = pd.concat([known, linked]).sort_values(["date", "symbol", "priority"])
    return everything.drop_duplicates(["date", "symbol"])


# ---------- filling and correcting ----------

def fill_missing(yahoo, nse_wide, membership):
    """Use NSE's prices where Yahoo has none in a month when the stock was in the index."""
    month_ends = pd.DatetimeIndex(sorted(membership))
    at_month_end = yahoo.ffill(limit=5).reindex(month_ends, method="ffill")
    missing = sorted({
        s for month, members in membership.items() for s in members
        if s not in at_month_end or pd.isna(at_month_end.at[month, s])
    })
    filled = yahoo.copy()
    for symbol in missing:
        if symbol in nse_wide:
            official = nse_wide[symbol].dropna()
            filled = filled.reindex(filled.index.union(official.index))
            filled[symbol] = filled[symbol].combine_first(official) if symbol in filled else official
    return filled


def correct_stock(close, nse_close, nse_open, nse_previous, events):
    """Corrected daily returns for one stock, plus a list of what changed.

    close: our price series. events: {date: (kind, split ratio)} for known corporate actions.
    """
    ours = close.pct_change()
    official = nse_close.reindex(close.index).pct_change(fill_method=None)
    gap = (nse_open / nse_previous - 1).reindex(close.index)

    ordinary = (gap.abs() <= 0.055) & (official.abs() <= 0.21)  # no sign of a corporate action
    stale = (ours == 0) & (official.abs() > 0.005) & ordinary   # Yahoo repeated yesterday's price
    extra = (1 + ours) / (1 + official) - 1                     # dividends only make ours higher
    reversal = extra.shift(1) > 0.02                            # a fall that undoes yesterday's false jump
    too_low = (extra < -0.02) & ~reversal
    use_official = (stale | stale.shift(1, fill_value=False) | too_low) & ordinary & official.notna()

    corrected = ours.where(~use_official, official)
    log = [(day, "stale or wrong Yahoo price", ours[day], official[day]) for day in close.index[use_official]]
    for day, (kind, ratio) in events.items():
        if day not in close.index:
            continue
        if kind == "split":
            corrected[day] = (1 + official[day]) * ratio - 1
            reason = f"split or bonus x{ratio:.0f} missing"
        else:  # demerger: holders receive the new shares, so the overnight gap is not a loss
            corrected[day] = nse_close[day] / nse_open[day] - 1
            reason = "demerger or restructuring: opening gap removed"
        log.append((day, reason, ours[day], corrected[day]))
    return corrected, log


def main():
    membership = load_membership()
    symbols = sorted(set.union(*membership.values()))
    yahoo_close, yahoo_volume = download_yahoo(symbols)
    nse = load_nse(yahoo_close.index)

    own_name = nse[nse["sym"].isin(symbols)]
    raw_close = own_name.pivot(index="date", columns="sym", values="close")
    raw_volume = own_name.pivot(index="date", columns="sym", values="vol")
    close = fill_missing(yahoo_close, raw_close, membership)
    official_volume = raw_volume.reindex(index=close.index, columns=close.columns).where(close.notna())
    volume = yahoo_volume.reindex(index=close.index, columns=close.columns).combine_first(official_volume)

    matched = match_symbols(nse, set(close.columns))
    wide = {
        column: matched.pivot(index="date", columns="symbol", values=column).reindex(columns=close.columns)
        for column in ("open", "close", "prev", "vol")
    }
    days = yahoo_close.index.difference(FAULTY_DAYS)
    close, volume = close.loc[days], volume.loc[days]

    actions = pd.read_csv(DATA / "corporate_actions.csv", parse_dates=["date"])
    prices, log = {}, []
    for symbol in close.columns:
        series = close[symbol].dropna()
        if series.empty:
            continue
        mine = actions[actions["symbol"] == symbol]
        events = {row.date: (row.kind, row.ratio) for row in mine.itertuples()}
        returns, changes = correct_stock(series, wide["close"][symbol], wide["open"][symbol],
                                         wide["prev"][symbol], events)
        level = (1 + returns.fillna(0)).cumprod()
        prices[symbol] = level * series.iloc[-1] / level.iloc[-1]
        log += [(day.date(), symbol, *rest) for day, *rest in changes]

    prices = pd.DataFrame(prices).reindex(days)
    prices.to_csv(INTERIM / "prices.csv.gz")
    traded = (wide["close"] * wide["vol"]).reindex(days)
    traded.fillna(close * volume).to_csv(INTERIM / "traded_value.csv.gz")
    log = pd.DataFrame(log, columns=["date", "symbol", "reason", "return_before", "return_after"])
    log.sort_values(["date", "symbol"]).round(4).to_csv(RESULTS / "price_corrections.csv", index=False)
    print(f"{prices.shape[1]} stocks, {len(days)} trading days, {len(log)} corrections")


if __name__ == "__main__":
    main()
