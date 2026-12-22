"""Step 1: which stocks were in the NIFTY 500 in each month?

Testing only today's 500 stocks would leave out companies that failed or were dropped, and
make any strategy look better than it was. So we start from the December 2026 list and
undo each published index change, newest first, to get back to January 2020.

Reads:  data/nifty500_december_2026.csv and NSE Indices' change notices (PDFs)
Writes: data/membership_changes.csv and data/membership_monthly.csv
"""
import re
import time

import pandas as pd
import pypdfium2
import requests

from common import DATA, MONTHS, PRICE_END, RAW, WEB_HEADERS

SITE = "https://www.niftyindices.com"

# Old symbol -> symbol used today
RENAMED = {
    "IIFLWAM": "360ONE", "CENTURYTEX": "ABREL", "PAPERPROD": "HUHTAMAKI", "SUVENPHAR": "COHANCE",
    "MAHINDCIE": "CIEINDIA", "ANGELBRKG": "ANGELONE", "BURGERKING": "RBA", "ZOMATO": "ETERNAL",
    "GMRINFRA": "GMRAIRPORT", "SWANENERGY": "SWANCORP", "MFL": "EPIGRAL", "HBLPOWER": "HBLENGINE",
    "GET&D": "GVT&D", "AKZOINDIA": "JSWDULUX",
}


def list_notices():
    """Every press release on the NSE Indices site: date, link and title."""
    path = RAW / "press_releases.csv"
    if not path.exists():
        page = requests.get(f"{SITE}/press-release", headers=WEB_HEADERS, timeout=60).text
        found = re.findall(
            r'data-date="([^"]+)".*?<a href=\'(/Press_Release/[^\']+\.pdf)\'[^>]*>(.*?)</a>', page, re.S
        )
        if not found:
            raise RuntimeError("No notices found: the press release page may have changed")
        table = pd.DataFrame(found, columns=["date", "href", "title"]).drop_duplicates("href")
        table["date"] = pd.to_datetime(table["date"], errors="coerce")
        table.sort_values("date").to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["date"])


def read_notice(href):
    """Download one notice if needed and return its text."""
    path = RAW / "notices" / href.split("/")[-1]
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        reply = requests.get(SITE + href, headers=WEB_HEADERS, timeout=60)
        if reply.status_code != 200 or not reply.content.startswith(b"%PDF"):
            print("could not download", href)
            return ""
        path.write_bytes(reply.content)
        time.sleep(0.2)
    pdf = pypdfium2.PdfDocument(path)
    return "\n".join(pdf[i].get_textpage().get_text_range() for i in range(len(pdf)))


def effective_date(text):
    for pattern in (r"effective\s+from\s+", r"w\.e\.f\.\s+"):
        match = re.search(pattern + r"([A-Za-z]+\s+\d{1,2},?\s+\d{4})", text, re.I)
        if match:
            return pd.to_datetime(match.group(1).replace(",", ""), errors="coerce")
    return pd.NaT


def parse_changes(text):
    """The (action, symbol, company) rows under a notice's NIFTY 500 heading."""
    index_name, action, rows = None, None, []
    for line in (raw.strip() for raw in text.splitlines()):
        heading = re.match(r"^(?:\d+|[ivx]+|[a-z])\)\s*(.+)$", line, re.I)
        if heading and len(line) < 80:
            index_name, action = heading.group(1), None
        elif re.search(r"being excluded", line, re.I):
            action = "out"
        elif re.search(r"being included", line, re.I):
            action = "in"
        elif index_name and action:
            name = re.sub(r"\s+", " ", index_name.strip().lower()).rstrip(":").strip()
            row = re.match(r"^\d+\s+(.+?)\s+([A-Z0-9&\-]+)$", line)
            if row and name in ("nifty 500", "nifty500", "nifty 500 index"):
                rows.append((action, row.group(2), row.group(1)))
    return rows


def collect_changes():
    notices = list_notices()
    about_changes = notices["title"].str.contains(r"change|replace|rebalanc", case=False, na=False)
    other_indices = notices["title"].str.contains(
        r"Fixed Income|SME|G-Sec|bond|debt|T-bill|SDL|IPO|FPI|ESG", case=False, na=False
    )
    chosen = notices[
        notices["date"].between("2019-10-01", PRICE_END) & about_changes & ~other_indices
    ]
    rows = []
    for href in chosen["href"]:
        text = read_notice(href)
        rows += [(effective_date(text), href, *change) for change in parse_changes(text)]
    columns = ["effective", "href", "action", "symbol", "company"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates()


def fix_by_hand(changes):
    """Corrections for five notices that the parser cannot read properly."""
    # IREDA and V-Guard: announced for March 2024, then withdrawn
    withdrawn = changes["symbol"].isin(["IREDA", "VGUARD"]) & (
        changes["effective"].dt.strftime("%Y-%m") == "2024-03"
    )
    changes = changes[~withdrawn]
    # 2024 notice: Prism Johnson left, not Vodafone Idea
    wrong = (changes["symbol"] == "IDEA") & (changes["action"] == "out") & (changes["effective"].dt.year == 2024)
    idea_date = changes.loc[wrong, "effective"].iloc[0]
    dvr_date = effective_date(read_notice("/Press_Release/ind_prs23082024_1.pdf"))
    by_hand = [
        (pd.Timestamp("2020-03-27"), "manual", "out", "GAYAPROJ", "Gayatri Projects"),
        (pd.Timestamp("2020-03-27"), "manual", "in", "FLUOROCHEM", "Gujarat Fluorochemicals"),
        (idea_date, "manual", "out", "PRSMJOHNSN", "Prism Johnson"),
        (dvr_date, "manual", "out", "TATAMTRDVR", "Tata Motors DVR"),
    ]
    return pd.concat([changes[~wrong], pd.DataFrame(by_hand, columns=changes.columns)], ignore_index=True)


def drop_repeats(changes):
    """A postponed change is announced twice. Keep only the later announcement."""
    changes = changes.sort_values("effective", kind="stable")
    last, keep = {}, []
    for row in changes.itertuples():
        if row.symbol in last and last[row.symbol][0] == row.action:
            keep.remove(last[row.symbol][1])
        keep.append(row.Index)
        last[row.symbol] = (row.action, row.Index)
    return changes.loc[keep]


def walk_back(current, changes, months):
    """Undo every change that took effect after each month-end, newest first."""
    newest_first = changes.sort_values("effective", ascending=False, kind="stable")
    membership = {}
    for month in months:
        members = set(current)
        for row in newest_first[newest_first["effective"] > month].itertuples():
            if row.action == "in":
                members.discard(row.symbol)  # it had not joined yet
            else:
                members.add(row.symbol)      # it had not left yet
        membership[month] = members
    return membership


def main():
    current = set(pd.read_csv(DATA / "nifty500_december_2026.csv")["Symbol"])
    changes = drop_repeats(fix_by_hand(collect_changes()))
    changes["symbol"] = changes["symbol"].replace(RENAMED)
    membership = walk_back(current, changes, MONTHS)

    changes.to_csv(DATA / "membership_changes.csv", index=False)
    rows = [(month.date(), symbol) for month, members in membership.items() for symbol in sorted(members)]
    pd.DataFrame(rows, columns=["month_end", "symbol"]).to_csv(DATA / "membership_monthly.csv", index=False)

    sizes = [len(members) for members in membership.values()]
    print(f"{len(set.union(*membership.values()))} different stocks; {min(sizes)} to {max(sizes)} in each month")


if __name__ == "__main__":
    main()
