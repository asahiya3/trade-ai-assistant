"""Monthly low-volatility and quality paper portfolio for TSE stocks."""

from argparse import ArgumentParser
from calendar import monthrange
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, time, timedelta
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from bs4 import BeautifulSoup
import pandas as pd
import requests
import yfinance as yf

from trading_common import (
    TSE_DAILY_BAR_CUTOFF,
    TSE_TIMEZONE,
    fetch_adjusted_daily_bars,
    fetch_jpx_stock_universe,
    trading_date_key,
)

DB_PATH = "lowvol_paper_trades.sqlite3"
INITIAL_CASH = 10_000_000
LOT_SIZE = 100
COST_PER_SIDE = 0.001
CLOSE_TIME = time(15, 30)
PR_BRANCH = "codex/lowvol-quality-paper"
CALENDAR_URL = "https://www.jpx.co.jp/english/corporate/about-jpx/calendar/index.html"


@dataclass(frozen=True)
class Candidate:
    ticker: str
    price: float
    volatility: float
    average_turnover: float
    period_end: str
    disclosed_at: str
    operating_income: float
    net_income: float


def market_holidays(years, historical_before=None):
    response = requests.get(CALENDAR_URL, timeout=20)
    response.raise_for_status()
    page = BeautifulSoup(response.text, "html.parser")
    holidays = set()
    for year in years:
        heading = page.find("h2", string=str(year))
        if heading is None:
            if historical_before is not None and year < historical_before:
                continue
            raise RuntimeError(f"JPX calendar unavailable for {year}")
        dates = {
            datetime.strptime(f"{year} {row.find('td').text.split(' (')[0]}".replace(".", ""),
                              "%Y %b %d").date()
            for row in heading.find_next("table").find_all("tr")
            if row.find("td")
        }
        if date(year, 12, 31) not in dates or len(dates) < 15:
            raise RuntimeError(f"Incomplete JPX calendar for {year}")
        holidays.update(dates)
    return holidays


def month_end(year, month, holidays):
    session = date(year, month, monthrange(year, month)[1])
    while session.weekday() >= 5 or session in holidays:
        session -= timedelta(days=1)
    return session


def bars_by_date(frame):
    bars = frame.copy()
    bars.index = pd.Index([trading_date_key(day) for day in bars.index])
    return bars[~bars.index.duplicated(keep="last")]


def stock_splits(bars):
    if "Stock Splits" not in bars:
        return {}
    return {
        day: float(ratio)
        for day, ratio in bars["Stock Splits"].dropna().items()
        if ratio > 0
    }


def close_on_share_basis(bars, session, splits):
    # Yahoo restates earlier bars for splits. Undo splits effective after
    # this session so the close matches the shares outstanding on that day.
    close = float(bars["Close"].get(session, math.nan))
    return close * math.prod(ratio for day, ratio in splits.items() if day > session)


def disclosed_quarter(instrument, session):
    cutoff = pd.Timestamp(datetime.combine(session, CLOSE_TIME, TSE_TIMEZONE))
    earnings = instrument.get_earnings_dates(limit=12)
    if earnings is None or earnings.empty:
        return None
    actual = earnings.loc[earnings["Reported EPS"].notna()].index
    disclosed = [stamp.tz_convert(TSE_TIMEZONE) for stamp in actual if stamp <= cutoff]
    if not disclosed:
        return None

    stamp = max(disclosed)
    income = instrument.quarterly_income_stmt
    periods = [col for col in income.columns if col.date() < stamp.date()]
    if not periods:
        return None
    period = max(periods)
    # Quarterly columns carry period ends only. Require a nearby actual earnings
    # release and reject ambiguous multiple releases for the same period.
    if not 7 <= (stamp.date() - period.date()).days <= 90:
        return None
    matching = [item for item in disclosed if period.date() < item.date() <= stamp.date()]
    if len(matching) != 1 or not {"Operating Income", "Net Income"} <= set(income.index):
        return None
    operating, net = income.loc[["Operating Income", "Net Income"], period]
    if not all(math.isfinite(value) for value in (operating, net)):
        return None
    return period.date().isoformat(), stamp.isoformat(), float(operating), float(net)


def screen_ticker(ticker, frame, sessions, session, raw_frame=None):
    if frame is None or len(sessions) != 61:
        return "price_unavailable", None
    closes = bars_by_date(frame)["Close"].reindex(sessions)
    if not closes.map(math.isfinite).all() or not closes.gt(0).all():
        return "insufficient_prices", None

    instrument = yf.Ticker(ticker)
    if raw_frame is None:
        raw_frame = instrument.history(
            start=sessions[-20], end=(session + timedelta(days=1)).isoformat(),
            auto_adjust=False,
        )
    if raw_frame.empty:
        return "turnover_unavailable", None
    raw = bars_by_date(raw_frame).reindex(sessions[-20:])
    turnover = raw["Close"] * raw["Volume"]
    if not turnover.map(math.isfinite).all() or not turnover.ge(0).all():
        return "turnover_unavailable", None
    average = float(turnover.mean())
    if average < 100_000_000:
        return "low_turnover", None

    quarter = disclosed_quarter(instrument, session)
    if quarter is None:
        return "financials_unavailable", None
    if quarter[-2] <= 0 or quarter[-1] <= 0:
        return "non_positive_profit", None
    volatility = float(closes.pct_change().dropna().std(ddof=1))
    return "eligible", Candidate(ticker, float(closes.iloc[-1]), volatility, average, *quarter)


def earnings_calendar_available():
    # Probe through the same client as the screen. An HTTP failure can
    # surface as an empty earnings table in yfinance.
    try:
        earnings = yf.Ticker("7203.T").get_earnings_dates(limit=12)
        return (
            earnings is not None
            and not earnings.empty
            and bool(earnings["Reported EPS"].notna().any())
        )
    except Exception:
        return False


def check_earnings_calendar():
    # The calendar probe is a canary, not a gate. When Yahoo's earnings
    # endpoint is down, per-ticker screening already classifies every
    # affected stock as financials_unavailable, and the ten-stock minimum
    # enforced by run_monthly()/rebalance() still blocks a rebalance built
    # on missing financials. Warn and let the screen proceed, so a
    # transient endpoint failure cannot stall the monthly rebalance.
    if not earnings_calendar_available():
        print("[lowvol] WARNING: Yahoo Finance earnings calendar unavailable "
              "via yfinance; proceeding with selection anyway")


def select(universe, frames, sessions, session, raw_frames=None):
    check_earnings_calendar()

    def evaluate(ticker):
        try:
            raw = raw_frames.get(ticker) if raw_frames is not None else None
            return screen_ticker(ticker, frames.get(ticker), sessions, session, raw)
        except Exception as error:
            print(f"[lowvol] {ticker}: data retrieval failed ({type(error).__name__})")
            return "fetch_error", None

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(evaluate, sorted(set(universe))))
    check_earnings_calendar()
    counts = Counter(reason for reason, _ in results)
    eligible = sorted(
        (candidate for _, candidate in results if candidate is not None),
        key=lambda item: (item.volatility, item.ticker),
    )
    return eligible[:10], dict(counts)


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    # The preceding row plus the trades can reconstruct each month's account.
    db.execute("""
        CREATE TABLE IF NOT EXISTS rebalances (
            month TEXT PRIMARY KEY,
            session TEXT NOT NULL,
            executed_at TEXT NOT NULL,
            selection_json TEXT NOT NULL,
            filters_json TEXT NOT NULL,
            trades_json TEXT NOT NULL,
            holdings_json TEXT NOT NULL,
            cash REAL NOT NULL,
            nav REAL NOT NULL,
            monthly_return REAL NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS stock_split_events (
            month TEXT NOT NULL,
            ticker TEXT NOT NULL,
            session TEXT NOT NULL,
            ratio REAL NOT NULL,
            PRIMARY KEY (month, ticker, session)
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS dividend_events (
            month TEXT NOT NULL,
            ticker TEXT NOT NULL,
            session TEXT NOT NULL,
            amount_per_share REAL NOT NULL,
            shares REAL NOT NULL,
            cash_credit REAL NOT NULL,
            PRIMARY KEY (month, ticker, session)
        )
    """)
    return db


def account(db):
    row = db.execute("SELECT * FROM rebalances ORDER BY month DESC LIMIT 1").fetchone()
    if row is None:
        return "", INITIAL_CASH, INITIAL_CASH, {}
    return row["month"], row["cash"], row["nav"], json.loads(row["holdings_json"])


def rebalance(db, session, now, selection, counts, prices, previous_month,
              split_events=(), dividends=()):
    month = session.strftime("%Y-%m")
    with db:
        db.execute("BEGIN IMMEDIATE")
        last_month, cash, previous_nav, holdings = account(db)
        if last_month >= month:
            return False
        if last_month != previous_month:
            raise RuntimeError("Ledger advanced during selection; retry in order")
        if len(selection) != 10:
            raise RuntimeError("Fewer than ten confirmed eligible stocks; retry")

        dividend_records = []
        events = [(day, 0, ticker, ratio) for ticker, day, ratio in split_events]
        events.extend((day, 1, ticker, amount) for ticker, day, amount in dividends)
        for day, is_dividend, ticker, value in sorted(events):
            holding = holdings[ticker]
            if is_dividend:
                credit = round(holding["shares"] * value, 2)
                cash = round(cash + credit, 2)
                dividend_records.append((month, ticker, day, value, holding["shares"], credit))
            else:
                holding["shares"] = round(holding["shares"] * value, 10)
                holding["average_price"] /= value

        old = {ticker: item["shares"] for ticker, item in holdings.items()}
        nav = cash + sum(shares * prices[ticker] for ticker, shares in old.items())
        weight = nav / len(selection)
        target = {
            item.ticker: LOT_SIZE * math.floor(weight / item.price / LOT_SIZE + 0.5)
            for item in selection
        }

        def cash_after_trades():
            return round(cash - sum(
                quantity * prices[ticker] + round(abs(quantity) * prices[ticker] * COST_PER_SIDE, 2)
                for ticker in sorted(old.keys() | target.keys())
                if (quantity := target.get(ticker, 0) - old.get(ticker, 0))
            ), 2)

        # Nearest-lot rounding can overspend. Remove the lot with the least
        # increase in squared deviation from its equal-weight allocation.
        while cash_after_trades() < 0:
            def allocation_error_increase(ticker):
                lot_value = LOT_SIZE * prices[ticker]
                excess = target[ticker] * prices[ticker] - weight
                return (excess - lot_value) ** 2 - excess ** 2, ticker

            ticker = min((ticker for ticker in target if target[ticker]),
                         key=allocation_error_increase)
            target[ticker] -= LOT_SIZE

        trades = []
        new_holdings = {}
        for ticker in sorted(old.keys() | target.keys()):
            shares = target.get(ticker, 0)
            previous_shares = old.get(ticker, 0)
            delta = shares - previous_shares
            price = prices[ticker]
            average = holdings.get(ticker, {}).get("average_price", 0)
            if delta:
                fee = round(abs(delta) * price * COST_PER_SIDE, 2)
                trades.append({"ticker": ticker, "shares": delta, "price": price, "fee": fee})
            if shares:
                if delta > 0:
                    average = (previous_shares * average + delta * price) / shares
                new_holdings[ticker] = {"shares": shares, "average_price": average, "close": price}

        remaining = cash_after_trades()
        new_nav = round(remaining + sum(shares * prices[ticker] for ticker, shares in target.items()), 2)
        db.execute(
            "INSERT INTO rebalances VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (month, session.isoformat(), now.isoformat(),
             json.dumps([asdict(item) for item in selection]), json.dumps(counts),
             json.dumps(trades), json.dumps(new_holdings), remaining, new_nav,
             new_nav / previous_nav - 1),
        )
        db.executemany(
            "INSERT INTO stock_split_events VALUES (?, ?, ?, ?)",
            [(month, ticker, day, ratio) for ticker, day, ratio in split_events],
        )
        db.executemany("INSERT INTO dividend_events VALUES (?, ?, ?, ?, ?, ?)", dividend_records)
    print(f"[lowvol] {month}: cash={remaining:,.2f}, NAV={new_nav:,.2f}, trades={len(trades)}")
    return True


def github_get(endpoint, **params):
    repository = os.environ["GITHUB_REPOSITORY"]
    response = requests.get(
        f"{os.environ.get('GITHUB_API_URL', 'https://api.github.com')}/repos/{repository}/{endpoint}",
        params=params,
        headers={"Authorization": f"Bearer {os.environ['LOWVOL_GITHUB_TOKEN']}",
                 "Accept": "application/vnd.github+json"},
        timeout=30,
    )
    response.raise_for_status()
    return response


def merge_time():
    repository = os.environ.get("GITHUB_REPOSITORY")
    token = os.environ.get("LOWVOL_GITHUB_TOKEN")
    if not repository or not token:
        return None
    base = os.environ.get("LOWVOL_BASE_BRANCH", "main")
    if os.environ.get("GITHUB_REF_NAME", base) != base:
        return None
    response = github_get(
        "pulls", state="closed", head=f"{repository.split('/')[0]}:{PR_BRANCH}", base=base,
    )
    merged = [datetime.fromisoformat(pr["merged_at"]) for pr in response.json() if pr["merged_at"]]
    return min(merged).astimezone(TSE_TIMEZONE) if merged else None


def restore_artifact(path, merged):
    """Recover the last ledger if the Actions cache was evicted."""
    path = Path(path).resolve()
    if path.exists() or not os.environ.get("GITHUB_ACTIONS"):
        return
    branch = os.environ["GITHUB_REF_NAME"]
    archives = github_get("actions/artifacts", per_page=100).json()["artifacts"]
    for artifact in sorted(archives, key=lambda item: item["created_at"], reverse=True):
        run = artifact.get("workflow_run") or {}
        if (artifact["expired"] or not artifact["name"].startswith("paper-trades-")
                or run.get("head_branch") != branch
                or datetime.fromisoformat(artifact["created_at"]) < merged):
            continue
        archive = github_get(f"actions/artifacts/{artifact['id']}/zip")
        with ZipFile(BytesIO(archive.content)) as snapshot:
            if DB_PATH not in snapshot.namelist():
                continue
            with TemporaryDirectory(dir=path.parent) as directory:
                temporary = Path(directory) / DB_PATH
                temporary.write_bytes(snapshot.read(DB_PATH))
                with closing(sqlite3.connect(f"{temporary.as_uri()}?mode=ro", uri=True)) as db:
                    db.execute("SELECT month FROM rebalances LIMIT 1").fetchone()
                temporary.replace(path)
            print(f"[lowvol] restored ledger from {artifact['name']}")
            return


def price_sessions(market_frame, session):
    market = bars_by_date(market_frame)
    sessions = list(market.loc[:session.isoformat(), "Close"].dropna().tail(61).index)
    if not sessions or sessions[-1] != session.isoformat():
        raise RuntimeError(f"Month-end price data unavailable for {session}")
    return sessions


def run_monthly(frames, universe, market_frame, path=DB_PATH, now=None):
    now = now or datetime.now(TSE_TIMEZONE)
    merged = merge_time()
    if merged is not None and merged <= now:
        restore_artifact(path, merged)
    with closing(connect(path)) as db:
        if merged is None or merged > now:
            return
        if market_frame is None or market_frame.empty:
            raise RuntimeError("Nikkei daily bars unavailable")
        last_month, _, _, holdings = account(db)
        start = date.fromisoformat(last_month + "-01") if last_month else merged.date()
        holidays = market_holidays(range(start.year, now.year + 1), historical_before=now.year)
        calendar_years = {holiday.year for holiday in holidays}
        for month in pd.period_range(start, now.date(), freq="M"):
            if str(month) <= last_month:
                continue
            if month.year in calendar_years:
                session = month_end(month.year, month.month, holidays)
            else:
                # JPX drops old years from its public calendar. A subsequent
                # index session confirms the prior calendar month has closed.
                market_frame = fetch_adjusted_daily_bars("^N225", period="2y")
                closes = bars_by_date(market_frame)["Close"].dropna().index
                end = month.end_time.date().isoformat()
                historical = closes[(closes >= f"{month}-01") & (closes <= end)]
                if historical.empty or closes[-1] <= end:
                    raise RuntimeError(f"Historical market month unavailable for {month}")
                session = date.fromisoformat(historical[-1])
            if datetime.combine(session, CLOSE_TIME, TSE_TIMEZONE) <= merged:
                continue
            if datetime.combine(session, TSE_DAILY_BAR_CUTOFF, TSE_TIMEZONE) > now:
                break
            dates = bars_by_date(market_frame).loc[:session.isoformat(), "Close"].dropna()
            if len(dates) < 61:
                market_frame = fetch_adjusted_daily_bars("^N225", period="2y")
            sessions = price_sessions(market_frame, session)
            if len(sessions) != 61:
                raise RuntimeError(f"Fewer than 61 market sessions available for {session}")
            selection, counts = select((ticker for ticker, _ in universe), frames, sessions, session)
            print(f"[lowvol] {session} filters={counts}")
            if len(selection) != 10:
                raise RuntimeError("Fewer than ten confirmed eligible stocks; retry")

            prices = {}
            split_events = []
            dividends = []
            as_of = session.isoformat()
            previous_session = (
                db.execute("SELECT session FROM rebalances WHERE month = ?", (last_month,))
                .fetchone()["session"]
                if holdings else None
            )
            for ticker in sorted(holdings.keys() | {item.ticker for item in selection}):
                start_date = previous_session if ticker in holdings else as_of
                # Request through today because Yahoo restates even raw Close
                # and cash distributions for splits after the target month.
                bars = bars_by_date(yf.Ticker(ticker).history(
                    start=start_date, auto_adjust=False, actions=True,
                ))
                if bars.empty or not {"Close", "Dividends", "Stock Splits"} <= set(bars):
                    raise RuntimeError(f"Missing price or corporate actions for {ticker}")
                splits = stock_splits(bars)
                price = close_on_share_basis(bars, as_of, splits)
                if not math.isfinite(price) or price <= 0:
                    raise RuntimeError(f"Missing month-end mark for {ticker}")
                prices[ticker] = price
                if ticker in holdings:
                    split_events.extend(
                        (ticker, day, ratio) for day, ratio in splits.items()
                        if previous_session < day <= as_of
                    )
                    for day, value in bars["Dividends"].loc[previous_session:as_of].items():
                        if day > previous_session and math.isfinite(value) and value > 0:
                            later_splits = math.prod(ratio for split_day, ratio in splits.items()
                                                     if split_day > day)
                            dividends.append((ticker, day, float(value) * later_splits))
            selection = [replace(item, price=prices[item.ticker]) for item in selection]
            rebalance(db, session, now, selection, counts, prices, last_month, split_events, dividends)
            last_month, _, _, holdings = account(db)


def main():
    parser = ArgumentParser(description="Screen a month end using Yahoo Finance and the JPX universe.")
    parser.add_argument("--dry-run", type=date.fromisoformat, required=True, metavar="YYYY-MM-DD")
    args = parser.parse_args()
    session = args.dry_run
    if session != month_end(session.year, session.month, market_holidays([session.year])):
        parser.error("--dry-run must be the last TSE session of the month")
    check_earnings_calendar()
    market = fetch_adjusted_daily_bars("^N225", period="2y")
    sessions = price_sessions(market, session)
    universe = fetch_jpx_stock_universe()
    frames = {}
    raw_frames = {}
    def fetch(ticker):
        try:
            return yf.Ticker(ticker).history(
                start=sessions[0], end=(session + timedelta(days=1)).isoformat(),
                auto_adjust=False,
            )
        except Exception:
            return pd.DataFrame()

    tickers = [ticker for ticker, _ in universe]
    with ThreadPoolExecutor(max_workers=8) as executor:
        for ticker, raw in zip(tickers, executor.map(fetch, tickers)):
            if not raw.empty:
                raw_frames[ticker] = raw
                frames[ticker] = raw.assign(Close=raw["Adj Close"])
    selected, counts = select(tickers, frames, sessions, session, raw_frames)
    print(json.dumps({"session": str(session), "filters": counts,
                      "selection": [asdict(item) for item in selected]}, indent=2))


if __name__ == "__main__":
    main()
