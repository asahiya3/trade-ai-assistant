"""Run Screening and summary against synthetic inputs in a disposable directory."""

import argparse
from contextlib import ExitStack, chdir, closing
from datetime import date, datetime, time
import json
import os
from pathlib import Path
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Allow local execution by absolute script path, independent of the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dotenv
import numpy as np
import pandas as pd

with patch.object(dotenv, "load_dotenv", return_value=False):
    import daily_runner
    import gemini_paper_filter
    import lowvol_paper
    import trading_common
    from scripts import daily_drop_alert, daily_screening_summary


TZ = trading_common.TSE_TIMEZONE
DAYS = (date(2025, 6, 27), date(2025, 6, 30))
TICKERS = ["7203.T"] + [f"{code}.T" for code in range(9001, 9012)]
UNIVERSE = [(ticker, f"Fixture {ticker}") for ticker in TICKERS]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


class FixtureClock(datetime):
    current_day = DAYS[0]

    @classmethod
    def now(cls, tz=None):
        now = cls.combine(cls.current_day, time(20), TZ)
        return now.astimezone(tz) if tz else now.replace(tzinfo=None)


class FixtureTicker:
    def __init__(self, ticker):
        self.ticker = ticker
        if ticker not in (*TICKERS, "^N225"):
            raise ValueError(f"Unexpected fixture ticker: {ticker}")

    def history(self, period=None, *, start=None, end=None, **kwargs):
        index = pd.bdate_range("2024-01-04", DAYS[-1], tz="Asia/Tokyo")
        axis = np.arange(len(index))
        close = 31000 + axis * 20.0 if self.ticker == "^N225" else (
            1000.0 + axis * 0.3 + np.sin(axis / 7) * 3
        )
        volume = np.full(len(index), 800_000)
        if self.ticker == TICKERS[0]:
            close[-2] = close[-3] * 0.92
            close[-1] = close[-2] * 1.04
        elif self.ticker == TICKERS[1]:
            close[-2] = close[-3] * 1.05
            close[-1] = close[-2] * 1.002
            volume[-2] *= 5
        result = pd.DataFrame({
            "Open": close * 0.995, "High": close * 1.007, "Low": close * 0.99,
            "Close": close, "Volume": volume, "Dividends": 0.0, "Stock Splits": 0.0,
        }, index=index)
        if self.ticker == TICKERS[1]:
            result.loc[index[-2], "High"] = close[-2] * 1.001
        result = result.loc[:FixtureClock.current_day.isoformat()]
        if start:
            result = result.loc[result.index.date >= date.fromisoformat(start)]
        if end:
            result = result.loc[result.index.date < date.fromisoformat(end)]
        return result

    def get_earnings_dates(self, limit=12):
        return pd.DataFrame({"Reported EPS": [10.0]},
                            index=pd.DatetimeIndex(["2025-05-12 14:00"], tz="Asia/Tokyo"))

    @property
    def quarterly_income_stmt(self):
        return pd.DataFrame({pd.Timestamp("2025-03-31"): [100_000, 50_000]},
                            index=["Operating Income", "Net Income"])


def select_rows(path, sql):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(sql).fetchall()


def screen_one_day(ledgers, day):
    FixtureClock.current_day = day
    with patch.object(sys, "argv", ["daily_runner.py", "--paper-trading"]):
        daily_runner.main()
    daily_drop_alert.run(
        price_db=Path("daily_price_cache.sqlite3"),
        outcome_db=ledgers / "drop_5pct_outcomes.sqlite3",
        dry_run=True,
    )


def check_issue_publication(event, report, output):
    issues = [{"number": 1, "title": "Daily Screening 2025-05", "state": "open"}]
    comments = []

    def issue_api(endpoint, *, fields=None, payload=None):
        require(endpoint.startswith("repos/fixture/screening/issues"), "Unexpected Issue API endpoint")
        if payload is None:
            return comments if endpoint.endswith("/comments") else issues
        if endpoint.endswith("/comments"):
            comments.append({"body": payload["body"], "user": {"login": "github-actions[bot]"}})
        elif "state" in payload:
            issues[0]["state"] = payload["state"]
        else:
            issues.append({"number": 2, "title": payload["title"], "state": "open"})
            return issues[-1]

    with patch.object(daily_screening_summary, "github", issue_api):
        daily_screening_summary.publish(event, report, "1", "success")
        daily_screening_summary.publish(event, report, "2", "success")
        require(len(issues) == 2 and issues[1]["title"] == "Daily Screening 2025-06"
                and issues[0]["state"] == "closed", "Monthly Issue creation or rollover failed")
        require(len(comments) == 1, "Repeat publication must produce exactly one comment")

        failure = {"workflow_run": dict(event["workflow_run"], id=2, conclusion="failure")}
        daily_screening_summary.publish(failure, output / "nonexistent.md", "3", "skipped")
        require(len(comments) == 2 and "集計失敗" in comments[-1]["body"],
                "Missing report did not produce a failure comment")
    (output / "simulated_issue_comments.md").write_text(
        "# Simulated Issue comments\n\n" + "\n\n---\n\n".join(item["body"] for item in comments),
        encoding="utf-8",
    )


def run_fixture(ledgers, output, sha):
    notifications = []
    with ExitStack() as stack:
        stack.enter_context(chdir(ledgers))
        stack.enter_context(patch.dict(os.environ, {
            "HOME": str(ledgers), "XDG_CACHE_HOME": str(ledgers), "GITHUB_REPOSITORY": "fixture/screening",
            "DAILY_PRICE_CACHE_DB": str(ledgers / "daily_price_cache.sqlite3"),
        }, clear=True))
        # Local execution also fails if a Python socket unexpectedly attempts egress.
        stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("External network in fixture")))
        stack.enter_context(patch.object(socket.socket, "connect_ex", side_effect=AssertionError("External network in fixture")))
        for module in (trading_common, lowvol_paper, daily_drop_alert, daily_screening_summary):
            stack.enter_context(patch.object(module, "datetime", FixtureClock))
        for module in (trading_common, daily_runner):
            stack.enter_context(patch.object(module, "fetch_jpx_stock_universe", return_value=UNIVERSE))
        stack.enter_context(patch.object(trading_common, "YFINANCE_REQUEST_DELAY_SECONDS", 0))
        stack.enter_context(patch.object(trading_common.yf, "Ticker", FixtureTicker))
        stack.enter_context(patch.object(lowvol_paper, "merge_time", return_value=datetime(2025, 6, 1, tzinfo=TZ)))
        stack.enter_context(patch.object(lowvol_paper, "market_holidays", return_value={date(2025, 1, 1)}))
        stack.enter_context(patch.object(daily_runner, "send_line_message", side_effect=notifications.append))
        stack.enter_context(patch.object(daily_drop_alert, "_fetch_jpx_credit_ratios", return_value=({}, None, 0)))
        stack.enter_context(patch.object(daily_drop_alert, "_fetch_fundamentals", side_effect=lambda t: {"company_name": t}))
        stack.enter_context(patch.object(gemini_paper_filter, "_request_combined_decisions",
                                        side_effect=lambda batch, _: {
                                            item["request_id"]: {"accept": True, "reason": "Fixture"}
                                            for item in batch
                                        }))
        try:
            screen_one_day(ledgers, DAYS[0])
            screen_one_day(ledgers, DAYS[1])
            screen_one_day(ledgers, DAYS[1])
            require(len(notifications) == 3, "Expected three captured Screening notifications")
            drop_path = ledgers / "drop_5pct_outcomes.sqlite3"
            drops = select_rows(drop_path, "SELECT ticker, target_reached FROM drop_outcomes WHERE signal_date='2025-06-27'")
            require(drops == [(TICKERS[0], 1)], f"Expected one resolved drop, got {drops}")
            monthly = select_rows(ledgers / lowvol_paper.DB_PATH, "SELECT month, session FROM rebalances")
            require(monthly == [("2025-06", "2025-06-30")], f"Expected one month-end rebalance, got {monthly}")

            for ledger in daily_screening_summary.HYBRIDS:
                position = select_rows(
                    ledgers / f"{ledger}.sqlite3",
                    "SELECT ticker, status, selection_features FROM paper_trades WHERE strategy_type='momentum'",
                )
                require(len(position) == 1 and position[0][:2] == (TICKERS[1], "open"),
                        f"{ledger}: Expected one open momentum order")
                legs = json.loads(position[0][2]).get("entry_legs", [])
                require(bool(legs) and legs[0]["status"] == "filled",
                        f"{ledger}: Momentum fill details missing")

            event = {"workflow_run": {
                "id": 1, "run_number": 1, "run_attempt": 1, "head_sha": sha,
                "created_at": "2025-06-30T11:00:00Z", "conclusion": "success",
                "html_url": "https://example.invalid/fixture/1",
            }}
            # Keep the market-price cache in the working directory; production
            # summary receives only the paper-trades artifact.
            artifact = ledgers / "paper-trades"
            artifact.mkdir()
            price_cache = ledgers / "daily_price_cache.sqlite3"
            for path in ledgers.glob("*.sqlite3"):
                if path != price_cache:
                    path.rename(artifact / path.name)
            markdown, failed = daily_screening_summary.make_report(event, artifact, "success")
            report = output / "daily_summary.md"
            report.write_text("# 検証用データ\n\n" + markdown, encoding="utf-8")
            require(not failed, f"Summary failed, see {report}")
            check_issue_publication(event, report, output)
            (output / "simulated_line.txt").write_text("\n\n---\n\n".join(notifications), encoding="utf-8")
            print("Fixture passed: 5% drop resolution, one monthly rebalance, hybrid fills, SQLite checks and Issue deduplication")
        finally:
            if trading_common._PRICE_CACHE_CONNECTION is not None:
                trading_common._PRICE_CACHE_CONNECTION.close()
                trading_common._PRICE_CACHE_CONNECTION = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sha", default="local-fixture")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="screening-fixture-") as directory:
        run_fixture(Path(directory), output, args.sha)


if __name__ == "__main__":
    main()
