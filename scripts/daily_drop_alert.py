#!/usr/bin/env python3
"""Notify LINE about TSE stocks whose adjusted close fell at least 5% in one day.

Daily OHLCV is read only from the shared daily_price_cache.sqlite3 written by
daily_runner.py. yfinance is queried only for the fundamentals of the resulting
drop candidates. The three labels are transparent heuristic grades, not
historically calibrated next-day probabilities or investment recommendations.
"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
import math
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
import yfinance as yf

from trading_common import TSE_DAILY_BAR_CUTOFF, TSE_TIMEZONE


DEFAULT_PRICE_DB = os.environ.get(
    "DAILY_PRICE_CACHE_DB", str(PROJECT_ROOT / "daily_price_cache.sqlite3")
)
DEFAULT_OUTCOME_DB = os.environ.get(
    "DROP_5PCT_OUTCOME_DB", str(PROJECT_ROOT / "drop_5pct_outcomes.sqlite3")
)
DROP_THRESHOLD = 0.05
MAX_LINE_TEXT_LENGTH = 4_500
LINE_MAX_MESSAGES_PER_REQUEST = 5
FUNDAMENTAL_WORKERS = 3
JPX_MARGIN_PAGE_URL = (
    "https://www.jpx.co.jp/markets/statistics-equities/margin/01.html"
)
JPX_MARGIN_PDF_PATTERN = re.compile(r"/(\d{8})_mtall\.pdf(?:$|[?#])", re.IGNORECASE)


def _as_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _read_price_db(path: Path) -> tuple[list[dict[str, Any]], str, int, int, int]:
    """Read the latest completed daily bars from the shared SQLite price cache."""
    if not path.is_file():
        raise FileNotFoundError(
            f"価格キャッシュがありません: {path}。先にdaily_runner.pyを実行してください。"
        )

    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=20)
    connection.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "daily_bars" not in tables:
            raise RuntimeError(f"{path} に daily_bars テーブルがありません。")

        today = datetime.now(TSE_TIMEZONE)
        market_rows = connection.execute(
            """SELECT bar_date FROM daily_bars
               WHERE ticker='^N225' AND bar_date<=?
               ORDER BY bar_date DESC LIMIT 2""",
            (today.date().isoformat(),),
        ).fetchall()
        if not market_rows:
            raise RuntimeError(
                "価格キャッシュに日経平均(^N225)がありません。daily_runner.pyを先に実行してください。"
            )

        target_date = market_rows[0]["bar_date"]
        if (
            target_date == today.date().isoformat()
            and today.time() < TSE_DAILY_BAR_CUTOFF
        ):
            if len(market_rows) < 2:
                raise RuntimeError("確定済みの日経平均日足が2日分ありません。")
            target_date = market_rows[1]["bar_date"]

        try:
            from trading_common import fetch_jpx_stock_universe

            universe = fetch_jpx_stock_universe(verbose=False)
            name_by_ticker = {ticker: name for ticker, name in universe}
            tickers = list(name_by_ticker)
        except Exception as error:
            # Keep the alert usable if JPX's listing file is temporarily unavailable.
            tickers = [
                row[0]
                for row in connection.execute(
                    "SELECT DISTINCT ticker FROM daily_bars WHERE ticker LIKE '%.T' ORDER BY ticker"
                )
            ]
            name_by_ticker = {}
            print(
                "警告: JPX銘柄一覧を取得できず、価格キャッシュ内の.T銘柄を使います。"
                f"銘柄の網羅性や普通株以外の混入に注意してください ({error})",
                file=sys.stderr,
            )

        available = {
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT ticker FROM daily_bars WHERE ticker LIKE '%.T'"
            )
        }
        tickers = [ticker for ticker in tickers if ticker in available]

        candidates: list[dict[str, Any]] = []
        market_rows = connection.execute(
            """SELECT bar_date, close FROM daily_bars
               WHERE ticker='^N225' AND bar_date<=?
               ORDER BY bar_date DESC LIMIT 6""",
            (target_date,),
        ).fetchall()
        market_closes = [_as_float(row["close"]) for row in market_rows]
        market_daily_return = (
            market_closes[0] / market_closes[1] - 1
            if len(market_closes) >= 2
            and market_closes[0]
            and market_closes[1]
            and market_closes[1] > 0
            else None
        )
        market_return5d = (
            market_closes[0] / market_closes[5] - 1
            if len(market_closes) >= 6
            and market_closes[0]
            and market_closes[5]
            and market_closes[5] > 0
            else None
        )
        stale_count = 0
        missing_count = 0
        scanned_count = 0
        for ticker in tickers:
            rows = connection.execute(
                """SELECT bar_date, open, high, low, close, volume
                   FROM daily_bars
                   WHERE ticker=? AND bar_date<=?
                   ORDER BY bar_date DESC LIMIT 26""",
                (ticker, target_date),
            ).fetchall()
            if len(rows) < 2:
                missing_count += 1
                continue
            if rows[0]["bar_date"] != target_date:
                stale_count += 1
                continue

            bars = [dict(row) for row in reversed(rows)]
            current, previous = bars[-1], bars[-2]
            previous_close = _as_float(previous["close"])
            close = _as_float(current["close"])
            if not previous_close or not close or previous_close <= 0:
                missing_count += 1
                continue
            scanned_count += 1

            daily_return = close / previous_close - 1.0
            if daily_return > -DROP_THRESHOLD:
                continue

            close_values = np.asarray(
                [_as_float(bar["close"]) or np.nan for bar in bars], dtype=float
            )
            volumes = np.asarray(
                [_as_float(bar["volume"]) or np.nan for bar in bars], dtype=float
            )
            turnovers = close_values * volumes
            current_volume = _as_float(current["volume"])
            prev_volumes = volumes[-21:-1]
            average_prev_volume = (
                float(np.nanmean(prev_volumes))
                if np.isfinite(prev_volumes).any()
                else None
            )
            high = _as_float(current["high"])
            low = _as_float(current["low"])
            open_price = _as_float(current["open"])
            intraday_range = (high - low) if high is not None and low is not None else 0.0
            close_location = (
                (close - low) / intraday_range if intraday_range > 0 and low is not None else None
            )
            lower_wick_ratio = (
                (min(open_price, close) - low) / intraday_range
                if intraday_range > 0
                and open_price is not None
                and low is not None
                else None
            )
            upper_wick_ratio = (
                (high - max(open_price, close)) / intraday_range
                if intraday_range > 0
                and open_price is not None
                and high is not None
                else None
            )
            true_ranges: list[float] = []
            for index in range(1, len(bars)):
                bar_high = _as_float(bars[index]["high"])
                bar_low = _as_float(bars[index]["low"])
                prior_close = _as_float(bars[index - 1]["close"])
                if bar_high is None or bar_low is None or prior_close is None:
                    continue
                true_ranges.append(
                    max(
                        bar_high - bar_low,
                        abs(bar_high - prior_close),
                        abs(bar_low - prior_close),
                    )
                )
            atr14 = (
                float(np.mean(true_ranges[-14:]))
                if len(true_ranges) >= 14
                else None
            )
            sma25 = (
                float(np.nanmean(close_values[-25:]))
                if np.isfinite(close_values[-25:]).sum() == 25
                else None
            )
            delta = np.diff(close_values)
            if len(delta) >= 14:
                gains = pd.Series(np.clip(delta, 0, None)).ewm(
                    alpha=1 / 14, adjust=False, min_periods=14
                ).mean()
                losses = pd.Series(np.clip(-delta, 0, None)).ewm(
                    alpha=1 / 14, adjust=False, min_periods=14
                ).mean()
                avg_gain = _as_float(gains.iloc[-1])
                avg_loss = _as_float(losses.iloc[-1])
                if avg_gain is not None and avg_loss is not None:
                    rsi14 = (
                        100.0
                        if avg_loss == 0 and avg_gain > 0
                        else 50.0
                        if avg_loss == 0
                        else 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)
                    )
                else:
                    rsi14 = None
            else:
                rsi14 = None

            median_turnover20 = (
                float(np.nanmedian(turnovers[-20:]))
                if np.isfinite(turnovers[-20:]).sum() == 20
                else None
            )
            volume_ratio = (
                current_volume / average_prev_volume
                if current_volume is not None
                and average_prev_volume is not None
                and average_prev_volume > 0
                else None
            )
            candidates.append(
                {
                    "ticker": ticker,
                    "name": name_by_ticker.get(ticker, ticker),
                    "date": target_date,
                    "daily_return": daily_return,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close,
                    "previous_close": previous_close,
                    "open_gap_return": (
                        open_price / previous_close - 1
                        if open_price is not None and previous_close > 0
                        else None
                    ),
                    "intraday_range_pct": (
                        intraday_range / previous_close
                        if previous_close > 0 and intraday_range > 0
                        else None
                    ),
                    "volume_ratio": volume_ratio,
                    "average_prev_volume20": average_prev_volume,
                    "signal_turnover": (
                        close * current_volume
                        if current_volume is not None
                        else None
                    ),
                    "close_location": close_location,
                    "lower_wick_ratio": lower_wick_ratio,
                    "upper_wick_ratio": upper_wick_ratio,
                    "rsi14": rsi14,
                    "atr14": atr14,
                    "atr14_ratio": atr14 / close if atr14 is not None and close > 0 else None,
                    "sma25": sma25,
                    "sma25_deviation": close / sma25 - 1 if sma25 and sma25 > 0 else None,
                    "return5d": (
                        close / close_values[-6] - 1
                        if len(close_values) >= 6
                        and np.isfinite(close_values[-6])
                        and close_values[-6] > 0
                        else None
                    ),
                    "return20d": (
                        close / close_values[-21] - 1
                        if len(close_values) >= 21
                        and np.isfinite(close_values[-21])
                        and close_values[-21] > 0
                        else None
                    ),
                    "median_turnover20": median_turnover20,
                    "market_daily_return": market_daily_return,
                    "market_return5d": market_return5d,
                }
            )
        return candidates, target_date, scanned_count, stale_count, missing_count
    finally:
        connection.close()


def _ticker_to_jpx_code(ticker: str) -> str:
    """Convert a Yahoo Japan ticker such as 1301.T to the exchange code."""
    return str(ticker).split(".", 1)[0].strip().upper()


def _parse_jpx_number(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "").replace(" ", "")
    if not text or text in {"-", "－", "―", "*", "＊"}:
        return None
    negative = text.startswith("▲") or text.startswith("△")
    text = text.lstrip("▲△")
    number = _as_float(text)
    if number is None:
        return None
    return -number if negative else number


def _fetch_jpx_credit_ratios(
    candidate_tickers: list[str],
) -> tuple[dict[str, float], str, int]:
    """Download JPX's latest issue-level margin PDF and derive buy/sell ratios.

    The share-count rows are used, not the yen valuation rows. JPX publishes
    the source as total margin sales and purchases rather than a ratio field.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; trade-ai-assistant/1.0)"}
    page_response = requests.get(JPX_MARGIN_PAGE_URL, headers=headers, timeout=30)
    page_response.raise_for_status()
    soup = BeautifulSoup(page_response.content, "html.parser")

    pdf_links: dict[str, str] = {}
    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"])
        match = JPX_MARGIN_PDF_PATTERN.search(href)
        if match:
            pdf_links[match.group(1)] = urljoin(JPX_MARGIN_PAGE_URL, href)
    if not pdf_links:
        raise RuntimeError("JPXページから銘柄別信用取引残高PDFを見つけられません。")

    as_of = max(pdf_links)
    pdf_response = requests.get(pdf_links[as_of], headers=headers, timeout=90)
    pdf_response.raise_for_status()
    if not pdf_response.content.startswith(b"%PDF"):
        raise RuntimeError("JPXから取得した銘柄別信用残高ファイルがPDFではありません。")

    required_codes = {_ticker_to_jpx_code(ticker) for ticker in candidate_tickers}
    code_patterns = {
        code: re.compile(rf"(?<![0-9A-Z]){re.escape(code)}0(?![0-9A-Z])")
        for code in required_codes
    }
    number_pattern = re.compile(
        r"(?:▲|△)?\s*(?:\d[\d,]*(?:\.\d+)?%?|[*＊]|[－—-])"
    )
    from pypdf import PdfReader

    ratios: dict[str, float] = {}
    matched_codes: set[str] = set()
    pdf = PdfReader(BytesIO(pdf_response.content))
    for page in pdf.pages:
        page_text = page.extract_text() or ""
        if not page_text:
            continue
        for line in page_text.splitlines():
            page_codes = [
                code for code, pattern in code_patterns.items() if pattern.search(line)
            ]
            if not page_codes:
                continue
            unit_match = re.search(r"株数\s*Shs\.|\bShs\.", line, re.IGNORECASE)
            if unit_match is None:
                continue

            # The JPX row starts with total sales, daily change, listed-share
            # ratio, then total purchases. Use the 1st and 4th values after
            # the share-count marker; the next line is the yen-value row.
            values = number_pattern.findall(line[unit_match.end() :])
            if len(values) < 4:
                continue
            sales = _parse_jpx_number(values[0])
            purchases = _parse_jpx_number(values[3])
            for code in page_codes:
                matched_codes.add(code)
                if sales is not None and purchases is not None and sales > 0:
                    ratios[code] = purchases / sales

    # Do not silently accept a page/PDF parsing failure for all candidates.
    if not matched_codes:
        raise RuntimeError(
            "JPX信用残高PDFから急落候補の銘柄コードを読み取れませんでした。"
        )
    return ratios, as_of, len(ratios)


def _find_statement_series(
    frame: Any, row_names: tuple[str, ...]
) -> pd.Series | None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    normalized = {
        str(index).strip().lower().replace(" ", "").replace("_", ""): index
        for index in frame.index
    }
    for row_name in row_names:
        key = row_name.lower().replace(" ", "").replace("_", "")
        if key in normalized:
            series = pd.to_numeric(frame.loc[normalized[key]], errors="coerce").dropna()
            if series.empty:
                return None
            try:
                return series.sort_index()
            except TypeError:
                return series
    return None


def _latest_yoy(frame: Any, row_names: tuple[str, ...]) -> float | None:
    series = _find_statement_series(frame, row_names)
    if series is None or len(series) < 2:
        return None
    latest, previous = _as_float(series.iloc[-1]), _as_float(series.iloc[-2])
    if latest is None or previous is None or previous <= 0:
        return None
    return latest / previous - 1.0


def _fetch_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch latest available company fundamentals; missing fields remain None."""
    result: dict[str, Any] = {
        "roe": None,
        "equity_ratio": None,
        "bps": None,
        "eps": None,
        "pbr": None,
        "trailing_pe": None,
        "forward_pe": None,
        "revenue_growth": None,
        "operating_income_growth": None,
        "net_income_growth": None,
        "profit_margin": None,
        "debt_to_equity": None,
        "credit_ratio": None,
        "company_name": ticker,
        "error": None,
    }
    try:
        instrument = yf.Ticker(ticker)
        info = instrument.info or {}
        result["company_name"] = (
            info.get("longName") or info.get("shortName") or ticker
        )
        result["roe"] = _as_float(info.get("returnOnEquity"))
        result["bps"] = _as_float(info.get("bookValue"))
        result["eps"] = _as_float(info.get("trailingEps"))
        result["pbr"] = _as_float(info.get("priceToBook"))
        result["trailing_pe"] = _as_float(info.get("trailingPE"))
        result["forward_pe"] = _as_float(info.get("forwardPE"))
        result["revenue_growth"] = _as_float(info.get("revenueGrowth"))
        result["operating_income_growth"] = _as_float(
            info.get("operatingIncomeGrowth")
        )
        result["net_income_growth"] = _as_float(info.get("earningsGrowth"))
        result["profit_margin"] = _as_float(info.get("profitMargins"))
        result["debt_to_equity"] = _as_float(info.get("debtToEquity"))

        try:
            balance_sheet = instrument.balance_sheet
        except Exception:
            balance_sheet = None
        equity = _find_statement_series(
            balance_sheet,
            (
                "Stockholders Equity",
                "Total Stockholder Equity",
                "Total Equity Gross Minority Interest",
            ),
        )
        assets = _find_statement_series(balance_sheet, ("Total Assets",))
        if equity is not None and assets is not None and len(equity) and len(assets):
            equity_value = _as_float(equity.iloc[-1])
            assets_value = _as_float(assets.iloc[-1])
            if equity_value is not None and assets_value and assets_value > 0:
                result["equity_ratio"] = equity_value / assets_value

        try:
            income_stmt = instrument.income_stmt
        except Exception:
            income_stmt = None
        if result["revenue_growth"] is None:
            result["revenue_growth"] = _latest_yoy(
                income_stmt, ("Total Revenue", "Operating Revenue", "Revenue")
            )
        if result["operating_income_growth"] is None:
            result["operating_income_growth"] = _latest_yoy(
                income_stmt, ("Operating Income", "OperatingIncome")
            )
        if result["net_income_growth"] is None:
            result["net_income_growth"] = _latest_yoy(
                income_stmt, ("Net Income", "Net Income Common Stockholders")
            )
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {str(error)[:240]}"
    return result


def _score_candidate(candidate: dict[str, Any], fundamentals: dict[str, Any]) -> dict[str, Any]:
    score = 0.0
    reasons: list[str] = []

    close = candidate["close"]
    open_price = candidate["open"]
    location = candidate["close_location"]
    rsi = candidate["rsi14"]
    deviation = candidate["sma25_deviation"]
    volume_ratio = candidate["volume_ratio"]
    turnover = candidate["median_turnover20"]

    if close is not None and open_price is not None and close > open_price:
        score += 1.2
        reasons.append("急落日に陽線")
    if location is not None:
        if location >= 0.70:
            score += 1.0
            reasons.append("安値から戻して引け")
        elif location >= 0.50:
            score += 0.4
        elif location <= 0.25:
            score -= 0.7
            reasons.append("安値圏引け")
    if rsi is not None:
        if rsi <= 30:
            score += 0.8
            reasons.append("RSI売られ過ぎ")
        elif rsi <= 40:
            score += 0.4
        elif rsi >= 70:
            score -= 0.5
    if deviation is not None:
        if deviation >= 0:
            score += 0.4
        elif deviation <= -0.12:
            score -= 0.5
            reasons.append("25日線を大きく下回る")
    if volume_ratio is not None and volume_ratio >= 1.5:
        if location is not None and location >= 0.5:
            score += 0.5
            reasons.append("出来高を伴う戻し")
        elif location is not None and location <= 0.25:
            score -= 0.4
    if turnover is not None:
        if turnover >= 200_000_000:
            score += 0.3
        elif turnover < 20_000_000:
            score -= 0.8
            reasons.append("売買代金が小さい")

    scored_fields = 0
    roe = fundamentals.get("roe")
    if roe is not None:
        scored_fields += 1
        if roe >= 0.10:
            score += 1.0
            reasons.append("ROE 10%以上")
        elif roe >= 0.05:
            score += 0.5
        elif roe <= 0:
            score -= 0.8
    equity_ratio = fundamentals.get("equity_ratio")
    if equity_ratio is not None:
        scored_fields += 1
        if equity_ratio >= 0.40:
            score += 0.9
            reasons.append("自己資本比率40%以上")
        elif equity_ratio >= 0.25:
            score += 0.4
        elif equity_ratio < 0.15:
            score -= 0.8
    revenue_growth = fundamentals.get("revenue_growth")
    operating_growth = fundamentals.get("operating_income_growth")
    for growth, label in (
        (revenue_growth, "売上成長"),
        (operating_growth, "営業利益成長"),
    ):
        if growth is not None:
            scored_fields += 1
            if growth >= 0.10:
                score += 0.8
                reasons.append(f"{label}10%以上")
            elif growth > 0:
                score += 0.4
            elif growth <= -0.10:
                score -= 0.8
    net_growth = fundamentals.get("net_income_growth")
    if net_growth is not None:
        scored_fields += 1
        score += 0.4 if net_growth > 0 else -0.5 if net_growth < -0.10 else 0

    eps, bps = fundamentals.get("eps"), fundamentals.get("bps")
    if eps is not None:
        scored_fields += 1
        score += 0.4 if eps > 0 else -0.8
        if eps > 0:
            reasons.append("EPS黒字")
    if bps is not None:
        scored_fields += 1
        score += 0.2 if bps > 0 else -0.5

    per = fundamentals.get("forward_pe")
    if per is None:
        per = fundamentals.get("trailing_pe")
    if per is not None:
        scored_fields += 1
        if 0 < per <= 15:
            score += 0.5
        elif 0 < per <= 25:
            score += 0.2
        elif per <= 0:
            score -= 0.7
        elif per > 60:
            score -= 0.4

    pbr = fundamentals.get("pbr")
    if pbr is not None:
        scored_fields += 1
        if 0 < pbr <= 1.5:
            score += 0.4
        elif 0 < pbr <= 3:
            score += 0.2
        elif pbr > 6:
            score -= 0.4

    credit_ratio = fundamentals.get("credit_ratio")
    if credit_ratio is not None:
        scored_fields += 1
        if 0 < credit_ratio <= 3:
            score += 0.3
        elif credit_ratio > 20:
            score -= 0.5
        elif credit_ratio > 10:
            score -= 0.2

    profit_margin = fundamentals.get("profit_margin")
    if profit_margin is not None:
        scored_fields += 1
        if profit_margin >= 0.10:
            score += 0.5
        elif profit_margin > 0:
            score += 0.2
        else:
            score -= 0.7
    debt_to_equity = fundamentals.get("debt_to_equity")
    if debt_to_equity is not None:
        scored_fields += 1
        if debt_to_equity <= 100:
            score += 0.3
        elif debt_to_equity >= 200:
            score -= 0.5

    drop = candidate["daily_return"]
    if drop <= -0.12:
        score -= 0.8
        reasons.append("下落率が大きく値動きリスク")
    elif drop <= -0.08:
        score -= 0.3

    # Require adequate fundamentals before assigning the highest heuristic grade.
    fundamentals_complete_enough = (
        scored_fields >= 5 and roe is not None and equity_ratio is not None
    )
    if score >= 6.0 and fundamentals_complete_enough and not fundamentals.get("error"):
        grade = "高"
    elif score >= 2.4:
        grade = "中"
    else:
        grade = "低"
    if not reasons:
        reasons.append("反発確認材料が限られる")
    return {
        "grade": grade,
        "score": round(score, 2),
        "reasons": reasons[:4],
        "fundamentals_coverage": scored_fields,
    }


def _format_number(value: Any, suffix: str = "", decimals: int = 1) -> str:
    number = _as_float(value)
    return "取得不可" if number is None else f"{number:,.{decimals}f}{suffix}"


def _format_pct(value: Any) -> str:
    number = _as_float(value)
    return "取得不可" if number is None else f"{number * 100:+.1f}%"


def _candidate_block(candidate: dict[str, Any], fundamentals: dict[str, Any], grade: dict[str, Any]) -> str:
    ticker = candidate["ticker"]
    name = fundamentals.get("company_name") or candidate["name"] or ticker
    per = fundamentals.get("forward_pe")
    per_kind = "予想" if per is not None else "実績"
    if per is None:
        per = fundamentals.get("trailing_pe")
    reasons = "、".join(grade["reasons"])
    close = candidate["close"]
    plus_2_5_price = close * 1.025
    return (
        f"・{name} ({ticker}) | 評価: {grade['grade']}（スコア{grade['score']:.1f}） | "
        f"前日比 {_format_pct(candidate['daily_return'])} | "
        f"調整後終値 ¥{close:,.1f} / 終値+2.5%参考価格 ¥{plus_2_5_price:,.1f}\n"
        f"  RSI14={_format_number(candidate['rsi14'], '', 1)} / "
        f"25日線乖離={_format_pct(candidate['sma25_deviation'])} / "
        f"出来高比={_format_number(candidate['volume_ratio'], '倍', 2)} / "
        f"20日中央値売買代金=¥{_format_number(candidate['median_turnover20'], '', 0)}\n"
        f"  ROE={_format_pct(fundamentals.get('roe'))} / "
        f"自己資本比率={_format_pct(fundamentals.get('equity_ratio'))} / "
        f"BPS=¥{_format_number(fundamentals.get('bps'), '', 1)} / "
        f"EPS=¥{_format_number(fundamentals.get('eps'), '', 1)}\n"
        f"  PBR={_format_number(fundamentals.get('pbr'), '倍', 2)} / "
        f"PER({per_kind})={_format_number(per, '倍', 1)} / "
        f"売上成長={_format_pct(fundamentals.get('revenue_growth'))} / "
        f"営業利益成長={_format_pct(fundamentals.get('operating_income_growth'))}\n"
        f"  純利益成長={_format_pct(fundamentals.get('net_income_growth'))} / "
        f"利益率={_format_pct(fundamentals.get('profit_margin'))} / "
        f"負債/自己資本={_format_number(fundamentals.get('debt_to_equity'), '%', 1)}\n"
        f"  信用倍率={_format_number(fundamentals.get('credit_ratio'), '倍', 2)} / "
        f"財務指標取得={grade['fundamentals_coverage']}項目 / "
        f"主な材料: {reasons}"
    )


def _build_line_report(candidates: list[dict[str, Any]], as_of: str) -> str:
    """Build a compact LINE message containing only high-grade candidates."""
    high_candidates = [
        candidate
        for candidate in candidates
        if candidate.get("grade", {}).get("grade") == "高"
    ]
    high_candidates.sort(key=lambda item: (item["daily_return"], item["ticker"]))
    lines = [
        f"【5%以上下落銘柄・反発条件スクリーニング】対象日={as_of}",
        f"評価「高」: {len(high_candidates)}銘柄",
        "評価はルール分類で、翌日上昇を保証するものではありません。",
    ]
    if not high_candidates:
        lines.append("評価「高」の候補はありませんでした。")
        return "\n".join(lines)

    for candidate in high_candidates:
        fundamentals = candidate.get("fundamentals", {})
        name = fundamentals.get("company_name") or candidate.get("name") or candidate["ticker"]
        close = candidate["close"]
        lines.append(
            f"・{name} ({candidate['ticker']}) | 評価: 高 | "
            f"前日比 {_format_pct(candidate['daily_return'])}\n"
            f"  終値 ¥{close:,.1f} / +2.5%参考価格 ¥{close * 1.025:,.1f}"
        )
    return "\n".join(lines)


def _build_signal_feature_snapshot(
    candidate: dict[str, Any], fundamentals: dict[str, Any]
) -> str:
    """Persist signal-time features for later outcome analysis, not as probabilities."""
    technical_keys = (
        "daily_return",
        "open_gap_return",
        "intraday_range_pct",
        "volume_ratio",
        "average_prev_volume20",
        "signal_turnover",
        "close_location",
        "lower_wick_ratio",
        "upper_wick_ratio",
        "rsi14",
        "atr14",
        "atr14_ratio",
        "sma25_deviation",
        "return5d",
        "return20d",
        "median_turnover20",
        "market_daily_return",
        "market_return5d",
    )
    fundamental_keys = (
        "roe",
        "equity_ratio",
        "revenue_growth",
        "operating_income_growth",
        "net_income_growth",
        "eps",
        "bps",
        "forward_pe",
        "trailing_pe",
        "pbr",
        "credit_ratio",
        "profit_margin",
        "debt_to_equity",
    )
    snapshot = {
        "technical": {
            key: _as_float(candidate.get(key)) for key in technical_keys
        },
        "fundamentals_snapshot": {
            key: _as_float(fundamentals.get(key)) for key in fundamental_keys
        },
    }
    return json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _miss_reason(
    *,
    target_reached: bool,
    signal_close: float,
    next_open: float | None,
    next_low: float | None,
    next_close: float | None,
) -> str:
    """Describe the observed path mechanically; it is not a causal diagnosis."""
    if target_reached:
        return "翌日高値が+2.5%目標に到達"
    if next_close is None:
        return "翌日終値未取得"
    if next_close < signal_close:
        if next_open is not None and next_open < signal_close:
            return "翌日ギャップ安・終値も基準終値未満"
        if next_low is not None and next_low < signal_close:
            return "日中に基準終値を割り、終値も未回復"
        return "終値が基準終値未満"
    if next_close > signal_close:
        if next_low is not None and next_low < signal_close:
            return "日中に基準終値を割った後に回復、+2.5%未達"
        return "上昇したが+2.5%未達"
    return "終値横ばいで+2.5%未達"


def _next_session_metrics(
    *,
    price_connection: sqlite3.Connection,
    ticker: str,
    signal_date: str,
    next_date: str,
    signal_close: float,
    signal_features_json: str | None,
) -> dict[str, Any] | None:
    bar = price_connection.execute(
        """SELECT open, high, low, close, volume FROM daily_bars
           WHERE ticker=? AND bar_date=? LIMIT 1""",
        (ticker, next_date),
    ).fetchone()
    if bar is None or _as_float(bar["high"]) is None:
        return None

    next_open = _as_float(bar["open"])
    next_high = _as_float(bar["high"])
    next_low = _as_float(bar["low"])
    next_close = _as_float(bar["close"])
    next_volume = _as_float(bar["volume"])
    try:
        snapshot = json.loads(signal_features_json or "{}")
        technical = snapshot.get("technical", {})
    except (TypeError, ValueError):
        technical = {}

    average_volume = _as_float(technical.get("average_prev_volume20"))
    if average_volume is None or average_volume <= 0:
        average_row = price_connection.execute(
            """SELECT AVG(volume) FROM (
                   SELECT volume FROM daily_bars
                   WHERE ticker=? AND bar_date<?
                   ORDER BY bar_date DESC LIMIT 20
               )""",
            (ticker, signal_date),
        ).fetchone()
        average_volume = _as_float(average_row[0]) if average_row else None

    market_rows = price_connection.execute(
        """SELECT bar_date, close FROM daily_bars
           WHERE ticker='^N225' AND bar_date<=?
           ORDER BY bar_date DESC LIMIT 2""",
        (next_date,),
    ).fetchall()
    market_return = None
    if (
        len(market_rows) >= 2
        and market_rows[0]["bar_date"] == next_date
    ):
        market_close = _as_float(market_rows[0]["close"])
        prior_market_close = _as_float(market_rows[1]["close"])
        if market_close is not None and prior_market_close and prior_market_close > 0:
            market_return = market_close / prior_market_close - 1

    return {
        "next_open": next_open,
        "next_high": next_high,
        "next_low": next_low,
        "next_close": next_close,
        "next_volume": next_volume,
        "next_open_return": next_open / signal_close - 1 if next_open is not None else None,
        "next_high_return": next_high / signal_close - 1,
        "next_low_return": next_low / signal_close - 1 if next_low is not None else None,
        "next_close_return": next_close / signal_close - 1 if next_close is not None else None,
        "next_volume_ratio": (
            next_volume / average_volume
            if next_volume is not None and average_volume is not None and average_volume > 0
            else None
        ),
        "next_market_return": market_return,
    }


def _update_outcome_ledger(
    *,
    price_db: Path,
    outcome_db: Path,
    candidates: list[dict[str, Any]],
    as_of: str,
) -> str:
    """Record drop signals and resolve each one against the next TSE session high."""
    outcome_db.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(outcome_db, timeout=30)
    connection.row_factory = sqlite3.Row
    price_connection = sqlite3.connect(
        f"file:{price_db}?mode=ro", uri=True, timeout=30
    )
    price_connection.row_factory = sqlite3.Row
    resolved_this_run = 0
    try:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS drop_outcomes (
                signal_date TEXT NOT NULL,
                ticker TEXT NOT NULL,
                company_name TEXT,
                grade TEXT NOT NULL,
                score REAL,
                daily_return REAL NOT NULL,
                signal_close REAL NOT NULL,
                target_price REAL NOT NULL,
                signal_features_json TEXT,
                next_session_date TEXT,
                next_open REAL,
                next_high REAL,
                next_low REAL,
                next_close REAL,
                next_volume REAL,
                next_open_return REAL,
                next_high_return REAL,
                next_low_return REAL,
                next_close_return REAL,
                next_volume_ratio REAL,
                next_market_return REAL,
                target_reached INTEGER,
                miss_reason TEXT,
                recorded_at TEXT NOT NULL,
                resolved_at TEXT,
                PRIMARY KEY (signal_date, ticker),
                CHECK (target_reached IS NULL OR target_reached IN (0, 1))
            )"""
        )
        # Existing Actions caches keep the same DB file across runs. Add fields
        # in place so older ledgers continue without a reset or history loss.
        existing_columns = {
            row["name"]
            for row in connection.execute('PRAGMA table_info("drop_outcomes")')
        }
        optional_columns = {
            "signal_features_json": "TEXT",
            "next_open": "REAL",
            "next_low": "REAL",
            "next_close": "REAL",
            "next_volume": "REAL",
            "next_open_return": "REAL",
            "next_high_return": "REAL",
            "next_low_return": "REAL",
            "next_close_return": "REAL",
            "next_volume_ratio": "REAL",
            "next_market_return": "REAL",
            "miss_reason": "TEXT",
        }
        for column, column_type in optional_columns.items():
            if column not in existing_columns:
                connection.execute(
                    f'ALTER TABLE drop_outcomes ADD COLUMN "{column}" {column_type}'
                )
        connection.execute(
            """CREATE INDEX IF NOT EXISTS idx_drop_outcomes_status_date
               ON drop_outcomes (target_reached, signal_date)"""
        )

        # Enrich already-resolved older rows if the shared cache still has the
        # next-session OHLCV. This never changes their stored target result.
        backfill_rows = connection.execute(
            """SELECT signal_date, ticker, signal_close, target_reached,
                      signal_features_json, next_session_date
               FROM drop_outcomes
               WHERE target_reached IS NOT NULL AND next_session_date IS NOT NULL
                 AND (next_close IS NULL OR next_low IS NULL OR miss_reason IS NULL)
               ORDER BY signal_date, ticker"""
        ).fetchall()
        enriched_this_run = 0
        for row in backfill_rows:
            metrics = _next_session_metrics(
                price_connection=price_connection,
                ticker=row["ticker"],
                signal_date=row["signal_date"],
                next_date=row["next_session_date"],
                signal_close=float(row["signal_close"]),
                signal_features_json=row["signal_features_json"],
            )
            if metrics is None:
                continue
            reason = _miss_reason(
                target_reached=bool(row["target_reached"]),
                signal_close=float(row["signal_close"]),
                next_open=metrics["next_open"],
                next_low=metrics["next_low"],
                next_close=metrics["next_close"],
            )
            connection.execute(
                """UPDATE drop_outcomes SET
                       next_open=COALESCE(next_open, ?),
                       next_low=COALESCE(next_low, ?),
                       next_close=COALESCE(next_close, ?),
                       next_volume=COALESCE(next_volume, ?),
                       next_open_return=COALESCE(next_open_return, ?),
                       next_high_return=COALESCE(next_high_return, ?),
                       next_low_return=COALESCE(next_low_return, ?),
                       next_close_return=COALESCE(next_close_return, ?),
                       next_volume_ratio=COALESCE(next_volume_ratio, ?),
                       next_market_return=COALESCE(next_market_return, ?),
                       miss_reason=COALESCE(miss_reason, ?)
                   WHERE signal_date=? AND ticker=?""",
                (
                    metrics["next_open"],
                    metrics["next_low"],
                    metrics["next_close"],
                    metrics["next_volume"],
                    metrics["next_open_return"],
                    metrics["next_high_return"],
                    metrics["next_low_return"],
                    metrics["next_close_return"],
                    metrics["next_volume_ratio"],
                    metrics["next_market_return"],
                    reason,
                    row["signal_date"],
                    row["ticker"],
                ),
            )
            enriched_this_run += 1

        # Resolve an old signal only when the next market session has completed
        # and the matching stock OHLCV is present in the shared price cache.
        pending = connection.execute(
            """SELECT signal_date, ticker, target_price, signal_close,
                      signal_features_json
               FROM drop_outcomes
               WHERE target_reached IS NULL AND signal_date < ?
               ORDER BY signal_date, ticker""",
            (as_of,),
        ).fetchall()
        now_text = datetime.now(TSE_TIMEZONE).isoformat(timespec="seconds")
        for row in pending:
            session = price_connection.execute(
                """SELECT bar_date FROM daily_bars
                   WHERE ticker='^N225' AND bar_date>? AND bar_date<=?
                   ORDER BY bar_date ASC LIMIT 1""",
                (row["signal_date"], as_of),
            ).fetchone()
            if session is None:
                continue
            next_date = session["bar_date"]
            metrics = _next_session_metrics(
                price_connection=price_connection,
                ticker=row["ticker"],
                signal_date=row["signal_date"],
                next_date=next_date,
                signal_close=float(row["signal_close"]),
                signal_features_json=row["signal_features_json"],
            )
            if metrics is None:
                # The cache can lag for an individual issue; retry on the next run.
                continue
            target_reached = int(metrics["next_high"] >= float(row["target_price"]))
            reason = _miss_reason(
                target_reached=bool(target_reached),
                signal_close=float(row["signal_close"]),
                next_open=metrics["next_open"],
                next_low=metrics["next_low"],
                next_close=metrics["next_close"],
            )
            connection.execute(
                """UPDATE drop_outcomes
                   SET next_session_date=?, next_open=?, next_high=?, next_low=?,
                       next_close=?, next_volume=?, next_open_return=?, next_high_return=?,
                       next_low_return=?, next_close_return=?, next_volume_ratio=?,
                       next_market_return=?, target_reached=?, miss_reason=?, resolved_at=?
                   WHERE signal_date=? AND ticker=? AND target_reached IS NULL""",
                (
                    next_date,
                    metrics["next_open"],
                    metrics["next_high"],
                    metrics["next_low"],
                    metrics["next_close"],
                    metrics["next_volume"],
                    metrics["next_open_return"],
                    metrics["next_high_return"],
                    metrics["next_low_return"],
                    metrics["next_close_return"],
                    metrics["next_volume_ratio"],
                    metrics["next_market_return"],
                    target_reached,
                    reason,
                    now_text,
                    row["signal_date"],
                    row["ticker"],
                ),
            )
            resolved_this_run += 1

        count_before = connection.execute(
            "SELECT COUNT(*) FROM drop_outcomes WHERE signal_date=?", (as_of,)
        ).fetchone()[0]
        for candidate in candidates:
            grade = candidate.get("grade", {})
            fundamentals = candidate.get("fundamentals", {})
            close = float(candidate["close"])
            signal_features_json = _build_signal_feature_snapshot(
                candidate, fundamentals
            )
            connection.execute(
                """INSERT INTO drop_outcomes (
                       signal_date, ticker, company_name, grade, score,
                       daily_return, signal_close, target_price,
                       signal_features_json, recorded_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(signal_date, ticker) DO UPDATE SET
                       company_name=excluded.company_name,
                       grade=excluded.grade,
                       score=excluded.score,
                       daily_return=excluded.daily_return,
                       signal_close=excluded.signal_close,
                       signal_features_json=excluded.signal_features_json,
                       target_price=excluded.target_price
                   WHERE drop_outcomes.target_reached IS NULL""",
                (
                    as_of,
                    candidate["ticker"],
                    fundamentals.get("company_name") or candidate.get("name"),
                    grade.get("grade", "低"),
                    _as_float(grade.get("score")),
                    float(candidate["daily_return"]),
                    close,
                    close * 1.025,
                    signal_features_json,
                    now_text,
                ),
            )
        count_after = connection.execute(
            "SELECT COUNT(*) FROM drop_outcomes WHERE signal_date=?", (as_of,)
        ).fetchone()[0]
        newly_recorded = max(0, count_after - count_before)
        connection.commit()

        totals = connection.execute(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN target_reached IS NOT NULL THEN 1 ELSE 0 END) AS resolved,
                      SUM(CASE WHEN target_reached=1 THEN 1 ELSE 0 END) AS hits,
                      SUM(CASE WHEN target_reached=0 THEN 1 ELSE 0 END) AS misses,
                      SUM(CASE WHEN target_reached IS NULL THEN 1 ELSE 0 END) AS pending
               FROM drop_outcomes"""
        ).fetchone()
        groups = connection.execute(
            """SELECT grade, COUNT(*) AS resolved,
                      SUM(target_reached) AS hits
               FROM drop_outcomes
               WHERE target_reached IS NOT NULL
               GROUP BY grade"""
        ).fetchall()
        high_stats = connection.execute(
            """SELECT COUNT(*) AS resolved,
                      SUM(target_reached) AS hits,
                      AVG(next_high_return) AS mean_high_return,
                      AVG(next_close_return) AS mean_close_return,
                      AVG(next_low_return) AS mean_low_return
               FROM drop_outcomes
               WHERE grade='高' AND target_reached IS NOT NULL"""
        ).fetchone()
        high_pending = connection.execute(
            "SELECT COUNT(*) FROM drop_outcomes WHERE grade='高' AND target_reached IS NULL"
        ).fetchone()[0]
        high_misses = connection.execute(
            """SELECT signal_date, ticker, company_name, signal_close, target_price,
                      next_high, next_low, next_close, next_volume_ratio,
                      next_market_return, next_high_return, next_low_return,
                      next_close_return, miss_reason
               FROM drop_outcomes
               WHERE grade='高' AND target_reached=0
               ORDER BY signal_date DESC, ticker
               LIMIT 10"""
        ).fetchall()
        high_feature_rows = connection.execute(
            """SELECT target_reached, signal_features_json
               FROM drop_outcomes
               WHERE grade='高' AND target_reached IS NOT NULL
                 AND signal_features_json IS NOT NULL"""
        ).fetchall()
    finally:
        price_connection.close()
        connection.close()

    resolved = int(totals["resolved"] or 0)
    hits = int(totals["hits"] or 0)
    misses = int(totals["misses"] or 0)
    hit_rate = f"{hits / resolved:.1%}" if resolved else "サンプル蓄積中"
    above_rate = f"{misses / resolved:.1%}" if resolved else "サンプル蓄積中"
    lines = [
        "【5%以上下落・翌取引日高値のペーパーテスト】",
        f"対象日={as_of} / 今回の候補={len(candidates)} / 新規記録={newly_recorded} / "
        f"今回確定={resolved_this_run} / 判定待ち={int(totals['pending'] or 0)}",
        f"累計判定={resolved}件 / 翌日高値が+2.5%目標以上={hits}件（到達率 {hit_rate}）/ "
        f"終値+2.5%が翌日高値を上回った={misses}件（確率 {above_rate}）",
    ]
    by_grade = {row["grade"]: row for row in groups}
    for grade in ("高", "中", "低"):
        row = by_grade.get(grade)
        if row is None:
            lines.append(f"評価「{grade}」: 判定済み0件")
            continue
        n = int(row["resolved"] or 0)
        grade_hits = int(row["hits"] or 0)
        grade_misses = n - grade_hits
        lines.append(
            f"評価「{grade}」: 判定済み{n}件 / +2.5%到達率 {grade_hits / n:.1%} / "
            f"目標価格が翌日高値を上回った確率 {grade_misses / n:.1%}"
        )

    high_resolved = int(high_stats["resolved"] or 0)
    high_hits = int(high_stats["hits"] or 0)
    lines.append(
        f"高評価の翌日値動き: 判定済み{high_resolved}件 / 未到達{high_resolved - high_hits}件 / "
        f"判定待ち{int(high_pending)}件 / 平均翌日高値 {_format_pct(high_stats['mean_high_return'])} / "
        f"平均翌日安値 {_format_pct(high_stats['mean_low_return'])} / "
        f"平均翌日終値 {_format_pct(high_stats['mean_close_return'])}"
    )

    if high_misses:
        lines.append("高評価・+2.5%未到達（直近10件。値動きはsignal close比）:")
        for row in high_misses:
            high_return = _as_float(row["next_high_return"])
            if high_return is None and row["next_high"] is not None:
                high_return = float(row["next_high"]) / float(row["signal_close"]) - 1
            low_return = _as_float(row["next_low_return"])
            close_return = _as_float(row["next_close_return"])
            shortfall = (
                (float(row["target_price"]) - float(row["next_high"]))
                / float(row["signal_close"])
                if row["next_high"] is not None and float(row["signal_close"]) > 0
                else None
            )
            detail = (
                f"{row['signal_date']} {row['company_name'] or row['ticker']} ({row['ticker']}): "
                f"翌日高値 {_format_pct(high_return)} / 安値 {_format_pct(low_return)} / "
                f"終値 {_format_pct(close_return)} / 目標まで不足 {_format_pct(shortfall)} / "
                f"翌日出来高比 {_format_number(row['next_volume_ratio'], '倍', 2)} / "
                f"日経平均 {_format_pct(row['next_market_return'])} / "
                f"観測分類={row['miss_reason'] or '翌日OHLCV補完待ち'}"
            )
            lines.append(f"・{detail}")
    else:
        lines.append("高評価の+2.5%未到達銘柄: 現時点で判定済みなし")

    # Show factor averages only where snapshots were actually stored. The old
    # ledger lacks point-in-time feature snapshots, so no retrospective values
    # are fabricated for those rows.
    factor_labels = {
        "volume_ratio": ("急落日の出来高比", "multiple"),
        "open_gap_return": ("急落日の始値ギャップ", "percent"),
        "return20d": ("急落日までの20日騰落率", "percent"),
        "return5d": ("急落日までの5日騰落率", "percent"),
        "atr14_ratio": ("急落日のATR14比率", "percent"),
        "lower_wick_ratio": ("急落日の下ヒゲ比率", "percent"),
        "close_location": ("急落日の終値位置", "percent"),
        "sma25_deviation": ("急落日の25日線乖離", "percent"),
        "rsi14": ("急落日のRSI14", "number"),
        "market_daily_return": ("急落日の日経平均騰落率", "percent"),
        "roe": ("ROE", "percent"),
        "equity_ratio": ("自己資本比率", "percent"),
        "revenue_growth": ("売上成長率", "percent"),
        "operating_income_growth": ("営業利益成長率", "percent"),
        "forward_pe": ("予想PER", "multiple"),
        "pbr": ("PBR", "multiple"),
        "credit_ratio": ("信用倍率", "multiple"),
    }
    factor_groups: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for row in high_feature_rows:
        try:
            snapshot = json.loads(row["signal_features_json"])
            technical = snapshot.get("technical", {})
            fundamentals = snapshot.get("fundamentals_snapshot", {})
            factor_groups[int(row["target_reached"])].append(
                {**technical, **fundamentals}
            )
        except (TypeError, ValueError, AttributeError):
            continue
    if factor_groups[0] or factor_groups[1]:
        lines.append("高評価の到達/未達別・急落日時点の追加指標平均（記録のある分のみ。因果関係を示すものではありません）:")
        for reached, label in ((1, "到達"), (0, "未達")):
            samples = factor_groups[reached]
            if not samples:
                lines.append(f"・{label}: 特徴量スナップショット不足")
                continue
            values = []
            for key, (feature_name, display_type) in factor_labels.items():
                observed = [
                    value
                    for sample in samples
                    if (value := _as_float(sample.get(key))) is not None
                ]
                if observed:
                    average = float(np.mean(observed))
                    formatted = (
                        _format_pct(average)
                        if display_type == "percent"
                        else _format_number(
                            average,
                            "" if display_type == "number" else "倍",
                            1 if display_type == "number" else 2,
                        )
                    )
                    values.append(f"{feature_name} {formatted}")
            lines.append(f"・{label} n={len(samples)}: " + " / ".join(values))
    return "\n".join(lines)


def _build_report(
    candidates: list[dict[str, Any]],
    as_of: str,
    scanned_count: int,
    stale_count: int,
    missing_count: int,
) -> str:
    groups = {"高": [], "中": [], "低": []}
    negative_score_count = sum(
        candidate["grade"]["score"] < 0 for candidate in candidates
    )
    for candidate in candidates:
        if candidate["grade"]["score"] < 0:
            continue
        groups[candidate["grade"]["grade"]].append(candidate)
    for group in groups.values():
        group.sort(key=lambda item: (item["daily_return"], item["ticker"]))

    lines = [
        f"【5%以上下落銘柄・反発条件スクリーニング】対象日={as_of}",
        f"対象銘柄={scanned_count} / 5%以上下落={len(candidates)} / "
        f"スコア負値省略={negative_score_count} / 通知対象={len(candidates) - negative_score_count} / "
        f"株価日付不一致={stale_count} / データ不足={missing_count}",
        "評価はテクニカル・財務指標に基づくルール分類です。翌日上昇確率を過去検証で校正したものではなく、上昇を保証しません。",
    ]
    for grade_name in ("高", "中", "低"):
        items = groups[grade_name]
        lines.append(f"\n【反発条件評価: {grade_name}】{len(items)}銘柄")
        if not items:
            lines.append("該当なし")
            continue
        for candidate in items:
            lines.append(_candidate_block(candidate, candidate["fundamentals"], candidate["grade"]))
    if stale_count or missing_count:
        lines.append(
            "\n注意: 株価日付不一致・データ不足の銘柄は判定対象に含めていません。"
        )
    return "\n".join(lines)


def _split_line_text(text: str) -> list[str]:
    if len(text) <= MAX_LINE_TEXT_LENGTH:
        return [text]
    lines = text.splitlines()
    header = lines[0]
    chunks: list[str] = []
    current = header
    current_heading = ""
    index = 1
    while index < len(lines):
        line = lines[index]
        if line.startswith("【反発条件評価:"):
            current_heading = line
            addition = "\n" + line
            if len(current) + len(addition) > MAX_LINE_TEXT_LENGTH:
                chunks.append(current)
                current = header + "（続き）" + addition
            else:
                current += addition
            index += 1
            continue

        if line.startswith("・"):
            block_lines = [line]
            index += 1
            while index < len(lines) and lines[index].startswith("  "):
                block_lines.append(lines[index])
                index += 1
            block = "\n" + "\n".join(block_lines)
            if len(current) + len(block) > MAX_LINE_TEXT_LENGTH:
                chunks.append(current)
                current = header + "（続き）"
                if current_heading:
                    current += "\n" + current_heading
                current += block
            else:
                current += block
            continue

        addition = "\n" + line
        if len(current) + len(addition) > MAX_LINE_TEXT_LENGTH:
            chunks.append(current)
            current = header + "（続き）"
            if current_heading:
                current += "\n" + current_heading
        current += addition
        index += 1
    if current.strip():
        chunks.append(current)
    return chunks


def _send_line(text: str) -> None:
    token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    user_id = os.environ.get("LINE_USER_ID")
    if not token or not user_id:
        raise RuntimeError(
            "LINE_CHANNEL_ACCESS_TOKEN または LINE_USER_ID が設定されていません。"
        )
    chunks = _split_line_text(text)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    url = "https://api.line.me/v2/bot/message/push"
    for start in range(0, len(chunks), LINE_MAX_MESSAGES_PER_REQUEST):
        messages = [
            {"type": "text", "text": part}
            for part in chunks[start : start + LINE_MAX_MESSAGES_PER_REQUEST]
        ]
        response = requests.post(
            url,
            headers=headers,
            json={"to": user_id, "messages": messages},
            timeout=25,
        )
        response.raise_for_status()


def run(
    *,
    price_db: Path,
    outcome_db: Path = Path(DEFAULT_OUTCOME_DB),
    dry_run: bool = False,
) -> str:
    bars, as_of, scanned_count, stale_count, missing_count = _read_price_db(price_db)
    credit_ratios: dict[str, float] = {}
    if bars:
        try:
            credit_ratios, credit_as_of, credit_count = _fetch_jpx_credit_ratios(
                [candidate["ticker"] for candidate in bars]
            )
            print(
                "JPX銘柄別信用残高: "
                f"申込日={credit_as_of} / 信用倍率取得={credit_count}銘柄"
            )
        except Exception as error:
            print(
                "警告: JPX銘柄別信用残高を取得できませんでした。"
                f"信用倍率は未取得として評価します ({type(error).__name__}: {error})",
                file=sys.stderr,
            )
    candidates = []
    for candidate in bars:
        jpx_code = _ticker_to_jpx_code(candidate["ticker"])
        candidate["fundamentals"] = {
            "credit_ratio": credit_ratios.get(jpx_code),
        }
        candidates.append(candidate)

    if candidates:
        with ThreadPoolExecutor(max_workers=FUNDAMENTAL_WORKERS) as executor:
            futures = {
                executor.submit(_fetch_fundamentals, candidate["ticker"]): candidate
                for candidate in candidates
            }
            for future in as_completed(futures):
                candidate = futures[future]
                try:
                    fundamentals = future.result()
                except Exception as error:
                    fundamentals = {
                        "company_name": candidate["name"],
                        "error": f"{type(error).__name__}: {str(error)[:240]}",
                    }
                jpx_code = _ticker_to_jpx_code(candidate["ticker"])
                fundamentals["credit_ratio"] = credit_ratios.get(jpx_code)
                candidate["fundamentals"] = fundamentals
                candidate["grade"] = _score_candidate(candidate, fundamentals)
                if fundamentals.get("error"):
                    print(
                        f"財務データ取得警告 ({candidate['ticker']}): "
                        f"{fundamentals['error']}",
                        file=sys.stderr,
                    )

    # JPX names are preferred; use Yahoo names only when the listing lookup did not provide one.
    for candidate in candidates:
        fundamentals = candidate["fundamentals"]
        if candidate["name"] and candidate["name"] != candidate["ticker"]:
            fundamentals["company_name"] = candidate["name"]
        elif not fundamentals.get("company_name") or fundamentals.get("company_name") == candidate["ticker"]:
            fundamentals["company_name"] = candidate["name"]

    report = _build_report(
        candidates,
        as_of,
        scanned_count=scanned_count,
        stale_count=stale_count,
        missing_count=missing_count,
    )
    try:
        outcome_report = _update_outcome_ledger(
            price_db=price_db,
            outcome_db=outcome_db,
            candidates=candidates,
            as_of=as_of,
        )
        report = f"{report}\n\n{outcome_report}"
    except Exception as error:
        print(
            "警告: 翌取引日高値のペーパーテスト台帳を更新できませんでした。"
            f"({type(error).__name__}: {error})",
            file=sys.stderr,
        )
    print(report)
    line_report = _build_line_report(candidates, as_of)
    if dry_run:
        print("\n--dry-run 指定のためLINE送信は行っていません。")
    else:
        _send_line(line_report)
        print("LINE通知を送信しました。")
    return report


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="調整済み株価キャッシュから5%以上下落した日本株を抽出してLINE通知します。"
    )
    parser.add_argument(
        "--price-db",
        default=DEFAULT_PRICE_DB,
        help=f"daily_runner.pyと共有する株価キャッシュ（既定: {DEFAULT_PRICE_DB}）",
    )
    parser.add_argument(
        "--outcome-db",
        default=DEFAULT_OUTCOME_DB,
        help=f"急落候補の翌取引日検証台帳（既定: {DEFAULT_OUTCOME_DB}）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="LINE送信をせず、抽出結果だけを標準出力に表示する",
    )
    args = parser.parse_args()
    run(
        price_db=Path(args.price_db),
        outcome_db=Path(args.outcome_db),
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
