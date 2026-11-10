"""複数の売買戦略で共有する日本株データ・価格処理。"""

from datetime import date, datetime, time as datetime_time, timedelta
import atexit
import json
import math
import os
import re
import sqlite3
import time
from typing import Optional
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup


ATR_PERIOD = 14
MIN_MEDIAN_TURNOVER_YEN = 200_000_000
DEFAULT_MIN_MEDIAN_TURNOVER_YEN = MIN_MEDIAN_TURNOVER_YEN
TSE_TIMEZONE = ZoneInfo("Asia/Tokyo")
TSE_TIMEZONE_NAME = "Asia/Tokyo"
TSE_DAILY_BAR_CUTOFF = datetime_time(15, 35)
DEFAULT_DAILY_PRICE_CACHE_DB = os.environ.get(
    "DAILY_PRICE_CACHE_DB", "daily_price_cache.sqlite3"
)
PRICE_CACHE_FULL_REFRESH_DAYS = 30
YFINANCE_REQUEST_DELAY_SECONDS = 0.2

_PRICE_CACHE_CONNECTION = None
_PRICE_CACHE_CONNECTION_PATH = None
_PRICE_CACHE_STATS = {
    "hit": 0,
    "same_as_of_skip": 0,
    "incremental": 0,
    "full_refresh": 0,
    "error": 0,
}

# TOPIX500銘柄にも適用可能な「その他の銘柄」の呼値を保守的に使う。
# JPXの制度変更予定（2027-03-01）後は見直しが必要。
TSE_OTHER_STOCK_TICKS = (
    (1_000, 1),
    (5_000, 5),
    (10_000, 10),
    (30_000, 10),
    (50_000, 50),
    (100_000, 100),
    (300_000, 100),
    (500_000, 500),
    (1_000_000, 1_000),
    (3_000_000, 1_000),
    (5_000_000, 5_000),
    (10_000_000, 10_000),
    (30_000_000, 10_000),
    (50_000_000, 50_000),
    (float("inf"), 100_000),
)


def latest_completed_position(
    df: pd.DataFrame, now: Optional[datetime] = None
) -> Optional[int]:
    """場中に取得した当日足を除き、確定済みの最新日足位置を返す。"""
    if df.empty:
        return None

    now = now or datetime.now(TSE_TIMEZONE)
    if now.tzinfo is None:
        now = now.replace(tzinfo=TSE_TIMEZONE)
    else:
        now = now.astimezone(TSE_TIMEZONE)

    latest_timestamp = pd.Timestamp(df.index[-1])
    if latest_timestamp.tzinfo is not None:
        # IANA名で変換し、pandasの旧版とZoneInfoの相性問題を避ける。
        latest_date = latest_timestamp.tz_convert(TSE_TIMEZONE_NAME).date()
    else:
        latest_date = latest_timestamp.date()

    if latest_date == now.date() and now.time() < TSE_DAILY_BAR_CUTOFF:
        return len(df) - 2 if len(df) >= 2 else None
    return len(df) - 1


def _price_cache_connection():
    """プロセス内で共有するSQLite価格キャッシュ接続を返す。"""
    global _PRICE_CACHE_CONNECTION, _PRICE_CACHE_CONNECTION_PATH
    cache_path = os.environ.get(
        "DAILY_PRICE_CACHE_DB", DEFAULT_DAILY_PRICE_CACHE_DB
    )
    if _PRICE_CACHE_CONNECTION is not None and _PRICE_CACHE_CONNECTION_PATH != cache_path:
        _PRICE_CACHE_CONNECTION.close()
        _PRICE_CACHE_CONNECTION = None

    if _PRICE_CACHE_CONNECTION is None:
        _PRICE_CACHE_CONNECTION = sqlite3.connect(cache_path, timeout=30)
        _PRICE_CACHE_CONNECTION.execute("PRAGMA journal_mode=DELETE")
        _PRICE_CACHE_CONNECTION.execute("PRAGMA synchronous=NORMAL")
        _PRICE_CACHE_CONNECTION.executescript(
            """
            CREATE TABLE IF NOT EXISTS daily_bars (
                ticker TEXT NOT NULL,
                bar_date TEXT NOT NULL,
                bar_timestamp TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                volume REAL,
                dividends REAL NOT NULL DEFAULT 0,
                stock_splits REAL NOT NULL DEFAULT 0,
                PRIMARY KEY (ticker, bar_date)
            );
            CREATE INDEX IF NOT EXISTS idx_daily_bars_ticker_date
                ON daily_bars (ticker, bar_date);
            CREATE TABLE IF NOT EXISTS daily_bars_metadata (
                ticker TEXT PRIMARY KEY,
                requested_period TEXT NOT NULL,
                last_full_refresh TEXT NOT NULL,
                last_update TEXT NOT NULL,
                timezone_name TEXT,
                last_checked_as_of TEXT
            );
            """
        )
        metadata_columns = {
            row[1]
            for row in _PRICE_CACHE_CONNECTION.execute(
                "PRAGMA table_info(daily_bars_metadata)"
            ).fetchall()
        }
        if "timezone_name" not in metadata_columns:
            _PRICE_CACHE_CONNECTION.execute(
                "ALTER TABLE daily_bars_metadata ADD COLUMN timezone_name TEXT"
            )
        if "last_checked_as_of" not in metadata_columns:
            _PRICE_CACHE_CONNECTION.execute(
                "ALTER TABLE daily_bars_metadata ADD COLUMN last_checked_as_of TEXT"
            )
        _PRICE_CACHE_CONNECTION.commit()
        _PRICE_CACHE_CONNECTION_PATH = cache_path
    return _PRICE_CACHE_CONNECTION


def _close_price_cache_connection():
    global _PRICE_CACHE_CONNECTION
    if _PRICE_CACHE_CONNECTION is not None:
        _PRICE_CACHE_CONNECTION.close()
        _PRICE_CACHE_CONNECTION = None


atexit.register(_close_price_cache_connection)


def reset_price_cache_stats() -> None:
    for key in _PRICE_CACHE_STATS:
        _PRICE_CACHE_STATS[key] = 0


def get_price_cache_stats() -> dict:
    return dict(_PRICE_CACHE_STATS)


def _period_start_date(period: str) -> Optional[date]:
    match = re.fullmatch(r"(\d+)(d|wk|mo|y)", str(period).strip().lower())
    if not match:
        return None
    amount = int(match.group(1))
    unit = match.group(2)
    today = datetime.now(TSE_TIMEZONE).date()
    if unit == "d":
        return today - timedelta(days=amount + 7)
    if unit == "wk":
        return today - timedelta(weeks=amount, days=7)
    if unit == "mo":
        return (pd.Timestamp(today) - pd.DateOffset(months=amount) - pd.Timedelta(days=7)).date()
    return (pd.Timestamp(today) - pd.DateOffset(years=amount) - pd.Timedelta(days=7)).date()


def _cache_rows_to_frame(rows, timezone_name: Optional[str] = None) -> pd.DataFrame:
    columns = [
        "bar_timestamp", "Open", "High", "Low", "Close", "Volume",
        "Dividends", "Stock Splits",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    if frame.empty:
        return frame
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("bar_timestamp")))
    if timezone_name:
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize(timezone_name)
        else:
            frame.index = frame.index.tz_convert(timezone_name)
    frame.index.name = "Date"
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    if volume.notna().all() and (volume % 1 == 0).all():
        frame["Volume"] = volume.astype("int64")
    return frame


def _public_bar_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """YFinanceの調整済み価格・企業行動列を保ったまま呼び出し元へ返す。"""
    return frame.copy()


def _read_cached_bars(
    connection,
    ticker_symbol: str,
    period: str,
    timezone_fallback: Optional[str] = None,
) -> tuple[pd.DataFrame, Optional[str], Optional[str], Optional[str], Optional[str]]:
    cutoff = _period_start_date(period)
    if cutoff is None:
        rows = connection.execute(
            """SELECT bar_timestamp, open, high, low, close, volume,
                      dividends, stock_splits
               FROM daily_bars WHERE ticker=? ORDER BY bar_date""",
            (ticker_symbol,),
        ).fetchall()
    else:
        rows = connection.execute(
            """SELECT bar_timestamp, open, high, low, close, volume,
                      dividends, stock_splits
               FROM daily_bars WHERE ticker=? AND bar_date>=? ORDER BY bar_date""",
            (ticker_symbol, cutoff.isoformat()),
        ).fetchall()
    metadata = connection.execute(
        "SELECT requested_period, last_full_refresh, timezone_name, last_checked_as_of "
        "FROM daily_bars_metadata WHERE ticker=?",
        (ticker_symbol,),
    ).fetchone()
    timezone_name = (metadata[2] if metadata is not None else None) or timezone_fallback
    frame = _cache_rows_to_frame(rows, timezone_name)
    if metadata is None:
        return frame, None, None, timezone_name, None
    return frame, metadata[0], metadata[1], timezone_name, metadata[3]


def _frame_timezone_name(frame: pd.DataFrame) -> Optional[str]:
    timezone = frame.index.tz
    if timezone is None:
        return None
    return (
        getattr(timezone, "zone", None)
        or getattr(timezone, "key", None)
        or str(timezone)
    )


def _save_bars(connection, ticker_symbol: str, frame: pd.DataFrame) -> None:
    if frame.empty:
        return

    values = []
    for timestamp, row in frame.iterrows():
        stamp = pd.Timestamp(timestamp)
        bar_date = stamp.date().isoformat()
        bar_timestamp = stamp.isoformat()
        values.append(
            (
                ticker_symbol,
                bar_date,
                bar_timestamp,
                *[
                    None if pd.isna(row.get(column)) else float(row.get(column))
                    for column in ("Open", "High", "Low", "Close", "Volume")
                ],
                0.0
                if pd.isna(row.get("Dividends", 0.0))
                else float(row.get("Dividends", 0.0)),
                0.0
                if pd.isna(row.get("Stock Splits", 0.0))
                else float(row.get("Stock Splits", 0.0)),
            )
        )
    connection.executemany(
        """INSERT OR REPLACE INTO daily_bars
           (ticker, bar_date, bar_timestamp, open, high, low, close, volume,
            dividends, stock_splits)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        values,
    )


def _contains_corporate_action(frame: pd.DataFrame) -> bool:
    for column in ("Dividends", "Stock Splits"):
        if (
            column in frame
            and pd.to_numeric(frame[column], errors="coerce")
            .fillna(0)
            .ne(0)
            .any()
        ):
            return True
    return False


def _contains_new_corporate_action(
    frame: pd.DataFrame, cached_frame: Optional[pd.DataFrame]
) -> bool:
    if frame.empty:
        return False
    if cached_frame is None or cached_frame.empty:
        return _contains_corporate_action(frame)

    cached_by_date = {
        pd.Timestamp(timestamp).date(): row
        for timestamp, row in cached_frame.iterrows()
    }
    for timestamp, row in frame.iterrows():
        cached_row = cached_by_date.get(pd.Timestamp(timestamp).date())
        for column in ("Dividends", "Stock Splits"):
            current_value = pd.to_numeric(
                pd.Series([row.get(column, 0.0)]), errors="coerce"
            ).fillna(0.0).iloc[0]
            if current_value == 0:
                continue
            if cached_row is None:
                return True
            cached_value = pd.to_numeric(
                pd.Series([cached_row.get(column, 0.0)]), errors="coerce"
            ).fillna(0.0).iloc[0]
            if not math.isclose(
                float(current_value), float(cached_value), rel_tol=0.0, abs_tol=1e-12
            ):
                return True
    return False


def _merge_bar_frames(*frames: pd.DataFrame) -> pd.DataFrame:
    non_empty = [frame for frame in frames if frame is not None and not frame.empty]
    if not non_empty:
        return pd.DataFrame()
    merged = pd.concat(non_empty).sort_index()
    return merged.loc[~merged.index.duplicated(keep="last")]


def fetch_adjusted_daily_bars(
    ticker_symbol: str,
    period: str = "1y",
    market_as_of: Optional[object] = None,
) -> pd.DataFrame:
    """調整済み日足をSQLiteに保存し、既存銘柄は必要な日だけ差分更新する。

    日経平均などで取得済みの最新取引日を market_as_of に渡すと、キャッシュが
    その日まで揃っている銘柄はYahoo Financeへ問い合わせず、価格データの読込だけで済む。
    調整価格の修正に備え、銘柄ごとに30〜59日ごとと配当・分割検出時には指定期間を再取得する。
    """
    connection = _price_cache_connection()
    timezone_fallback = (
        TSE_TIMEZONE_NAME
        if ticker_symbol == "^N225" or ticker_symbol.endswith(".T")
        else None
    )
    (
        cached,
        cached_period,
        last_full_refresh,
        cached_timezone,
        last_checked_as_of,
    ) = _read_cached_bars(
        connection, ticker_symbol, period, timezone_fallback=timezone_fallback
    )
    cached_latest = cached.index[-1].date() if not cached.empty else None
    expected_date = None
    if market_as_of is not None:
        expected_date = pd.Timestamp(market_as_of).date()

    today_text = datetime.now(TSE_TIMEZONE).date().isoformat()
    check_key = expected_date.isoformat() if expected_date is not None else today_text
    full_refresh_due = not cached_period or cached_period != period or not last_full_refresh
    if last_full_refresh:
        try:
            refresh_date = date.fromisoformat(last_full_refresh)
            ticker_refresh_interval = PRICE_CACHE_FULL_REFRESH_DAYS + (
                sum(ord(character) for character in ticker_symbol) % 30
            )
            full_refresh_due = full_refresh_due or (
                (datetime.now(TSE_TIMEZONE).date() - refresh_date).days
                >= ticker_refresh_interval
            )
        except ValueError:
            full_refresh_due = True

    if (
        not cached.empty
        and not full_refresh_due
        and expected_date is not None
        and cached_latest is not None
        and cached_latest == expected_date
    ):
        _PRICE_CACHE_STATS["hit"] += 1
        return _public_bar_frame(cached)

    # 基準日を決める日経平均は同日でも再確認する。深夜実行後に市場が
    # 引けた場合、新しい基準日を検出して個別銘柄の差分更新へ進めるため。
    # 個別銘柄は同じ市場日を確認済みなら、同日中の再実行では再照会しない。
    # 期間変更・定期全更新期限では通常の取得経路を優先する。
    if (
        not cached.empty
        and not full_refresh_due
        and ticker_symbol != "^N225"
        and last_checked_as_of == check_key
    ):
        _PRICE_CACHE_STATS["same_as_of_skip"] += 1
        return _public_bar_frame(cached)

    try:
        ticker = yf.Ticker(ticker_symbol)
        if full_refresh_due or cached.empty:
            if YFINANCE_REQUEST_DELAY_SECONDS > 0:
                time.sleep(YFINANCE_REQUEST_DELAY_SECONDS)
            fetched = ticker.history(period=period, auto_adjust=True, actions=True)
            full_refresh = True
        else:
            if YFINANCE_REQUEST_DELAY_SECONDS > 0:
                time.sleep(YFINANCE_REQUEST_DELAY_SECONDS)
            fetched = ticker.history(period="1mo", auto_adjust=True, actions=True)
            full_refresh = _contains_new_corporate_action(fetched, cached)
            if full_refresh:
                if YFINANCE_REQUEST_DELAY_SECONDS > 0:
                    time.sleep(YFINANCE_REQUEST_DELAY_SECONDS)
                fetched = ticker.history(period=period, auto_adjust=True, actions=True)

        if fetched.empty:
            if not cached.empty and (
                expected_date is None
                or (cached_latest is not None and cached_latest >= expected_date)
            ):
                connection.execute(
                    "UPDATE daily_bars_metadata SET last_checked_as_of=? WHERE ticker=?",
                    (check_key, ticker_symbol),
                )
                connection.commit()
                _PRICE_CACHE_STATS["hit"] += 1
                return _public_bar_frame(cached)
            raise ValueError(f"データが取得できませんでした: {ticker_symbol}")

        if full_refresh:
            connection.execute("DELETE FROM daily_bars WHERE ticker=?", (ticker_symbol,))
            merged = fetched.sort_index()
            _PRICE_CACHE_STATS["full_refresh"] += 1
        else:
            merged = _merge_bar_frames(cached, fetched)
            _PRICE_CACHE_STATS["incremental"] += 1

        _save_bars(connection, ticker_symbol, merged)
        full_date = today_text if full_refresh else (last_full_refresh or today_text)
        timezone_name = _frame_timezone_name(fetched) or cached_timezone or timezone_fallback
        connection.execute(
            """INSERT OR REPLACE INTO daily_bars_metadata
               (ticker, requested_period, last_full_refresh, last_update, timezone_name,
                last_checked_as_of)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (ticker_symbol, period, full_date, today_text, timezone_name, check_key),
        )
        connection.commit()
        return _public_bar_frame(merged)
    except Exception:
        _PRICE_CACHE_STATS["error"] += 1
        raise


def add_common_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """日足に移動平均、RSI、ATR、流動性など共通指標を追加する。"""
    if df.empty:
        raise ValueError("指標を計算する株価データが空です。")

    df["SMA5"] = df["Close"].rolling(window=5).mean()
    df["SMA25"] = df["Close"].rolling(window=25).mean()
    df["SMA75"] = df["Close"].rolling(window=75).mean()

    diff = df["Close"].diff()
    gain = diff.clip(lower=0)
    loss = -diff.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss
    df["RSI14"] = 100 - (100 / (1 + rs))

    previous_close = df["Close"].shift(1)
    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR14"] = true_range.ewm(
        alpha=1 / ATR_PERIOD, adjust=False, min_periods=ATR_PERIOD
    ).mean()

    df["Vol_SMA5"] = df["Volume"].rolling(window=5).mean()
    df["Turnover_Median20"] = (df["Close"] * df["Volume"]).rolling(window=20).median()
    df["Daily_Range_Pct"] = (
        (df["High"] - df["Low"]) / df["Close"]
    ).rolling(window=5).mean()
    intraday_range = df["High"] - df["Low"]
    df["Close_Location"] = ((df["Close"] - df["Low"]) / intraday_range).where(
        intraday_range > 0
    )
    return df


def build_selection_metrics(
    close_location: float,
    sma25: float,
    sma75: float,
    turnover_median20: float,
    min_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
) -> dict:
    """保有枠が足りない日に候補を並べるための説明可能な優先度を作る。

    これは勝率予測ではなく、引けの強さ・中期トレンド・流動性を0〜1に
    正規化した候補選択用ヒューリスティック。
    """
    close_score = (
        float(np.clip(close_location, 0.0, 1.0))
        if np.isfinite(close_location)
        else 0.0
    )
    if np.isfinite(sma25) and np.isfinite(sma75) and sma75 > 0:
        trend_spread_pct = float(sma25 / sma75 - 1.0)
        trend_score = float(np.clip(trend_spread_pct / 0.10, 0.0, 1.0))
    else:
        trend_spread_pct = None
        trend_score = 0.0

    threshold = max(float(min_turnover_yen), 1.0)
    if np.isfinite(turnover_median20) and turnover_median20 > 0:
        turnover_multiple = float(turnover_median20 / threshold)
        liquidity_score = float(
            np.clip(math.log1p(turnover_multiple) / math.log1p(5.0), 0.0, 1.0)
        )
    else:
        turnover_multiple = 0.0
        liquidity_score = 0.0

    score = 0.50 * close_score + 0.30 * trend_score + 0.20 * liquidity_score
    return {
        "score": round(float(score), 6),
        "features": {
            "close_location": round(close_score, 6),
            "sma25_over_sma75_pct": (
                round(trend_spread_pct, 6) if trend_spread_pct is not None else None
            ),
            "turnover_median20_yen": (
                round(float(turnover_median20), 2)
                if np.isfinite(turnover_median20)
                else None
            ),
            "turnover_multiple_of_threshold": round(turnover_multiple, 6),
            "normalized_close_score": round(close_score, 6),
            "normalized_trend_score": round(trend_score, 6),
            "normalized_liquidity_score": round(liquidity_score, 6),
            "weights": {"close": 0.50, "trend": 0.30, "liquidity": 0.20},
        },
    }


def selection_metrics_are_valid(score, features_json: Optional[str]) -> bool:
    """保存済みの優先度スコアに、再計算が必要な欠落特徴量がないか確認する。"""
    try:
        numeric_score = float(score)
        features = json.loads(features_json) if features_json else None
    except (TypeError, ValueError, json.JSONDecodeError):
        return False

    if not np.isfinite(numeric_score) or not isinstance(features, dict):
        return False

    required_numeric_features = (
        "normalized_close_score",
        "normalized_trend_score",
        "normalized_liquidity_score",
        "turnover_median20_yen",
    )
    for key in required_numeric_features:
        value = features.get(key)
        if value is None:
            return False
        try:
            if not np.isfinite(float(value)):
                return False
        except (TypeError, ValueError):
            return False

    # 適格候補は最低売買代金を満たすため、0以下は未計算値として扱う。
    return float(features["turnover_median20_yen"]) > 0


def fetch_jpx_stock_universe(verbose: bool = True) -> list[tuple[str, str]]:
    """JPXの上場銘柄一覧から国内普通株のティッカーと銘柄名を返す。"""
    page_url = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
    response = requests.get(page_url, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    excel_url = None

    for link in soup.find_all("a", href=True):
        href = link["href"]
        if href.endswith(".xls") or href.endswith(".xlsx"):
            excel_url = urljoin(page_url, href)
            break

    if excel_url is None:
        raise RuntimeError("上場銘柄一覧のExcelファイルが見つかりません。")

    if verbose:
        print("JPXから銘柄一覧を取得中...")
    df_jpx = pd.read_excel(excel_url, sheet_name=0)
    exclude_categories = [
        "ETF・ETN",
        "REIT・ベンチャーファンド・カントリーファンド・インフラファンド",
        "PRO Market",
        "プライム（外国株式）",
        "グロース（外国株式）",
        "スタンダード（外国株式）",
        "出資証券",
    ]
    df_filtered = df_jpx[~df_jpx["市場・商品区分"].isin(exclude_categories)]
    return [
        (f"{code}.T", str(name))
        for code, name in zip(df_filtered["コード"].astype(str), df_filtered["銘柄名"])
    ]


def tse_tick_size(price: float) -> int:
    """価格水準に応じた、その他の東証内国株の呼値を返す。"""
    for upper_bound, tick_size in TSE_OTHER_STOCK_TICKS:
        if price <= upper_bound:
            return tick_size
    return TSE_OTHER_STOCK_TICKS[-1][1]


def round_tse_price(price: float, direction: str = "down") -> float:
    """JPX「その他の銘柄」の呼値で価格を上または下に丸める。"""
    if not np.isfinite(price) or price <= 0:
        raise ValueError("価格は有限の正数で指定してください。")
    if direction not in {"down", "up"}:
        raise ValueError("direction は 'down' または 'up' を指定してください。")

    candidate = float(price)
    for _ in range(4):
        tick_size = tse_tick_size(candidate)
        units = candidate / tick_size
        rounded = (
            np.floor(units + 1e-10) if direction == "down" else np.ceil(units - 1e-10)
        ) * tick_size
        rounded = float(rounded)
        if tse_tick_size(rounded) == tick_size:
            return rounded
        candidate = rounded
    return float(rounded)


def buy_limit_fill_price(bar: pd.Series, limit_price: float) -> Optional[float]:
    """日足OHLC上で買い指値が約定したとみなす価格を呼値に合わせて返す。"""
    if bar["Open"] <= limit_price:
        rounded_open = round_tse_price(float(bar["Open"]), "up")
        if rounded_open <= limit_price:
            return rounded_open
    if bar["Low"] <= limit_price:
        return float(limit_price)
    return None


def trading_date_key(value) -> str:
    """日足インデックスをSQLiteで扱うYYYY-MM-DD形式に変換する。"""
    return pd.Timestamp(value).date().isoformat()
