"""複数の売買戦略で共有する日本株データ・価格処理。"""

from datetime import datetime, time as datetime_time
import json
import math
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


def fetch_adjusted_daily_bars(ticker_symbol: str, period: str = "1y") -> pd.DataFrame:
    """分割・配当調整後の日足OHLCVを取得する。"""
    df = yf.Ticker(ticker_symbol).history(period=period, auto_adjust=True)
    if df.empty:
        raise ValueError(f"データが取得できませんでした: {ticker_symbol}")
    return df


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
