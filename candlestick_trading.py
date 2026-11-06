"""日本株の日足ローソク足パターンを使う候補抽出・ペーパートレード。"""

import argparse
import json
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from trading import (
    DEFAULT_PAPER_INITIAL_CAPITAL,
    DEFAULT_PAPER_LOT_SIZE,
    DEFAULT_PAPER_MAX_POSITIONS,
    PaperTradeStore,
    build_trade_plan,
)
from trading_common import (
    DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    TSE_TIMEZONE,
    add_common_indicators,
    build_selection_metrics,
    fetch_adjusted_daily_bars,
    fetch_jpx_stock_universe,
    latest_completed_position,
    trading_date_key,
)


DEFAULT_CANDLESTICK_PAPER_DB = "candlestick_paper_trades.sqlite3"
DEFAULT_CANDLESTICK_SHADOW_PAPER_DB = "candlestick_shadow_paper_trades.sqlite3"
DEFAULT_COST_BPS_PER_SIDE = 5.0
MIN_CLOSE_LOCATION = 0.60
MAX_CLOSE_ABOVE_SMA25_PCT = 0.10
SHADOW_MAX_ATR_RATIO = 0.04
SHADOW_MAX_CLOSE_ABOVE_SMA25_PCT = 0.075


def _candle(bar: pd.Series) -> dict:
    open_price = float(bar["Open"])
    high = float(bar["High"])
    low = float(bar["Low"])
    close = float(bar["Close"])
    body_high = max(open_price, close)
    body_low = min(open_price, close)
    candle_range = max(high - low, 0.0)
    return {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "body": abs(close - open_price),
        "body_high": body_high,
        "body_low": body_low,
        "upper_shadow": max(0.0, high - body_high),
        "lower_shadow": max(0.0, body_low - low),
        "range": candle_range,
        "bullish": close > open_price,
        "bearish": close < open_price,
        "close_location": (close - low) / candle_range if candle_range else np.nan,
    }


def detect_candlestick_patterns(df: pd.DataFrame, position: int) -> dict[str, list[str]]:
    """確定足までのOHLCから、代表的な買い・売りパターンを判定する。"""
    if position < 0 or position >= len(df):
        return {"bullish": [], "bearish": []}

    current = _candle(df.iloc[position])
    bullish: list[str] = []
    bearish: list[str] = []

    def at(offset: int) -> Optional[dict]:
        row_position = position + offset
        if row_position < 0:
            return None
        return _candle(df.iloc[row_position])

    previous = at(-1)
    if previous is not None:
        if (
            previous["bearish"]
            and current["bullish"]
            and current["body_low"] <= previous["body_low"]
            and current["body_high"] >= previous["body_high"]
            and current["close_location"] >= MIN_CLOSE_LOCATION
        ):
            bullish.append("陽の包み足")
        if (
            previous["bearish"]
            and previous["body"] > 0
            and current["bullish"]
            and current["body_high"] < previous["body_high"]
            and current["body_low"] > previous["body_low"]
            and current["body"] <= previous["body"] * 0.60
            and current["close_location"] >= MIN_CLOSE_LOCATION
        ):
            bullish.append("陽のはらみ足")
        if (
            previous["bullish"]
            and current["bearish"]
            and current["body_low"] <= previous["body_low"]
            and current["body_high"] >= previous["body_high"]
            and current["close_location"] <= 1 - MIN_CLOSE_LOCATION
        ):
            bearish.append("陰の包み足")
        if (
            previous["bullish"]
            and previous["body"] > 0
            and current["bearish"]
            and current["body_high"] < previous["body_high"]
            and current["body_low"] > previous["body_low"]
            and current["body"] <= previous["body"] * 0.60
            and current["close_location"] <= 1 - MIN_CLOSE_LOCATION
        ):
            bearish.append("陰のはらみ足")

    if current["range"] > 0 and current["body"] > 0:
        if (
            current["lower_shadow"] >= current["body"] * 2
            and current["upper_shadow"] <= current["body"] * 0.5
            and current["close_location"] >= MIN_CLOSE_LOCATION
        ):
            bullish.append("たくり線")
        if (
            current["upper_shadow"] >= current["body"] * 2
            and current["lower_shadow"] <= current["body"] * 0.5
            and current["close_location"] <= 1 - MIN_CLOSE_LOCATION
        ):
            bearish.append("流れ星")

    first, middle = at(-2), at(-1)
    if first is not None and middle is not None:
        first_midpoint = (first["open"] + first["close"]) / 2
        if (
            first["bearish"]
            and first["range"] > 0
            and first["body"] >= first["range"] * 0.55
            and middle["body"] <= first["body"] * 0.35
            and max(middle["open"], middle["close"]) < first_midpoint
            and current["bullish"]
            and current["body"] >= first["body"] * 0.45
            and current["close"] > first_midpoint
            and current["close_location"] >= MIN_CLOSE_LOCATION
        ):
            bullish.append("明けの明星")
        if (
            first["bullish"]
            and first["range"] > 0
            and first["body"] >= first["range"] * 0.55
            and middle["body"] <= first["body"] * 0.35
            and min(middle["open"], middle["close"]) > first_midpoint
            and current["bearish"]
            and current["body"] >= first["body"] * 0.45
            and current["close"] < first_midpoint
            and current["close_location"] <= 1 - MIN_CLOSE_LOCATION
        ):
            bearish.append("宵の明星")

    if position >= 2:
        three = [_candle(df.iloc[i]) for i in range(position - 2, position + 1)]
        if (
            all(item["bullish"] and item["range"] > 0 for item in three)
            and three[0]["close"] < three[1]["close"] < three[2]["close"]
            and all(item["body"] >= item["range"] * 0.45 for item in three)
            and all(item["close_location"] >= MIN_CLOSE_LOCATION for item in three)
            and all(
                three[i - 1]["body_low"] <= three[i]["open"] <= three[i - 1]["body_high"]
                for i in (1, 2)
            )
        ):
            bullish.append("赤三兵")
        if (
            all(item["bearish"] and item["range"] > 0 for item in three)
            and three[0]["close"] > three[1]["close"] > three[2]["close"]
            and all(item["body"] >= item["range"] * 0.45 for item in three)
            and all(item["close_location"] <= 1 - MIN_CLOSE_LOCATION for item in three)
            and all(
                three[i - 1]["body_low"] <= three[i]["open"] <= three[i - 1]["body_high"]
                for i in (1, 2)
            )
        ):
            bearish.append("黒三兵")

    if position >= 4:
        five = [_candle(df.iloc[i]) for i in range(position - 4, position + 1)]
        first_bar, middle_bars, last_bar = five[0], five[1:4], five[4]
        if (
            first_bar["bullish"]
            and first_bar["range"] > 0
            and first_bar["body"] >= first_bar["range"] * 0.55
            and all(item["bearish"] for item in middle_bars)
            and all(item["high"] <= first_bar["high"] and item["low"] >= first_bar["low"] for item in middle_bars)
            and all(item["body"] <= first_bar["body"] * 0.60 for item in middle_bars)
            and last_bar["bullish"]
            and last_bar["close"] > first_bar["high"]
            and last_bar["close_location"] >= MIN_CLOSE_LOCATION
        ):
            bullish.append("上げ三法")
        if (
            first_bar["bearish"]
            and first_bar["range"] > 0
            and first_bar["body"] >= first_bar["range"] * 0.55
            and all(item["bullish"] for item in middle_bars)
            and all(item["high"] <= first_bar["high"] and item["low"] >= first_bar["low"] for item in middle_bars)
            and all(item["body"] <= first_bar["body"] * 0.60 for item in middle_bars)
            and last_bar["bearish"]
            and last_bar["close"] < first_bar["low"]
            and last_bar["close_location"] <= 1 - MIN_CLOSE_LOCATION
        ):
            bearish.append("下げ三法")

    return {"bullish": bullish, "bearish": bearish}


def find_candlestick_candidate(
    df: pd.DataFrame,
    position: int,
    min_median_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    max_atr_ratio: Optional[float] = None,
    max_close_above_sma25_pct: Optional[float] = None,
) -> Optional[dict]:
    """上昇基調・流動性・買いパターンがそろった確定足を候補として返す。"""
    if position < 75:
        return None
    signal = df.iloc[position]
    required = ["Close", "SMA25", "SMA75", "ATR14", "Turnover_Median20"]
    if any(column not in df.columns for column in required):
        return None
    values = [float(signal[column]) for column in required]
    if not all(np.isfinite(value) for value in values):
        return None
    close, sma25, sma75, atr, turnover = values
    if atr <= 0 or turnover < min_median_turnover_yen:
        return None
    # 長期の上昇基調を確認し、反転足だけで下降相場に逆張りしないようにする。
    max_extension = (
        MAX_CLOSE_ABOVE_SMA25_PCT
        if max_close_above_sma25_pct is None
        else float(max_close_above_sma25_pct)
    )
    if not (close > sma75 and sma25 > sma75 and close <= sma25 * (1 + max_extension)):
        return None
    if max_atr_ratio is not None and atr / close > float(max_atr_ratio):
        return None

    patterns = detect_candlestick_patterns(df, position)
    if not patterns["bullish"] or patterns["bearish"]:
        return None
    return {
        "signal_date": df.index[position],
        "signal_close": close,
        "atr": atr,
        "sma25": sma25,
        "sma75": sma75,
        "close_location": float(signal["Close_Location"]),
        "turnover_median20": turnover,
        "bullish_patterns": patterns["bullish"],
        "bearish_patterns": patterns["bearish"],
    }


class CandlestickPaperLedger:
    """ローソク足戦略専用DB。約定・資金管理は既存台帳と同じルールを使う。"""

    def __init__(
        self,
        path: str = DEFAULT_CANDLESTICK_PAPER_DB,
        cost_bps_per_side: float = DEFAULT_COST_BPS_PER_SIDE,
        shares_per_trade: int = DEFAULT_PAPER_LOT_SIZE,
        initial_capital: float = DEFAULT_PAPER_INITIAL_CAPITAL,
        max_positions: int = DEFAULT_PAPER_MAX_POSITIONS,
    ):
        self.store = PaperTradeStore(
            path,
            cost_bps_per_side=cost_bps_per_side,
            shares_per_trade=shares_per_trade,
            initial_capital=initial_capital,
            max_positions=max_positions,
        )
        self.connection = self.store.connection
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS candlestick_signal_patterns (
                ticker TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                bullish_patterns TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (ticker, signal_date)
            )
            """
        )
        self.connection.commit()

    def active_tickers(self) -> list[str]:
        return self.store.active_tickers()

    def record_signal(self, ticker: str, name: str, candidate: dict) -> bool:
        signal_date = trading_date_key(candidate["signal_date"])
        pending = self.store.record_signal(
            ticker,
            name,
            candidate["signal_date"],
            float(candidate["signal_close"]),
            float(candidate["atr"]),
            selection_metrics=candidate.get("selection_metrics"),
        )
        self.connection.execute(
            """
            INSERT OR IGNORE INTO candlestick_signal_patterns (
                ticker, signal_date, bullish_patterns, created_at
            ) VALUES (?, ?, ?, ?)
            """,
            (
                ticker,
                signal_date,
                json.dumps(candidate["bullish_patterns"], ensure_ascii=False),
                datetime.now(TSE_TIMEZONE).isoformat(timespec="seconds"),
            ),
        )
        self.connection.commit()
        return pending

    def process_active_data(self, frames: dict[str, pd.DataFrame]) -> int:
        return self.store.process_active_data(frames)

    def print_summary(self) -> None:
        self.store.print_summary()
        rows = self.connection.execute(
            "SELECT bullish_patterns FROM candlestick_signal_patterns"
        ).fetchall()
        counts = {}
        for row in rows:
            for pattern in json.loads(row["bullish_patterns"]):
                counts[pattern] = counts.get(pattern, 0) + 1
        if counts:
            details = " / ".join(
                f"{pattern}={count}" for pattern, count in sorted(counts.items())
            )
            print(f"記録したローソク足パターン: {details}")

    def close(self) -> None:
        self.store.close()


def run_screening(
    paper_ledger: Optional[CandlestickPaperLedger] = None,
    tickers: Optional[list[str]] = None,
    universe: Optional[list[tuple[str, str]]] = None,
    frames: Optional[dict[str, pd.DataFrame]] = None,
    period: str = "1y",
    min_median_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    max_tickers: Optional[int] = None,
    verbose: bool = True,
    macro_favorable: Optional[bool] = None,
    max_atr_ratio: Optional[float] = None,
    max_close_above_sma25_pct: Optional[float] = None,
    report_heading: str = "【本日のローソク足買い候補】",
) -> str:
    """日足ローソク足の買いパターンを抽出する。弱気パターンは買い見送りに使う。"""
    if universe is not None:
        scan_universe = list(universe)
    elif tickers:
        scan_universe = [(ticker, ticker) for ticker in tickers]
    else:
        scan_universe = fetch_jpx_stock_universe(verbose=verbose)
    if max_tickers is not None:
        scan_universe = scan_universe[:max_tickers]

    active_frames = {}
    if paper_ledger is not None:
        active_tickers = set(paper_ledger.active_tickers())
        if frames is None:
            for ticker in sorted(active_tickers):
                time.sleep(0.2)
                try:
                    active_frames[ticker] = add_common_indicators(
                        fetch_adjusted_daily_bars(ticker, period)
                    )
                except Exception as error:
                    if verbose:
                        print(f"⚠️ [{ticker}] ローソク足台帳更新をスキップ: {error}")
            paper_ledger.process_active_data(active_frames)
        else:
            paper_ledger.process_active_data(frames)

    if verbose:
        print(f"ローソク足スクリーニング対象: {len(scan_universe)}銘柄")

    candidates = []
    bearish_warnings = []
    error_count = 0
    for index, (ticker, name) in enumerate(scan_universe, start=1):
        if frames is None:
            if ticker not in active_frames:
                time.sleep(0.2)
        try:
            if frames is not None:
                df = frames.get(ticker)
            elif ticker in active_frames:
                df = active_frames[ticker]
            else:
                df = add_common_indicators(fetch_adjusted_daily_bars(ticker, period))
            if df is None or df.empty:
                continue
            position = latest_completed_position(df)
            if position is None or position < 75:
                continue
            patterns = detect_candlestick_patterns(df, position)
            row = df.iloc[position]
            turnover = float(row["Turnover_Median20"])
            if not np.isfinite(turnover) or turnover < min_median_turnover_yen:
                continue
            if patterns["bearish"]:
                bearish_warnings.append((name, ticker, patterns["bearish"]))
            if macro_favorable is False:
                continue
            candidate = find_candlestick_candidate(
                df,
                position,
                min_median_turnover_yen,
                max_atr_ratio=max_atr_ratio,
                max_close_above_sma25_pct=max_close_above_sma25_pct,
            )
            if candidate is None:
                continue
            candidate["ticker"] = ticker
            candidate["name"] = name
            candidate["plan"] = build_trade_plan(candidate["signal_close"], candidate["atr"])
            if candidate["plan"] is None:
                continue
            candidate["selection_metrics"] = build_selection_metrics(
                candidate["close_location"],
                candidate["sma25"],
                candidate["sma75"],
                candidate["turnover_median20"],
                min_turnover_yen=min_median_turnover_yen,
            )
            candidates.append(candidate)
            if paper_ledger is not None:
                paper_ledger.record_signal(ticker, name, candidate)
        except Exception as error:
            error_count += 1
            if verbose and error_count <= 5:
                print(f"⚠️ [{ticker}] ローソク足判定エラー: {error}")
        if verbose and index % 500 == 0:
            print(f"...{index}銘柄を処理しました...")

    if verbose and error_count:
        print(f"ローソク足判定に失敗した銘柄: {error_count}件")

    report = [report_heading]
    if not candidates:
        if macro_favorable is False:
            report.append("日経平均が25日線を下回ったため、比較版の新規候補は見送りました。既存注文・建玉は通常どおり更新済みです。")
        else:
            report.append("買いパターン・上昇基調・流動性条件がそろう銘柄はありませんでした。")
    else:
        for candidate in candidates:
            report.append(
                f"・{candidate['name']} ({candidate['ticker']}) | "
                f"パターン: {'、'.join(candidate['bullish_patterns'])} | "
                f"終値 {candidate['signal_close']:,.1f}円 | "
                f"翌営業日参考指値 {candidate['plan']['entry']:,.0f}円 | "
                f"損切り {candidate['plan']['stop']:,.0f}円 | "
                f"利確 {candidate['plan']['target']:,.0f}円 | "
                f"ATR14 {candidate['atr']:,.2f}円 | "
                f"20日中央値売買代金 {candidate['turnover_median20'] / 100_000_000:.2f}億円/日"
            )
    if bearish_warnings:
        report.append("\n【弱気パターン・新規買い見送り候補】")
        for name, ticker, patterns in bearish_warnings:
            report.append(f"・{name} ({ticker}) | パターン: {'、'.join(patterns)}")
    report_text = "\n".join(report)
    if verbose:
        print(report_text)
    return report_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ローソク足パターンで日本株の買い候補を抽出し、任意で専用台帳に記録します。"
    )
    parser.add_argument("--tickers", nargs="+", help="指定銘柄だけ確認。例: --tickers 8136.T 8303.T")
    parser.add_argument("--period", default="1y", help="株価取得期間（既定: 1y）")
    parser.add_argument("--max-tickers", type=int, help="全銘柄一覧の先頭から処理する銘柄数")
    parser.add_argument("--paper-trading", action="store_true", help="専用SQLite台帳を更新")
    parser.add_argument(
        "--paper-db", default=DEFAULT_CANDLESTICK_PAPER_DB,
        help=f"専用SQLite台帳（既定: {DEFAULT_CANDLESTICK_PAPER_DB}）",
    )
    parser.add_argument(
        "--min-median-turnover-yen", type=float, default=DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
        help="20日中央値売買代金の下限（円。既定: 2億円）",
    )
    parser.add_argument(
        "--paper-cost-bps-per-side", type=float, default=DEFAULT_COST_BPS_PER_SIDE,
        help="片道コスト仮定（bps。既定: 5）",
    )
    parser.add_argument("--paper-lot-size", type=int, default=DEFAULT_PAPER_LOT_SIZE)
    parser.add_argument("--paper-initial-capital", type=float, default=DEFAULT_PAPER_INITIAL_CAPITAL)
    parser.add_argument("--paper-max-positions", type=int, default=DEFAULT_PAPER_MAX_POSITIONS)
    args = parser.parse_args()

    if args.max_tickers is not None and args.max_tickers <= 0:
        parser.error("--max-tickers は1以上を指定してください。")
    if args.paper_lot_size <= 0 or args.paper_initial_capital <= 0 or args.paper_max_positions <= 0:
        parser.error("株数・初期資金・最大保有数は正数を指定してください。")
    if args.paper_cost_bps_per_side < 0:
        parser.error("--paper-cost-bps-per-side は0以上を指定してください。")
    if args.min_median_turnover_yen < 0:
        parser.error("--min-median-turnover-yen は0以上を指定してください。")

    ledger = None
    print("--- ローソク足スクリーナー起動 ---")
    try:
        if args.paper_trading:
            ledger = CandlestickPaperLedger(
                args.paper_db,
                args.paper_cost_bps_per_side,
                args.paper_lot_size,
                args.paper_initial_capital,
                args.paper_max_positions,
            )
        run_screening(
            paper_ledger=ledger,
            tickers=args.tickers,
            period=args.period,
            max_tickers=args.max_tickers,
        )
    finally:
        if ledger is not None:
            ledger.print_summary()
            ledger.close()


if __name__ == "__main__":
    main()
