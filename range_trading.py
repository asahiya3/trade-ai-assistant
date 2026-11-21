"""レンジ下限からの反発を探す独立スクリーナー兼ペーパートレード台帳。"""

import argparse
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trading_common import (
    DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    TSE_TIMEZONE,
    add_common_indicators,
    build_selection_metrics,
    buy_limit_fill_price,
    fetch_adjusted_daily_bars,
    fetch_jpx_stock_universe,
    latest_completed_position,
    round_tse_price,
    selection_metrics_are_valid,
    trading_date_key,
)
from gemini_paper_filter import filter_candidates_into_ledger


DEFAULT_RANGE_PAPER_DB = "range_paper_trades.sqlite3"
DEFAULT_RANGE_LEGACY_COMPARISON_PAPER_DB = "range_paper_trades_legacy_forward.sqlite3"
DEFAULT_RANGE_CONSERVATIVE_PAPER_DB = "range_paper_trades_conservative.sqlite3"
DEFAULT_RANGE_GEMINI_PAPER_DB = "range_paper_trades_gemini.sqlite3"
DEFAULT_PAPER_LOT_SIZE = 100
DEFAULT_PAPER_INITIAL_CAPITAL = 10_000_000
DEFAULT_PAPER_MAX_POSITIONS = 5
DEFAULT_COST_BPS_PER_SIDE = 5.0

# 初期検証用の仮ルール。成績を確認する前提で、利益や勝率は保証しない。
RANGE_LOOKBACK_DAYS = 60
RANGE_SUPPORT_QUANTILE = 0.10
RANGE_RESISTANCE_QUANTILE = 0.90
MIN_RANGE_WIDTH_PCT = 0.08
MAX_RANGE_WIDTH_PCT = 0.25
MAX_SMA25_DRIFT_PCT = 0.04
LEVEL_TOUCH_TOLERANCE_PCT = 0.03
MIN_LEVEL_TOUCHES = 2
MIN_TOUCH_GAP_DAYS = 5
BOUNCE_CONFIRMATION_PCT = 0.005
MAX_BOUNCE_DISTANCE_PCT = 0.06
MIN_CLOSE_LOCATION = 0.65
ENTRY_BUFFER_PCT = 0.01
STOP_BUFFER_ATR = 0.50
MIN_STOP_BUFFER_PCT = 0.005
TARGET_BUFFER_PCT = 0.01
MIN_REWARD_RISK = 1.0
MAX_HOLDING_DAYS = 20
SMA25_SLOPE_LOOKBACK_DAYS = 20


def count_independent_touches(values: pd.Series, level: float) -> int:
    """近接した日を重複カウントせず、支持・抵抗帯への接触回数を数える。"""
    if level <= 0:
        return 0
    touch_positions = np.flatnonzero(
        np.abs(values.to_numpy(dtype=float) / level - 1.0)
        <= LEVEL_TOUCH_TOLERANCE_PCT
    )
    accepted = []
    for position in touch_positions:
        if not accepted or position - accepted[-1] >= MIN_TOUCH_GAP_DAYS:
            accepted.append(int(position))
    return len(accepted)


def find_range_rebound_candidate(
    df: pd.DataFrame,
    signal_position: int,
    min_median_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    filter_profile: str = "conservative",
) -> Optional[dict]:
    """過去60営業日のレンジ下限で反発を確認した候補を返す。"""
    if filter_profile not in {"legacy", "conservative"}:
        raise ValueError("filter_profile は legacy または conservative を指定してください。")
    if signal_position < RANGE_LOOKBACK_DAYS:
        return None

    # 当日の値動きは支持・抵抗の算出に入れず、先読みを避ける。
    history = df.iloc[signal_position - RANGE_LOOKBACK_DAYS : signal_position]
    signal = df.iloc[signal_position]
    if len(history) < RANGE_LOOKBACK_DAYS:
        return None

    support = float(history["Low"].quantile(RANGE_SUPPORT_QUANTILE))
    resistance = float(history["High"].quantile(RANGE_RESISTANCE_QUANTILE))
    if not np.isfinite(support) or not np.isfinite(resistance) or support <= 0:
        return None

    range_width_pct = (resistance - support) / support
    if not MIN_RANGE_WIDTH_PCT <= range_width_pct <= MAX_RANGE_WIDTH_PCT:
        return None

    sma25 = history["SMA25"].dropna()
    if len(sma25) < SMA25_SLOPE_LOOKBACK_DAYS + 1:
        return None
    sma25_drift_pct = float(
        sma25.iloc[-1] / sma25.iloc[-(SMA25_SLOPE_LOOKBACK_DAYS + 1)] - 1.0
    )
    if filter_profile == "legacy":
        # 旧条件: 上下どちらの傾きも絶対値4%以内なら許可する。
        if abs(sma25_drift_pct) > MAX_SMA25_DRIFT_PCT:
            return None
    elif not 0.0 <= sma25_drift_pct <= MAX_SMA25_DRIFT_PCT:
        # 新条件: 下向きのSMA25を除外し、横ばい〜緩やかな上向きだけ許可する。
        return None

    support_touches = count_independent_touches(history["Low"], support)
    resistance_touches = count_independent_touches(history["High"], resistance)
    if min(support_touches, resistance_touches) < MIN_LEVEL_TOUCHES:
        return None

    close = float(signal["Close"])
    low = float(signal["Low"])
    open_price = float(signal["Open"])
    signal_sma25 = float(signal["SMA25"])
    close_location = float(signal["Close_Location"])
    turnover = float(signal["Turnover_Median20"])
    atr = float(signal["ATR14"])
    if not all(
        np.isfinite(value)
        for value in (close, low, open_price, signal_sma25, close_location, turnover, atr)
    ):
        return None
    if turnover < min_median_turnover_yen or atr <= 0:
        return None

    # 新条件では、反発シグナル日の終値が25日線を回復していることも確認する。
    if filter_profile == "conservative" and close <= signal_sma25:
        return None

    # 支持帯を下抜けた日は買わず、帯の近くから陽線で戻したことを確認する。
    if low < support * (1 - LEVEL_TOUCH_TOLERANCE_PCT):
        return None
    if low > support * (1 + LEVEL_TOUCH_TOLERANCE_PCT):
        return None
    if not support * (1 + BOUNCE_CONFIRMATION_PCT) < close:
        return None
    if close > support * (1 + MAX_BOUNCE_DISTANCE_PCT):
        return None
    if close >= resistance * (1 - TARGET_BUFFER_PCT):
        return None
    if close <= open_price or close_location < MIN_CLOSE_LOCATION:
        return None

    return {
        "support": support,
        "resistance": resistance,
        "range_width_pct": range_width_pct,
        "sma25_drift_pct": sma25_drift_pct,
        "signal_sma25": signal_sma25,
        "signal_sma75": float(signal["SMA75"]),
        "close_location": close_location,
        "support_touches": support_touches,
        "resistance_touches": resistance_touches,
        "turnover_median20": turnover,
        "atr": atr,
        "signal_close": close,
        "signal_date": df.index[signal_position],
    }


def build_range_trade_plan(candidate: dict) -> Optional[dict]:
    """支持帯付近の買い指値、支持帯下の損切り、抵抗帯手前の利確を作る。"""
    support = float(candidate["support"])
    resistance = float(candidate["resistance"])
    signal_close = float(candidate["signal_close"])
    atr = float(candidate["atr"])
    if not all(np.isfinite(value) and value > 0 for value in (support, resistance, signal_close, atr)):
        return None

    entry = round_tse_price(
        min(support * (1 + ENTRY_BUFFER_PCT), signal_close), "down"
    )
    stop_buffer = max(atr * STOP_BUFFER_ATR, support * MIN_STOP_BUFFER_PCT)
    stop = round_tse_price(support - stop_buffer, "down")
    target = round_tse_price(resistance * (1 - TARGET_BUFFER_PCT), "down")
    risk_per_share = entry - stop
    reward_per_share = target - entry
    if risk_per_share <= 0 or reward_per_share <= 0:
        return None
    if reward_per_share / risk_per_share < MIN_REWARD_RISK:
        return None

    return {
        "entry": entry,
        "stop": stop,
        "target": target,
        "risk_per_share": risk_per_share,
        "reward_risk": reward_per_share / risk_per_share,
    }


def resolve_range_exit(
    bar: pd.Series, stop_price: float, target_price: float, holding_day: int
) -> Optional[tuple[float, str]]:
    """日足OHLCで損切り・利確・保有期限を保守的に判定する。"""
    if bar["Open"] <= stop_price:
        return min(stop_price, round_tse_price(float(bar["Open"]), "down")), "stop_gap"
    if bar["Open"] >= target_price:
        return max(target_price, round_tse_price(float(bar["Open"]), "down")), "target_gap"
    if bar["Low"] <= stop_price:
        return stop_price, "stop"
    if bar["High"] >= target_price:
        return target_price, "target"
    if holding_day >= MAX_HOLDING_DAYS:
        return round_tse_price(float(bar["Close"]), "down"), "time_exit"
    return None


class RangePaperLedger:
    """レンジ戦略専用のペーパートレードSQLite台帳。"""

    def __init__(
        self,
        path: str = DEFAULT_RANGE_PAPER_DB,
        cost_bps_per_side: float = DEFAULT_COST_BPS_PER_SIDE,
        shares_per_trade: int = DEFAULT_PAPER_LOT_SIZE,
        initial_capital: float = DEFAULT_PAPER_INITIAL_CAPITAL,
        max_positions: int = DEFAULT_PAPER_MAX_POSITIONS,
        *,
        allow_new_entries: bool = True,
    ):
        if cost_bps_per_side < 0:
            raise ValueError("cost_bps_per_side は0以上を指定してください。")
        if shares_per_trade <= 0 or initial_capital <= 0 or max_positions <= 0:
            raise ValueError("株数・初期資金・最大保有数は正数を指定してください。")

        self.path = path
        self.allow_new_entries = (
            allow_new_entries and Path(path).name != DEFAULT_RANGE_LEGACY_COMPARISON_PAPER_DB
        )
        self.cost_bps_per_side = float(cost_bps_per_side)
        self.shares_per_trade = int(shares_per_trade)
        self.initial_capital = float(initial_capital)
        self.max_positions = int(max_positions)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS range_paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                name TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                signal_close REAL NOT NULL,
                support_price REAL NOT NULL,
                resistance_price REAL NOT NULL,
                range_width_pct REAL NOT NULL,
                support_touches INTEGER NOT NULL,
                resistance_touches INTEGER NOT NULL,
                atr REAL NOT NULL,
                limit_price REAL NOT NULL,
                stop_price REAL NOT NULL,
                target_price REAL NOT NULL,
                cost_bps_per_side REAL NOT NULL,
                shares INTEGER NOT NULL,
                status TEXT NOT NULL,
                skip_reason TEXT,
                entry_date TEXT,
                entry_price REAL,
                exit_date TEXT,
                exit_price REAL,
                exit_reason TEXT,
                net_return REAL,
                net_pnl_per_share REAL,
                net_pnl_yen REAL,
                selection_score REAL,
                selection_features TEXT,
                holding_days INTEGER NOT NULL DEFAULT 0,
                last_processed_date TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(ticker, signal_date)
            );
            CREATE TABLE IF NOT EXISTS range_portfolio_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_capital REAL NOT NULL,
                max_positions INTEGER NOT NULL,
                shares_per_trade INTEGER NOT NULL,
                cost_bps_per_side REAL NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._ensure_column("range_paper_trades", "selection_score", "REAL")
        self._ensure_column("range_paper_trades", "selection_features", "TEXT")
        self.connection.execute(
            """
            INSERT OR IGNORE INTO range_portfolio_config (
                id, initial_capital, max_positions, shares_per_trade,
                cost_bps_per_side, created_at
            ) VALUES (1, ?, ?, ?, ?, ?)
            """,
            (
                self.initial_capital,
                self.max_positions,
                self.shares_per_trade,
                self.cost_bps_per_side,
                self._now_iso(),
            ),
        )
        config = self.connection.execute(
            "SELECT * FROM range_portfolio_config WHERE id=1"
        ).fetchone()
        if (
            not np.isclose(float(config["initial_capital"]), self.initial_capital)
            or int(config["max_positions"]) != self.max_positions
            or int(config["shares_per_trade"]) != self.shares_per_trade
            or not np.isclose(float(config["cost_bps_per_side"]), self.cost_bps_per_side)
        ):
            self.connection.close()
            raise ValueError(
                "レンジ戦略台帳の設定と指定値が異なります。設定を変える場合は別の --paper-db を指定してください。"
            )
        self.connection.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(TSE_TIMEZONE).isoformat(timespec="seconds")

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            row["name"]
            for row in self.connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def active_tickers(self) -> list[str]:
        rows = self.connection.execute(
            "SELECT DISTINCT ticker FROM range_paper_trades "
            "WHERE status IN ('pending', 'open') ORDER BY ticker"
        ).fetchall()
        return [row["ticker"] for row in rows]

    def open_position_count(self) -> int:
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM range_paper_trades WHERE status='open'"
            ).fetchone()[0]
        )

    def available_cash(self) -> float:
        realized = self.connection.execute(
            "SELECT COALESCE(SUM(net_pnl_yen), 0) FROM range_paper_trades WHERE status='closed'"
        ).fetchone()[0]
        invested = self.connection.execute(
            """
            SELECT COALESCE(SUM(entry_price * shares * (1 + cost_bps_per_side / 10000.0)), 0)
            FROM range_paper_trades WHERE status='open'
            """
        ).fetchone()[0]
        return self.initial_capital + float(realized) - float(invested)

    def record_signal(self, ticker: str, name: str, candidate: dict, plan: dict) -> bool:
        if not self.allow_new_entries:
            return False
        signal_date = trading_date_key(candidate["signal_date"])
        existing = self.connection.execute(
            "SELECT 1 FROM range_paper_trades WHERE ticker=? AND signal_date=?",
            (ticker, signal_date),
        ).fetchone()
        if existing:
            return False

        active = self.connection.execute(
            "SELECT 1 FROM range_paper_trades WHERE ticker=? AND status IN ('pending', 'open') LIMIT 1",
            (ticker,),
        ).fetchone()
        status = "skipped_active" if active else "pending"
        skip_reason = "同一銘柄の注文または建玉が継続中" if active else None
        now_iso = self._now_iso()
        metrics = candidate.get("selection_metrics") or build_selection_metrics(
            float(candidate.get("close_location", 0.0)),
            float(candidate.get("signal_sma25", 0.0)),
            float(candidate.get("signal_sma75", float("nan"))),
            float(candidate.get("turnover_median20", 0.0)),
        )
        self.connection.execute(
            """
            INSERT INTO range_paper_trades (
                ticker, name, signal_date, signal_close, support_price, resistance_price,
                range_width_pct, support_touches, resistance_touches, atr, limit_price,
                stop_price, target_price, cost_bps_per_side, shares, status, skip_reason,
                selection_score, selection_features,
                last_processed_date, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker,
                name,
                signal_date,
                float(candidate["signal_close"]),
                float(candidate["support"]),
                float(candidate["resistance"]),
                float(candidate["range_width_pct"]),
                int(candidate["support_touches"]),
                int(candidate["resistance_touches"]),
                float(candidate["atr"]),
                float(plan["entry"]),
                float(plan["stop"]),
                float(plan["target"]),
                self.cost_bps_per_side,
                self.shares_per_trade,
                status,
                skip_reason,
                metrics["score"],
                json.dumps(metrics["features"], ensure_ascii=False),
                signal_date,
                now_iso,
                now_iso,
            ),
        )
        self.connection.commit()
        return status == "pending"

    def _set_terminal_status(
        self, trade_id: int, status: str, date_key: str, reason: Optional[str] = None
    ) -> None:
        self.connection.execute(
            """
            UPDATE range_paper_trades
            SET status=?, skip_reason=?, last_processed_date=?, updated_at=? WHERE id=?
            """,
            (status, reason, date_key, self._now_iso(), trade_id),
        )

    def _close_trade(
        self,
        trade: sqlite3.Row,
        date_key: str,
        entry_price: float,
        exit_price: float,
        exit_reason: str,
        holding_days: int,
        stop_price: float,
        target_price: float,
    ) -> None:
        cost_rate = float(trade["cost_bps_per_side"]) / 10000
        net_pnl_per_share = exit_price * (1 - cost_rate) - entry_price * (1 + cost_rate)
        self.connection.execute(
            """
            UPDATE range_paper_trades
            SET status='closed', entry_date=COALESCE(entry_date, ?), entry_price=?,
                stop_price=?, target_price=?, exit_date=?, exit_price=?, exit_reason=?,
                net_return=?, net_pnl_per_share=?, net_pnl_yen=?, holding_days=?,
                last_processed_date=?, updated_at=? WHERE id=?
            """,
            (
                date_key,
                entry_price,
                stop_price,
                target_price,
                date_key,
                exit_price,
                exit_reason,
                net_pnl_per_share / entry_price,
                net_pnl_per_share,
                net_pnl_per_share * int(trade["shares"]),
                holding_days,
                date_key,
                self._now_iso(),
                trade["id"],
            ),
        )

    def _process_bar(self, trade: sqlite3.Row, date_key: str, bar: pd.Series) -> None:
        if trade["status"] == "pending":
            # 寄り付き時点で損切り水準を割っていれば、落ちてくるナイフを買わない。
            if float(bar["Open"]) <= float(trade["stop_price"]):
                self._set_terminal_status(
                    int(trade["id"]),
                    "expired_support_break",
                    date_key,
                    "翌営業日の寄り付きが損切り水準以下",
                )
                return

            entry_price = buy_limit_fill_price(bar, float(trade["limit_price"]))
            if entry_price is None:
                self._set_terminal_status(
                    int(trade["id"]), "expired_unfilled", date_key, "翌営業日に指値未約定"
                )
                return

            if self.open_position_count() >= self.max_positions:
                self._set_terminal_status(
                    int(trade["id"]),
                    "skipped_capacity",
                    date_key,
                    f"最大同時保有数{self.max_positions}件に到達",
                )
                return

            cost_rate = float(trade["cost_bps_per_side"]) / 10000
            required_cash = entry_price * int(trade["shares"]) * (1 + cost_rate)
            if required_cash > self.available_cash() + 1e-8:
                self._set_terminal_status(
                    int(trade["id"]),
                    "skipped_insufficient_cash",
                    date_key,
                    f"必要資金{required_cash:,.0f}円に対し余力不足",
                )
                return

            stop_price = float(trade["stop_price"])
            target_price = float(trade["target_price"])
            exit_result = resolve_range_exit(bar, stop_price, target_price, 1)
            if exit_result is None:
                self.connection.execute(
                    """
                    UPDATE range_paper_trades
                    SET status='open', entry_date=?, entry_price=?, holding_days=1,
                        last_processed_date=?, updated_at=? WHERE id=?
                    """,
                    (date_key, entry_price, date_key, self._now_iso(), trade["id"]),
                )
            else:
                exit_price, exit_reason = exit_result
                self._close_trade(
                    trade,
                    date_key,
                    entry_price,
                    exit_price,
                    exit_reason,
                    1,
                    stop_price,
                    target_price,
                )
            return

        holding_day = int(trade["holding_days"]) + 1
        stop_price = float(trade["stop_price"])
        target_price = float(trade["target_price"])
        entry_price = float(trade["entry_price"])
        exit_result = resolve_range_exit(bar, stop_price, target_price, holding_day)
        if exit_result is None:
            self.connection.execute(
                """
                UPDATE range_paper_trades SET holding_days=?, last_processed_date=?,
                    updated_at=? WHERE id=?
                """,
                (holding_day, date_key, self._now_iso(), trade["id"]),
            )
            return

        exit_price, exit_reason = exit_result
        self._close_trade(
            trade,
            date_key,
            entry_price,
            exit_price,
            exit_reason,
            holding_day,
            stop_price,
            target_price,
        )

    def process_active_data(self, frames: dict[str, pd.DataFrame]) -> int:
        """未処理日足を日付順に進め、pending 注文は優先度スコア順に判定する。"""
        if not self.allow_new_entries:
            with self.connection:
                self.connection.execute(
                    "UPDATE range_paper_trades SET status='skipped_entries_disabled', "
                    "skip_reason=?, updated_at=? WHERE status='pending'",
                    ("新規エントリー停止", self._now_iso()),
                )

        pending_rows = self.connection.execute(
            "SELECT id, ticker, signal_date, selection_score, selection_features "
            "FROM range_paper_trades WHERE status='pending'"
        ).fetchall()
        historical_rows = {}
        rescored = False
        for trade in pending_rows:
            if selection_metrics_are_valid(
                trade["selection_score"], trade["selection_features"]
            ):
                continue
            ticker = trade["ticker"]
            if ticker not in historical_rows:
                df = frames.get(ticker)
                if df is None or df.empty:
                    historical_rows[ticker] = {}
                else:
                    latest_position = latest_completed_position(df)
                    completed = df.iloc[: latest_position + 1] if latest_position is not None else df.iloc[:0]
                    historical_rows[ticker] = {
                        trading_date_key(bar_date): bar
                        for bar_date, bar in completed.iterrows()
                    }
            signal_bar = historical_rows[ticker].get(trade["signal_date"])
            if signal_bar is None:
                continue
            required_features = ("Close_Location", "SMA25", "SMA75", "Turnover_Median20")
            if any(column not in signal_bar.index for column in required_features):
                continue
            metrics = build_selection_metrics(
                float(signal_bar["Close_Location"]),
                float(signal_bar["SMA25"]),
                float(signal_bar["SMA75"]),
                float(signal_bar["Turnover_Median20"]),
            )
            self.connection.execute(
                "UPDATE range_paper_trades SET selection_score=?, selection_features=? WHERE id=?",
                (
                    metrics["score"],
                    json.dumps(metrics["features"], ensure_ascii=False),
                    trade["id"],
                ),
            )
            rescored = True
        if rescored:
            self.connection.commit()

        bars_by_ticker = {}
        dates = set()
        trades = self.connection.execute(
            "SELECT * FROM range_paper_trades WHERE status IN ('pending', 'open')"
        ).fetchall()
        for trade in trades:
            df = frames.get(trade["ticker"])
            if df is None or df.empty:
                continue
            latest_position = latest_completed_position(df)
            if latest_position is None:
                continue
            completed = df.iloc[: latest_position + 1]
            bars_by_ticker[trade["ticker"]] = {
                trading_date_key(bar_date): bar
                for bar_date, bar in completed.iterrows()
            }
            dates.update(
                date_key
                for date_key in bars_by_ticker[trade["ticker"]]
                if date_key > trade["last_processed_date"]
            )

        updates = 0
        for date_key in sorted(dates):
            for status in ("open", "pending"):
                day_trades = self.connection.execute(
                    "SELECT * FROM range_paper_trades WHERE status=?",
                    (status,),
                ).fetchall()
                if status == "open":
                    day_trades = sorted(day_trades, key=lambda trade: (trade["ticker"], trade["id"]))
                else:
                    day_trades = sorted(
                        day_trades,
                        key=lambda trade: (
                            trade["selection_score"] is None,
                            -(trade["selection_score"] or 0.0),
                            trade["ticker"],
                            trade["id"],
                        ),
                    )
                for trade in day_trades:
                    if date_key <= trade["last_processed_date"]:
                        continue
                    bar = bars_by_ticker.get(trade["ticker"], {}).get(date_key)
                    if bar is None:
                        continue
                    self._process_bar(trade, date_key, bar)
                    updates += 1
            self.connection.commit()
        return updates

    def print_summary(self) -> None:
        rows = self.connection.execute(
            "SELECT status, COUNT(*) AS count FROM range_paper_trades "
            "GROUP BY status ORDER BY status"
        ).fetchall()
        details = " / ".join(f"{row['status']}={row['count']}" for row in rows) or "記録なし"
        print(f"レンジ戦略台帳 ({self.path}): {details}")
        closed = self.connection.execute(
            "SELECT net_return, net_pnl_yen FROM range_paper_trades "
            "WHERE status='closed' AND net_return IS NOT NULL"
        ).fetchall()
        if closed:
            returns = np.asarray([row["net_return"] for row in closed], dtype=float)
            wins = returns[returns > 0]
            losses = returns[returns < 0]
            profit_factor = wins.sum() / abs(losses.sum()) if losses.size else float("inf")
            realized = sum(float(row["net_pnl_yen"] or 0) for row in closed)
            print(
                f"模擬完了取引: {len(returns)}件 | 勝率 {len(wins) / len(returns):.1%} | "
                f"平均損益率 {returns.mean():+.2%}/取引 | 実現損益合計 {realized:+,.0f}円 | "
                f"PF {profit_factor:.2f}"
            )
        print(
            f"模擬資金: 初期 {self.initial_capital:,.0f}円 | 余力 {self.available_cash():,.0f}円 | "
            f"保有 {self.open_position_count()}/{self.max_positions}銘柄"
        )

    def close(self) -> None:
        self.connection.close()


def update_active_paper_trades(
    ledger: RangePaperLedger,
    verbose: bool = True,
    frames: Optional[dict[str, pd.DataFrame]] = None,
) -> None:
    if frames is None:
        frames = {}
        for ticker in ledger.active_tickers():
            time.sleep(0.2)
            try:
                frames[ticker] = add_common_indicators(fetch_adjusted_daily_bars(ticker, "1y"))
            except Exception as exc:
                if verbose:
                    print(f"⚠️ [{ticker}] ペーパートレード更新をスキップ: {exc}")
    if frames or not ledger.allow_new_entries:
        updated = ledger.process_active_data(frames)
        if verbose:
            print(f"レンジ戦略の既存注文・建玉を {updated} 件更新しました。")


def run_screening(
    paper_ledger: Optional[RangePaperLedger] = None,
    tickers: Optional[list[str]] = None,
    period: str = "1y",
    min_median_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    max_tickers: Optional[int] = None,
    verbose: bool = True,
    universe: Optional[list[tuple[str, str]]] = None,
    frames: Optional[dict[str, pd.DataFrame]] = None,
    filter_profile: str = "conservative",
    gemini_ledger: Optional[RangePaperLedger] = None,
    gemini_batch_coordinator=None,
) -> str:
    """JPX上場銘柄または指定銘柄をレンジ反発条件でスクリーニングする。"""
    active_ledgers = [
        ledger for ledger in (paper_ledger, gemini_ledger) if ledger is not None
    ]
    for ledger in active_ledgers:
        update_active_paper_trades(ledger, verbose=verbose, frames=frames)

    if paper_ledger is not None and not paper_ledger.allow_new_entries:
        return "レンジ旧条件（レガシー・フォワード）の新規シグナル・エントリーは停止中です。"

    if universe is not None:
        universe = list(universe)
    elif tickers:
        universe = [(ticker, ticker) for ticker in tickers]
    else:
        universe = fetch_jpx_stock_universe(verbose=verbose)
    if max_tickers is not None:
        universe = universe[:max_tickers]

    if verbose:
        print(f"レンジ反発スクリーニング対象: {len(universe)}銘柄")
        print("過去60営業日の支持・抵抗帯と反発条件を確認します。")
        print(
            "レンジ条件: 旧条件（SMA25傾きの絶対値4%以内）"
            if filter_profile == "legacy"
            else "レンジ条件: SMA25下向きを除外し、シグナル終値がSMA25を上回る"
        )

    candidates = []
    error_count = 0
    for index, (ticker, name) in enumerate(universe, start=1):
        if frames is None:
            time.sleep(0.2)
        try:
            df = frames.get(ticker) if frames is not None else add_common_indicators(fetch_adjusted_daily_bars(ticker, period))
            if df is None or df.empty:
                continue
            latest_position = latest_completed_position(df)
            if latest_position is None:
                continue
            completed = df.iloc[: latest_position + 1]
            candidate = find_range_rebound_candidate(
                completed,
                len(completed) - 1,
                min_median_turnover_yen,
                filter_profile=filter_profile,
            )
            if candidate is None:
                continue
            plan = build_range_trade_plan(candidate)
            if plan is None:
                continue
            candidate["plan"] = plan
            candidate["ticker"] = ticker
            candidate["name"] = name
            candidate["selection_metrics"] = build_selection_metrics(
                candidate["close_location"],
                candidate["signal_sma25"],
                candidate["signal_sma75"],
                candidate["turnover_median20"],
                min_turnover_yen=min_median_turnover_yen,
            )
            candidates.append(candidate)
            if paper_ledger is not None:
                paper_ledger.record_signal(ticker, name, candidate, plan)
        except Exception as exc:
            error_count += 1
            if verbose and error_count <= 5:
                print(f"⚠️ [{ticker}] データ取得・判定エラー: {exc}")
        if verbose and index % 500 == 0:
            print(f"...{index}銘柄を処理しました...")

    if verbose and error_count:
        print(f"\nデータ取得などに失敗しスキップした銘柄: {error_count}件")

    if gemini_ledger is not None:
        gemini_input = [
            {
                **candidate,
                "signal_close": candidate["signal_close"],
            }
            for candidate in candidates
        ]
        approved, rejected, errors, api_calls = filter_candidates_into_ledger(
            f"レンジ反発-{filter_profile}",
            gemini_input,
            gemini_ledger.connection,
            lambda candidate: gemini_ledger.record_signal(
                candidate["ticker"],
                candidate["name"],
                candidate,
                candidate["plan"],
            ),
            batch_coordinator=gemini_batch_coordinator,
        )
        if gemini_batch_coordinator is not None:
            print(f"レンジGemini比較（{filter_profile}）: 共通候補={len(candidates)}件 / 一括判定キューに登録")
        else:
            print(
                f"レンジGemini比較（{filter_profile}）: "
                f"共通候補={len(candidates)}件 / Gemini採用={approved}件 / "
                f"Gemini見送り={rejected}件 / 判定エラー={errors}件 / API呼出={api_calls}回"
            )

    if not candidates:
        return "本日のレンジ反発条件に一致する銘柄はありませんでした。"

    report = ["【本日のレンジ下限・反発候補銘柄】"]
    for candidate in candidates:
        plan = candidate["plan"]
        report.append(
            f"・{candidate['name']} ({candidate['ticker']}) | "
            f"支持帯 {candidate['support']:,.1f}円 | 抵抗帯 {candidate['resistance']:,.1f}円 | "
            f"レンジ幅 {candidate['range_width_pct']:.1%} | "
            f"独立接触 支持{candidate['support_touches']}回/抵抗{candidate['resistance_touches']}回 | "
            f"翌営業日指値 {plan['entry']:,.0f}円 | 損切り目安 {plan['stop']:,.0f}円 | "
            f"抵抗帯手前の利確目安 {plan['target']:,.0f}円 | "
            f"参考R/R {plan['reward_risk']:.2f} | "
            f"20日中央値売買代金 {candidate['turnover_median20'] / 100_000_000:.2f}億円/日"
        )
    return "\n".join(report)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="日本株のレンジ下限反発候補を探し、専用SQLiteにペーパートレードを記録します。"
    )
    parser.add_argument("--tickers", nargs="+", help="指定銘柄だけを確認する例: --tickers 8136.T")
    parser.add_argument("--period", default="1y", help="株価取得期間（既定: 1y）")
    parser.add_argument(
        "--min-median-turnover-yen",
        type=float,
        default=DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
        help="20日中央値売買代金の下限（円。既定: 2億円）",
    )
    parser.add_argument("--max-tickers", type=int, help="取得順の先頭から処理する銘柄数")
    parser.add_argument(
        "--filter-profile",
        choices=("conservative", "legacy"),
        default="conservative",
        help="候補条件（既定: conservative。legacyは従来条件の比較用）",
    )
    parser.add_argument("--paper-trading", action="store_true", help="実注文なしで専用台帳を更新")
    parser.add_argument("--paper-db", default=DEFAULT_RANGE_PAPER_DB, help="専用SQLite台帳の保存先")
    parser.add_argument(
        "--paper-cost-bps-per-side", type=float, default=DEFAULT_COST_BPS_PER_SIDE,
        help="片道コスト仮定（bps。既定: 5）",
    )
    parser.add_argument(
        "--paper-lot-size", type=int, default=DEFAULT_PAPER_LOT_SIZE,
        help="1候補あたり株数（既定: 100）",
    )
    parser.add_argument(
        "--paper-initial-capital", type=float, default=DEFAULT_PAPER_INITIAL_CAPITAL,
        help="初期資金（円。既定: 1000万円）",
    )
    parser.add_argument(
        "--paper-max-positions", type=int, default=DEFAULT_PAPER_MAX_POSITIONS,
        help="最大同時保有銘柄数（既定: 5）",
    )
    args = parser.parse_args()

    if args.max_tickers is not None and args.max_tickers <= 0:
        parser.error("--max-tickers は1以上を指定してください。")

    print("--- レンジ反発スクリーナー起動 ---")
    ledger = None
    try:
        if args.paper_trading:
            ledger = RangePaperLedger(
                args.paper_db,
                args.paper_cost_bps_per_side,
                args.paper_lot_size,
                args.paper_initial_capital,
                args.paper_max_positions,
            )
        print(
            run_screening(
                paper_ledger=ledger,
                tickers=args.tickers,
                period=args.period,
                min_median_turnover_yen=args.min_median_turnover_yen,
                max_tickers=args.max_tickers,
                filter_profile=args.filter_profile,
            )
        )
    finally:
        if ledger is not None:
            ledger.print_summary()
            ledger.close()


if __name__ == "__main__":
    main()
