"""押し目コア＋ロング順張りの独立ペーパートレード台帳。"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trading import TSE_TIMEZONE, resolve_daily_exit
from trading_common import (
    DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    buy_limit_fill_price,
    latest_completed_position,
    round_tse_price,
    tse_tick_size,
    trading_date_key,
)
from gemini_paper_filter import filter_candidates_into_ledger


DEFAULT_HYBRID_PAPER_DB = "trend_follow_hybrid_paper_trades.sqlite3"
DEFAULT_HYBRID_GEMINI_PAPER_DB = "trend_follow_hybrid_gemini_paper_trades.sqlite3"
INITIAL_CAPITAL = 3_000_000.0
COST_BPS_PER_SIDE = 5.0
LOT_SIZE = 100
MAX_POSITIONS = 15
MAX_PULLBACK_POSITIONS = 10
MAX_MOMENTUM_POSITIONS = 5
MAX_POSITION_WEIGHT = 0.20
PULLBACK_RISK = 0.02
TREND_RISK = 0.003
TREND_RISK_TOLERANCE = 1.1
MAX_ATR_RATIO = 0.04
PULLBACK_STOP_ATR = 0.75
PULLBACK_TARGET_R = 1.15
PULLBACK_MAX_HOLDING_DAYS = 7
MOMENTUM_LOOKBACK = 20
MOMENTUM_VOLUME_MULTIPLE = 1.2
MOMENTUM_CLOSE_LOCATION = 0.70
MOMENTUM_STOP_ATR = 1.5
MOMENTUM_TRAIL_ATR = 3.0
ENTRY_LIMIT_DISCOUNT = 0.005
ENTRY_LADDER_STEP_ATR = 0.25


def _bar_value(bar: pd.Series, name: str) -> float:
    try:
        return float(bar[name])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _tradeable(bar: pd.Series) -> bool:
    values = [_bar_value(bar, key) for key in ("Open", "High", "Low", "Close", "Volume")]
    return bool(
        np.isfinite(values).all()
        and min(values[:4]) > 0
        and values[4] > 0
    )


def _build_entry_limit_ladder(base_price: float, atr: float, shares: int) -> list[float]:
    """Split a risk-sized order into 100-share levels, each 0.25 ATR lower."""
    lots = max(0, int(shares) // LOT_SIZE)
    if lots == 0 or not np.isfinite(base_price) or not np.isfinite(atr) or atr <= 0:
        return []

    prices: list[float] = []
    for index in range(lots):
        raw = float(base_price) - index * float(atr) * ENTRY_LADDER_STEP_ATR
        if prices:
            minimum_next = prices[-1] - tse_tick_size(prices[-1])
            raw = min(raw, minimum_next)
        if raw <= 0:
            break
        price = round_tse_price(raw, "down")
        if prices and price >= prices[-1]:
            price = round_tse_price(prices[-1] - tse_tick_size(prices[-1]), "down")
        if price <= 0:
            break
        prices.append(price)
    return prices


def _closed_row(df: pd.DataFrame) -> pd.DataFrame:
    position = latest_completed_position(df)
    return df.iloc[: position + 1].copy() if position is not None else df.iloc[:0].copy()


def _signal_frame(df: pd.DataFrame) -> pd.DataFrame:
    """今回の検証で使ったコア／順張り条件を確定足だけで再計算する。"""
    out = _closed_row(df)
    if out.empty:
        return out
    close = out["Close"]
    previous_close = close.shift(1)
    out["SMA25_5D_Change"] = out["SMA25"] / out["SMA25"].shift(5) - 1.0
    out["ATR_Ratio"] = out["ATR14"] / close
    out["Relative_Strength20"] = close / close.shift(20) - 1.0

    pullback_base = (
        (close > out["SMA75"])
        & (out["SMA25"] > out["SMA75"])
        & ((out["RSI14"] <= 25.0) | (close / out["SMA25"] - 1.0 <= -0.04))
        & (close > out["Open"])
        & (out["RSI14"] > out["RSI14"].shift(1))
        & (out["Open"] >= previous_close * 0.95)
        & (out["Turnover_Median20"] >= DEFAULT_MIN_MEDIAN_TURNOVER_YEN)
        & (out["Daily_Range_Pct"] <= 0.045)
    )
    out["Signal_Pullback"] = (
        pullback_base
        & (close > previous_close)
        & (out["Close_Location"] >= 0.65)
        & (out["Volume"] >= out["Volume"].rolling(20).median())
    ).fillna(False)

    prior_high = out["High"].shift(1).rolling(MOMENTUM_LOOKBACK, min_periods=MOMENTUM_LOOKBACK).max()
    prior_volume_median = out["Volume"].shift(1).rolling(20, min_periods=20).median()
    out["Breakout_Strength"] = close / prior_high - 1.0
    out["Volume_Ratio_Prior20"] = out["Volume"] / prior_volume_median
    out["Signal_Momentum"] = (
        (close > prior_high)
        & (close > out["Open"])
        & (close > out["SMA25"])
        & (out["SMA25"] > out["SMA75"])
        & (out["SMA25_5D_Change"] > 0)
        & (out["Turnover_Median20"] >= DEFAULT_MIN_MEDIAN_TURNOVER_YEN)
        & (out["Volume"] >= prior_volume_median * MOMENTUM_VOLUME_MULTIPLE)
        & (out["Close_Location"] >= MOMENTUM_CLOSE_LOCATION)
        & (out["Daily_Range_Pct"] <= 0.15)
        & (out["Open"] >= previous_close * 0.95)
        & (out["ATR_Ratio"] <= MAX_ATR_RATIO)
    ).fillna(False)
    return out


class TrendFollowHybridPaperLedger:
    """同一口座で押し目と順張りを追跡し、順張りのみATRで追随する。"""

    def __init__(self, path: str = DEFAULT_HYBRID_PAPER_DB):
        self.path = str(path)
        Path(self.path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS portfolio_config (
                id INTEGER PRIMARY KEY CHECK(id=1),
                config_json TEXT NOT NULL,
                last_processed_date TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                name TEXT NOT NULL,
                strategy_type TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                signal_close REAL NOT NULL,
                signal_atr REAL NOT NULL,
                signal_atr_ratio REAL,
                limit_price REAL,
                selection_score REAL NOT NULL,
                risk_per_share REAL,
                initial_stop_price REAL,
                stop_price REAL,
                target_price REAL,
                shares INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                skip_reason TEXT,
                entry_date TEXT,
                entry_price REAL,
                exit_date TEXT,
                exit_price REAL,
                exit_reason TEXT,
                net_pnl_yen REAL,
                net_return REAL,
                holding_days INTEGER NOT NULL DEFAULT 0,
                high_close REAL,
                last_processed_date TEXT NOT NULL,
                selection_features TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(ticker, signal_date)
            );
            CREATE INDEX IF NOT EXISTS idx_hybrid_status_date
                ON paper_trades(status, signal_date, selection_score DESC);
            """
        )
        config = {
            "initial_capital": INITIAL_CAPITAL,
            "cost_bps_per_side": COST_BPS_PER_SIDE,
            "lot_size": LOT_SIZE,
            "max_positions": MAX_POSITIONS,
            "max_pullback_positions": MAX_PULLBACK_POSITIONS,
            "max_momentum_positions": MAX_MOMENTUM_POSITIONS,
            "max_position_weight": MAX_POSITION_WEIGHT,
            "pullback_risk": PULLBACK_RISK,
            "trend_risk": TREND_RISK,
            "trend_risk_tolerance": TREND_RISK_TOLERANCE,
            "max_atr_ratio": MAX_ATR_RATIO,
            "pullback_stop_atr": PULLBACK_STOP_ATR,
            "pullback_target_r": PULLBACK_TARGET_R,
            "pullback_max_holding_days": PULLBACK_MAX_HOLDING_DAYS,
            "momentum_lookback": MOMENTUM_LOOKBACK,
            "momentum_volume_multiple": MOMENTUM_VOLUME_MULTIPLE,
            "momentum_close_location": MOMENTUM_CLOSE_LOCATION,
            "momentum_stop_atr": MOMENTUM_STOP_ATR,
            "momentum_trail_atr": MOMENTUM_TRAIL_ATR,
        }
        encoded = json.dumps(config, sort_keys=True)
        state = self.db.execute("SELECT config_json FROM portfolio_config WHERE id=1").fetchone()
        if state is None:
            self.db.execute("INSERT INTO portfolio_config(id,config_json) VALUES(1,?)", (encoded,))
        elif state["config_json"] != encoded:
            self.db.close()
            raise ValueError(
                f"{self.path} の設定が現在のハイブリッド条件と異なります。"
                "既存台帳は変更せず、別の専用台帳パスを指定してください。"
            )
        self.db.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(TSE_TIMEZONE).isoformat(timespec="seconds")

    def close(self) -> None:
        self.db.close()

    def active_tickers(self) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT ticker FROM paper_trades WHERE status IN ('pending','open') ORDER BY ticker"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def _state(self) -> sqlite3.Row:
        return self.db.execute("SELECT * FROM portfolio_config WHERE id=1").fetchone()

    def _cash(self) -> float:
        realized = self.db.execute(
            "SELECT COALESCE(SUM(net_pnl_yen),0) FROM paper_trades WHERE status='closed'"
        ).fetchone()[0]
        invested = self.db.execute(
            "SELECT COALESCE(SUM(entry_price*shares*(1+?)),0) FROM paper_trades WHERE status='open'",
            (COST_BPS_PER_SIDE / 10_000.0,),
        ).fetchone()[0]
        return INITIAL_CAPITAL + float(realized) - float(invested)

    def _open_rows(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM paper_trades WHERE status='open' ORDER BY id").fetchall()

    def _nav(self, bars: dict[str, pd.Series], use_open: bool = False) -> float:
        nav = self._cash()
        column = "Open" if use_open else "Close"
        for position in self._open_rows():
            bar = bars.get(position["ticker"])
            mark = _bar_value(bar, column) if bar is not None else float(position["entry_price"])
            if not np.isfinite(mark):
                mark = float(position["entry_price"])
            nav += int(position["shares"]) * mark
        return max(nav, 0.0)

    def _active_count(
        self, strategy_type: Optional[str] = None, exclude_pending_id: Optional[int] = None
    ) -> int:
        query = "SELECT COUNT(*) FROM paper_trades WHERE status IN ('pending','open')"
        params: tuple = ()
        if strategy_type:
            query += " AND strategy_type=?"
            params = (strategy_type,)
        if exclude_pending_id is not None:
            query += " AND id<>?"
            params = (*params, int(exclude_pending_id))
        return int(self.db.execute(query, params).fetchone()[0])

    def _trim_pending_to_capacity(self) -> int:
        """既存pendingを優先順位順に保有枠へ予約し、超過候補を非アクティブ化する。"""
        open_rows = self._open_rows()
        total_reserved = len(open_rows)
        by_strategy = {
            "pullback": sum(row["strategy_type"] == "pullback" for row in open_rows),
            "momentum": sum(row["strategy_type"] == "momentum" for row in open_rows),
        }
        strategy_caps = {
            "pullback": MAX_PULLBACK_POSITIONS,
            "momentum": MAX_MOMENTUM_POSITIONS,
        }
        pending = self.db.execute(
            "SELECT id,strategy_type FROM paper_trades WHERE status='pending' "
            "ORDER BY CASE strategy_type WHEN 'pullback' THEN 0 ELSE 1 END, "
            "selection_score DESC, ticker"
        ).fetchall()
        cancelled = 0
        now = self._now()
        date_key = trading_date_key(datetime.now(TSE_TIMEZONE))
        for order in pending:
            strategy = str(order["strategy_type"])
            if (
                total_reserved >= MAX_POSITIONS
                or by_strategy.get(strategy, 0) >= strategy_caps.get(strategy, 0)
            ):
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_capacity',skip_reason=?, "
                    "last_processed_date=?,updated_at=? WHERE id=?",
                    ("保有枠を超えるpending候補をスコア順に整理", date_key, now, order["id"]),
                )
                cancelled += 1
                continue
            total_reserved += 1
            by_strategy[strategy] = by_strategy.get(strategy, 0) + 1
        if cancelled:
            self.db.commit()
        return cancelled

    def _open_risk(self) -> float:
        return sum(
            max(0.0, float(row["entry_price"]) - float(row["stop_price"])) * int(row["shares"])
            for row in self._open_rows()
        )

    def _finish(self, position: sqlite3.Row, date_key: str, exit_price: float,
                reason: str, holding_days: int) -> None:
        entry_price = float(position["entry_price"])
        shares = int(position["shares"])
        cost_rate = COST_BPS_PER_SIDE / 10_000.0
        net_pnl = shares * exit_price * (1 - cost_rate) - shares * entry_price * (1 + cost_rate)
        self.db.execute(
            """UPDATE paper_trades SET status='closed',exit_date=?,exit_price=?,exit_reason=?,
               net_pnl_yen=?,net_return=?,holding_days=?,last_processed_date=?,updated_at=? WHERE id=?""",
            (date_key, exit_price, reason, net_pnl, net_pnl / (shares * entry_price * (1 + cost_rate)),
             holding_days, date_key, self._now(), position["id"]),
        )

    def _size_shares(self, strategy_type: str, entry: float, atr: float,
                     nav: float) -> tuple[int, Optional[float], Optional[float], Optional[str]]:
        risk_rate = PULLBACK_RISK if strategy_type == "pullback" else TREND_RISK
        stop_atr = PULLBACK_STOP_ATR if strategy_type == "pullback" else MOMENTUM_STOP_ATR
        stop = round_tse_price(entry - atr * stop_atr, "down")
        if stop <= 0 or stop >= entry:
            return 0, None, None, "invalid_stop"
        risk_per_share = entry - stop
        target = (
            round_tse_price(entry + risk_per_share * PULLBACK_TARGET_R, "up")
            if strategy_type == "pullback" else None
        )
        risk_budget = min(
            nav * risk_rate,
            max(0.0, nav * PULLBACK_RISK * MAX_POSITIONS - self._open_risk()),
        )
        cost_rate = COST_BPS_PER_SIDE / 10_000.0
        risk_cash_per_share = risk_per_share + entry * cost_rate + stop * cost_rate
        risk_shares_raw = int(risk_budget // risk_cash_per_share) if risk_cash_per_share > 0 else 0
        risk_shares = (risk_shares_raw // LOT_SIZE) * LOT_SIZE
        min_risk = risk_per_share * LOT_SIZE
        if strategy_type == "momentum" and risk_shares < LOT_SIZE:
            if min_risk > nav * TREND_RISK * TREND_RISK_TOLERANCE:
                return 0, stop, target, "minimum_lot_risk_rejected"
            risk_shares = LOT_SIZE
        cash_shares = int(self._cash() // (entry * (1 + cost_rate)) // LOT_SIZE) * LOT_SIZE
        weight_shares = int(nav * MAX_POSITION_WEIGHT // (entry * (1 + cost_rate)) // LOT_SIZE) * LOT_SIZE
        shares = min(risk_shares, cash_shares, weight_shares)
        if shares < LOT_SIZE:
            return 0, stop, target, "risk_cash_or_20pct_cap_below_one_lot"
        return shares, stop, target, None

    def _process_day(self, date: pd.Timestamp, bars: dict[str, pd.Series],
                     frames: dict[str, pd.DataFrame]) -> int:
        date_key = trading_date_key(date)
        updates = 0
        exited_today: dict[str, str] = {}
        holding_days_today: dict[str, int] = {}

        # Open gaps are handled before new orders are considered.
        for position in list(self._open_rows()):
            bar = bars.get(position["ticker"])
            if bar is None or not _tradeable(bar):
                continue
            holding_days = int(position["holding_days"]) + 1
            holding_days_today[position["ticker"]] = holding_days
            opening = _bar_value(bar, "Open")
            stop = float(position["stop_price"])
            target = float(position["target_price"]) if position["target_price"] is not None else None
            exit_at_open = None
            if position["strategy_type"] == "momentum" and opening <= stop:
                exit_at_open = (min(stop, round_tse_price(opening, "down")), "momentum_stop_gap")
            elif position["strategy_type"] == "pullback":
                if opening <= stop:
                    exit_at_open = (min(stop, round_tse_price(opening, "down")), "stop_gap")
                elif target is not None and opening >= target:
                    exit_at_open = (max(target, round_tse_price(opening, "down")), "target_gap")
            if exit_at_open:
                self._finish(position, date_key, exit_at_open[0], exit_at_open[1], holding_days)
                exited_today[position["ticker"]] = position["strategy_type"]
                updates += 1

        pending = self.db.execute(
            "SELECT * FROM paper_trades WHERE status='pending' AND signal_date<? ORDER BY "
            "CASE strategy_type WHEN 'pullback' THEN 0 ELSE 1 END, selection_score DESC, ticker",
            (date_key,),
        ).fetchall()
        filled_ids: set[int] = set()
        for order in pending:
            ticker, strategy_type = order["ticker"], order["strategy_type"]
            bar = bars.get(ticker)
            if bar is None:
                continue
            now = self._now()
            if not _tradeable(bar):
                self.db.execute(
                    "UPDATE paper_trades SET status='expired',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("翌営業日の日足が取引可能でない", date_key, now, order["id"]),
                )
                updates += 1
                continue
            if ticker in exited_today and exited_today[ticker] != strategy_type:
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_conflict',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("同日決済後の別戦略エントリーを禁止", date_key, now, order["id"]),
                )
                updates += 1
                continue
            if any(row["ticker"] == ticker for row in self._open_rows()):
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_duplicate',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("保有中銘柄への追加エントリーを禁止", date_key, now, order["id"]),
                )
                updates += 1
                continue
            strategy_cap = MAX_PULLBACK_POSITIONS if strategy_type == "pullback" else MAX_MOMENTUM_POSITIONS
            # 現在処理しているpending自身は予約済み枠なので、容量計算から除外する。
            if (
                self._active_count(exclude_pending_id=int(order["id"])) >= MAX_POSITIONS
                or self._active_count(strategy_type, exclude_pending_id=int(order["id"])) >= strategy_cap
            ):
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_capacity',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("ポートフォリオまたは戦略別保有枠に到達", date_key, now, order["id"]),
                )
                updates += 1
                continue
            if strategy_type == "momentum":
                entry = round_tse_price(_bar_value(bar, "Open"), "up")
            else:
                entry = buy_limit_fill_price(bar, float(order["limit_price"]))
                if entry is None:
                    self.db.execute(
                        "UPDATE paper_trades SET status='expired',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                        ("翌営業日の指値が未約定", date_key, now, order["id"]),
                    )
                    updates += 1
                    continue
            nav = self._nav(bars, use_open=True)
            planned_shares, stop, target, skip_reason = self._size_shares(
                strategy_type, float(entry), float(order["signal_atr"]), nav
            )
            if planned_shares <= 0:
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_risk',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    (skip_reason or "リスク上限", date_key, now, order["id"]),
                )
                updates += 1
                continue

            ladder_base = (
                float(order["limit_price"])
                if strategy_type == "pullback" and order["limit_price"] is not None
                else float(entry)
            )
            ladder = _build_entry_limit_ladder(
                ladder_base, float(order["signal_atr"]), planned_shares
            )
            filled_legs = []
            leg_audit = []
            for leg_index, leg_limit in enumerate(ladder):
                if leg_index == 0:
                    # The first tranche keeps the strategy's original execution:
                    # pullback limit fill, or momentum's next-session opening fill.
                    leg_fill = float(entry)
                else:
                    leg_fill = buy_limit_fill_price(bar, leg_limit)
                leg = {
                    "leg": leg_index + 1,
                    "shares": LOT_SIZE,
                    "order_type": "market_open" if strategy_type == "momentum" and leg_index == 0 else "limit",
                    "limit_price": (
                        None if strategy_type == "momentum" and leg_index == 0
                        else float(leg_limit)
                    ),
                    "fill_price": float(leg_fill) if leg_fill is not None else None,
                    "status": "filled" if leg_fill is not None else "unfilled",
                }
                leg_audit.append(leg)
                if leg_fill is not None:
                    filled_legs.append(leg)

            shares = LOT_SIZE * len(filled_legs)
            if shares <= 0:
                self.db.execute(
                    "UPDATE paper_trades SET status='expired',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("段階指値がすべて未約定", date_key, now, order["id"]),
                )
                updates += 1
                continue

            # Stops and targets follow the actual weighted-average fill, while the
            # total shares remain capped by the original risk-based sizing result.
            entry = sum(
                float(leg["fill_price"]) * int(leg["shares"]) for leg in filled_legs
            ) / shares
            stop_atr = PULLBACK_STOP_ATR if strategy_type == "pullback" else MOMENTUM_STOP_ATR
            stop = round_tse_price(
                entry - float(order["signal_atr"]) * stop_atr, "down"
            )
            if stop <= 0 or stop >= entry:
                self.db.execute(
                    "UPDATE paper_trades SET status='skipped_risk',skip_reason=?,last_processed_date=?,updated_at=? WHERE id=?",
                    ("約定加重平均から有効な損切り価格を計算できない", date_key, now, order["id"]),
                )
                updates += 1
                continue
            risk_per_share = float(entry) - float(stop)
            target = (
                round_tse_price(entry + risk_per_share * PULLBACK_TARGET_R, "up")
                if strategy_type == "pullback" else None
            )
            try:
                features = json.loads(order["selection_features"])
            except (TypeError, json.JSONDecodeError):
                features = {}
            features["planned_shares"] = int(planned_shares)
            features["entry_ladder_step_atr"] = ENTRY_LADDER_STEP_ATR
            features["entry_legs"] = leg_audit
            self.db.execute(
                """UPDATE paper_trades SET status='open',entry_date=?,entry_price=?,risk_per_share=?,
                   initial_stop_price=?,stop_price=?,target_price=?,shares=?,holding_days=0,high_close=?,
                   selection_features=?,last_processed_date=?,updated_at=? WHERE id=?""",
                (date_key, float(entry), risk_per_share, stop, stop, target, shares,
                 float(entry), json.dumps(features, ensure_ascii=False, allow_nan=True),
                 date_key, now, order["id"]),
            )
            filled_ids.add(int(order["id"]))
            updates += 1

        # Stops/targets see today's full bar. A newly opened trade is checked on its entry bar.
        for position in list(self._open_rows()):
            ticker = str(position["ticker"])
            bar = bars.get(ticker)
            if bar is None or not _tradeable(bar):
                continue
            is_new = int(position["id"]) in filled_ids
            holding_days = (
                1 if is_new else
                holding_days_today.get(ticker, int(position["holding_days"]) + 1)
            )
            stop = float(position["stop_price"])
            if position["strategy_type"] == "momentum":
                exit_result = None
                if _bar_value(bar, "Low") <= stop:
                    exit_result = (stop, "momentum_stop")
            else:
                exit_result = resolve_daily_exit(
                    bar, stop, float(position["target_price"]), holding_days,
                    max_holding_days=PULLBACK_MAX_HOLDING_DAYS,
                )
            if exit_result is not None:
                self._finish(position, date_key, float(exit_result[0]), str(exit_result[1]), holding_days)
                exited_today[position["ticker"]] = position["strategy_type"]
                updates += 1
                continue
            new_stop = stop
            high_close = max(float(position["high_close"] or position["entry_price"]), _bar_value(bar, "Close"))
            if position["strategy_type"] == "momentum":
                atr = _bar_value(bar, "ATR14")
                if np.isfinite(atr) and atr > 0:
                    candidate_stop = round_tse_price(high_close - MOMENTUM_TRAIL_ATR * atr, "down")
                    new_stop = max(stop, candidate_stop)
            self.db.execute(
                """UPDATE paper_trades SET holding_days=?,high_close=?,stop_price=?,
                   last_processed_date=?,updated_at=? WHERE id=?""",
                (holding_days, high_close, new_stop, date_key, self._now(), position["id"]),
            )
            updates += 1
        return updates

    def _candidate_rows(self, date: pd.Timestamp, signal_frames: dict[str, pd.DataFrame],
                        names: dict[str, str]) -> list[dict]:
        candidates: list[dict] = []
        for ticker, df in signal_frames.items():
            if date not in df.index:
                continue
            row = df.loc[date]
            for strategy, flag in (("pullback", "Signal_Pullback"), ("momentum", "Signal_Momentum")):
                if not bool(row.get(flag, False)):
                    continue
                if strategy == "momentum" and (
                    not np.isfinite(_bar_value(row, "ATR_Ratio"))
                    or _bar_value(row, "ATR_Ratio") > MAX_ATR_RATIO
                ):
                    continue
                candidates.append({
                    "ticker": ticker, "name": names.get(ticker, ticker), "strategy_type": strategy,
                    "signal_date": trading_date_key(date), "signal_close": _bar_value(row, "Close"),
                    "signal_atr": _bar_value(row, "ATR14"),
                    "signal_atr_ratio": _bar_value(row, "ATR_Ratio"),
                    "limit_price": (
                        round_tse_price(
                            _bar_value(row, "Close") * (1 - ENTRY_LIMIT_DISCOUNT), "down"
                        )
                        if strategy == "pullback" else None
                    ),
                    "turnover": _bar_value(row, "Turnover_Median20"),
                    "close_location": _bar_value(row, "Close_Location"),
                    "breakout_strength": _bar_value(row, "Breakout_Strength"),
                    "volume_ratio": _bar_value(row, "Volume_Ratio_Prior20"),
                    "relative_strength20": _bar_value(row, "Relative_Strength20"),
                })
        for strategy in ("pullback", "momentum"):
            group = [item for item in candidates if item["strategy_type"] == strategy]
            score_keys = (
                ("close_location", "turnover") if strategy == "pullback"
                else ("breakout_strength", "volume_ratio", "relative_strength20")
            )
            if not group:
                continue
            table = pd.DataFrame(group).set_index("ticker")
            rank_columns = [table[key].rank(pct=True).fillna(0.0) for key in score_keys]
            scores = pd.concat(rank_columns, axis=1).mean(axis=1).to_dict()
            for item in group:
                item["selection_score"] = float(scores.get(item["ticker"], 0.0))
        chosen: dict[str, dict] = {}
        for item in candidates:
            current = chosen.get(item["ticker"])
            item_rank = (item["selection_score"], item["strategy_type"] == "pullback")
            current_rank = (
                current["selection_score"], current["strategy_type"] == "pullback"
            ) if current else None
            if current is None or item_rank > current_rank:
                chosen[item["ticker"]] = item
        return sorted(
            chosen.values(),
            key=lambda item: (0 if item["strategy_type"] == "pullback" else 1,
                              -item["selection_score"], item["ticker"]),
        )

    def _record_candidates(self, candidates: list[dict], frames: dict[str, pd.DataFrame]) -> int:
        inserted = 0
        existing = set(self.active_tickers())
        open_rows = self._open_rows()
        active_total = len(open_rows) + int(self.db.execute(
            "SELECT COUNT(*) FROM paper_trades WHERE status='pending'"
        ).fetchone()[0])
        active_by_strategy = {
            strategy: sum(row["strategy_type"] == strategy for row in open_rows)
            + int(self.db.execute(
                "SELECT COUNT(*) FROM paper_trades WHERE status='pending' AND strategy_type=?",
                (strategy,),
            ).fetchone()[0])
            for strategy in ("pullback", "momentum")
        }
        strategy_caps = {"pullback": MAX_PULLBACK_POSITIONS, "momentum": MAX_MOMENTUM_POSITIONS}
        for item in candidates:
            ticker = item["ticker"]
            if ticker in existing:
                continue
            strategy = item["strategy_type"]
            has_capacity = (
                active_total < MAX_POSITIONS
                and active_by_strategy.get(strategy, 0) < strategy_caps.get(strategy, 0)
            )
            features = {key: value for key, value in item.items() if key not in {"name", "ticker"}}
            now = self._now()
            cursor = self.db.execute(
                """INSERT OR IGNORE INTO paper_trades (
                   ticker,name,strategy_type,signal_date,signal_close,signal_atr,signal_atr_ratio,
                   limit_price,selection_score,status,skip_reason,last_processed_date,
                   selection_features,created_at,updated_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (ticker, item["name"], item["strategy_type"], item["signal_date"], item["signal_close"],
                 item["signal_atr"], item["signal_atr_ratio"], item["limit_price"], item["selection_score"],
                 "pending" if has_capacity else "skipped_capacity",
                 None if has_capacity else "保有枠を超える候補のため新規注文を記録しない",
                 item["signal_date"], json.dumps(features, ensure_ascii=False, allow_nan=True), now, now),
            )
            inserted += int(cursor.rowcount > 0)
            existing.add(ticker)
            if cursor.rowcount > 0 and has_capacity:
                active_total += 1
                active_by_strategy[strategy] = active_by_strategy.get(strategy, 0) + 1
        self.db.commit()
        return inserted

    def run(
        self,
        frames: dict[str, pd.DataFrame],
        universe: list[tuple[str, str]],
        gemini_filter: bool = False,
        gemini_batch_coordinator=None,
    ) -> tuple[str, int, int]:
        names = {ticker: name for ticker, name in universe}
        signal_frames: dict[str, pd.DataFrame] = {}
        scan_tickers = set(names)
        all_dates: set[pd.Timestamp] = set()
        for ticker, frame in frames.items():
            closed = _closed_row(frame)
            if closed.empty:
                continue
            signal_frames[ticker] = _signal_frame(closed)
            all_dates.update(pd.Timestamp(value) for value in closed.index)
        if not all_dates:
            return "【本日の押し目＋順張り候補銘柄】\n・確定済み日足がありません", 0, 0
        ordered_dates = sorted(all_dates)
        latest_date = ordered_dates[-1]
        state = self._state()
        last_date = str(state["last_processed_date"] or "")
        updates = 0
        if not last_date:
            # 新規台帳を過去へ遡って売買させず、本日のシグナルから開始する。
            self.db.execute(
                "UPDATE portfolio_config SET last_processed_date=? WHERE id=1",
                (trading_date_key(latest_date),),
            )
            self.db.commit()
        else:
            updates += self._trim_pending_to_capacity()
            pending_dates = [date for date in ordered_dates if trading_date_key(date) > last_date]
            for date in pending_dates:
                bars = {
                    ticker: df.loc[date]
                    for ticker, df in signal_frames.items()
                    if date in df.index
                }
                updates += self._process_day(date, bars, signal_frames)
                self.db.execute(
                    "UPDATE portfolio_config SET last_processed_date=? WHERE id=1",
                    (trading_date_key(date),),
                )
            self.db.commit()
        latest_candidates = self._candidate_rows(
            latest_date,
            {ticker: frame for ticker, frame in signal_frames.items() if ticker in scan_tickers},
            names,
        )
        if gemini_filter:
            common_candidate_count = len(latest_candidates)
            approved_candidates = []

            def record_approved(candidate):
                approved_candidates.append(candidate)
                if gemini_batch_coordinator is not None:
                    self._record_candidates([candidate], signal_frames)

            approved, rejected, errors, api_calls = filter_candidates_into_ledger(
                "押し目＋順張りハイブリッド",
                latest_candidates,
                self.db,
                record_approved,
                batch_coordinator=gemini_batch_coordinator,
            )
            if gemini_batch_coordinator is not None:
                latest_candidates = []
                print(f"ハイブリッドGemini比較: 共通候補={common_candidate_count}件 / 一括判定キューに登録")
            else:
                latest_candidates = approved_candidates
                print(
                    "ハイブリッドGemini比較: "
                    f"共通候補={approved + rejected + errors}件 / Gemini採用={approved}件 / "
                    f"Gemini見送り={rejected}件 / 判定エラー={errors}件 / API呼出={api_calls}回"
                )
        recorded = 0 if gemini_filter and gemini_batch_coordinator is not None else self._record_candidates(latest_candidates, signal_frames)
        lines = ["【本日の押し目＋順張り候補銘柄】"]
        if not latest_candidates:
            lines.append(
                "・Gemini一括判定後に採用候補を記録します"
                if gemini_filter and gemini_batch_coordinator is not None
                else "・候補なし"
            )
        for item in latest_candidates:
            tag = "[押し目]" if item["strategy_type"] == "pullback" else "[順張り]"
            lines.append(
                f"・{item['name']} ({item['ticker']}) {tag} | 終値 {item['signal_close']:,.1f}円 | "
                f"ATR14/終値 {item['signal_atr_ratio']:.2%} | "
                f"20日中央値売買代金 {item['turnover'] / 100_000_000:.2f}億円/日"
            )
        report = "\n".join(lines)
        return report, updates, recorded

    def print_summary(self) -> None:
        rows = self.db.execute(
            "SELECT status,strategy_type,COUNT(*) AS n,COALESCE(SUM(net_pnl_yen),0) AS pnl "
            "FROM paper_trades GROUP BY status,strategy_type ORDER BY strategy_type,status"
        ).fetchall()
        totals = {"pending": 0, "open": 0, "closed": 0, "realized": 0.0}
        for row in rows:
            totals[row["status"]] = totals.get(row["status"], 0) + int(row["n"])
            totals["realized"] += float(row["pnl"])
        positions = self._open_rows()
        print(
            f"ハイブリッド台帳: 注文待ち={totals['pending']}件 / 保有中={totals['open']}件 / "
            f"決済済み={totals['closed']}件 / 累計実現損益={totals['realized']:+,.0f}円 / "
            f"設定初期資金={INITIAL_CAPITAL:,.0f}円"
        )
        for row in positions:
            tag = "[押し目]" if row["strategy_type"] == "pullback" else "[順張り]"
            exit_text = f"損切り {row['stop_price']:,.1f}円"
            if row["target_price"] is not None:
                exit_text += f" / 利確 {row['target_price']:,.1f}円"
            try:
                features = json.loads(row["selection_features"])
            except (TypeError, json.JSONDecodeError):
                features = {}
            filled_legs = [
                leg for leg in features.get("entry_legs", [])
                if leg.get("status") == "filled"
            ]
            fill_text = ""
            if filled_legs:
                fill_text = " / 約定内訳: " + "、".join(
                    f"{leg['fill_price']:,.1f}円×{leg['shares']}株"
                    for leg in filled_legs
                )
            lines = (
                f"保有中: {row['ticker']} {tag} {row['shares']}株 / "
                f"建値(加重平均) {row['entry_price']:,.1f}円 / {exit_text}{fill_text}"
            )
            if row["strategy_type"] == "momentum":
                lines += f" / ATR追随 {MOMENTUM_TRAIL_ATR:g}ATR"
            print(lines)
