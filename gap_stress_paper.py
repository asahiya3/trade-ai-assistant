"""Daily paper ledger for the optional gap-buffer portfolio candidate.

This module mirrors the frozen `recovery_gap` / `gap_buffer_252` candidate in
trading_test.py. It is paper trading only and writes to an independent ledger.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trading import TSE_TIMEZONE, fetch_and_calculate_indicators, resolve_daily_exit
from trading_common import (
    DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    add_common_indicators,
    buy_limit_fill_price,
    latest_completed_position,
    round_tse_price,
    tse_tick_size,
    trading_date_key,
)
DEFAULT_GAP_STRESS_PAPER_DB = "gap_stress_paper_trades.sqlite3"
DEFAULT_GAP_STRESS_GEMINI_PAPER_DB = "gap_stress_gemini_paper_trades.sqlite3"
INITIAL_CAPITAL = 3_000_000.0
RISK_PER_TRADE = 0.015
MAX_POSITIONS = 5
LOT_SIZE = 100
COST_BPS_PER_SIDE = 5.0
MAX_POSITION_WEIGHT = 0.20
PORTFOLIO_STRESS_CAP_PCT = 0.065
MIN_DAILY_RANGE_PCT = 0.01
ENTRY_LIMIT_DISCOUNT = 0.005
ENTRY_LADDER_STEP_ATR = 0.25
ALLOCATION_POLICY = "gap_buffer_252"
SELECTION_POLICY = "recovery_gap"
MEAN_REVERSION_PROFILE = "r25_d4_t05_h5"
EXIT_PROFILE = "t115_s075_h7"
MEAN_REVERSION_SETTINGS = {
    "rsi_max": 25.0,
    "pullback": 0.04,
    "target_r": 0.50,
    "hold_days": 5,
    "range_max": 0.045,
    "close_location": 0.65,
}
EXIT_SETTINGS = {"target_r": 1.15, "stop_atr": 0.75, "hold_days": 7}


def _add_research_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Use only information available on the current or earlier bar."""
    out = df.copy()
    out["Return1D"] = out["Close"].pct_change(fill_method=None)
    out["Return20"] = out["Close"].pct_change(20, fill_method=None)
    out["RSI14_Change"] = out["RSI14"].diff()
    mean_volume20 = out["Volume"].rolling(20).mean().replace(0, np.nan)
    out["Volume_Ratio5_20"] = out["Volume"].rolling(5).mean() / mean_volume20
    gap = out["Open"] / out["Close"].shift(1) - 1.0
    down_gap = (gap <= -0.03).astype(float).where(gap.notna())
    out["Gap_Down_Frequency60"] = down_gap.rolling(60, min_periods=40).mean()
    out["Worst_Gap60"] = gap.rolling(60, min_periods=40).min()
    out["Worst_Gap252"] = gap.rolling(252, min_periods=180).min()
    out["ATR_Pct"] = out["ATR14"] / out["Close"]
    return out


def _add_candidate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Frozen high-liquidity pullback/recovery entry used in the backtest."""
    out = add_common_indicators(df.copy())
    out = _add_research_indicators(out)
    settings = MEAN_REVERSION_SETTINGS
    prev_close = out["Close"].shift(1)
    sma25_distance = out["Close"] / out["SMA25"] - 1.0
    long_term_uptrend = (out["SMA25"] > out["SMA75"]) & (out["Close"] > out["SMA75"])
    oversold_pullback = (out["RSI14"] <= settings["rsi_max"]) | (sma25_distance <= -settings["pullback"])
    reversal = (out["Close"] > out["Open"]) & (out["RSI14"] > out["RSI14"].shift(1))
    normal_gap = out["Open"] >= prev_close * 0.95
    base = (
        long_term_uptrend & oversold_pullback & reversal & normal_gap
        & (out["Turnover_Median20"] >= DEFAULT_MIN_MEDIAN_TURNOVER_YEN)
        & (out["Daily_Range_Pct"] <= settings["range_max"])
    )
    out["Buy_Signal_Gemini"] = (
        base
        & (out["Close"] > prev_close)
        & (out["Close_Location"] >= settings["close_location"])
        & (out["Volume"] >= out["Volume"].rolling(20).median())
    ).fillna(False)
    return out


def _build_gap_exit_plan(entry_price: float, risk_per_share: float) -> Optional[dict]:
    if not np.isfinite(entry_price) or not np.isfinite(risk_per_share):
        return None
    if entry_price <= 0 or risk_per_share <= 0 or risk_per_share >= entry_price:
        return None
    stop = round_tse_price(entry_price - risk_per_share, "down")
    if stop <= 0 or stop >= entry_price:
        return None
    actual_risk = entry_price - stop
    target = round_tse_price(entry_price + actual_risk * EXIT_SETTINGS["target_r"], "up")
    return {"stop": stop, "target": target, "risk_per_share": actual_risk}


def _build_entry_limit_ladder(base_limit: float, atr: float, shares: int) -> list[float]:
    """Split a risk-sized order into 100-share limits, spaced by 0.25 ATR."""
    lots = max(0, int(shares) // LOT_SIZE)
    if lots == 0 or not np.isfinite(base_limit) or not np.isfinite(atr) or atr <= 0:
        return []

    prices: list[float] = []
    for index in range(lots):
        raw = float(base_limit) - index * float(atr) * ENTRY_LADDER_STEP_ATR
        if prices:
            # Keep each tranche at a distinct valid TSE tick, including when ATR is small.
            min_next = prices[-1] - tse_tick_size(prices[-1])
            raw = min(raw, min_next)
        if raw <= 0:
            break
        price = round_tse_price(raw, "down")
        if prices and price >= prices[-1]:
            price = round_tse_price(prices[-1] - tse_tick_size(prices[-1]), "down")
        if price <= 0:
            break
        prices.append(price)
    return prices


def _recovery_gap_scores(candidates: list[dict]) -> dict[str, float]:
    """Average percentile ranks of RSI recovery and low 60-day down-gap frequency."""
    table = pd.DataFrame(candidates).set_index("ticker")
    rsi_rank = table["rsi_change"].rank(pct=True, method="average").fillna(0.0)
    gap_rank = (-table["gap_down_frequency60"]).rank(pct=True, method="average").fillna(0.0)
    return ((rsi_rank + gap_rank) / 2.0).to_dict()


class GapStressPaperLedger:
    """Replay daily OHLC bars and persist virtual orders/positions idempotently."""

    def __init__(self, path: str = DEFAULT_GAP_STRESS_PAPER_DB):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS portfolio_state (
                id INTEGER PRIMARY KEY CHECK (id=1),
                initial_capital REAL NOT NULL,
                risk_per_trade REAL NOT NULL,
                max_positions INTEGER NOT NULL,
                lot_size INTEGER NOT NULL,
                cost_bps_per_side REAL NOT NULL,
                max_position_weight REAL NOT NULL,
                stress_cap_pct REAL NOT NULL,
                allocation_policy TEXT NOT NULL,
                mean_reversion_profile TEXT NOT NULL,
                exit_profile TEXT NOT NULL,
                last_processed_date TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                name TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                signal_close REAL NOT NULL,
                atr REAL NOT NULL,
                limit_price REAL NOT NULL,
                risk_per_share REAL NOT NULL,
                stop_price REAL,
                target_price REAL,
                shares INTEGER NOT NULL DEFAULT 0,
                score REAL NOT NULL,
                worst_gap252 REAL,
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
                last_processed_date TEXT NOT NULL,
                selection_features TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(ticker, signal_date)
            );
            CREATE INDEX IF NOT EXISTS idx_gap_paper_status_date
                ON paper_trades(status, signal_date, score DESC);
            """
        )
        state = self.db.execute("SELECT * FROM portfolio_state WHERE id=1").fetchone()
        config = (
            INITIAL_CAPITAL, RISK_PER_TRADE, MAX_POSITIONS, LOT_SIZE,
            COST_BPS_PER_SIDE, MAX_POSITION_WEIGHT, PORTFOLIO_STRESS_CAP_PCT,
            ALLOCATION_POLICY, MEAN_REVERSION_PROFILE, EXIT_PROFILE,
        )
        if state is None:
            self.db.execute(
                """INSERT INTO portfolio_state (
                    id, initial_capital, risk_per_trade, max_positions, lot_size,
                    cost_bps_per_side, max_position_weight, stress_cap_pct,
                    allocation_policy, mean_reversion_profile, exit_profile
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                config,
            )
        elif tuple(state[key] for key in (
            "initial_capital", "risk_per_trade", "max_positions", "lot_size",
            "cost_bps_per_side", "max_position_weight", "stress_cap_pct",
            "allocation_policy", "mean_reversion_profile", "exit_profile",
        )) != config:
            self.db.close()
            raise ValueError(
                f"{self.path} の戦略設定が現在の候補設定と異なります。"
                "別の専用台帳パスを指定してください。"
            )
        self.db.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now(TSE_TIMEZONE).isoformat(timespec="seconds")

    def close(self) -> None:
        self.db.close()

    def active_tickers(self) -> list[str]:
        rows = self.db.execute(
            "SELECT DISTINCT ticker FROM paper_trades WHERE status IN ('pending','open')"
        ).fetchall()
        return [str(row[0]) for row in rows]

    def _cash(self) -> float:
        realized = self.db.execute(
            "SELECT COALESCE(SUM(net_pnl_yen),0) FROM paper_trades WHERE status='closed'"
        ).fetchone()[0]
        invested = self.db.execute(
            "SELECT COALESCE(SUM(entry_price*shares*(1+?)),0) FROM paper_trades WHERE status='open'",
            (COST_BPS_PER_SIDE / 10_000,),
        ).fetchone()[0]
        return INITIAL_CAPITAL + float(realized) - float(invested)

    def _open_positions(self) -> list[sqlite3.Row]:
        return self.db.execute("SELECT * FROM paper_trades WHERE status='open'").fetchall()

    def _nav(self, date: pd.Timestamp, frames: dict[str, pd.DataFrame]) -> float:
        value = self._cash()
        for pos in self._open_positions():
            df = frames.get(pos["ticker"])
            if df is None:
                mark = float(pos["entry_price"])
            else:
                history = df.loc[df.index < date, "Close"]
                mark = float(history.iloc[-1]) if not history.empty else float(pos["entry_price"])
            value += mark * int(pos["shares"])
        return max(value, 0.0)

    def _risk_totals(self) -> tuple[float, float]:
        rows = self._open_positions()
        stop_risk = sum(
            max(0.0, float(row["entry_price"]) - float(row["stop_price"])) * int(row["shares"])
            for row in rows
        )
        stress_risk = sum(
            (max(float(row["risk_per_share"]), float(row["entry_price"]) * max(0.0, -float(row["worst_gap252"] or 0.0)))
             + float(row["entry_price"]) * COST_BPS_PER_SIDE / 10_000
             + float(row["stop_price"]) * COST_BPS_PER_SIDE / 10_000) * int(row["shares"])
            for row in rows
        )
        return stop_risk, stress_risk

    def _size_order(self, row: sqlite3.Row, entry: float, date: pd.Timestamp,
                    frames: dict[str, pd.DataFrame]) -> int:
        opened = self._open_positions()
        if len(opened) >= MAX_POSITIONS:
            return 0
        nav = self._nav(date, frames)
        open_risk, open_stress = self._risk_totals()
        stop_plan = _build_gap_exit_plan(entry, float(row["atr"]) * EXIT_SETTINGS["stop_atr"])
        if stop_plan is None:
            return 0
        stop_risk_per_share = float(entry) - float(stop_plan["stop"])
        sizing_risk = max(stop_risk_per_share,
                          float(entry) * max(0.0, -float(row["worst_gap252"] or 0.0)))
        fee = COST_BPS_PER_SIDE / 10_000
        risk_cash_per_share = sizing_risk + float(entry) * fee + float(stop_plan["stop"]) * fee
        risk_budget = min(nav * RISK_PER_TRADE,
                          max(0.0, nav * RISK_PER_TRADE * MAX_POSITIONS - open_risk))
        stress_budget = max(0.0, nav * PORTFOLIO_STRESS_CAP_PCT - open_stress)
        cash = self._cash()
        limits = [
            int(risk_budget // risk_cash_per_share) if risk_cash_per_share > 0 else 0,
            int(cash // (entry * (1 + fee))),
            int((nav * MAX_POSITION_WEIGHT) // (entry * (1 + fee))),
            int(stress_budget // risk_cash_per_share) if risk_cash_per_share > 0 else 0,
        ]
        raw = min(limits)
        return (raw // LOT_SIZE) * LOT_SIZE

    def process_new_bars(self, frames: dict[str, pd.DataFrame]) -> int:
        """Process only dates newer than the ledger cursor, oldest first."""
        latest_dates = [df.index[-1] for df in frames.values() if not df.empty]
        if not latest_dates:
            return 0
        latest = max(latest_dates)
        cursor = str(self.db.execute(
            "SELECT last_processed_date FROM portfolio_state WHERE id=1"
        ).fetchone()[0])
        if not cursor:
            self.db.execute("UPDATE portfolio_state SET last_processed_date=? WHERE id=1",
                             (trading_date_key(latest),))
            self.db.commit()
            return 0
        dates = sorted({pd.Timestamp(date) for df in frames.values() for date in df.index
                        if trading_date_key(date) > cursor and trading_date_key(date) <= trading_date_key(latest)})
        updates = 0
        exit_cfg = EXIT_SETTINGS
        fee = COST_BPS_PER_SIDE / 10_000
        for date in dates:
            day_bars = {ticker: df.loc[date] for ticker, df in frames.items() if date in df.index}
            # Pending orders execute at the open, before same-day exits release capacity.
            pending = self.db.execute(
                "SELECT * FROM paper_trades WHERE status='pending' AND signal_date < ? ORDER BY score DESC, ticker",
                (trading_date_key(date),),
            ).fetchall()
            for order in pending:
                bar = day_bars.get(order["ticker"])
                now = self._now()
                if bar is None:
                    continue
                base_fill = buy_limit_fill_price(bar, float(order["limit_price"]))
                if base_fill is None:
                    self.db.execute(
                        "UPDATE paper_trades SET status='expired', last_processed_date=?, updated_at=? WHERE id=?",
                        (trading_date_key(date), now, order["id"]),
                    )
                    updates += 1
                    continue
                planned_shares = self._size_order(order, float(base_fill), date, frames)
                if planned_shares <= 0:
                    self.db.execute(
                        "UPDATE paper_trades SET status='skipped_capacity', skip_reason=?, last_processed_date=?, updated_at=? WHERE id=?",
                        ("保有枠・損失予算・ストレス上限・資金のいずれかにより100株未満", trading_date_key(date), now, order["id"]),
                    )
                    updates += 1
                    continue

                ladder = _build_entry_limit_ladder(
                    float(order["limit_price"]), float(order["atr"]), planned_shares
                )
                filled_legs = []
                leg_audit = []
                for leg_index, leg_limit in enumerate(ladder):
                    leg_fill = buy_limit_fill_price(bar, leg_limit)
                    leg = {
                        "leg": leg_index + 1,
                        "shares": LOT_SIZE,
                        "limit_price": float(leg_limit),
                        "fill_price": float(leg_fill) if leg_fill is not None else None,
                        "status": "filled" if leg_fill is not None else "expired",
                    }
                    leg_audit.append(leg)
                    if leg_fill is not None:
                        filled_legs.append(leg)

                shares = LOT_SIZE * len(filled_legs)
                if shares <= 0:
                    self.db.execute(
                        "UPDATE paper_trades SET status='expired', last_processed_date=?, updated_at=? WHERE id=?",
                        (trading_date_key(date), now, order["id"]),
                    )
                    updates += 1
                    continue
                fill = sum(leg["fill_price"] * leg["shares"] for leg in filled_legs) / shares
                plan = _build_gap_exit_plan(float(fill), float(order["atr"]) * exit_cfg["stop_atr"])
                if plan is None:
                    self.db.execute("UPDATE paper_trades SET status='invalid_fill', last_processed_date=?, updated_at=? WHERE id=?",
                                     (trading_date_key(date), now, order["id"]))
                    updates += 1
                    continue
                try:
                    features = json.loads(order["selection_features"])
                except (TypeError, json.JSONDecodeError):
                    features = {}
                features["planned_shares"] = int(planned_shares)
                features["entry_ladder_step_atr"] = ENTRY_LADDER_STEP_ATR
                features["entry_legs"] = leg_audit
                self.db.execute(
                    """UPDATE paper_trades SET status='open', shares=?, entry_date=?, entry_price=?,
                       risk_per_share=?, stop_price=?, target_price=?, selection_features=?, holding_days=0,
                       last_processed_date=?, updated_at=? WHERE id=?""",
                    (shares, trading_date_key(date), fill, float(plan["risk_per_share"]), plan["stop"], plan["target"],
                     json.dumps(features, ensure_ascii=False, allow_nan=False),
                     trading_date_key(date), now, order["id"]),
                )
                updates += 1

            opened = self._open_positions()
            for pos in opened:
                bar = day_bars.get(pos["ticker"])
                if bar is None:
                    continue
                holding = int(pos["holding_days"]) + 1
                result = resolve_daily_exit(bar, float(pos["stop_price"]), float(pos["target_price"]),
                                            holding, max_holding_days=int(exit_cfg["hold_days"]))
                now = self._now()
                if result is None:
                    self.db.execute("UPDATE paper_trades SET holding_days=?, last_processed_date=?, updated_at=? WHERE id=?",
                                     (holding, trading_date_key(date), now, pos["id"]))
                    continue
                price, reason = result
                entry = float(pos["entry_price"])
                net_per_share = float(price) * (1 - fee) - entry * (1 + fee)
                pnl = net_per_share * int(pos["shares"])
                self.db.execute(
                    """UPDATE paper_trades SET status='closed', exit_date=?, exit_price=?, exit_reason=?,
                       net_pnl_yen=?, net_return=?, holding_days=?, last_processed_date=?, updated_at=? WHERE id=?""",
                    (trading_date_key(date), price, reason, pnl, net_per_share / entry,
                     holding, trading_date_key(date), now, pos["id"]),
                )
                updates += 1
            self.db.execute("UPDATE portfolio_state SET last_processed_date=? WHERE id=1",
                             (trading_date_key(date),))
            self.db.commit()
        return updates

    def record_signals(
        self,
        candidates: list[dict],
        signal_date,
        score_by_ticker: Optional[dict[str, float]] = None,
    ) -> int:
        if not candidates:
            return 0
        scores = score_by_ticker or _recovery_gap_scores(candidates)
        date_key = trading_date_key(signal_date)
        inserted = 0
        for candidate in sorted(candidates, key=lambda item: (-scores.get(item["ticker"], 0.0), item["ticker"])):
            exists = self.db.execute(
                "SELECT 1 FROM paper_trades WHERE ticker=? AND signal_date=?",
                (candidate["ticker"], date_key),
            ).fetchone()
            active = self.db.execute(
                "SELECT 1 FROM paper_trades WHERE ticker=? AND status IN ('pending','open') LIMIT 1",
                (candidate["ticker"],),
            ).fetchone()
            if exists or active:
                continue
            close = float(candidate["signal_close"])
            atr = float(candidate["signal_atr"])
            limit = round_tse_price(close * (1 - ENTRY_LIMIT_DISCOUNT), "down")
            stop_risk = atr * EXIT_SETTINGS["stop_atr"]
            if not np.isfinite(limit) or limit <= 0 or not np.isfinite(stop_risk) or stop_risk <= 0:
                continue
            features = {
                k: v for k, v in candidate.items()
                if k not in {"ticker", "legacy_score", "signal_date"}
            }
            now = self._now()
            self.db.execute(
                """INSERT INTO paper_trades (
                   ticker,name,signal_date,signal_close,atr,limit_price,risk_per_share,score,worst_gap252,
                   status,last_processed_date,selection_features,created_at,updated_at
                   ) VALUES (?,?,?,?,?,?,?,?,?,'pending',?,?,?,?)""",
                (candidate["ticker"], candidate["name"], date_key, close, atr, limit, stop_risk,
                 scores.get(candidate["ticker"], 0.0), candidate.get("worst_gap252"), date_key,
                 json.dumps(features, ensure_ascii=False, allow_nan=False), now, now),
            )
            inserted += 1
        self.db.commit()
        return inserted

    def report(self, candidates: Optional[list[dict]] = None) -> str:
        counts = self.db.execute(
            "SELECT status,COUNT(*) AS n FROM paper_trades GROUP BY status ORDER BY status"
        ).fetchall()
        pnl = float(self.db.execute(
            "SELECT COALESCE(SUM(net_pnl_yen),0) FROM paper_trades WHERE status='closed'"
        ).fetchone()[0])
        open_rows = self._open_positions()
        lines = [
            "【ギャップ耐性・リスク配分候補（検証中）】",
            "設定: リスク1.5% / 最大5銘柄 / 100株単位 / 最大個別比率20% / ポートフォリオ・ギャップ損失上限6.5%",
            "約定想定: 片道5bps / 初回指値はシグナル終値の0.5%下、追加100株ごとに0.25ATR下 / 損切り0.75ATR / 利確1.15R / 最大保有7営業日",
            "累計実現損益（手数料控除後）: {:,.0f}円 / 保有中: {}件".format(pnl, len(open_rows)),
            "台帳状態: " + (" / ".join(f"{row['status']}={row['n']}" for row in counts) if counts else "記録なし"),
            "この候補はペーパートレード中で、利益を保証しません。",
        ]
        if candidates:
            scores = _recovery_gap_scores(candidates)
            ranked = sorted(candidates, key=lambda item: (-scores.get(item["ticker"], 0.0), item["ticker"]))
            lines.append(f"本日の候補: {len(ranked)}件（Recovery Gap順位上位）")
            for item in ranked[:3]:
                lines.append(f"候補: {item['ticker']} {item['name']} / 20日中央値売買代金 {item['turnover_median20']/100_000_000:.2f}億円/日")
        else:
            lines.append("本日の新規候補: 0件")
        open_by_name = {row["ticker"]: row for row in open_rows}
        for row in open_by_name.values():
            try:
                features = json.loads(row["selection_features"])
            except (TypeError, json.JSONDecodeError):
                features = {}
            fills = [leg for leg in features.get("entry_legs", []) if leg.get("status") == "filled"]
            fill_text = " / 約定内訳: " + "、".join(
                f"{leg['fill_price']:,.1f}円×{leg['shares']}株" for leg in fills
            ) if fills else ""
            lines.append(f"保有中: {row['ticker']} {row['shares']}株 / 建値(加重平均) {row['entry_price']:,.1f}円 / 損切り {row['stop_price']:,.1f}円 / 利確 {row['target_price']:,.1f}円{fill_text}")
        return "\n".join(lines)


def screen_gap_stress_candidates(frames: dict[str, pd.DataFrame], universe: list[tuple[str, str]]) -> tuple[list[dict], Optional[pd.Timestamp]]:
    """Apply frozen backtest signal/universe rules to the latest completed day."""
    names = dict(universe)
    prepared = {}
    latest_dates = []
    for ticker, df in frames.items():
        if df is None or df.empty:
            continue
        signaled = _add_candidate_signals(df)
        latest_pos = latest_completed_position(signaled)
        if latest_pos is None:
            continue
        prepared[ticker] = (signaled, latest_pos)
        latest_dates.append(signaled.index[latest_pos])
    if not latest_dates:
        return [], None
    as_of = max(latest_dates)
    profile = MEAN_REVERSION_SETTINGS
    eligible = []
    for ticker, (df, pos) in prepared.items():
        row = df.iloc[pos]
        if df.index[pos] != as_of:
            continue
        values = [row.get("Close"), row.get("SMA25"), row.get("SMA75"),
                  row.get("Turnover_Median20"), row.get("Daily_Range_Pct"),
                  row.get("Worst_Gap252"), row.get("Gap_Down_Frequency60"),
                  row.get("RSI14_Change")]
        if not all(np.isfinite(float(value)) for value in values):
            continue
        if not (
            float(row["Turnover_Median20"]) >= DEFAULT_MIN_MEDIAN_TURNOVER_YEN
            and float(row["SMA25"]) > float(row["SMA75"])
            and float(row["Close"]) > float(row["SMA75"])
            and MIN_DAILY_RANGE_PCT <= float(row["Daily_Range_Pct"]) <= profile["range_max"]
        ):
            continue
        if not bool(row.get("Buy_Signal_Gemini", False)):
            continue
        eligible.append({
            "ticker": ticker, "name": names.get(ticker, ticker),
            "legacy_score": float(row["Close_Location"]),
            "signal_close": float(row["Close"]), "signal_atr": float(row["ATR14"]),
            "rsi_change": float(row["RSI14_Change"]),
            "return20": float(row["Return20"]),
            "relative_strength20": float(row["Return20"]),
            "volume_ratio5_20": float(row["Volume_Ratio5_20"]),
            "gap_down_frequency60": float(row["Gap_Down_Frequency60"]),
            "worst_gap252": float(row["Worst_Gap252"]),
            "worst_gap60": float(row["Worst_Gap60"]),
            "atr_pct": float(row["ATR_Pct"]),
            "close_location": float(row["Close_Location"]),
            "turnover_median20": float(row["Turnover_Median20"]),
            "daily_range_pct": float(row["Daily_Range_Pct"]),
        })
    return eligible, pd.Timestamp(as_of)
