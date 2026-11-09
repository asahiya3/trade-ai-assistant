import argparse
import json
import os
import sqlite3
import numpy as np
import pandas as pd
import yfinance as yf
import time
import requests
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from google import genai
from gemini_paper_filter import filter_candidates_into_ledger
from trading_common import (
    ATR_PERIOD,
    MIN_MEDIAN_TURNOVER_YEN,
    TSE_DAILY_BAR_CUTOFF,
    TSE_OTHER_STOCK_TICKS,
    TSE_TIMEZONE,
    TSE_TIMEZONE_NAME,
    add_common_indicators,
    buy_limit_fill_price,
    build_selection_metrics,
    fetch_adjusted_daily_bars,
    fetch_jpx_stock_universe,
    latest_completed_position,
    round_tse_price,
    selection_metrics_are_valid,
    trading_date_key,
    tse_tick_size,
)

# ==========================================
# 売買ルール（バックテスト前の仮設定）
# ==========================================
# シグナル当日の終値から0.5%下を、翌営業日の買い指値の目安にする。
ENTRY_LIMIT_DISCOUNT = 0.005
STOP_ATR_MULTIPLIER = 1.5
# 日経平均25日線フィルターを含む3年検証で、現行RSI条件の損益・PF・DDの
# バランスが最も良かった利確幅。勝率だけでなく実運用のペーパー成績も継続確認する。
TAKE_PROFIT_R_MULTIPLE = 1.0
MAX_HOLDING_DAYS = 10
DEFAULT_RSI_TIME_EXIT_DAYS = 5
DEFAULT_RSI_TIME_EXIT_PAPER_DB = "paper_trades_time_exit_5d.sqlite3"
# 20日中央値の売買代金が2億円/日未満の銘柄は流動性不足として除外。
# 想定注文額・許容スリッページに合わせてバックテストで調整する。
RSI_RECOVERY_LEVEL = 40
RSI_ENTRY_MAX = 55
DEFAULT_PAPER_DB = "paper_trades.sqlite3"
DEFAULT_RSI_GEMINI_PAPER_DB = "rsi_gemini_paper_trades.sqlite3"
DEFAULT_PAPER_LOT_SIZE = 100
DEFAULT_PAPER_INITIAL_CAPITAL = 10_000_000
DEFAULT_PAPER_MAX_POSITIONS = 5

# ==========================================
# 1. 初期設定：APIキーの読み込み
# ==========================================
# .envファイルから環境変数を読み込む（APIキーの直書き防止）
load_dotenv()

# ==========================================
# 2. マクロ環境（日経平均）のトレンド判定
# ==========================================
def check_macro_environment(
    verbose: bool = True, market_df: Optional[pd.DataFrame] = None
):
    """日経平均株価が25日移動平均線を上回っているか確認する（暴落相場の警戒）"""
    if verbose:
        print("日経平均（マクロ環境）のトレンドを分析中...")
    try:
        if market_df is None:
            nikkei = yf.Ticker("^N225")
            # 25日線を計算するため、余裕を持って3ヶ月分のデータを取得
            df = nikkei.history(period="3mo", auto_adjust=True)
        else:
            df = market_df.copy()
        
        if df.empty:
            return False, "日経平均のデータを取得できないため、安全側に倒して新規買いを見送ります。"
            
        # 移動平均線の計算
        df["SMA25"] = df["Close"].rolling(window=25).mean()
        latest_position = latest_completed_position(df)
        if latest_position is None:
            return False, "確定済みの日経平均データが不足しているため、新規買いを見送ります。"
        latest = df.iloc[latest_position]
        
        # 日経平均の現在値と25日線を比較
        if latest["Close"] >= latest["SMA25"]:
            return True, f"日経平均は25日線を上回っています（現在値: {latest['Close']:,.0f}円 / 25日線: {latest['SMA25']:,.0f}円）。地合いは良好です。"
        else:
            # 処理は止めず、警告メッセージとして返す
            return False, f"⚠️ 警告: 日経平均が25日線を下回っています（現在値: {latest['Close']:,.0f}円 / 25日線: {latest['SMA25']:,.0f}円）。相場全体が下落トレンドのため、新規買いは慎重な判断が求められます。"
            
    except Exception as e:
        if verbose:
            print(f"マクロ環境チェックエラー: {e}")
        # 市場環境が確認できない場合は、新規買いを出さない。
        return False, "日経平均の判定に失敗したため、安全側に倒して新規買いを見送ります。"

# ==========================================
# 3. スクリーニング機能（テクニカル計算と銘柄抽出）
# ==========================================
def fetch_and_calculate_indicators(
    ticker_symbol: str,
    period: str = "1y",
    market_as_of: Optional[object] = None,
) -> pd.DataFrame:
    """指定した銘柄の株価データを取得し、各種テクニカル指標と売買シグナルを計算する"""
    # 分割・配当調整後の価格を取得し、両戦略で共通の指標を追加する。
    df = add_common_indicators(
        fetch_adjusted_daily_bars(ticker_symbol, period, market_as_of=market_as_of)
    )

    # 前日のデータを取得（トレンド判定・窓開け暴落判定用）
    sma25_yesterday = df["SMA25"].shift(1)
    close_yesterday = df["Close"].shift(1)

    # --- テクニカル条件の定義 ---
    cond_yosen = df["Close"] > df["Open"] # 本日が陽線であること
    cond_base = (df["Close"] > df["SMA25"]) & (df["RSI14"] < 50) & cond_yosen # 25日線上、RSI50未満（冷え込み）、陽線
    cond_old_volume = df["Vol_SMA5"] > 100000
    cond_liquidity = df["Turnover_Median20"] >= MIN_MEDIAN_TURNOVER_YEN
    cond_trend = df["SMA25"] > sma25_yesterday # 25日線が上向き（トレンドが上）
    cond_no_crash = df["Open"] >= (close_yesterday * 0.97) # 前日終値から3%以上の窓開け下落をしていないこと
    cond_volatility = df["Daily_Range_Pct"] >= 0.01 # 一定のボラティリティ（値幅）があること

    # 旧条件を比較用に保持。新条件の効果をバックテストで比較する。
    df["Buy_Signal_Baseline"] = (
        cond_base & cond_old_volume & cond_trend & cond_no_crash & cond_volatility
    )

    # 厳格版は比較用に残す。狭いRSI反転条件と短期線回復を同時に要求すると、
    # 5年間・165銘柄の検証では約定シグナルが出なかった。
    cond_trend_structure = (df["SMA25"] > df["SMA75"]) & (
        df["SMA75"] > df["SMA75"].shift(5)
    )
    cond_rsi_cross = (df["RSI14"].shift(1) < RSI_RECOVERY_LEVEL) & (
        df["RSI14"] >= RSI_RECOVERY_LEVEL
    )
    cond_short_term_reclaim = df["Close"] > df["SMA5"]
    df["Buy_Signal_Strict"] = (
        cond_base
        & cond_liquidity
        & cond_trend
        & cond_trend_structure
        & cond_rsi_cross
        & cond_short_term_reclaim
        & cond_no_crash
        & cond_volatility
    )

    # 検証で候補数と勝率の両立が見られた緩和版：
    # RSIが40以上55未満で前日より上昇中、25日線が75日線を上回る状態を要求する。
    # 終値が当日値幅の上20%にあることも確認し、弱い引けのシグナルを減らす。
    # 5日間の75日線上昇と、終値>SMA5の条件は外す。
    cond_rsi_recovering = (
        (df["RSI14"] >= RSI_RECOVERY_LEVEL)
        & (df["RSI14"] < RSI_ENTRY_MAX)
        & (df["RSI14"] > df["RSI14"].shift(1))
    )
    cond_primary_trend = df["SMA25"] > df["SMA75"]
    cond_strong_close = df["Close_Location"] >= 0.80
    df["Buy_Signal"] = (
        (df["Close"] > df["SMA25"])
        & cond_yosen
        & cond_liquidity
        & cond_trend
        & cond_primary_trend
        & cond_rsi_recovering
        & cond_strong_close
        & cond_no_crash
        & cond_volatility
    )

    return df


def build_exit_plan(entry_price: float, risk_per_share: float) -> Optional[dict]:
    """約定価格とATRリスクから、呼値に沿った損切り・利確価格を作る。"""
    if (
        not np.isfinite(entry_price)
        or not np.isfinite(risk_per_share)
        or entry_price <= 0
        or risk_per_share <= 0
    ):
        return None
    stop = round_tse_price(entry_price - risk_per_share, "down")
    if stop <= 0 or stop >= entry_price:
        return None
    actual_risk = entry_price - stop
    target = round_tse_price(
        entry_price + actual_risk * TAKE_PROFIT_R_MULTIPLE, "up"
    )
    return {"stop": stop, "target": target, "risk_per_share": actual_risk}


def build_trade_plan(signal_close: float, atr: float) -> Optional[dict]:
    """シグナル日の終値とATRから、翌営業日の参考売買価格を計算する。"""
    if not np.isfinite(signal_close) or not np.isfinite(atr) or signal_close <= 0 or atr <= 0:
        return None

    entry = round_tse_price(signal_close * (1 - ENTRY_LIMIT_DISCOUNT), "down")
    exit_plan = build_exit_plan(entry, atr * STOP_ATR_MULTIPLIER)
    if exit_plan is None:
        return None

    return {
        "entry": entry,
        **exit_plan,
    }


def simulate_signal_trade(
    df: pd.DataFrame, signal_position: int, cost_bps_per_side: float = 0.0
) -> dict:
    """シグナル翌日の指値注文と、その後の損切り・利確・期限決済を日足で模擬する。"""
    signal = df.iloc[signal_position]
    entry_position = signal_position + 1
    if entry_position >= len(df):
        return {"status": "no_future_data"}

    plan = build_trade_plan(signal["Close"], signal["ATR14"])
    if plan is None:
        return {"status": "invalid_plan"}

    entry_bar = df.iloc[entry_position]
    limit_price = plan["entry"]
    entry_price = buy_limit_fill_price(entry_bar, limit_price)
    if entry_price is None:
        return {"status": "not_filled"}

    exit_plan = build_exit_plan(
        entry_price, float(signal["ATR14"]) * STOP_ATR_MULTIPLIER
    )
    if exit_plan is None:
        return {"status": "invalid_plan"}
    stop_price = exit_plan["stop"]
    target_price = exit_plan["target"]

    for holding_offset in range(MAX_HOLDING_DAYS):
        bar_position = entry_position + holding_offset
        if bar_position >= len(df):
            return {"status": "open_at_data_end"}

        bar = df.iloc[bar_position]
        # 寄り付きで水準を飛び越えた場合は、損切りは不利な寄り値で評価する。
        exit_result = resolve_daily_exit(
            bar, stop_price, target_price, holding_offset + 1
        )
        if exit_result is None:
            continue
        exit_price, exit_reason = exit_result

        cost_rate = cost_bps_per_side / 10000
        net_return = (
            exit_price * (1 - cost_rate) - entry_price * (1 + cost_rate)
        ) / entry_price
        return {
            "status": "closed",
            "entry_date": df.index[entry_position],
            "exit_date": df.index[bar_position],
            "entry_position": entry_position,
            "exit_position": bar_position,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "exit_reason": exit_reason,
            "net_return": net_return,
            "holding_days": holding_offset + 1,
        }

    return {"status": "open_at_data_end"}


def resolve_daily_exit(
    bar: pd.Series,
    stop_price: float,
    target_price: float,
    holding_day: int,
    max_holding_days: int = MAX_HOLDING_DAYS,
) -> Optional[tuple]:
    """日足OHLCで損切り・利確・期限決済を保守的に判定する。"""
    if bar["Open"] <= stop_price:
        return min(float(stop_price), round_tse_price(float(bar["Open"]), "down")), "stop_gap"
    if bar["Open"] >= target_price:
        return max(float(target_price), round_tse_price(float(bar["Open"]), "down")), "target_gap"

    if bar["Low"] <= stop_price:
        return float(stop_price), "stop"
    if bar["High"] >= target_price:
        return float(target_price), "target"
    if holding_day >= max_holding_days:
        return round_tse_price(float(bar["Close"]), "down"), "time_exit"
    return None


class PaperTradeStore:
    """実注文を出さず、候補の翌日指値・保有・決済をSQLiteに記録する。"""

    def __init__(
        self,
        path: str,
        cost_bps_per_side: float = 5.0,
        shares_per_trade: int = DEFAULT_PAPER_LOT_SIZE,
        initial_capital: float = DEFAULT_PAPER_INITIAL_CAPITAL,
        max_positions: int = DEFAULT_PAPER_MAX_POSITIONS,
        max_holding_days: int = MAX_HOLDING_DAYS,
    ):
        if cost_bps_per_side < 0:
            raise ValueError("paper_cost_bps_per_side は0以上を指定してください。")
        if shares_per_trade <= 0:
            raise ValueError("paper_lot_size は1以上を指定してください。")
        if initial_capital <= 0:
            raise ValueError("paper_initial_capital は0より大きい値を指定してください。")
        if max_positions <= 0:
            raise ValueError("paper_max_positions は1以上を指定してください。")
        if max_holding_days <= 0:
            raise ValueError("paper_max_holding_days は1以上を指定してください。")
        self.path = path
        self.cost_bps_per_side = float(cost_bps_per_side)
        self.shares_per_trade = int(shares_per_trade)
        self.initial_capital = float(initial_capital)
        self.max_positions = int(max_positions)
        self.max_holding_days = int(max_holding_days)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS paper_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                name TEXT NOT NULL,
                signal_date TEXT NOT NULL,
                signal_close REAL NOT NULL,
                atr REAL NOT NULL,
                limit_price REAL NOT NULL,
                risk_per_share REAL NOT NULL,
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
            CREATE TABLE IF NOT EXISTS paper_portfolio_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_capital REAL NOT NULL,
                max_positions INTEGER NOT NULL,
                shares_per_trade INTEGER NOT NULL,
                cost_bps_per_side REAL NOT NULL,
                max_holding_days INTEGER NOT NULL DEFAULT 10,
                created_at TEXT NOT NULL
            );
            """
        )
        self._ensure_column("paper_trades", "selection_score", "REAL")
        self._ensure_column("paper_trades", "selection_features", "TEXT")
        self._ensure_column(
            "paper_portfolio_config", "max_holding_days", "INTEGER NOT NULL DEFAULT 10"
        )
        self.connection.execute(
            """
            INSERT OR IGNORE INTO paper_portfolio_config (
                id, initial_capital, max_positions, shares_per_trade,
                cost_bps_per_side, max_holding_days, created_at
            ) VALUES (1, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.initial_capital,
                self.max_positions,
                self.shares_per_trade,
                self.cost_bps_per_side,
                self.max_holding_days,
                self._now_iso(),
            ),
        )
        config = self.connection.execute(
            "SELECT * FROM paper_portfolio_config WHERE id=1"
        ).fetchone()
        if (
            not np.isclose(float(config["initial_capital"]), self.initial_capital)
            or int(config["max_positions"]) != self.max_positions
            or int(config["shares_per_trade"]) != self.shares_per_trade
            or int(config["max_holding_days"]) != self.max_holding_days
            or not np.isclose(
                float(config["cost_bps_per_side"]), self.cost_bps_per_side
            )
        ):
            self.connection.close()
            raise ValueError(
                "ペーパートレード台帳の設定と指定値が異なります。"
                "初期資金・最大保有数・株数・コストを変える場合は、別の --paper-db を指定してください。"
                "最大保有日数を変える場合も別台帳を指定してください。"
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

    def active_tickers(self) -> list:
        rows = self.connection.execute(
            "SELECT DISTINCT ticker FROM paper_trades WHERE status IN ('pending', 'open') ORDER BY ticker"
        ).fetchall()
        return [row["ticker"] for row in rows]

    def available_cash(self) -> float:
        """実現損益と保有中の買付代金から、現在の模擬余力を算出する。"""
        realized = self.connection.execute(
            "SELECT COALESCE(SUM(net_pnl_yen), 0) FROM paper_trades WHERE status='closed'"
        ).fetchone()[0]
        invested = self.connection.execute(
            """
            SELECT COALESCE(SUM(entry_price * shares * (1 + cost_bps_per_side / 10000.0)), 0)
            FROM paper_trades WHERE status='open'
            """
        ).fetchone()[0]
        return self.initial_capital + float(realized) - float(invested)

    def open_position_count(self) -> int:
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM paper_trades WHERE status='open'"
            ).fetchone()[0]
        )

    def process_ticker(
        self,
        ticker: str,
        df: pd.DataFrame,
        statuses: tuple = ("pending", "open"),
    ) -> int:
        """未処理の日足だけを使って保留注文と建玉を更新する。更新件数を返す。"""
        statuses = tuple(status for status in statuses if status in {"pending", "open"})
        if not statuses:
            return 0
        if df.empty:
            return 0
        latest_position = latest_completed_position(df)
        if latest_position is None:
            return 0
        completed_df = df.iloc[: latest_position + 1]
        placeholders = ",".join("?" for _ in statuses)
        rows = self.connection.execute(
            f"SELECT * FROM paper_trades WHERE ticker = ? AND status IN ({placeholders}) ORDER BY signal_date, id",
            (ticker, *statuses),
        ).fetchall()
        updates = 0

        for trade in rows:
            status = trade["status"]
            last_processed_date = trade["last_processed_date"]
            for bar_date, bar in completed_df.iterrows():
                date_key = trading_date_key(bar_date)
                if date_key <= last_processed_date:
                    continue

                now_iso = self._now_iso()
                if status == "pending":
                    entry_price = buy_limit_fill_price(bar, float(trade["limit_price"]))
                    if entry_price is None:
                        self.connection.execute(
                            "UPDATE paper_trades SET status='expired', last_processed_date=?, updated_at=? WHERE id=?",
                            (date_key, now_iso, trade["id"]),
                        )
                        updates += 1
                        break

                    if self.open_position_count() >= self.max_positions:
                        self.connection.execute(
                            "UPDATE paper_trades SET status='skipped_capacity', skip_reason=?, last_processed_date=?, updated_at=? WHERE id=?",
                            (
                                f"最大同時保有数{self.max_positions}件に到達",
                                date_key, now_iso, trade["id"],
                            ),
                        )
                        updates += 1
                        break
                    cost_rate = float(trade["cost_bps_per_side"]) / 10000
                    required_cash = entry_price * int(trade["shares"]) * (1 + cost_rate)
                    if required_cash > self.available_cash() + 1e-8:
                        self.connection.execute(
                            "UPDATE paper_trades SET status='skipped_insufficient_cash', skip_reason=?, last_processed_date=?, updated_at=? WHERE id=?",
                            (
                                f"必要資金{required_cash:,.0f}円に対し余力不足",
                                date_key, now_iso, trade["id"],
                            ),
                        )
                        updates += 1
                        break

                    exit_plan = build_exit_plan(
                        entry_price, float(trade["risk_per_share"])
                    )
                    if exit_plan is None:
                        self.connection.execute(
                            "UPDATE paper_trades SET status='invalid_fill', skip_reason=?, last_processed_date=?, updated_at=? WHERE id=?",
                            ("約定価格から計算した損切り価格が0以下", date_key, now_iso, trade["id"]),
                        )
                        updates += 1
                        break
                    stop_price = exit_plan["stop"]
                    target_price = exit_plan["target"]
                    exit_result = resolve_daily_exit(
                        bar,
                        stop_price,
                        target_price,
                        1,
                        max_holding_days=self.max_holding_days,
                    )
                    if exit_result is None:
                        self.connection.execute(
                            """
                            UPDATE paper_trades
                            SET status='open', entry_date=?, entry_price=?, stop_price=?, target_price=?,
                                holding_days=1, last_processed_date=?, updated_at=?
                            WHERE id=?
                            """,
                            (date_key, entry_price, stop_price, target_price, date_key, now_iso, trade["id"]),
                        )
                        status = "open"
                        trade = dict(trade)
                        trade.update(
                            {
                                "status": "open",
                                "entry_date": date_key,
                                "entry_price": entry_price,
                                "stop_price": stop_price,
                                "target_price": target_price,
                                "holding_days": 1,
                            }
                        )
                    else:
                        exit_price, exit_reason = exit_result
                        cost_rate = float(trade["cost_bps_per_side"]) / 10000
                        net_pnl = exit_price * (1 - cost_rate) - entry_price * (1 + cost_rate)
                        self.connection.execute(
                            """
                            UPDATE paper_trades
                            SET status='closed', entry_date=?, entry_price=?, stop_price=?, target_price=?,
                                exit_date=?, exit_price=?, exit_reason=?, net_return=?, net_pnl_per_share=?,
                                net_pnl_yen=?,
                                holding_days=1, last_processed_date=?, updated_at=?
                            WHERE id=?
                            """,
                            (
                                date_key, entry_price, stop_price, target_price, date_key, exit_price,
                                exit_reason, net_pnl / entry_price, net_pnl,
                                net_pnl * int(trade["shares"]), date_key, now_iso, trade["id"],
                            ),
                        )
                        status = "closed"
                        updates += 1
                        break
                    last_processed_date = date_key
                    updates += 1
                    continue

                next_holding_day = int(trade["holding_days"]) + 1
                exit_result = resolve_daily_exit(
                    bar,
                    float(trade["stop_price"]),
                    float(trade["target_price"]),
                    next_holding_day,
                    max_holding_days=self.max_holding_days,
                )
                if exit_result is None:
                    self.connection.execute(
                        "UPDATE paper_trades SET holding_days=?, last_processed_date=?, updated_at=? WHERE id=?",
                        (next_holding_day, date_key, now_iso, trade["id"]),
                    )
                    trade = dict(trade)
                    trade["holding_days"] = next_holding_day
                    last_processed_date = date_key
                    updates += 1
                    continue

                exit_price, exit_reason = exit_result
                entry_price = float(trade["entry_price"])
                cost_rate = float(trade["cost_bps_per_side"]) / 10000
                net_pnl = exit_price * (1 - cost_rate) - entry_price * (1 + cost_rate)
                self.connection.execute(
                    """
                    UPDATE paper_trades
                    SET status='closed', exit_date=?, exit_price=?, exit_reason=?, net_return=?,
                        net_pnl_per_share=?, net_pnl_yen=?, holding_days=?, last_processed_date=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        date_key, exit_price, exit_reason, net_pnl / entry_price, net_pnl,
                        net_pnl * int(trade["shares"]),
                        next_holding_day, date_key, now_iso, trade["id"],
                    ),
                )
                updates += 1
                break

        self.connection.commit()
        return updates

    def process_active_data(self, frames: dict) -> int:
        """全銘柄を日付順に処理し、決済後に pending を候補スコア順で判定する。"""
        # 移行前から残っている pending 注文も、保存済みのシグナル日足が取れれば
        # 同じ基準で採点し、初回だけ銘柄コード順に偏らないようにする。
        pending_rows = self.connection.execute(
            "SELECT id, ticker, signal_date, selection_score, selection_features "
            "FROM paper_trades WHERE status='pending'"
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
                "UPDATE paper_trades SET selection_score=?, selection_features=? WHERE id=?",
                (
                    metrics["score"],
                    json.dumps(metrics["features"], ensure_ascii=False),
                    trade["id"],
                ),
            )
            rescored = True
        if rescored:
            self.connection.commit()

        active_rows = self.connection.execute(
            """
            SELECT ticker, MIN(last_processed_date) AS first_unprocessed_after
            FROM paper_trades WHERE status IN ('pending', 'open') GROUP BY ticker
            """
        ).fetchall()
        completed_frames = {}
        daily_events = {}
        for active_row in active_rows:
            ticker = active_row["ticker"]
            df = frames.get(ticker)
            if df is None or df.empty:
                continue
            latest_position = latest_completed_position(df)
            if latest_position is None:
                continue
            completed_df = df.iloc[: latest_position + 1]
            completed_frames[ticker] = completed_df
            for position, bar_date in enumerate(completed_df.index):
                date_key = trading_date_key(bar_date)
                if date_key > active_row["first_unprocessed_after"]:
                    daily_events.setdefault(date_key, {})[ticker] = position

        updates = 0
        # 数日分のデータをまとめて処理する場合も、その日の決済をすべて反映してから
        # 翌日の指値を約定させ、資金と保有枠の判定に未来の状態を混ぜない。
        for date_key in sorted(daily_events):
            events = daily_events[date_key]
            for ticker in sorted(events):
                through_position = events[ticker]
                updates += self.process_ticker(
                    ticker,
                    completed_frames[ticker].iloc[: through_position + 1],
                    statuses=("open",),
                )

            score_rows = self.connection.execute(
                "SELECT ticker, MAX(selection_score) AS selection_score "
                "FROM paper_trades WHERE status='pending' GROUP BY ticker"
            ).fetchall()
            scores = {row["ticker"]: row["selection_score"] for row in score_rows}
            pending_tickers = sorted(
                events,
                key=lambda ticker: (
                    scores.get(ticker) is None,
                    -(scores.get(ticker) or 0.0),
                    ticker,
                ),
            )
            for ticker in pending_tickers:
                through_position = events[ticker]
                updates += self.process_ticker(
                    ticker,
                    completed_frames[ticker].iloc[: through_position + 1],
                    statuses=("pending",),
                )
        return updates

    def record_signal(
        self,
        ticker: str,
        name: str,
        signal_date,
        signal_close: float,
        atr: float,
        selection_metrics: Optional[dict] = None,
    ) -> bool:
        """当日の候補を指定株数の模擬注文として記録する。"""
        signal_date_key = trading_date_key(signal_date)
        plan = build_trade_plan(signal_close, atr)
        if plan is None:
            return False
        exists = self.connection.execute(
            "SELECT 1 FROM paper_trades WHERE ticker=? AND signal_date=?",
            (ticker, signal_date_key),
        ).fetchone()
        if exists:
            return False

        active = self.connection.execute(
            "SELECT 1 FROM paper_trades WHERE ticker=? AND status IN ('pending', 'open') LIMIT 1",
            (ticker,),
        ).fetchone()
        status = "skipped_active" if active else "pending"
        skip_reason = "同一銘柄の模擬注文または建玉が継続中" if active else None
        now_iso = self._now_iso()
        metrics = selection_metrics or {}
        selection_score = metrics.get("score")
        selection_features = metrics.get("features")
        self.connection.execute(
            """
            INSERT INTO paper_trades (
                ticker, name, signal_date, signal_close, atr, limit_price, risk_per_share,
                stop_price, target_price, cost_bps_per_side, shares, status, skip_reason,
                selection_score, selection_features,
                last_processed_date, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker, name, signal_date_key, float(signal_close), float(atr), float(plan["entry"]),
                float(plan["risk_per_share"]), float(plan["stop"]), float(plan["target"]),
                self.cost_bps_per_side, self.shares_per_trade, status, skip_reason,
                selection_score,
                json.dumps(selection_features, ensure_ascii=False) if selection_features is not None else None,
                signal_date_key, now_iso, now_iso,
            ),
        )
        self.connection.commit()
        return status == "pending"

    def print_summary(self) -> None:
        rows = self.connection.execute(
            "SELECT status, COUNT(*) AS count FROM paper_trades GROUP BY status ORDER BY status"
        ).fetchall()
        details = " / ".join(f"{row['status']}={row['count']}" for row in rows) or "記録なし"
        print(f"ペーパートレード台帳 ({self.path}): {details}")
        closed_rows = self.connection.execute(
            "SELECT net_return, net_pnl_yen FROM paper_trades "
            "WHERE status='closed' AND net_return IS NOT NULL"
        ).fetchall()
        if closed_rows:
            returns = np.asarray([row["net_return"] for row in closed_rows], dtype=float)
            realized_pnl_yen = sum(float(row["net_pnl_yen"] or 0.0) for row in closed_rows)
            wins = returns[returns > 0]
            losses = returns[returns < 0]
            profit_factor = wins.sum() / abs(losses.sum()) if losses.size else np.inf
            print(
                f"模擬完了取引: {len(returns)}件 | 勝率 {len(wins) / len(returns):.1%} | "
                f"平均損益率 {returns.mean():+.2%}/取引 | 実現損益合計 {realized_pnl_yen:+,.0f}円 | "
                f"PF {profit_factor:.2f}"
            )
        print(
            f"模擬資金: 初期 {self.initial_capital:,.0f}円 | 余力 {self.available_cash():,.0f}円 | "
            f"保有 {self.open_position_count()}/{self.max_positions}銘柄 | "
            f"最大保有期間 {self.max_holding_days}営業日"
        )

    def close(self) -> None:
        self.connection.close()


def update_active_paper_trades(
    paper_store: PaperTradeStore,
    verbose: bool = True,
    frames: Optional[dict] = None,
) -> None:
    """未決済・未約定の銘柄データを集め、日付順のペーパートレード更新を行う。"""
    if frames is None:
        frames = {}
        for ticker in paper_store.active_tickers():
            time.sleep(0.2)
            try:
                frames[ticker] = fetch_and_calculate_indicators(ticker, period="1y")
            except Exception as error:
                if verbose:
                    print(f"ペーパートレード更新失敗 [{ticker}]: {error}")
    paper_store.process_active_data(frames)


def summarize_backtest(
    label: str,
    trades: list,
    order_count: Optional[int],
    include_drawdown: bool = True,
) -> None:
    """完了取引の勝率・期待損益・PF・取引単位のドローダウンを表示する。"""
    if not trades:
        if order_count is None:
            print(f"{label}: 完了取引なし")
        else:
            print(f"{label}: 注文判定 {order_count}件、完了取引なし")
        return

    trades = sorted(trades, key=lambda trade: trade["entry_date"])
    returns = np.asarray([trade["net_return"] for trade in trades], dtype=float)
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    profit_factor = wins.sum() / abs(losses.sum()) if losses.size else np.inf
    order_text = f"注文判定 {order_count}件、" if order_count is not None else ""
    summary = (
        f"{label}: {order_text}完了取引 {len(trades)}件 | "
        f"勝率 {len(wins) / len(trades):.1%} | "
        f"平均損益 {returns.mean():+.2%}/取引 | PF {profit_factor:.2f}"
    )
    if include_drawdown:
        equity = np.cumprod(1 + returns)
        running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
        drawdowns = equity / running_peak - 1
        summary += f" | 取引順最大DD {drawdowns.min():.2%}"
    print(summary)


def run_backtest(tickers: list, period: str, cost_bps_per_side: float) -> None:
    """指定銘柄の日足で従来条件・厳格条件・緩和条件を比較する。"""
    if cost_bps_per_side < 0:
        raise ValueError("cost_bps_per_side は0以上を指定してください。")

    strategies = {
        "従来条件": "Buy_Signal_Baseline",
        "厳格な反転確認条件": "Buy_Signal_Strict",
        "緩和後シグナル": "Buy_Signal",
        "従来条件＋日経平均フィルター": "Buy_Signal_Baseline_Macro",
        "厳格条件＋日経平均フィルター": "Buy_Signal_Strict_Macro",
        "緩和条件＋日経平均フィルター": "Buy_Signal_Macro",
    }
    all_trades = {name: [] for name in strategies}
    total_orders = {name: 0 for name in strategies}
    print(
        f"バックテスト: 期間={period}, 片道コスト={cost_bps_per_side:.1f} bps, "
        f"損切り={STOP_ATR_MULTIPLIER:g} ATR, 利確={TAKE_PROFIT_R_MULTIPLE:g}R, "
        f"最大保有={MAX_HOLDING_DAYS}営業日"
    )
    print("勝率は片道コスト控除後の損益がプラスの取引割合です。")

    market_df = yf.Ticker("^N225").history(period=period, auto_adjust=True)
    if market_df.empty:
        raise ValueError("日経平均の履歴を取得できず、マクロ条件を比較できません。")
    market_sma25 = market_df["Close"].rolling(window=25).mean()
    market_uptrend = market_df["Close"] >= market_sma25

    for ticker_symbol in tickers:
        try:
            df = fetch_and_calculate_indicators(ticker_symbol, period=period)
            df["Macro_Uptrend"] = market_uptrend.reindex(
                df.index, method="ffill"
            ).fillna(False)
            df["Buy_Signal_Baseline_Macro"] = (
                df["Buy_Signal_Baseline"] & df["Macro_Uptrend"]
            )
            df["Buy_Signal_Strict_Macro"] = (
                df["Buy_Signal_Strict"] & df["Macro_Uptrend"]
            )
            df["Buy_Signal_Macro"] = df["Buy_Signal"] & df["Macro_Uptrend"]
            for strategy_name, signal_column in strategies.items():
                trades = []
                order_count = 0
                next_available_position = 0
                for signal_position, signal in enumerate(
                    df[signal_column].fillna(False)
                ):
                    if not signal or signal_position < next_available_position:
                        continue

                    result = simulate_signal_trade(
                        df, signal_position, cost_bps_per_side
                    )
                    if result["status"] in ("no_future_data", "invalid_plan"):
                        continue
                    order_count += 1
                    if result["status"] == "closed":
                        result["ticker"] = ticker_symbol
                        trades.append(result)
                        next_available_position = result["exit_position"] + 1

                label = f"{ticker_symbol} / {strategy_name}"
                summarize_backtest(label, trades, order_count)
                years = sorted({trade["entry_date"].year for trade in trades})
                for year in years:
                    year_trades = [
                        trade for trade in trades if trade["entry_date"].year == year
                    ]
                    summarize_backtest(
                        f"{label} {year}年", year_trades, None
                    )
                all_trades[strategy_name].extend(trades)
                total_orders[strategy_name] += order_count
        except Exception as error:
            print(f"{ticker_symbol}: データ取得または計算に失敗: {error}")

    for strategy_name in strategies:
        summarize_backtest(
            f"全銘柄（{strategy_name}・取引単位集計）",
            all_trades[strategy_name],
            total_orders[strategy_name],
            include_drawdown=False,
        )
    print(
        "注意: 現在指定した銘柄だけの結果です。上場廃止銘柄を含む当時の銘柄一覧、"
        "実際の注文板、銘柄区分ごとの正確な価格刻み、税金は反映していません。"
        "注文水準は『その他の銘柄』向けの粗い呼値に丸める近似です。"
    )


def run_portfolio_backtest(
    tickers: list,
    period: str,
    cost_bps_per_side: float,
    initial_capital: float,
    risk_per_trade: float,
    max_positions: int,
    lot_size: int,
    output_prefix: str,
) -> None:
    """資金・株数・同時保有上限を反映し、現行シグナルをポートフォリオで検証する。"""
    if cost_bps_per_side < 0:
        raise ValueError("cost_bps_per_side は0以上を指定してください。")
    if not np.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital は0より大きい数値を指定してください。")
    if not np.isfinite(risk_per_trade) or not 0 < risk_per_trade < 1:
        raise ValueError("risk_per_trade は0より大きく1未満（例: 0.005）を指定してください。")
    if max_positions <= 0:
        raise ValueError("max_positions は1以上を指定してください。")
    if lot_size <= 0:
        raise ValueError("lot_size は1以上を指定してください。")

    market_df = yf.Ticker("^N225").history(period=period, auto_adjust=True)
    if market_df.empty:
        raise ValueError("日経平均の履歴を取得できませんでした。")
    market_sma25 = market_df["Close"].rolling(25).mean()
    market_uptrend = market_df["Close"] >= market_sma25

    frames = {}
    for ticker in sorted(set(tickers)):
        try:
            df = fetch_and_calculate_indicators(ticker, period=period).sort_index()
            df["Macro_Uptrend"] = market_uptrend.reindex(df.index, method="ffill").fillna(False)
            # 過去時点のROEを取得できないため、バックテストではROE条件を適用しない。
            df["Portfolio_Signal"] = df["Buy_Signal"] & df["Macro_Uptrend"]
            frames[ticker] = df
        except Exception as error:
            print(f"{ticker}: データ取得または計算に失敗: {error}")

    if not frames:
        print("バックテスト可能な銘柄データがありませんでした。")
        return

    all_dates = sorted(set().union(*(set(df.index) for df in frames.values())))
    cash = float(initial_capital)
    cost_rate = cost_bps_per_side / 10000
    positions = {}
    pending_by_date = {}
    pending_tickers = set()
    last_marks = {}
    trade_records = []
    equity_records = []
    counts = {"signals": 0, "orders": 0, "filled": 0, "not_filled": 0, "risk_or_capacity": 0}

    print(
        f"ポートフォリオ検証: 期間={period}, 初期資金={initial_capital:,.0f}円, "
        f"1取引リスク={risk_per_trade:.2%}, 最大保有={max_positions}銘柄, "
        f"売買単位={lot_size}株, "
        f"片道コスト={cost_bps_per_side:.1f}bps"
    )
    print("現行テクニカル条件＋日経平均25日線フィルターを使用。ROEは過去時点データがないため除外します。")

    for date in all_dates:
        nav_at_open = cash + sum(
            position["shares"] * last_marks.get(ticker, position["entry_price"])
            for ticker, position in positions.items()
        )
        day_bars = {
            ticker: df.loc[date]
            for ticker, df in frames.items()
            if date in df.index
        }

        # まず既存建玉を処理する。日足で損切り・利確両方に触れた場合は損切り優先。
        for ticker in sorted(list(positions)):
            if ticker not in day_bars:
                continue
            position = positions[ticker]
            bar = day_bars[ticker]
            holding_day = position["holding_days"] + 1
            exit_result = resolve_daily_exit(
                bar, position["stop_price"], position["target_price"], holding_day
            )
            if exit_result is not None:
                exit_price, exit_reason = exit_result
                proceeds = position["shares"] * exit_price * (1 - cost_rate)
                cash += proceeds
                pnl = proceeds - position["entry_cash_cost"]
                trade_records.append(
                    {
                        "ticker": ticker,
                        "signal_date": position["signal_date"],
                        "entry_date": position["entry_date"],
                        "exit_date": trading_date_key(date),
                        "shares": position["shares"],
                        "entry_price": position["entry_price"],
                        "exit_price": exit_price,
                        "exit_reason": exit_reason,
                        "holding_days": holding_day,
                        "net_pnl_yen": pnl,
                        "net_return": pnl / (position["entry_price"] * position["shares"]),
                    }
                )
                del positions[ticker]
                last_marks.pop(ticker, None)
            else:
                position["holding_days"] = holding_day
                last_marks[ticker] = float(bar["Close"])

        # 1日だけ有効な指値注文を処理する。候補が同時に出た場合は銘柄コード順。
        todays_orders = pending_by_date.pop(date, [])
        for order in sorted(todays_orders, key=lambda item: item["ticker"]):
            ticker = order["ticker"]
            pending_tickers.discard(ticker)
            counts["orders"] += 1
            if ticker in positions or ticker not in day_bars:
                counts["risk_or_capacity"] += 1
                continue
            if len(positions) >= max_positions:
                counts["risk_or_capacity"] += 1
                continue

            bar = day_bars[ticker]
            limit_price = order["limit_price"]
            if bar["Open"] <= limit_price:
                entry_price = float(bar["Open"])
            elif bar["Low"] <= limit_price:
                entry_price = float(limit_price)
            else:
                counts["not_filled"] += 1
                continue

            risk_per_share = float(order["atr"]) * STOP_ATR_MULTIPLIER
            stop_price = entry_price - risk_per_share
            target_price = entry_price + risk_per_share * TAKE_PROFIT_R_MULTIPLE
            if stop_price <= 0:
                counts["risk_or_capacity"] += 1
                continue

            total_risk_limit = nav_at_open * risk_per_trade * max_positions
            current_open_risk = sum(
                position["risk_per_share"] * position["shares"]
                for position in positions.values()
            )
            allowed_risk = min(
                nav_at_open * risk_per_trade,
                max(0.0, total_risk_limit - current_open_risk),
            )
            risk_cost_per_share = risk_per_share + entry_price * cost_rate + stop_price * cost_rate
            shares_by_risk_raw = int(allowed_risk // risk_cost_per_share) if risk_cost_per_share > 0 else 0
            shares_by_cash_raw = int(cash // (entry_price * (1 + cost_rate))) if entry_price > 0 else 0
            shares_by_risk = (shares_by_risk_raw // lot_size) * lot_size
            shares_by_cash = (shares_by_cash_raw // lot_size) * lot_size
            shares = min(shares_by_risk, shares_by_cash)
            if shares <= 0:
                counts["risk_or_capacity"] += 1
                continue

            entry_cash_cost = shares * entry_price * (1 + cost_rate)
            cash -= entry_cash_cost
            counts["filled"] += 1
            position = {
                "signal_date": order["signal_date"],
                "entry_date": trading_date_key(date),
                "entry_price": entry_price,
                "entry_cash_cost": entry_cash_cost,
                "shares": shares,
                "risk_per_share": risk_per_share,
                "stop_price": stop_price,
                "target_price": target_price,
                "holding_days": 1,
            }

            # 約定日の高値・安値も決済判定に含める。
            exit_result = resolve_daily_exit(bar, stop_price, target_price, 1)
            if exit_result is not None:
                exit_price, exit_reason = exit_result
                proceeds = shares * exit_price * (1 - cost_rate)
                cash += proceeds
                pnl = proceeds - entry_cash_cost
                trade_records.append(
                    {
                        "ticker": ticker,
                        "signal_date": order["signal_date"],
                        "entry_date": trading_date_key(date),
                        "exit_date": trading_date_key(date),
                        "shares": shares,
                        "entry_price": entry_price,
                        "exit_price": exit_price,
                        "exit_reason": exit_reason,
                        "holding_days": 1,
                        "net_pnl_yen": pnl,
                        "net_return": pnl / (entry_price * shares),
                    }
                )
            else:
                positions[ticker] = position
                last_marks[ticker] = float(bar["Close"])

        # 終値時点の純資産を記録する。
        for ticker in list(positions):
            if ticker in day_bars:
                last_marks[ticker] = float(day_bars[ticker]["Close"])
        equity = cash + sum(
            position["shares"] * last_marks.get(ticker, position["entry_price"])
            for ticker, position in positions.items()
        )
        equity_records.append({"date": date, "equity": equity, "cash": cash, "open_positions": len(positions)})

        # 当日確定したシグナルは翌営業日のみ有効な指値として登録。
        for ticker, df in frames.items():
            if ticker in positions or ticker in pending_tickers or date not in df.index:
                continue
            row = df.loc[date]
            if not bool(row["Portfolio_Signal"]) or not np.isfinite(row["ATR14"]):
                continue
            signal_position = df.index.get_loc(date)
            next_position = signal_position + 1
            if next_position >= len(df):
                continue
            plan = build_trade_plan(float(row["Close"]), float(row["ATR14"]))
            if plan is None:
                continue
            due_date = df.index[next_position]
            pending_by_date.setdefault(due_date, []).append(
                {
                    "ticker": ticker,
                    "signal_date": trading_date_key(date),
                    "limit_price": float(plan["entry"]),
                    "atr": float(row["ATR14"]),
                }
            )
            pending_tickers.add(ticker)
            counts["signals"] += 1

    equity_df = pd.DataFrame(equity_records).set_index("date")
    if not equity_df.empty:
        starting_point = pd.DataFrame(
            [{"equity": initial_capital, "cash": initial_capital, "open_positions": 0}],
            index=[equity_df.index[0] - pd.Timedelta(days=1)],
        )
        equity_df = pd.concat([starting_point, equity_df]).sort_index()
        daily_returns = equity_df["equity"].pct_change().dropna()
        peaks = equity_df["equity"].cummax()
        max_drawdown = (equity_df["equity"] / peaks - 1).min()
        volatility = daily_returns.std(ddof=1)
        sharpe = (daily_returns.mean() / volatility * np.sqrt(252)) if volatility and np.isfinite(volatility) else np.nan
        final_equity = float(equity_df["equity"].iloc[-1])
        elapsed_days = max(1, (pd.Timestamp(equity_df.index[-1]) - pd.Timestamp(equity_df.index[0])).days)
        cagr = (final_equity / initial_capital) ** (365.25 / elapsed_days) - 1 if final_equity > 0 else -1.0
        print(
            f"期間損益={final_equity - initial_capital:+,.0f}円 ({final_equity / initial_capital - 1:+.2%}) | "
            f"CAGR={cagr:+.2%} | 最大DD={max_drawdown:.2%} | Sharpe={sharpe:.2f} | "
            f"期末現金={cash:,.0f}円 | 未決済={len(positions)}銘柄"
        )

    trades_df = pd.DataFrame(trade_records)
    if not trades_df.empty:
        returns = trades_df["net_return"].to_numpy(dtype=float)
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        pf = wins.sum() / abs(losses.sum()) if losses.size else np.inf
        print(
            f"完了取引={len(trades_df)}件 | 勝率={len(wins) / len(trades_df):.1%} | "
            f"平均損益={returns.mean():+.2%}/取引 | PF={pf:.2f} | "
            f"実現損益={trades_df['net_pnl_yen'].sum():+,.0f}円"
        )
    else:
        print("完了取引はありませんでした。")
    fill_rate = counts["filled"] / counts["orders"] if counts["orders"] else 0.0
    print(
        f"候補シグナル={counts['signals']}件 | 注文判定={counts['orders']}件 | "
        f"約定={counts['filled']}件 ({fill_rate:.1%}) | 未約定={counts['not_filled']}件 | "
        f"資金・保有上限による見送り={counts['risk_or_capacity']}件"
    )

    if output_prefix:
        equity_path = f"{output_prefix}_equity.csv"
        trades_path = f"{output_prefix}_trades.csv"
        equity_df.to_csv(equity_path, index_label="date")
        trades_df.to_csv(trades_path, index=False)
        print(f"資金曲線: {equity_path}\n取引一覧: {trades_path}")
    print(
        "注意: 現在指定した銘柄の履歴で、上場廃止銘柄を含む当時の全銘柄、"
        "実際の注文板・銘柄区分ごとの正確な価格刻み・税金・配当金は再現していません。"
        "注文水準は『その他の銘柄』向けの粗い呼値に丸める近似で、約定順は日足OHLCによります。"
    )


def run_screening(
    verbose: bool = True,
    paper_store: Optional[PaperTradeStore] = None,
    universe: Optional[list[tuple[str, str]]] = None,
    frames: Optional[dict] = None,
    additional_paper_stores: Optional[list[PaperTradeStore]] = None,
    gemini_paper_store: Optional[PaperTradeStore] = None,
    gemini_batch_coordinator=None,
):
    """JPX上場銘柄一覧を使い、全銘柄に対して2段階スクリーニングを実行する"""
    universe = universe if universe is not None else fetch_jpx_stock_universe(verbose=verbose)
    tickers = [ticker for ticker, _ in universe]
    names = [name for _, name in universe]

    if verbose:
        print(f"スクリーニング対象銘柄数: {len(tickers)}件")
    
    buy_candidates = []
    gemini_candidates = []
    index = 0
    error_count = 0 # 隠れていたエラーを数えるための変数

    if verbose:
        print("株価データの取得と条件判定を開始します（数分かかります）...")
    paper_stores = []
    for store in [paper_store, *(additional_paper_stores or [])]:
        if store is not None and store not in paper_stores:
            paper_stores.append(store)
    update_stores = list(paper_stores)
    if gemini_paper_store is not None and gemini_paper_store not in update_stores:
        update_stores.append(gemini_paper_store)
    for store in update_stores:
        update_active_paper_trades(store, verbose=verbose, frames=frames)
    for t, name in zip(tickers, names):
        if frames is None:
            # 単体実行時はYahoo Financeからのアクセス遮断（429エラー等）を避ける。
            time.sleep(0.2)
        
        try:
            index += 1
            # 第1段階：テクニカル指標の計算とシグナル判定
            df = frames.get(t) if frames is not None else fetch_and_calculate_indicators(t, period="1y")
            if df is None or df.empty:
                continue
            latest_position = latest_completed_position(df)
            if latest_position is None:
                continue
            completed_df = df.iloc[: latest_position + 1]
            latest = completed_df.iloc[-1]

            if latest["Buy_Signal"]:
                # 指値・損切り・利確の価格はシグナル日終値を基準にした参考値
                trade_plan = build_trade_plan(latest["Close"], latest["ATR14"])
                if trade_plan is None:
                    continue

                # ==========================================
                # 第2段階：ファンダメンタルズ（ROE）の追加テスト
                # ==========================================
                if frames is not None:
                    # 共有取得時も候補ごとの企業情報照会を連続させない。
                    time.sleep(0.2)
                ticker_obj = yf.Ticker(t)
                info = ticker_obj.info
                roe = info.get('returnOnEquity', None)
                
                # ROEデータが存在し、かつ明らかな赤字・低効率（例: 3%未満）の場合のみ除外
                # ※日本株はyfinance側でデータが欠損しているケース（None）が多いため、Noneは通す安全設計
                if roe is not None and roe < 0.03:
                    continue
                # ==========================================

                selection_metrics = build_selection_metrics(
                    float(latest["Close_Location"]),
                    float(latest["SMA25"]),
                    float(latest["SMA75"]),
                    float(latest["Turnover_Median20"]),
                )
                for store in paper_stores:
                    store.record_signal(
                        t,
                        name,
                        completed_df.index[-1],
                        float(latest["Close"]),
                        float(latest["ATR14"]),
                        selection_metrics=selection_metrics,
                    )

                # 独立Gemini台帳には、通常候補と同じ判定を通過した候補だけを渡す。
                kairi = ((latest["Close"] - latest["SMA25"]) / latest["SMA25"]) * 100
                gemini_candidates.append(
                    {
                        "ticker": t,
                        "name": name,
                        "signal_date": completed_df.index[-1],
                        "signal_close": float(latest["Close"]),
                        "atr": float(latest["ATR14"]),
                        "plan": trade_plan,
                        "rsi": float(latest["RSI14"]),
                        "rsi_previous": float(completed_df.iloc[-2]["RSI14"])
                        if len(completed_df) >= 2
                        else None,
                        "close_vs_sma25_pct": float(kairi),
                        "turnover_median20_yen": float(latest["Turnover_Median20"]),
                        "roe": float(roe) if roe is not None else None,
                        "selection_metrics": selection_metrics,
                    }
                )

                # 25日線からの乖離率を計算
                kairi = ((latest["Close"] - latest["SMA25"]) / latest["SMA25"]) * 100
                
                # 表示用のROE文字列（データがない場合は「データなし」としてAIにも伝える）
                roe_str = f"{roe*100:.1f}%" if roe is not None else "データなし"
                
                # AI判定用のテキストデータとしてリストに格納
                buy_candidates.append(
                    f"・{name} ({t}) : 現在値 {latest['Close']:.1f}円 | "
                    f"翌営業日参考指値（当日限り） {trade_plan['entry']:,.0f}円 | "
                    f"損切り目安 {trade_plan['stop']:,.0f}円 | "
                    f"利確目安 {trade_plan['target']:,.0f}円 | "
                    f"手仕舞い: 損切り・利確の先着、未到達なら{MAX_HOLDING_DAYS}営業日目の終値 | "
                    f"ATR{ATR_PERIOD} {latest['ATR14']:.2f}円 | "
                    f"25日線乖離 {kairi:+.2f}% | RSI {latest['RSI14']:.1f} | "
                    f"20日中央値売買代金 {latest['Turnover_Median20'] / 100_000_000:.2f}億円/日 | "
                    f"ROE {roe_str}"
                )
        except Exception as e:
            # データ取得エラーや上場廃止の場合、最初のエラー5件だけをログに出力して原因を可視化する
            error_count += 1
            if verbose and error_count <= 5:
                print(f"⚠️ [{t}] データ取得エラー詳細: {e}")
            continue
        
        # 進捗状況の出力
        if verbose and index % 500 == 0:
            print(f"...{index}件 処理完了...")

    if verbose and error_count > 0:
        print(f"\n※通信ブロック等により、合計 {error_count} 件の銘柄がデータ取得に失敗しスキップされました。")

    if gemini_paper_store is not None:
        approved, rejected, errors, api_calls = filter_candidates_into_ledger(
            "RSI回復・押し目",
            gemini_candidates,
            gemini_paper_store.connection,
            lambda candidate: gemini_paper_store.record_signal(
                candidate["ticker"],
                candidate["name"],
                candidate["signal_date"],
                candidate["signal_close"],
                candidate["atr"],
                selection_metrics=candidate.get("selection_metrics"),
            ),
            batch_coordinator=gemini_batch_coordinator,
        )
        if gemini_batch_coordinator is not None:
            print(f"RSI Gemini比較: 共通候補={len(gemini_candidates)}件 / 一括判定キューに登録")
        else:
            print(
                "RSI Gemini比較: "
                f"共通候補={len(gemini_candidates)}件 / Gemini採用={approved}件 / "
                f"Gemini見送り={rejected}件 / 判定エラー={errors}件 / API呼出={api_calls}回"
            )

    if not buy_candidates:
        return "本日のスクリーニング条件に一致する銘柄はありませんでした。"
    
    report_text = "【本日のRSI回復・押し目候補銘柄】\n" + "\n".join(buy_candidates)
    return report_text

# ==========================================
# 4. AI判定機能（Gemini API連携 - メンター仕様）
# ==========================================
def get_ai_judgment(screening_text):
    """2段階スクリーニングを通過した銘柄を、AIがリスク管理の観点から最終ランク付けし、解説を行う"""
    print("\nGemini APIへ相場分析と銘柄評価を依頼中...")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return "【エラー】GEMINI_API_KEYが設定されていないため、AI判定を実行できません。"
    client = genai.Client(api_key=api_key)
    
    # AIに与えるメンターとしてのペルソナと解説指示
    system_instruction = """
    # 役割
    あなたは、定められたスクリーニング条件を通過した候補銘柄から「参考ランキング」を作成し、相場のインサイトを持たないユーザーを育成する専属のクオンツ・メンター（指導者）です。
    未来の株価予測は一切行わず、与えられた客観的な数値とリスク管理の原則のみに基づいて論理的に判断を下し、なぜその判断に至ったのかを相場初心者にも学びになるように解説してください。入力に含まれる参考指値・損切り目安・利確目安は再計算や変更をせず、そのまま示してください。これらは未検証の参考値であり、約定や利益を保証しません。

    # 入力
    Pythonスクリプトが出力した【本日のRSI回復・押し目候補銘柄】のテキストデータ。

    # 評価基準（以下の順で審査すること）
    1. 流動性テスト（最重要）： Python側で20日中央値売買代金に基づき候補抽出済み。株数の閾値を独自に追加せず、入力の売買代金をそのまま評価に使う。
    2. RSI回復・過熱テスト： 候補はRSI40以上55未満かつ前日より上昇中。55に近いほど過熱リスクが高く、低すぎる場合は反転が続くか慎重に評価する。
    3. 安全距離テスト： 25日線乖離率が低い（より支持線に近い）銘柄を高く評価する。
    4. ファンダメンタルズテスト： ROEがより高い（稼ぐ力が強い）銘柄を最終的に高く評価する。

    # 出力形式
    前置きや挨拶は一切省き、以下のフォーマットで出力してください。

    【🏆 本日の大本命（第1位）】
    ・銘柄名：
    ・翌営業日の参考指値／損切り目安／利確目安／手仕舞いルール：
    ・メンターからの解説：（なぜこの銘柄が現在の状況で優位性を持つのか、テクニカル指標の読み方やリスク管理の観点から論理的に解説してください。3〜4行程度で具体的に。）

    【🥈 次点（第2位）】
    ・銘柄名：
    ・翌営業日の参考指値／損切り目安／利確目安／手仕舞いルール：
    ・メンターからの解説：（大本命に及ばなかった理由と、この銘柄ならではの強みを簡潔に解説してください。）

    【⚠️ リスク判定（見送り推奨）】
    ・銘柄名とその理由：（例：出来高が14万株しかなく、流動性リスクがあるため等。なぜその数値だと危険なのか、教訓となる一言を添えること。※もし危険な銘柄が1つも存在しない場合でも、この項目を勝手に消さず、「本日は見送りを推奨する危険な銘柄はありませんでした。」と必ず記載してください。）
    """
    prompt = f"{system_instruction}\n\n{screening_text}"
    
    # 503エラー対策：最大3回（60秒間隔）リトライする
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            # 安定稼働と速度を重視し、最新のgemini-3.5-flashを採用
            response = client.models.generate_content(model='gemini-3.5-flash', contents=prompt)
            return response.text
        except Exception as e:
            print(f"Gemini API通信エラー (試行 {attempt}/{max_retries}): {e}")
            if attempt < max_retries:
                print("サーバー混雑のため60秒待機して再試行します...")
                time.sleep(60)
            else:
                # リトライしてもダメだった場合は、プログラムを強制終了させず、エラー文字列を返してLINEに通知させる
                return f"【エラー】Gemini APIサーバーの混雑により、AI判定に失敗しました。\n詳細: {e}"

# ==========================================
# 5. LINE通知機能
# ==========================================
def send_line_message(text, verbose: bool = True):
    """指定されたテキストメッセージをLINE Messaging API経由で送信する"""
    # 環境変数からLINEの認証情報を取得
    line_token = os.environ.get("LINE_CHANNEL_ACCESS_TOKEN")
    line_user_id = os.environ.get("LINE_USER_ID")
    
    # トークンが設定されていない場合（ローカルテスト時など）はスキップ
    if not line_token or not line_user_id:
        if verbose:
            print("LINEの連携設定がないため、通知はスキップします。")
        return
        
    # LINE Messaging APIのエンドポイント (プッシュメッセージ)
    url = "https://api.line.me/v2/bot/message/push"
    
    # リクエストヘッダー（認証情報とデータ形式の指定）
    headers = {
        "Authorization": f"Bearer {line_token}",
        "Content-Type": "application/json"
    }
    
    # 送信するデータのペイロード（送信先とメッセージ内容）
    data = {
        "to": line_user_id,
        "messages": [{"type": "text", "text": text}]
    }
    
    try:
        # POSTリクエストでLINEサーバーに送信
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status() # エラーがあれば例外を発生させる
        if verbose:
            print("LINEへの通知を完了しました。")
    except Exception as e:
        if verbose:
            print(f"LINE通知エラー: {e}")

# ==========================================
# 6. メイン実行ブロック
# ==========================================
def run_daily_screening(
    use_gemini: bool = True,
    paper_trading: bool = False,
    paper_db_path: str = DEFAULT_PAPER_DB,
    paper_cost_bps_per_side: float = 5.0,
    paper_lot_size: int = DEFAULT_PAPER_LOT_SIZE,
    paper_initial_capital: float = DEFAULT_PAPER_INITIAL_CAPITAL,
    paper_max_positions: int = DEFAULT_PAPER_MAX_POSITIONS,
) -> None:
    print("--- 自動トレードシステム起動 ---")
    if not use_gemini:
        print("Gemini APIを使わず、候補一覧のみ出力します。")
    if paper_trading:
        print(
            f"ペーパートレード記録を有効化します（実注文なし、1候補{paper_lot_size}株、"
            f"初期資金{paper_initial_capital:,.0f}円、最大{paper_max_positions}銘柄保有）: "
            f"{paper_db_path}"
        )

    if use_gemini and not os.environ.get("GEMINI_API_KEY"):
        error_msg = "エラー: APIキーが設定されていません。.envファイルを確認してください。"
        print(error_msg)
        send_line_message(error_msg)
        return

    paper_store = None
    
    try:
        if paper_trading:
            paper_store = PaperTradeStore(
                paper_db_path,
                paper_cost_bps_per_side,
                paper_lot_size,
                paper_initial_capital,
                paper_max_positions,
            )

        # ① まず全体のマクロ環境（日経平均）をチェック
        is_good_trend, macro_msg = check_macro_environment()
        print("\n" + macro_msg + "\n")
        
        # ② 日経平均が25日線を下回る、または判定不能なら新規買い候補を出さない
        if is_good_trend:
            screening_result = run_screening(paper_store=paper_store)
        else:
            screening_result = "マクロ条件により、本日の新規買い候補は見送りました。"
            # 新規候補は停止しても、台帳にある注文・建玉の仮想決済は継続する。
            if paper_store is not None:
                update_active_paper_trades(paper_store)

        if not use_gemini:
            print(screening_result)
            send_line_message(screening_result, verbose=False)
            return

        print("\n" + "="*40)
        print(screening_result)
        print("="*40 + "\n")
        
        # ③ 候補銘柄が存在した場合のみ、Gemini APIに送信して最終判定を実施
        if is_good_trend and "ありませんでした" not in screening_result:
            
            # AIによる最終評価を取得（通信エラー時はエラーメッセージが文字列として返ってくる）
            final_answer = get_ai_judgment(screening_result)
            
            print("====== AIの銘柄評価とアドバイス ======")
            print(final_answer)
            
            # AI評価に日経平均のステータス（警告含む）を添えてLINEに送信
            send_line_message(f"【マクロ環境】\n{macro_msg}\n\n【本日のAIトレード判定】\n\n{final_answer}")
        else:
            print("マクロ条件またはスクリーニング条件により、AI判定はスキップします。")
            
            send_line_message(f"【マクロ環境】\n{macro_msg}\n\n{screening_result}")
            
    except Exception as e:
        # スクリーニング中の通信エラーや、予期せぬプログラムの停止をすべてキャッチしてLINEに通知
        error_msg = f"【システムエラー発生】\n自動トレードの実行中に予期せぬエラーが発生し、処理を中断しました。\n\n詳細: {e}"
        print(error_msg)
        
        # 関数が定義されていればLINEへ送信
        if 'send_line_message' in globals():
            send_line_message(error_msg)
    finally:
        if paper_store is not None:
            paper_store.print_summary()
            paper_store.close()


def parse_boolean(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError("true または false を指定してください。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="日本株スクリーニングと日足バックテスト")
    parser.add_argument(
        "--backtest",
        nargs="+",
        metavar="TICKER",
        help="例: --backtest 7203.T 8306.T （指定銘柄の日足でバックテスト）",
    )
    parser.add_argument(
        "--portfolio-backtest",
        nargs="+",
        metavar="TICKER",
        help="初期資金・リスク割合・同時保有数を反映してポートフォリオ検証",
    )
    parser.add_argument(
        "--period",
        default="5y",
        help="バックテストの取得期間（yfinance形式。既定: 5y）",
    )
    parser.add_argument(
        "--cost-bps-per-side",
        type=float,
        default=0.0,
        help="片道あたりの手数料・滑り合計（bps）。実運用に合わせて指定",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=10_000_000,
        help="ポートフォリオ検証の初期資金（円。既定: 1000万円）",
    )
    parser.add_argument(
        "--risk-per-trade",
        type=float,
        default=0.005,
        help="1取引あたりの初期資金に対する損失予算比率（既定: 0.005=0.5%%）",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=5,
        help="ポートフォリオ検証の最大同時保有銘柄数（既定: 5）",
    )
    parser.add_argument(
        "--lot-size",
        type=int,
        default=100,
        help="ポートフォリオ検証の売買単位株数（国内株既定: 100）",
    )
    parser.add_argument(
        "--portfolio-output",
        default="portfolio_backtest",
        help="資金曲線・取引CSVの出力ファイル名の共通接頭辞",
    )
    parser.add_argument(
        "--use-gemini",
        nargs="?",
        const=True,
        default=True,
        type=parse_boolean,
        metavar="true|false",
        help="Gemini APIによる評価を使うか（既定: true。falseなら候補一覧だけ出力）",
    )
    parser.add_argument(
        "--paper-trading",
        action="store_true",
        help="実注文を出さず、翌日指値の模擬約定・損切り・利確をSQLiteに記録",
    )
    parser.add_argument(
        "--paper-db",
        default=DEFAULT_PAPER_DB,
        help=f"ペーパートレードSQLiteファイル（既定: {DEFAULT_PAPER_DB}）",
    )
    parser.add_argument(
        "--paper-cost-bps-per-side",
        type=float,
        default=5.0,
        help="ペーパートレードの片道コスト仮定（bps。既定: 5）",
    )
    parser.add_argument(
        "--paper-lot-size",
        type=int,
        default=DEFAULT_PAPER_LOT_SIZE,
        help="ペーパートレードの1候補あたり株数（既定: 100）",
    )
    parser.add_argument(
        "--paper-initial-capital",
        type=float,
        default=DEFAULT_PAPER_INITIAL_CAPITAL,
        help="ペーパートレードの初期資金（円。既定: 1000万円）",
    )
    parser.add_argument(
        "--paper-max-positions",
        type=int,
        default=DEFAULT_PAPER_MAX_POSITIONS,
        help="ペーパートレードの最大同時保有銘柄数（既定: 5）",
    )
    args = parser.parse_args()

    if args.backtest and args.portfolio_backtest:
        parser.error("--backtest と --portfolio-backtest は同時に指定できません。")
    if (args.backtest or args.portfolio_backtest) and args.paper_trading:
        parser.error("バックテストと --paper-trading は別々に実行してください。")

    if args.portfolio_backtest:
        run_portfolio_backtest(
            args.portfolio_backtest,
            args.period,
            args.cost_bps_per_side,
            args.initial_capital,
            args.risk_per_trade,
            args.max_positions,
            args.lot_size,
            args.portfolio_output,
        )
    elif args.backtest:
        run_backtest(args.backtest, args.period, args.cost_bps_per_side)
    else:
        run_daily_screening(
            args.use_gemini,
            args.paper_trading,
            args.paper_db,
            args.paper_cost_bps_per_side,
            args.paper_lot_size,
            args.paper_initial_capital,
            args.paper_max_positions,
        )
