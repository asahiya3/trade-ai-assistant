"""共有日足データで既存戦略とギャップ耐性候補を実行する入口。"""

import argparse
import re
from typing import Optional

from candlestick_trading import (
    DEFAULT_CANDLESTICK_COMPARE_PAPER_DB,
    DEFAULT_CANDLESTICK_GEMINI_PAPER_DB,
    DEFAULT_CANDLESTICK_PAPER_DB,
    DEFAULT_CANDLESTICK_SHADOW_PAPER_DB,
    DEFAULT_CANDLESTICK_SHADOW_GEMINI_PAPER_DB,
    SHADOW_MAX_ATR_RATIO,
    SHADOW_MAX_CLOSE_ABOVE_SMA25_PCT,
    CandlestickGeminiPaperLedger,
    CandlestickPaperLedger,
    run_screening as run_candlestick_screening,
)
from range_trading import (
    DEFAULT_COST_BPS_PER_SIDE,
    DEFAULT_RANGE_CONSERVATIVE_PAPER_DB,
    DEFAULT_RANGE_GEMINI_PAPER_DB,
    DEFAULT_RANGE_LEGACY_COMPARISON_PAPER_DB,
    DEFAULT_RANGE_PAPER_DB,
    RangePaperLedger,
    run_screening as run_range_screening,
    update_active_paper_trades as update_range_paper_trades,
)
from trading import (
    DEFAULT_RSI_GEMINI_PAPER_DB,
    DEFAULT_PAPER_DB,
    DEFAULT_PAPER_INITIAL_CAPITAL,
    DEFAULT_PAPER_LOT_SIZE,
    DEFAULT_PAPER_MAX_POSITIONS,
    MAX_HOLDING_DAYS,
    DEFAULT_RSI_TIME_EXIT_DAYS,
    DEFAULT_RSI_TIME_EXIT_PAPER_DB,
    PaperTradeStore,
    check_macro_environment,
    fetch_and_calculate_indicators,
    run_screening as run_rsi_screening,
    send_line_message,
    update_active_paper_trades as update_rsi_paper_trades,
)
from trading_common import (
    DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    fetch_adjusted_daily_bars,
    fetch_jpx_stock_universe,
    get_price_cache_stats,
    latest_completed_position,
    reset_price_cache_stats,
)
from gap_stress_paper import (
    DEFAULT_GAP_STRESS_GEMINI_PAPER_DB,
    DEFAULT_GAP_STRESS_PAPER_DB,
    GapStressPaperLedger,
    _recovery_gap_scores,
    screen_gap_stress_candidates,
)
from gemini_paper_filter import GeminiBatchCoordinator, filter_candidates_into_ledger
from trend_follow_paper import (
    DEFAULT_HYBRID_GEMINI_PAPER_DB,
    DEFAULT_HYBRID_PAPER_DB,
    TrendFollowHybridPaperLedger,
)


def _unique_tickers(universe: list[tuple[str, str]]) -> list[str]:
    return list(dict.fromkeys(ticker for ticker, _ in universe))


def _candidate_lines(report: str, heading: str) -> list[str]:
    """指定した見出し配下の候補行だけを取り出す。"""
    lines = report.splitlines()
    try:
        start = lines.index(heading) + 1
    except ValueError:
        return []

    candidates = []
    for line in lines[start:]:
        if line.startswith("【"):
            break
        if line.startswith("・") and "(" in line and ")" in line:
            candidates.append(line)
    return candidates


def _candidate_liquidity(line: str) -> float:
    """候補行に記載された20日中央値売買代金（億円/日）を返す。"""
    match = re.search(r"20日中央値売買代金\s+([\d,.]+)億円/日", line)
    if not match:
        return 0.0
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return 0.0


def _ticker_from_candidate(line: str) -> str:
    match = re.search(r"\(([^)]+)\)", line)
    return match.group(1) if match else line


def _rank_by_liquidity(lines: list[str]) -> list[str]:
    """売買代金の大きい候補から通知する（勝率の順位付けではない）。"""
    return sorted(lines, key=lambda line: (-_candidate_liquidity(line), _ticker_from_candidate(line)))


def _count_section_candidates(report: str, heading: str) -> int:
    return len(_candidate_lines(report, heading))


def build_line_notification(
    rsi_report: str,
    range_report: str,
    candlestick_report: str,
    max_candidates_per_strategy: int = 3,
    gap_stress_report: str = "",
    hybrid_report: str = "",
) -> str:
    """候補総数と各戦略の流動性上位候補をまとめたLINE通知を作る。"""
    strategies = [
        ("RSI回復・押し目", rsi_report, "【本日のRSI回復・押し目候補銘柄】"),
        ("レンジ下限・反発", range_report, "【本日のレンジ下限・反発候補銘柄】"),
        ("ローソク足", candlestick_report, "【本日のローソク足買い候補】"),
    ]
    if hybrid_report:
        strategies.append(("押し目＋順張り（別台帳）", hybrid_report, "【本日の押し目＋順張り候補銘柄】"))
    sections = ["【本日のスクリーニング結果】"]
    for label, report, heading in strategies:
        candidates = _candidate_lines(report, heading)
        sections.append(f"\n【{label}】候補 {len(candidates)}件")
        if not candidates:
            if "マクロ条件により" in report:
                sections.append("日経平均の条件により新規買いを見送り")
            else:
                sections.append("候補なし")
            continue
        ranked = _rank_by_liquidity(candidates)
        shown = ranked[:max_candidates_per_strategy]
        sections.append(
            f"売買代金上位{len(shown)}件（勝率ランキングではありません）"
        )
        sections.extend(shown)
        if len(candidates) > len(shown):
            sections.append(f"ほか{len(candidates) - len(shown)}件はGitHub Actionsログを確認してください。")

    bearish_heading = "【弱気パターン・新規買い見送り候補】"
    bearish_count = _count_section_candidates(candlestick_report, bearish_heading)
    if bearish_count:
        sections.append(f"\nローソク足の弱気パターン警告: {bearish_count}銘柄（詳細はActionsログ）")
    sections.append(
        "\n参考情報です。掲載候補の売買代金は順位付けに使っていますが、"
        "勝率や利益を保証するものではありません。"
    )
    if gap_stress_report:
        sections.extend(["", gap_stress_report])
    return "\n".join(sections)


def run_daily(
    *,
    tickers: Optional[list[str]] = None,
    period: str = "2y",
    max_tickers: Optional[int] = None,
    min_median_turnover_yen: float = DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
    paper_trading: bool = False,
    rsi_paper_db: str = DEFAULT_PAPER_DB,
    rsi_time_exit_paper_db: str = DEFAULT_RSI_TIME_EXIT_PAPER_DB,
    rsi_time_exit_days: int = DEFAULT_RSI_TIME_EXIT_DAYS,
    rsi_gemini_paper_db: str = DEFAULT_RSI_GEMINI_PAPER_DB,
    range_paper_db: str = DEFAULT_RANGE_PAPER_DB,
    range_legacy_comparison_paper_db: str = DEFAULT_RANGE_LEGACY_COMPARISON_PAPER_DB,
    range_conservative_paper_db: str = DEFAULT_RANGE_CONSERVATIVE_PAPER_DB,
    range_gemini_paper_db: str = DEFAULT_RANGE_GEMINI_PAPER_DB,
    candlestick_paper_db: str = DEFAULT_CANDLESTICK_PAPER_DB,
    candlestick_shadow_paper_db: str = DEFAULT_CANDLESTICK_SHADOW_PAPER_DB,
    candlestick_compare_paper_db: str = DEFAULT_CANDLESTICK_COMPARE_PAPER_DB,
    candlestick_gemini_paper_db: str = DEFAULT_CANDLESTICK_GEMINI_PAPER_DB,
    candlestick_shadow_gemini_paper_db: str = DEFAULT_CANDLESTICK_SHADOW_GEMINI_PAPER_DB,
    gap_stress_paper_db: str = DEFAULT_GAP_STRESS_PAPER_DB,
    gap_stress_gemini_paper_db: str = DEFAULT_GAP_STRESS_GEMINI_PAPER_DB,
    hybrid_paper_db: str = DEFAULT_HYBRID_PAPER_DB,
    hybrid_gemini_paper_db: str = DEFAULT_HYBRID_GEMINI_PAPER_DB,
    paper_cost_bps_per_side: float = DEFAULT_COST_BPS_PER_SIDE,
    paper_lot_size: int = DEFAULT_PAPER_LOT_SIZE,
    paper_initial_capital: float = DEFAULT_PAPER_INITIAL_CAPITAL,
    paper_max_positions: int = DEFAULT_PAPER_MAX_POSITIONS,
) -> tuple[str, str, str, str, str]:
    """銘柄一覧と株価履歴を一度用意し、全戦略条件へ同じDataFrameを渡す。"""
    if max_tickers is not None and max_tickers <= 0:
        raise ValueError("max_tickers は1以上を指定してください。")
    if paper_trading and (
        rsi_time_exit_days <= 0 or rsi_time_exit_days == MAX_HOLDING_DAYS
    ):
        raise ValueError(
            f"RSI比較台帳の日数は1以上かつ既存ルールの{MAX_HOLDING_DAYS}日以外を指定してください。"
        )
    if paper_trading and len(
        {
            rsi_paper_db,
            rsi_time_exit_paper_db,
            rsi_gemini_paper_db,
            range_paper_db,
            range_legacy_comparison_paper_db,
            range_conservative_paper_db,
            range_gemini_paper_db,
            candlestick_paper_db,
            candlestick_shadow_paper_db,
            candlestick_compare_paper_db,
            candlestick_gemini_paper_db,
            candlestick_shadow_gemini_paper_db,
            gap_stress_paper_db,
            gap_stress_gemini_paper_db,
            hybrid_paper_db,
            hybrid_gemini_paper_db,
        }
    ) != 16:
        raise ValueError("各戦略・比較条件の16個の台帳には個別のファイルパスが必要です。")

    if tickers:
        scan_universe = [(ticker, ticker) for ticker in dict.fromkeys(tickers)]
    else:
        scan_universe = fetch_jpx_stock_universe(verbose=True)
    if max_tickers is not None:
        scan_universe = scan_universe[:max_tickers]

    rsi_ledger = None
    rsi_time_exit_ledger = None
    rsi_gemini_ledger = None
    range_existing_ledger = None
    range_legacy_ledger = None
    range_conservative_ledger = None
    range_gemini_ledger = None
    candlestick_ledger = None
    candlestick_shadow_ledger = None
    candlestick_compare_ledger = None
    candlestick_gemini_ledger = None
    candlestick_shadow_gemini_ledger = None
    gap_stress_ledger = None
    gap_stress_gemini_ledger = None
    hybrid_ledger = None
    hybrid_gemini_ledger = None
    gemini_batch_coordinator = GeminiBatchCoordinator() if paper_trading else None
    if paper_trading:
        rsi_ledger = PaperTradeStore(
            rsi_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        rsi_time_exit_ledger = PaperTradeStore(
            rsi_time_exit_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
            max_holding_days=rsi_time_exit_days,
        )
        rsi_gemini_ledger = PaperTradeStore(
            rsi_gemini_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        range_existing_ledger = RangePaperLedger(
            range_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        range_legacy_ledger = RangePaperLedger(
            range_legacy_comparison_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        range_conservative_ledger = RangePaperLedger(
            range_conservative_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        range_gemini_ledger = RangePaperLedger(
            range_gemini_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        candlestick_ledger = CandlestickPaperLedger(
            candlestick_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        candlestick_shadow_ledger = CandlestickPaperLedger(
            candlestick_shadow_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        candlestick_compare_ledger = CandlestickPaperLedger(
            candlestick_compare_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        candlestick_gemini_ledger = CandlestickGeminiPaperLedger(
            candlestick_gemini_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        candlestick_shadow_gemini_ledger = CandlestickGeminiPaperLedger(
            candlestick_shadow_gemini_paper_db,
            cost_bps_per_side=paper_cost_bps_per_side,
            shares_per_trade=paper_lot_size,
            initial_capital=paper_initial_capital,
            max_positions=paper_max_positions,
        )
        gap_stress_ledger = GapStressPaperLedger(gap_stress_paper_db)
        gap_stress_gemini_ledger = GapStressPaperLedger(gap_stress_gemini_paper_db)
        hybrid_ledger = TrendFollowHybridPaperLedger(hybrid_paper_db)
        hybrid_gemini_ledger = TrendFollowHybridPaperLedger(hybrid_gemini_paper_db)

    try:
        # 既存の建玉・未約定注文は、今回の候補抽出対象外でも日足を更新する。
        fetch_universe = list(scan_universe)
        if rsi_ledger is not None:
            names = {ticker: name for ticker, name in fetch_universe}
            active_tickers = (
                set(rsi_ledger.active_tickers())
                | set(rsi_time_exit_ledger.active_tickers())
                | set(rsi_gemini_ledger.active_tickers())
                | set(range_existing_ledger.active_tickers())
                | set(range_legacy_ledger.active_tickers())
                | set(range_conservative_ledger.active_tickers())
                | set(range_gemini_ledger.active_tickers())
                | set(candlestick_ledger.active_tickers())
                | set(candlestick_shadow_ledger.active_tickers())
                | set(candlestick_compare_ledger.active_tickers())
                | set(candlestick_gemini_ledger.active_tickers())
                | set(candlestick_shadow_gemini_ledger.active_tickers())
                | set(gap_stress_ledger.active_tickers())
                | set(gap_stress_gemini_ledger.active_tickers())
                | set(hybrid_ledger.active_tickers())
                | set(hybrid_gemini_ledger.active_tickers())
            )
            fetch_universe.extend(
                (ticker, names.get(ticker, ticker))
                for ticker in sorted(active_tickers - set(names))
            )

        unique_tickers = _unique_tickers(fetch_universe)
        print(f"共通株価取得: {len(unique_tickers)}銘柄、期間={period}")
        reset_price_cache_stats()
        market_df = None
        market_as_of = None
        try:
            # 最新の市場日付を1回だけ取得し、同日まで揃った銘柄は個別APIを呼ばず
            # SQLiteキャッシュから読み込む。
            market_df = fetch_adjusted_daily_bars("^N225", period="3mo")
            market_position = latest_completed_position(market_df)
            if market_position is not None:
                market_as_of = market_df.index[market_position]
            print(f"株価キャッシュ基準日: {market_as_of}")
        except Exception as error:
            print(f"⚠️ 市場データ基準日の取得に失敗。銘柄ごとに差分更新します: {error}")
        frames = {}
        error_count = 0
        for index, ticker in enumerate(unique_tickers, start=1):
            try:
                # RSI用指標もここで計算し、そのままレンジ戦略にも共有する。
                frames[ticker] = fetch_and_calculate_indicators(
                    ticker, period=period, market_as_of=market_as_of
                )
            except Exception as error:
                error_count += 1
                if error_count <= 5:
                    print(f"⚠️ [{ticker}] 共通株価データ取得に失敗: {error}")
        print(
            f"共通株価取得完了: 成功 {len(frames)}銘柄 / 失敗 {error_count}銘柄。"
            "失敗銘柄は各戦略のスクリーニングと台帳更新から除外します。"
        )
        cache_stats = get_price_cache_stats()
        print(
            "価格キャッシュ: "
            f"再利用={cache_stats['hit']}件 / "
            f"同日再取得回避={cache_stats['same_as_of_skip']}件 / "
            f"差分更新={cache_stats['incremental']}件 / "
            f"全期間更新={cache_stats['full_refresh']}件 / エラー={cache_stats['error']}件"
        )

        # 検証用のハイブリッド候補は、既存戦略の台帳と分けた資金・建玉で日次追跡する。
        hybrid_report = ""
        if hybrid_ledger is not None:
            hybrid_report, hybrid_updates, hybrid_recorded = hybrid_ledger.run(frames, scan_universe)
            print("\n--- 押し目＋順張り（最終検証設定・独立ペーパートレード）---")
            print(
                f"台帳更新: {hybrid_updates}件 / 新規候補記録: {hybrid_recorded}件 / "
                "順張りリスク=0.3% / 単元リスク許容=1.1倍 / ATR比率上限=4%"
            )
            print(hybrid_report)
        if hybrid_gemini_ledger is not None:
            gemini_hybrid_report, gemini_hybrid_updates, gemini_hybrid_recorded = (
                hybrid_gemini_ledger.run(
                    frames,
                    scan_universe,
                    gemini_filter=True,
                    gemini_batch_coordinator=gemini_batch_coordinator,
                )
            )
            print("\n--- 押し目＋順張り（Gemini採用候補のみ・独立台帳）---")
            if gemini_batch_coordinator is not None:
                print(f"台帳更新: {gemini_hybrid_updates}件 / Gemini候補を一括判定キューへ登録済み")
            else:
                print(
                    f"台帳更新: {gemini_hybrid_updates}件 / 新規採用記録: "
                    f"{gemini_hybrid_recorded}件"
                )
            print(gemini_hybrid_report)

        # 検証用のギャップ候補は、既存戦略の台帳と分けて日次ペーパートレードする。
        gap_stress_report = ""
        if gap_stress_ledger is not None:
            gap_updates = gap_stress_ledger.process_new_bars(frames)
            gap_candidates, gap_as_of = screen_gap_stress_candidates(frames, scan_universe)
            recorded = gap_stress_ledger.record_signals(gap_candidates, gap_as_of) if gap_as_of is not None else 0
            gap_stress_report = gap_stress_ledger.report(gap_candidates)
            print("\n--- ギャップ耐性・リスク配分候補（独立ペーパートレード）---")
            print(f"台帳更新: {gap_updates}件 / 新規注文記録: {recorded}件")
            print(gap_stress_report)
            gemini_gap_updates = gap_stress_gemini_ledger.process_new_bars(frames)
            gemini_candidates = [
                {**candidate, "signal_date": gap_as_of}
                for candidate in gap_candidates
            ] if gap_as_of is not None else []
            approved_gap_candidates = []

            def record_approved_gap_candidate(candidate):
                if gemini_batch_coordinator is None:
                    approved_gap_candidates.append(candidate)
                else:
                    scores = _recovery_gap_scores(gap_candidates)
                    gap_stress_gemini_ledger.record_signals(
                        [candidate],
                        gap_as_of,
                        score_by_ticker={candidate["ticker"]: scores[candidate["ticker"]]},
                    )

            approved, rejected, errors, api_calls = filter_candidates_into_ledger(
                "gap-stress",
                gemini_candidates,
                gap_stress_gemini_ledger.db,
                record_approved_gap_candidate,
                batch_coordinator=gemini_batch_coordinator,
            )
            if gemini_batch_coordinator is None:
                gemini_recorded = (
                    gap_stress_gemini_ledger.record_signals(
                        approved_gap_candidates,
                        gap_as_of,
                        score_by_ticker=_recovery_gap_scores(gap_candidates),
                    )
                    if gap_as_of is not None else 0
                )
                gemini_gap_report = gap_stress_gemini_ledger.report(approved_gap_candidates)
            else:
                gemini_recorded = 0
                gemini_gap_report = "Gemini一括判定後に独立台帳へ反映されます。"
            print("\n--- ギャップ耐性・Gemini採用候補（独立ペーパートレード）---")
            print(
                "比較台帳: Geminiなし=gap_stress_paper_trades.sqlite3 / "
                "Gemini採用=gap_stress_gemini_paper_trades.sqlite3"
            )
            if gemini_batch_coordinator is not None:
                print(
                    f"台帳更新: {gemini_gap_updates}件 / 共通候補={len(gap_candidates)}件 / "
                    "一括判定キューへ登録済み"
                )
            else:
                print(
                    f"台帳更新: {gemini_gap_updates}件 / 共通候補={len(gap_candidates)}件 / "
                    f"Gemini採用={approved}件 / 見送り={rejected}件 / "
                    f"判定エラー={errors}件 / API呼出={api_calls}回 / "
                    f"新規注文記録={gemini_recorded}件"
                )
            print(gemini_gap_report)

        market_is_favorable, macro_report = check_macro_environment(market_df=market_df)
        print(f"\n{macro_report}\n")
        print("\n--- RSI回復・押し目戦略 ---")
        if market_is_favorable:
            rsi_report = run_rsi_screening(
                verbose=True,
                paper_store=rsi_ledger,
                additional_paper_stores=[rsi_time_exit_ledger],
                gemini_paper_store=rsi_gemini_ledger,
                gemini_batch_coordinator=gemini_batch_coordinator,
                universe=scan_universe,
                frames=frames,
            )
        else:
            # trading.py と同様、日経平均が25日線を下回る日は新規候補を出さず、
            # 既存の模擬注文と建玉だけ更新する。
            if rsi_ledger is not None:
                update_rsi_paper_trades(rsi_ledger, verbose=True, frames=frames)
                update_rsi_paper_trades(
                    rsi_time_exit_ledger, verbose=True, frames=frames
                )
                update_rsi_paper_trades(
                    rsi_gemini_ledger, verbose=True, frames=frames
                )
            rsi_report = "マクロ条件により、本日の新規買い候補は見送りました。"
        print(rsi_report)

        print("\n--- レンジ下限・反発戦略 ---")
        # 旧台帳の既存注文・建玉は引き続き更新するが、新しい比較シグナルは別台帳に記録する。
        if range_existing_ledger is not None:
            update_range_paper_trades(
                range_existing_ledger, verbose=True, frames=frames
            )

        legacy_range_report = run_range_screening(
            paper_ledger=range_legacy_ledger,
            period=period,
            min_median_turnover_yen=min_median_turnover_yen,
            verbose=False,
            universe=scan_universe,
            frames=frames,
            filter_profile="legacy",
        )
        print("旧条件（比較用）の候補。LINE通知には含めません:")
        print(legacy_range_report)

        range_report = run_range_screening(
            paper_ledger=range_conservative_ledger,
            period=period,
            min_median_turnover_yen=min_median_turnover_yen,
            verbose=True,
            universe=scan_universe,
            frames=frames,
            filter_profile="conservative",
            gemini_ledger=range_gemini_ledger,
            gemini_batch_coordinator=gemini_batch_coordinator,
        )
        print(range_report)

        print("\n--- ローソク足パターン戦略 ---")
        # 旧・通常ローソク足台帳は新規候補の記録を停止し、既存注文/建玉だけ更新する。
        # 新条件の検証は独立したシャドー台帳で継続する。
        if candlestick_gemini_ledger is not None:
            candlestick_gemini_ledger.process_active_data(frames)
        if candlestick_compare_ledger is not None:
            candlestick_compare_ledger.process_active_data(frames)
        candlestick_report = run_candlestick_screening(
            paper_ledger=candlestick_ledger,
            period=period,
            min_median_turnover_yen=min_median_turnover_yen,
            verbose=True,
            universe=scan_universe,
            frames=frames,
            record_new_candidates=False,
        )
        print(candlestick_report)
        print(
            "通常ローソク足台帳: 検証終了につき新規記録を停止中。"
            "既存注文・建玉のみ更新します。"
        )

        if candlestick_shadow_ledger is not None:
            shadow_report = run_candlestick_screening(
                paper_ledger=candlestick_shadow_ledger,
                period=period,
                min_median_turnover_yen=min_median_turnover_yen,
                verbose=False,
                universe=scan_universe,
                frames=frames,
                macro_favorable=market_is_favorable,
                max_atr_ratio=SHADOW_MAX_ATR_RATIO,
                max_close_above_sma25_pct=SHADOW_MAX_CLOSE_ABOVE_SMA25_PCT,
                report_heading="【ローソク足候補条件比較・シャドー】",
                gemini_ledger=candlestick_shadow_gemini_ledger,
                gemini_batch_coordinator=gemini_batch_coordinator,
            )
            print("\n--- ローソク足候補条件比較（独立シャドー台帳）---")
            print(
                "条件: 日経平均>=25日線 / ATR14÷終値<=4% / "
                "終値の25日線乖離<=7.5% / 現行のローソク足・売買ルールを維持"
            )
            print(
                "比較台帳: Geminiなし=candlestick_shadow_paper_trades.sqlite3 / "
                "Gemini採用=candlestick_shadow_gemini_paper_trades.sqlite3"
            )
            print(shadow_report)
        if candlestick_compare_ledger is not None or candlestick_gemini_ledger is not None:
            print("\n旧・通常ローソク足比較台帳は新規候補を記録せず、既存注文・建玉のみ更新します。")
        print(
            "Gemini比較台帳: RSI=rsi_gemini_paper_trades.sqlite3 / "
            "保守レンジ=range_paper_trades_gemini.sqlite3 / "
            "押し目＋順張り=trend_follow_hybrid_gemini_paper_trades.sqlite3 / "
            "ギャップ耐性=gap_stress_gemini_paper_trades.sqlite3"
        )
        if gemini_batch_coordinator is not None:
            gemini_batch_coordinator.flush()
        return rsi_report, range_report, candlestick_report, gap_stress_report, hybrid_report
    finally:
        if rsi_ledger is not None:
            rsi_ledger.print_summary()
            rsi_ledger.close()
        if rsi_time_exit_ledger is not None:
            rsi_time_exit_ledger.print_summary()
            rsi_time_exit_ledger.close()
        if range_legacy_ledger is not None:
            range_legacy_ledger.print_summary()
            range_legacy_ledger.close()
        if range_existing_ledger is not None:
            range_existing_ledger.print_summary()
            range_existing_ledger.close()
        if range_conservative_ledger is not None:
            range_conservative_ledger.print_summary()
            range_conservative_ledger.close()
        if candlestick_ledger is not None:
            candlestick_ledger.print_summary()
            candlestick_ledger.close()
        if candlestick_shadow_ledger is not None:
            candlestick_shadow_ledger.print_summary()
            candlestick_shadow_ledger.close()
        if candlestick_compare_ledger is not None:
            # 履歴と保有中取引は保全しつつ、現行の比較結果として誤認させないため集計表示しない。
            candlestick_compare_ledger.close()
        if candlestick_gemini_ledger is not None:
            # 旧通常条件のGemini台帳も既存取引だけ更新し、現行の比較表示からは外す。
            candlestick_gemini_ledger.close()
        if candlestick_shadow_gemini_ledger is not None:
            print("Gemini採用・ローソク足シャドー台帳（candlestick_shadow_gemini_paper_trades.sqlite3）:")
            candlestick_shadow_gemini_ledger.print_summary()
            candlestick_shadow_gemini_ledger.close()
        if rsi_gemini_ledger is not None:
            print("Gemini採用・RSI台帳（rsi_gemini_paper_trades.sqlite3）:")
            rsi_gemini_ledger.print_summary()
            rsi_gemini_ledger.close()
        if range_gemini_ledger is not None:
            print("Gemini採用・保守レンジ台帳（range_paper_trades_gemini.sqlite3）:")
            range_gemini_ledger.print_summary()
            range_gemini_ledger.close()
        if gap_stress_ledger is not None:
            gap_stress_ledger.close()
        if gap_stress_gemini_ledger is not None:
            print("Gemini採用・ギャップ耐性台帳（gap_stress_gemini_paper_trades.sqlite3）:")
            gap_stress_gemini_ledger.close()
        if hybrid_ledger is not None:
            hybrid_ledger.print_summary()
            hybrid_ledger.close()
        if hybrid_gemini_ledger is not None:
            print("Gemini採用・ハイブリッド台帳（trend_follow_hybrid_gemini_paper_trades.sqlite3）:")
            hybrid_gemini_ledger.print_summary()
            hybrid_gemini_ledger.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RSI・新旧レンジ反発・ローソク足を共通の日足データでスクリーニングします。"
    )
    parser.add_argument("--tickers", nargs="+", help="指定銘柄だけ確認。例: --tickers 8136.T 8303.T")
    parser.add_argument("--period", default="2y", help="株価取得期間（既定: 2y。252営業日のギャップ履歴を含む）")
    parser.add_argument("--max-tickers", type=int, help="全銘柄一覧の先頭から処理する銘柄数")
    parser.add_argument(
        "--min-median-turnover-yen",
        type=float,
        default=DEFAULT_MIN_MEDIAN_TURNOVER_YEN,
        help="レンジ戦略の20日中央値売買代金の下限（円。既定: 2億円）",
    )
    parser.add_argument("--paper-trading", action="store_true", help="各戦略条件の専用SQLite台帳を更新")
    parser.add_argument("--rsi-paper-db", default=DEFAULT_PAPER_DB, help="RSI戦略のSQLite台帳")
    parser.add_argument(
        "--rsi-time-exit-paper-db",
        default=DEFAULT_RSI_TIME_EXIT_PAPER_DB,
        help="RSIの期限決済比較用に分離するSQLite台帳",
    )
    parser.add_argument(
        "--rsi-time-exit-days",
        type=int,
        default=DEFAULT_RSI_TIME_EXIT_DAYS,
        help=f"RSI比較台帳の最大保有営業日（既定: {DEFAULT_RSI_TIME_EXIT_DAYS}）",
    )
    parser.add_argument(
        "--rsi-gemini-paper-db",
        default=DEFAULT_RSI_GEMINI_PAPER_DB,
        help="Gemini採用候補だけを記録するRSI独立SQLite台帳",
    )
    parser.add_argument(
        "--range-paper-db", default=DEFAULT_RANGE_PAPER_DB,
        help="従来からのレンジ台帳。既存の注文・建玉更新専用（既定: range_paper_trades.sqlite3）",
    )
    parser.add_argument(
        "--range-legacy-comparison-paper-db",
        default=DEFAULT_RANGE_LEGACY_COMPARISON_PAPER_DB,
        help="明日以降の新旧比較用・旧条件台帳",
    )
    parser.add_argument(
        "--range-conservative-paper-db",
        default=DEFAULT_RANGE_CONSERVATIVE_PAPER_DB,
        help="レンジ戦略の保守条件用SQLite台帳",
    )
    parser.add_argument(
        "--range-gemini-paper-db",
        default=DEFAULT_RANGE_GEMINI_PAPER_DB,
        help="Gemini採用候補だけを記録する保守レンジ独立SQLite台帳",
    )
    parser.add_argument(
        "--candlestick-paper-db", default=DEFAULT_CANDLESTICK_PAPER_DB,
        help="ローソク足戦略のSQLite台帳",
    )
    parser.add_argument(
        "--candlestick-shadow-paper-db",
        default=DEFAULT_CANDLESTICK_SHADOW_PAPER_DB,
        help="ローソク足候補条件比較用の独立SQLite台帳",
    )
    parser.add_argument(
        "--candlestick-compare-paper-db",
        default=DEFAULT_CANDLESTICK_COMPARE_PAPER_DB,
        help="旧・通常条件ローソク足比較台帳（新規候補の記録は停止）",
    )
    parser.add_argument(
        "--candlestick-gemini-paper-db",
        default=DEFAULT_CANDLESTICK_GEMINI_PAPER_DB,
        help="旧・通常ローソク足Gemini台帳（既存注文・建玉の更新用）",
    )
    parser.add_argument(
        "--candlestick-shadow-gemini-paper-db",
        default=DEFAULT_CANDLESTICK_SHADOW_GEMINI_PAPER_DB,
        help="シャドー条件のGemini採用候補だけを記録する独立SQLite台帳",
    )
    parser.add_argument(
        "--gap-stress-paper-db", default=DEFAULT_GAP_STRESS_PAPER_DB,
        help="ギャップ耐性・リスク配分候補の独立SQLite台帳（検証中）",
    )
    parser.add_argument(
        "--hybrid-paper-db", default=DEFAULT_HYBRID_PAPER_DB,
        help="押し目＋順張り統合戦略の独立SQLite台帳（検証中）",
    )
    parser.add_argument(
        "--hybrid-gemini-paper-db",
        default=DEFAULT_HYBRID_GEMINI_PAPER_DB,
        help="Gemini採用候補だけを記録するハイブリッド独立SQLite台帳",
    )
    parser.add_argument(
        "--gap-stress-gemini-paper-db",
        default=DEFAULT_GAP_STRESS_GEMINI_PAPER_DB,
        help="Gemini採用候補だけを記録するギャップ耐性独立SQLite台帳",
    )
    parser.add_argument(
        "--paper-cost-bps-per-side", type=float, default=DEFAULT_COST_BPS_PER_SIDE,
        help="台帳の片道コスト仮定（bps。既定: 5）",
    )
    parser.add_argument(
        "--paper-lot-size", type=int, default=DEFAULT_PAPER_LOT_SIZE,
        help="1候補あたり株数（既定: 100）",
    )
    parser.add_argument(
        "--paper-initial-capital", type=float, default=DEFAULT_PAPER_INITIAL_CAPITAL,
        help="各戦略の初期資金（円。既定: 1,000万円）",
    )
    parser.add_argument(
        "--paper-max-positions", type=int, default=DEFAULT_PAPER_MAX_POSITIONS,
        help="各戦略の最大同時保有銘柄数（既定: 5）",
    )
    parser.add_argument(
        "--line-max-candidates", type=int, default=3,
        help="LINEに載せる各戦略の候補上限（売買代金上位。既定: 3）",
    )
    args = parser.parse_args()

    if args.max_tickers is not None and args.max_tickers <= 0:
        parser.error("--max-tickers は1以上を指定してください。")
    if (
        args.paper_lot_size <= 0
        or args.paper_initial_capital <= 0
        or args.paper_max_positions <= 0
        or args.rsi_time_exit_days <= 0
    ):
        parser.error("株数・初期資金・最大保有数・保有日数は正数を指定してください。")
    if args.paper_trading and args.rsi_time_exit_days == MAX_HOLDING_DAYS:
        parser.error(
            f"RSI比較台帳の日数は既存ルールの{MAX_HOLDING_DAYS}日と異なる値を指定してください。"
        )
    if args.paper_cost_bps_per_side < 0:
        parser.error("--paper-cost-bps-per-side は0以上を指定してください。")
    if args.line_max_candidates <= 0:
        parser.error("--line-max-candidates は1以上を指定してください。")
    if args.paper_trading and len(
        {
            args.rsi_paper_db,
            args.rsi_time_exit_paper_db,
            args.rsi_gemini_paper_db,
            args.range_paper_db,
            args.range_legacy_comparison_paper_db,
            args.range_conservative_paper_db,
            args.range_gemini_paper_db,
            args.candlestick_paper_db,
            args.candlestick_shadow_paper_db,
            args.candlestick_compare_paper_db,
            args.candlestick_gemini_paper_db,
            args.candlestick_shadow_gemini_paper_db,
            args.gap_stress_paper_db,
            args.gap_stress_gemini_paper_db,
            args.hybrid_paper_db,
            args.hybrid_gemini_paper_db,
        }
    ) < 16:
        parser.error("各戦略・比較条件の16個の台帳ファイルにはそれぞれ別のパスを指定してください。")

    print("--- 共有株価データ・新旧レンジ条件比較スクリーニング起動 ---")
    try:
        (
            rsi_report,
            range_report,
            candlestick_report,
            gap_stress_report,
            hybrid_report,
        ) = run_daily(
            tickers=args.tickers,
            period=args.period,
            max_tickers=args.max_tickers,
            min_median_turnover_yen=args.min_median_turnover_yen,
            paper_trading=args.paper_trading,
            rsi_paper_db=args.rsi_paper_db,
            rsi_time_exit_paper_db=args.rsi_time_exit_paper_db,
            rsi_time_exit_days=args.rsi_time_exit_days,
            rsi_gemini_paper_db=args.rsi_gemini_paper_db,
            range_paper_db=args.range_paper_db,
            range_legacy_comparison_paper_db=args.range_legacy_comparison_paper_db,
            range_conservative_paper_db=args.range_conservative_paper_db,
            range_gemini_paper_db=args.range_gemini_paper_db,
            candlestick_paper_db=args.candlestick_paper_db,
            candlestick_shadow_paper_db=args.candlestick_shadow_paper_db,
            candlestick_compare_paper_db=args.candlestick_compare_paper_db,
            candlestick_gemini_paper_db=args.candlestick_gemini_paper_db,
            candlestick_shadow_gemini_paper_db=args.candlestick_shadow_gemini_paper_db,
            gap_stress_paper_db=args.gap_stress_paper_db,
            gap_stress_gemini_paper_db=args.gap_stress_gemini_paper_db,
            hybrid_paper_db=args.hybrid_paper_db,
            hybrid_gemini_paper_db=args.hybrid_gemini_paper_db,
            paper_cost_bps_per_side=args.paper_cost_bps_per_side,
            paper_lot_size=args.paper_lot_size,
            paper_initial_capital=args.paper_initial_capital,
            paper_max_positions=args.paper_max_positions,
        )
        notification = build_line_notification(
            rsi_report,
            range_report,
            candlestick_report,
            max_candidates_per_strategy=args.line_max_candidates,
            gap_stress_report=gap_stress_report,
            hybrid_report=hybrid_report,
        )
        print("\n--- LINE通知（候補は各戦略の売買代金上位のみ）---")
        print(notification)
        send_line_message(notification)
    except Exception as error:
        send_line_message(f"【daily_runner実行エラー】\n{error}")
        raise


if __name__ == "__main__":
    main()
