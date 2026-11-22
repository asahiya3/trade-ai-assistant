"""Summarize the SQLite snapshots produced by Auto Trade Screening."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, datetime, time, timedelta
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

TOKYO = ZoneInfo("Asia/Tokyo")
UNKNOWN = "不明"
HYBRID = "trend_follow_hybrid"
TRADE_TABLES = ("paper_trades", "range_paper_trades")
JUDGMENT_TABLES = ("gemini_candidate_judgments", "candlestick_gemini_judgments")


def cell(value):
    if value is None or value == "":
        return UNKNOWN
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(
        ">", "&gt;"
    ).replace("|", "&#124;").replace("\r", " ").replace("\n", " ")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(cell, values)) + " |"

    return [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows), ""]


def timestamp(value):
    if value:
        try:
            parsed = datetime.fromisoformat(value)
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
        except (TypeError, ValueError):
            pass
    return None


def json_field(row, key, expected_type):
    try:
        value = json.loads(row.get(key))
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, expected_type) else None


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def consistency(rows, status, fields):
    counts = Counter()
    for row in rows:
        if row.get("status") != status:
            continue
        if any(key not in row for key in fields):
            counts[UNKNOWN] += 1
        elif all(check(row[key]) for key, check in fields.items()):
            counts["正常"] += 1
        else:
            counts["不整合"] += 1
    if any("status" not in row for row in rows):
        return UNKNOWN, False
    return (
        " / ".join(f"{key} {counts[key]}" for key in ("正常", "不整合", UNKNOWN)),
        bool(counts["不整合"]),
    )


def trade_rows(name, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("strategy_type")].append(row)
    if not groups:
        groups[None] = []
    for strategy, trades in sorted(groups.items(), key=lambda group: str(group[0])):
        counts = Counter(row.get("status") or UNKNOWN for row in trades)
        closed = [row for row in trades if row.get("status") == "closed"]
        profits = [row.get("net_pnl_yen") for row in closed]
        pnl = UNKNOWN
        if UNKNOWN not in counts and all(
            isinstance(value, (int, float)) and math.isfinite(value) for value in profits
        ):
            pnl = f"{sum(profits):+,.2f}"
        yield (
            name, strategy or ("台帳全体" if not name.startswith(HYBRID) or not trades else UNKNOWN),
            UNKNOWN if UNKNOWN in counts else len(closed), pnl,
            " / ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "記録なし",
        )


def hybrid_rows(name, rows):
    for row in sorted(rows, key=lambda item: str(item.get("ticker"))):
        status = row.get("status")
        if status not in {"open", "pending"}:
            continue
        features = json_field(row, "selection_features", dict) or {}
        legs = features.get("entry_legs")
        details = UNKNOWN
        if isinstance(legs, list) and legs and all(isinstance(leg, dict) for leg in legs):
            details = " / ".join(
                "{leg}段 {shares}株 指値 {limit} 約定値 {fill} {status}".format(
                    leg=leg.get("leg") or UNKNOWN,
                    shares=leg.get("shares", UNKNOWN),
                    limit="寄付成行" if leg.get("order_type") == "market_open" else (
                        leg.get("limit_price") or UNKNOWN
                    ),
                    fill=leg.get("fill_price") or UNKNOWN,
                    status={"filled": "約定", "unfilled": "未約定"}.get(leg.get("status"), UNKNOWN),
                )
                for leg in legs
            )
        yield (
            "Gemini版" if "gemini" in name else "通常版", row.get("ticker"),
            row.get("strategy_type"), {"open": "保有中", "pending": "注文待ち"}[status],
            row.get("shares") or UNKNOWN, row.get("entry_price"),
            row.get("limit_price"), row.get("stop_price"), row.get("target_price"), details,
        )


def lowvol_row(name, tables):
    rebalances = sorted(tables.get("rebalances", []), key=lambda row: row.get("month", ""))
    sales = 0
    pnl = 0.0
    sales_known = "rebalances" in tables
    pnl_known = sales_known and "stock_split_events" in tables
    splits = defaultdict(list)
    for split in tables.get("stock_split_events", []):
        splits[split.get("month")].append(split)
    entry_errors = 0
    exit_errors = 0
    holdings = {}
    for row in rebalances:
        trades = json_field(row, "trades_json", list)
        if trades is None:
            sales_known = False
            pnl_known = False
            exit_errors += 1
        for trade in trades or []:
            if not isinstance(trade, dict) or not isinstance(trade.get("shares"), (int, float)):
                sales_known = False
                pnl_known = False
                exit_errors += 1
                continue
            if trade["shares"] >= 0:
                continue
            sales += 1
            ticker = trade.get("ticker")
            basis = (holdings or {}).get(ticker)
            price, fee = trade.get("price"), trade.get("fee")
            if (
                not isinstance(basis, dict) or not positive(basis.get("average_price"))
                or not positive(price) or not isinstance(fee, (int, float))
                or not math.isfinite(fee) or fee < 0
            ):
                pnl_known = False
                exit_errors += 1
                continue
            ratios = [split.get("ratio") for split in splits[row.get("month")] if split.get("ticker") == ticker]
            if not all(map(positive, ratios)):
                pnl_known = False
                exit_errors += 1
                continue
            average = basis["average_price"] / math.prod(ratios)
            pnl += -trade["shares"] * (price - average) - fee
        holdings = json_field(row, "holdings_json", dict)
        if holdings is None:
            entry_errors += 1
        else:
            entry_errors += sum(
                not isinstance(item, dict) or not positive(item.get("average_price"))
                or not positive(item.get("shares")) for item in holdings.values()
            )
    counts = " / ".join(f"{key}={len(rows)}" for key, rows in sorted(tables.items()))
    summary = (
        name, "低ボラティリティ＋クオリティ（売却約定数）",
        sales if sales_known else UNKNOWN,
        f"{pnl:+,.2f}" if pnl_known or (sales_known and not sales) else UNKNOWN,
        f"{counts or UNKNOWN} / 保有銘柄={len(holdings) if holdings is not None else UNKNOWN}",
    )
    checks = (
        f"売却履歴の不整合・欠損 {exit_errors}件" if "rebalances" in tables else UNKNOWN,
        f"保有履歴の不整合・欠損 {entry_errors}件" if "rebalances" in tables else UNKNOWN,
    )
    return summary, checks, bool(exit_errors or entry_errors)


def gemini_rows(name, rows, start, end):
    groups = defaultdict(Counter)
    for row in rows:
        counts = groups[row.get("strategy_key") or name]
        created = timestamp(row.get("created_at"))
        decision = row.get("decision")
        if created is None:
            counts["日時不明"] += 1
        elif start <= created < end:
            counts[decision if decision in {"approved", "rejected", "error"} else UNKNOWN] += 1
        elif created < start and decision == "error":
            counts["過去エラー"] += 1
    if not groups:
        groups[name] = Counter()
    for strategy, counts in sorted(groups.items()):
        yield (name, strategy, *(counts[key] for key in (
            "approved", "rejected", "error", "過去エラー", "日時不明", UNKNOWN
        )))


def drop_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row.get("grade") or UNKNOWN].append(row)
    for grade, records in [("全評価", rows), *sorted(groups.items())]:
        if any("target_reached" not in row for row in records):
            yield (grade, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN)
            continue
        resolved = sum(row["target_reached"] in (0, 1) for row in records)
        hits = sum(row["target_reached"] == 1 for row in records)
        pending = sum(row["target_reached"] is None for row in records)
        yield (grade, resolved, hits, f"{hits / resolved:.1%}" if resolved else "—", pending)


def artifact_databases():
    # Keep the expected ledger list in the producer's upload-artifact configuration.
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/auto_trade.yml"
    upload = workflow.read_text(encoding="utf-8").split("name: paper-trades-", 1)[1]
    paths = upload.split("path: |", 1)[1].split("if-no-files-found:", 1)[0]
    return {line.strip() for line in paths.splitlines() if line.strip().endswith(".sqlite3")}


def summarize(directory, run, download_ok):
    day = timestamp(run["created_at"]).astimezone(TOKYO).date()
    start = datetime.combine(day, time.min, TOKYO).astimezone(UTC)
    end = (start.astimezone(TOKYO) + timedelta(days=1)).astimezone(UTC)
    integrity, trades, positions, gemini = [], [], [], []
    drops = [(UNKNOWN,) * 5]
    problems = not download_ok
    paths = {str(path.relative_to(directory)): path for path in directory.rglob("*.sqlite3")}
    if not paths:
        problems = True

    for name in sorted(artifact_databases() | paths.keys()):
        path = paths.get(name)
        if path is None:
            integrity.append((name, "成果物に未収録", UNKNOWN, UNKNOWN))
            if "paper_trades" in name:
                trades.append((name, UNKNOWN, UNKNOWN, UNKNOWN, "未収録"))
            if "gemini" in name:
                gemini.append((name, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN))
            problems = True
            continue
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                db.row_factory = sqlite3.Row
                check = [row[0] for row in db.execute("PRAGMA integrity_check")]
                if check != ["ok"]:
                    raise sqlite3.DatabaseError(" / ".join(check))
                names = {row[0] for row in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}

                def read(key):
                    return [dict(row) for row in db.execute(f'SELECT * FROM "{key}"')]

                if name == "drop_5pct_outcomes.sqlite3":
                    if "drop_outcomes" in names:
                        drops = list(drop_rows(read("drop_outcomes")))
                    integrity.append((name, "ok", "対象外", "対象外"))
                    continue
                if name == "lowvol_paper_trades.sqlite3":
                    summary, checks, invalid = lowvol_row(name, {
                        key: read(key) for key in ("rebalances", "stock_split_events", "dividend_events")
                        if key in names
                    })
                    trades.append(summary)
                    integrity.append((name, "ok", *checks))
                    problems |= invalid
                    continue

                ledger_tables = [key for key in TRADE_TABLES if key in names]
                rows = [row for key in ledger_tables for row in read(key)]
                exit_check, entry_check = UNKNOWN, UNKNOWN
                if ledger_tables:
                    exit_check, exit_invalid = consistency(rows, "closed", {
                        "exit_date": bool, "exit_price": positive, "exit_reason": bool,
                        "net_pnl_yen": lambda value: isinstance(value, (int, float)) and math.isfinite(value),
                    })
                    entry_check, entry_invalid = consistency(rows, "open", {
                        "entry_date": bool, "entry_price": positive, "shares": positive,
                    })
                    problems |= exit_invalid or entry_invalid
                    trades.extend(trade_rows(name, rows))
                    if name.startswith(HYBRID):
                        positions.extend(hybrid_rows(name, rows))
                elif "paper_trades" in name:
                    trades.append((name, UNKNOWN, UNKNOWN, UNKNOWN, "取引テーブルなし"))
                integrity.append((name, "ok", exit_check, entry_check))

                judgments = [key for key in JUDGMENT_TABLES if key in names]
                for key in judgments:
                    gemini.extend(gemini_rows(name, read(key), start, end))
                if "gemini" in name and not judgments:
                    gemini.append((name, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN))
        except sqlite3.DatabaseError as error:
            problems = True
            integrity.append((name, f"失敗 ({error})", UNKNOWN, UNKNOWN))
            if "paper_trades" in name:
                trades.append((name, UNKNOWN, UNKNOWN, UNKNOWN, "読取失敗"))

    report = [
        f"## Daily Screening {day} (JST)", "",
        f"- Screening [run #{run['run_number']}]({run['html_url']}) / ID `{run['id']}` "
        f"/ attempt {run['run_attempt']} / `{run['conclusion']}`",
        f"- 台帳 artifact `paper-trades-{run['run_number']}-{run['run_attempt']}` / "
        f"commit `{run['head_sha']}`",
        f"- 集計 {'異常あり' if problems else '完了'} / 台帳取得 {'成功' if download_ok else '失敗'}",
        "", "### SQLite 整合性", "",
        *table(("台帳", "integrity_check", "決済済み exit", "保有中 entry"), integrity),
        "### 台帳別累計", "",
        *table(("台帳", "戦略", "決済数", "実現損益（円）", "全ステータス・記録件数"), trades),
        "低ボラティリティ＋クオリティの実現損益は台帳の平均取得単価と売却約定から算出（売却手数料控除、配当を除く）。", "",
        "### 押し目＋順張りハイブリッド", "",
        *table(("版", "銘柄", "戦略", "状態", "株数", "約定値", "指値", "損切", "利確", "段階指値"), positions),
        "### Gemini 判定件数", "",
        f"判定記録日時の集計範囲（UTC） `[{start.isoformat()}, {end.isoformat()})`。"
        "過去エラーは台帳に現在残っている当日より前のエラー。", "",
        *table(("台帳", "戦略", "採用", "見送り", "エラー", "過去エラー", "日時不明", "判定不明"), gemini),
        "### 5%下落検証の累計", "",
        *table(("評価", "解決済", "目標到達", "到達率", "未解決"), drops),
    ]
    return "\n".join(report), problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", type=Path)
    parser.add_argument("ledgers", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--download-outcome", required=True)
    args = parser.parse_args()
    run = json.loads(args.event.read_text(encoding="utf-8"))["workflow_run"]
    report, problems = summarize(args.ledgers, run, args.download_outcome == "success")
    args.output.write_text(report, encoding="utf-8")
    return int(problems)


if __name__ == "__main__":
    raise SystemExit(main())
