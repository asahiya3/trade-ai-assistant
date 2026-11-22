"""Summarize one completed Screening run and publish its monthly Issue entry."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
from zoneinfo import ZoneInfo

TOKYO = ZoneInfo("Asia/Tokyo")
UNKNOWN = "不明"
LEDGERS = dict.fromkeys((
    "paper_trades", "paper_trades_time_exit_5d", "rsi_gemini_paper_trades",
    "candlestick_compare_paper_trades", "candlestick_gemini_paper_trades",
    "candlestick_shadow_paper_trades", "candlestick_shadow_gemini_paper_trades",
    "gap_stress_paper_trades", "gap_stress_gemini_paper_trades",
    "trend_follow_hybrid_paper_trades", "trend_follow_hybrid_gemini_paper_trades",
), "paper_trades")
LEDGERS.update(dict.fromkeys((
    "range_paper_trades", "range_paper_trades_legacy_forward",
    "range_paper_trades_conservative", "range_paper_trades_gemini",
), "range_paper_trades"))
LEDGERS.update(lowvol_paper_trades="rebalances", drop_5pct_outcomes="drop_outcomes")
HYBRIDS = ("trend_follow_hybrid_paper_trades", "trend_follow_hybrid_gemini_paper_trades")


def cell(value):
    if value is None or value == "":
        return UNKNOWN
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".")
    # Values from SQLite are plain text, including any Markdown or mentions.
    return (str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace("@", "&#64;").replace("|", "&#124;").replace("\n", " ").replace("\r", " "))


def table(headers, rows):
    return "\n".join(
        "| " + " | ".join(map(cell, row)) + " |"
        for row in (headers, ("---",) * len(headers), *rows)
    )


def rows(db, name):
    if not db.execute(
        "SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?", (name,),
    ).fetchone():
        return None
    # Callers only provide table names declared in the source.
    return [dict(row) for row in db.execute(f'SELECT * FROM "{name}"')]


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def valid_date(value):
    try:
        date.fromisoformat(value)
        return True
    except (TypeError, ValueError):
        return False


def field_audit(records, status, fields):
    matching = [r for r in records if r.get("status") == status]
    unknown = invalid = 0
    for row in matching:
        if any(field not in row for field in fields):
            unknown += 1
        elif not all(check(row[field]) for field, check in fields.items()):
            invalid += 1
        elif status == "closed" and valid_date(row.get("entry_date")):
            if date.fromisoformat(row["exit_date"]) < date.fromisoformat(row["entry_date"]):
                invalid += 1
    return f"対象 {len(matching)} / 不整合 {invalid} / 不明 {unknown}", invalid


def trade_stats(records):
    statuses = Counter(r.get("status") or UNKNOWN for r in records)
    closed = [r for r in records if r.get("status") == "closed"]
    pnl = [r.get("net_pnl_yen") for r in closed]
    amount = sum(pnl) if all(isinstance(x, (float, int)) and math.isfinite(x) for x in pnl) else None
    if statuses.get(UNKNOWN):
        return None, None, statuses
    return len(closed), amount, statuses


def lowvol_stats(records):
    holdings = {}
    statuses = Counter()
    count = pnl = bad_exit = 0
    for row in sorted(records, key=lambda r: r["month"]):
        for split in row.get("_splits", []):
            if split["ticker"] in holdings:
                holdings[split["ticker"]]["average_price"] /= split["ratio"]
        for trade in json.loads(row["trades_json"]):
            if trade["shares"] < 0:
                count += 1
                avg = holdings.get(trade.get("ticker"), {}).get("average_price")
                if (positive(avg) and positive(trade.get("price"))
                        and isinstance(trade.get("fee"), (int, float))
                        and math.isfinite(trade["fee"]) and trade["fee"] >= 0):
                    pnl += -trade["shares"] * (trade["price"] - avg) - trade["fee"]
                else:
                    bad_exit += 1
        holdings = json.loads(row["holdings_json"])
        statuses["rebalance"] += 1
    bad_entry = sum(not positive(row.get("average_price")) or not positive(row.get("shares"))
                    for row in holdings.values())
    statuses.update({"open": len(holdings), "sell": count})
    return count, None if bad_exit else pnl, statuses, bad_exit, bad_entry


def hybrids(ledger, records):
    result = []
    for row in sorted(records, key=lambda r: (str(r.get("ticker")), str(r.get("id")))):
        if row.get("status") not in {"open", "pending"}:
            continue
        try:
            legs = json.loads(row.get("selection_features") or "{}").get("entry_legs")
        except (ValueError, TypeError, AttributeError):
            legs = None
        steps = " / ".join(
            f'{leg.get("leg", UNKNOWN)}段 {leg.get("shares", UNKNOWN)}株 '
            f'指値 {leg.get("limit_price") if leg.get("limit_price") is not None else UNKNOWN} '
            f'約定 {leg.get("fill_price") if leg.get("fill_price") is not None else UNKNOWN} '
            f'{leg.get("status", UNKNOWN)}'
            for leg in legs if isinstance(leg, dict)
        ) if isinstance(legs, list) else ""
        result.append((ledger, *(row.get(k) for k in (
            "ticker", "strategy_type", "status", "shares", "entry_price",
            "limit_price", "stop_price", "target_price",
        )), steps or UNKNOWN))
    return result


def timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
        return stamp if stamp.tzinfo else stamp.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def gemini_counts(records, start, end):
    today = Counter()
    past_errors = undated = 0
    for row in records:
        stamp = timestamp(row.get("created_at"))
        decision = row.get("decision")
        if stamp is None or decision not in {"approved", "rejected", "error"}:
            undated += 1
        elif start <= stamp < end:
            today[decision] += 1
        elif stamp < start and decision == "error":
            past_errors += 1
    return (*[today[k] for k in ("approved", "rejected", "error")], past_errors, undated)


def drop_counts(records):
    output = []
    groups = {"全体": records}
    for row in records:
        grade = row.get("grade") or UNKNOWN
        groups.setdefault(f"評価 {grade}", []).append(row)
    for grade, group in groups.items():
        matches = sum(row.get("target_reached") == 1 for row in group)
        resolved = sum(row.get("target_reached") in (0, 1) for row in group)
        pending = sum("target_reached" in row and row["target_reached"] is None for row in group)
        output.append((grade, resolved, matches, f"{matches / resolved:.1%}" if resolved else None,
                       pending, len(group) - resolved - pending))
    return output


def collect(directory, start, end):
    stats, audits, positions, gemini, drops, problems = [], [], [], [], [], []
    paths = {path.stem: path for path in directory.rglob("*.sqlite3")}
    for name in dict.fromkeys((*LEDGERS, *sorted(paths))):
        integrity = "未取得"
        entry = exit_info = UNKNOWN
        stats_row = (name, "未取得", None, None, None)
        path = paths.get(name)
        if path is None:
            problems.append(f"{name}: 台帳なし")
            audits.append((name, integrity, exit_info, entry))
            stats.append(stats_row)
            continue

        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
                db.row_factory = sqlite3.Row
                checks = [row[0] for row in db.execute("PRAGMA integrity_check")]
                integrity = "ok" if checks == ["ok"] else "異常 / " + " / ".join(checks[:5])
                if checks != ["ok"]:
                    raise ValueError("integrity_check")
                trade_table = LEDGERS.get(name)
                records = rows(db, trade_table) if trade_table else None
                if records is None and trade_table:
                    stats_row = (name, "表なし", None, None, None)
                    problems.append(f"{name}: 対象テーブルなし")
                elif trade_table == "rebalances":
                    split_rows = rows(db, "stock_split_events") or []
                    grouped_splits = {}
                    for split in split_rows:
                        grouped_splits.setdefault(split["month"], []).append(split)
                    for record in records:
                        record["_splits"] = grouped_splits.get(record["month"], [])
                    count, pnl, statuses, bad_exit, bad_entry = lowvol_stats(records)
                    exit_info = f"売却 {count} / 不整合 {bad_exit}"
                    entry = f"当月保有 {statuses['open']} / 不整合 {bad_entry}"
                    if bad_exit or bad_entry:
                        problems.append(f"{name}: 売買記録の不整合 {bad_exit + bad_entry} 件")
                    stats_row = (name, "記録あり" if records else "記録なし", count, pnl, status_text(statuses))
                elif trade_table == "drop_outcomes":
                    drops = drop_counts(records)
                    stats_row = (name, "検証台帳", None, None, status_text({
                        "resolved": drops[0][1], "pending": drops[0][4], UNKNOWN: drops[0][5],
                    }))
                    exit_info = entry = "対象外"
                elif records is not None:
                    count, pnl, statuses = trade_stats(records)
                    exit_info, bad_exit = field_audit(records, "closed", {
                        "exit_date": valid_date, "exit_price": positive, "exit_reason": bool,
                    })
                    entry, bad_entry = field_audit(records, "open", {
                        "entry_date": valid_date, "entry_price": positive, "shares": positive,
                    })
                    if bad_exit or bad_entry:
                        problems.append(f"{name}: 売買記録の不整合 {bad_exit + bad_entry} 件")
                    stats_row = (name, "記録あり" if records else "記録なし", count, pnl, status_text(statuses))
                    if name in HYBRIDS:
                        positions.extend(hybrids(name, records))
                else:
                    stats_row = (name, "集計形式不明", None, None, None)

                found = False
                for judgment_table in ("gemini_candidate_judgments", "candlestick_gemini_judgments"):
                    judgments = rows(db, judgment_table)
                    if judgments is not None:
                        found = True
                        gemini.append((name, judgment_table, *gemini_counts(judgments, start, end)))
                if not found and "gemini" in name:
                    gemini.append((name, "表なし", None, None, None, None, None))
        except (sqlite3.Error, ValueError, TypeError, KeyError, ArithmeticError) as error:
            if integrity == "未取得":
                integrity = f"取得失敗 ({type(error).__name__})"
            problems.append(f"{name}: 集計失敗 ({type(error).__name__})")
            stats_row = (name, "集計失敗", None, None, None)
        audits.append((name, integrity, exit_info, entry))
        stats.append(stats_row)
    return stats, audits, positions, gemini, drops, problems


def status_text(statuses):
    return " / ".join(f"{key}={value}" for key, value in sorted(statuses.items())) or "0件"


def run_details(event):
    run = event["workflow_run"]
    stamp = timestamp(run["created_at"])
    if stamp is None:
        raise ValueError("Invalid workflow run creation time")
    day = stamp.astimezone(TOKYO).date()
    start = datetime.combine(day, datetime.min.time(), TOKYO).astimezone(timezone.utc)
    return run, day, start, start + timedelta(days=1)


def make_report(event, directory, download):
    run, day, start, end = run_details(event)
    stats, audits, positions, gemini, drops, problems = collect(directory, start, end)
    if download != "success":
        problems.insert(0, f"台帳Artifactの取得結果 {download}")
    attempt = run["run_attempt"]
    artifact = f'paper-trades-{run["run_number"]}-{attempt}'
    lines = [
        f"# Screening {day} (JST)",
        f'- Screening [#{run["run_number"]} / ID {run["id"]}]({run["html_url"]}) / attempt {attempt}',
        f'- 台帳Artifact `{artifact}` / commit `{run["head_sha"]}`',
        f'- Screening {run["conclusion"]} / 集計 {"要確認" if problems else "成功"}',
        f"- 対象UTC範囲 `{start.isoformat()}` 以上、`{end.isoformat()}` 未満",
        "",
    ]
    if problems:
        lines.extend(["## 確認事項", *(f"- {cell(problem)}" for problem in problems), ""])
    lines.extend([
        "## SQLite整合性",
        table(("台帳", "integrity_check", "決済済み exit", "保有中 entry"), audits),
        "", "## 台帳別集計",
        table(("台帳", "記録", "決済数", "累計実現損益（円）", "全ステータス"), stats),
        "",
        "低ボラティリティの決済数は売却約定数、実現損益は平均取得単価と売却手数料による売却分です。",
        "", "## 押し目＋順張りハイブリッド 通常版・Gemini版",
        table(("台帳", "銘柄", "戦略", "状態", "株数", "約定値", "指値", "損切", "利確", "段階指値"), positions)
        if positions else "確認できた保有・注文待ちの記録は0件です。取得状況は台帳別集計を参照してください。",
        "", "## Gemini判定",
        table(("台帳", "判定表", "当日採用", "当日見送り", "当日エラー", "過去エラー残存", "項目不明"), gemini)
        if gemini else UNKNOWN,
        "",
        "判定の保存日時で集計します。再利用された判定や上書きで消えた過去エラーは台帳から集計できません。",
        "", "## 5%下落検証",
        table(("評価", "解決済", "到達", "到達率", "未解決", "状態不明"), drops) if drops else UNKNOWN,
    ])
    return "\n".join(lines) + "\n", bool(problems) or run["conclusion"] != "success"


def github(endpoint, *, fields=None, payload=None):
    command = ["gh", "api", endpoint]
    if fields:
        command += ["--method", "GET", "--paginate", "--slurp"]
        for key, value in fields.items():
            command += ["-f", f"{key}={value}"]
    if payload is not None:
        command += ["--method", "PATCH" if "state" in payload else "POST", "--input", "-"]
    response = subprocess.run(
        command, input=json.dumps(payload) if payload is not None else None,
        text=True, check=True, stdout=subprocess.PIPE,
    )
    parsed = json.loads(response.stdout)
    return [item for page in parsed for item in page] if fields else parsed


def publish(event, report, summary_run_id, upload_result):
    run, day, _, _ = run_details(event)
    prefix = f'repos/{os.environ["GITHUB_REPOSITORY"]}/issues'
    title = f"Daily Screening {day:%Y-%m}"
    previous = day.replace(day=1) - timedelta(days=1)
    previous_title = f"Daily Screening {previous:%Y-%m}"
    issues = github(prefix, fields={"state": "all", "per_page": 100})
    monthly = {
        issue["title"]: issue for issue in reversed(issues)
        if "pull_request" not in issue and issue["title"] in {title, previous_title}
    }
    issue = monthly.get(title)
    if issue is None:
        issue = github(prefix, payload={"title": title, "body": "日次スクリーニングの集計記録（Asia/Tokyo）。"})

    issue_endpoint = f'{prefix}/{issue["number"]}'
    marker = f'<!-- daily-screening-run-id:{run["id"]} -->'
    comments = github(f"{issue_endpoint}/comments", fields={"per_page": 100})
    if not any(marker in (comment.get("body") or "").splitlines()
               and comment.get("user", {}).get("login") == "github-actions[bot]"
               for comment in comments):
        text = report.read_text(encoding="utf-8") if report.is_file() else (
            f"# Screening {day} (JST)\n"
            f'- Screening [#{run["run_number"]} / ID {run["id"]}]({run["html_url"]}) '
            f'/ {run["conclusion"]}\n'
            f'- 台帳Artifact `paper-trades-{run["run_number"]}-{run["run_attempt"]}` / commit `{run["head_sha"]}`\n'
            "- 集計失敗。レポートを生成できませんでした。\n"
        )
        server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
        url = f'{server}/{os.environ["GITHUB_REPOSITORY"]}/actions/runs/{summary_run_id}'
        footer = f"\n[集計WorkflowとArtifact]({url})（アップロード: {upload_result}）\n\n{marker}"
        if len((text + footer).encode("utf-8")) > 60_000:
            text = text.encode("utf-8")[:55_000].decode("utf-8", errors="ignore").rsplit("\n", 1)[0]
            text += "\n\n続きはArtifactの daily_summary.md を参照してください。\n"
        github(f"{issue_endpoint}/comments", payload={"body": text + footer})

    prior = monthly.get(previous_title)
    today = datetime.now(TOKYO).date()
    if prior and prior["state"] == "open" and day.replace(day=1) == today.replace(day=1):
        github(f'{prefix}/{prior["number"]}', payload={"state": "closed"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", type=Path, default=os.environ.get("GITHUB_EVENT_PATH"), required=False)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report")
    report.add_argument("--ledgers", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--download", required=True)
    post = commands.add_parser("publish")
    post.add_argument("--report", type=Path, required=True)
    post.add_argument("--summary-run-id", required=True)
    post.add_argument("--upload-result", required=True)
    args = parser.parse_args()
    if args.event is None:
        parser.error("--event or GITHUB_EVENT_PATH is required")
    event = json.loads(args.event.read_text(encoding="utf-8"))
    if args.command == "report":
        markdown, failed = make_report(event, args.ledgers, args.download)
        args.output.write_text(markdown, encoding="utf-8")
        return int(failed)
    publish(event, args.report, args.summary_run_id, args.upload_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
