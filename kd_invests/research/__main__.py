"""Run the research scanner independently of portfolio and order execution."""

import argparse
from datetime import datetime, timezone
import sys
import time
from zoneinfo import ZoneInfo

import requests

from .provider import collect
from .events import load_events
from .analysis import effective_result
from .store import Store, select_company
from .universe import UniverseError, fetch_universe


def parser():
    root = argparse.ArgumentParser(description="Research-only listed-company scanner")
    root.add_argument("--db", default="data/research.db", help="Separate local research cache")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("sync", help="Download current NSE and BSE lists")
    scan = commands.add_parser("scan", help="Analyze and cache companies")
    scan.add_argument("--symbol", help="Scan one NSE/BSE symbol, BSE code or ISIN")
    scan.add_argument("--limit", type=int, help="Maximum companies to attempt in this invocation")
    scan.add_argument("--delay", type=float, default=1.0, help="Seconds between companies (default 1)")
    scan.add_argument("--refresh", action="store_true", help="Re-fetch previously scanned companies")
    scan.add_argument("--retry-errors", action="store_true", help="Retry previously scanned partial/failed companies")
    scan.add_argument("--events", help="CSV of manually reviewed news events (used when scanning)")
    commands.add_parser("rank", help="Print ranked companies and coverage totals")
    export = commands.add_parser("export", help="Generate an Excel workbook from cached results")
    export.add_argument("--symbol", help="Export one company; omit for all companies")
    export.add_argument("--out", required=True, help="Output .xlsx path")
    return root


def _utc():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "scan" and (args.delay < 0 or (args.limit is not None and args.limit < 1)):
        print("Error: --delay must be nonnegative and --limit must be positive.", file=sys.stderr)
        return 2
    store = Store(args.db)
    try:
        if args.command == "sync":
            companies, issues = fetch_universe()
            store.replace_universe(companies, issues, _utc())
            print(f"Saved {len(companies)} unique ISINs; {len(issues)} list issues.")
            for issue in issues:
                print(f"Warning: {issue}", file=sys.stderr)
            return 0
        rows = store.rows()
        if not rows:
            raise ValueError("No active universe. Run 'python -m kd_invests.research sync' first.")
        if args.command == "scan":
            as_of = datetime.now(ZoneInfo("Asia/Kolkata")).date()
            events = load_events(args.events, {r["isin"] for r in rows}, as_of) if args.events else {}
            if args.symbol:
                rows = [select_company(rows, args.symbol)]
            selected = [r for r in rows if args.refresh or r["result"] is None
                        or (args.retry_errors and r["result"].get("errors"))]
            if args.limit is not None:
                selected = selected[:args.limit]
            failures = 0
            for index, row in enumerate(selected):
                if index and args.delay:
                    time.sleep(args.delay)
                result = collect(row, datetime.now(ZoneInfo("Asia/Kolkata")).date(), events.get(row["isin"], []))
                store.save(row["isin"], result, _utc())
                failures += bool(result["errors"])
                outcome = result.get("analysis") or {}
                print(f"{index + 1}/{len(selected)} {row['isin']} {row['name']}: "
                      f"score={outcome.get('score')} coverage={outcome.get('coverage')} "
                      f"errors={len(result['errors'])}", flush=True)
                for error in result["errors"]:
                    print(f"  Warning: {error}", file=sys.stderr)
            print(f"Attempted {len(selected)} companies. Results saved; use --retry-errors or --refresh as needed.")
            if failures:
                print(f"{failures} companies had provider errors; see warnings or the workbook Issues sheet.",
                      file=sys.stderr)
                return 1
        elif args.command == "rank":
            today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
            rows = [{**row, "result": effective_result(row["result"], today) if row["result"] else None}
                    for row in rows]
            ranked = sorted((r for r in rows if r["result"] and r["result"].get("analysis")
                             and r["result"]["analysis"]["score"] is not None),
                            key=lambda r: (-r["result"]["analysis"]["score"], r["isin"]))
            for index, row in enumerate(ranked, 1):
                a = row["result"]["analysis"]
                print(f"{index:5} {row['isin']:12} {row['nse'] or row['bse']:16} "
                      f"{a['score']:6.2f} coverage={a['coverage']:3}% {row['name']}")
            attempted = sum(row["result"] is not None for row in rows)
            print(f"Ranked {len(ranked)} / {len(rows)} active ISINs; attempted {attempted}, "
                  f"not scanned {len(rows) - attempted}. Not a probability or recommendation.")
        elif args.command == "export":
            from .export import export_workbook
            selected = [select_company(rows, args.symbol)] if args.symbol else rows
            if args.symbol and not selected[0]["result"]:
                raise ValueError("Company has not been scanned. Scan it before exporting.")
            if not args.out.lower().endswith(".xlsx"):
                raise ValueError("Excel output must have an .xlsx extension.")
            export_workbook(args.out, selected, store.metadata())
            print(f"Wrote {args.out} ({len(selected)} companies).")
        return 0
    except (ValueError, UniverseError, requests.RequestException, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
