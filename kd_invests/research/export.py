"""Excel exports from the local research cache."""

import json
from datetime import datetime
from zoneinfo import ZoneInfo

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from .analysis import METRICS, MIN_COVERAGE, effective_result


def _safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _sheet(book, title, headers, rows):
    sheet = book.create_sheet(title)
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for row in rows:
        sheet.append([_safe(value) for value in row])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    for i, header in enumerate(headers, 1):
        sheet.column_dimensions[get_column_letter(i)].width = min(45, max(16, len(header) + 3))


def export_workbook(path: str, rows: list[dict], metadata: dict):
    today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
    rows = [{**row, "result": effective_result(row["result"], today) if row["result"] else None}
            for row in rows]
    book = Workbook()
    book.remove(book.active)
    ranked = sorted(
        rows,
        key=lambda r: (r["result"] is None or r["result"].get("analysis") is None
                       or r["result"]["analysis"]["score"] is None,
                       -(r["result"]["analysis"]["score"] or 0)
                       if r["result"] and r["result"].get("analysis") else 0, r["isin"]),
    )
    rank_rows, metric_rows, news_rows, event_rows, errors = [], [], [], [], []
    rank = 0
    for row in ranked:
        result = row["result"] or {}
        analysis = result.get("analysis") or {}
        score = analysis.get("score")
        if score is not None:
            rank += 1
        rank_rows.append([
            rank if score is not None else None, row["isin"], row["name"], row["nse"], row["bse"],
            row["bse_code"], row["nse_series"], row["bse_group"], result.get("yahoo_symbol"),
            score, analysis.get("coverage"), analysis.get("price"), analysis.get("price_date"),
            analysis.get("stale_price"), analysis.get("sector"), analysis.get("industry"),
            analysis.get("up_frequency"), analysis.get("down_frequency"), analysis.get("flat_frequency"),
            analysis.get("windows"), analysis.get("wins"), analysis.get("losses"), analysis.get("flat"),
            analysis.get("history_start"), row["scanned_at"],
            "not scanned" if not result else "partial" if result.get("errors") else "complete",
        ])
        for key, component in analysis.get("components", {}).items():
            metric_rows.append([row["isin"], row["name"], key, component["value"], component["weight"],
                                component["points"], row["scanned_at"], analysis.get("fundamental_period")])
        for item in result.get("news", []):
            news_rows.append([row["isin"], row["name"], item["published"], item["publisher"],
                              item["title"], item["url"], row["scanned_at"]])
        for event in result.get("reviewed_events", []):
            event_rows.append([row["isin"], row["name"], event["date"], event["sentiment"],
                               event["headline"], event["url"], row["scanned_at"]])
        for error in result.get("errors", []):
            errors.append([row["isin"], row["name"], error, row["scanned_at"]])
    for issue in json.loads(metadata.get("universe_issues", "[]")):
        errors.append(["", "Universe", issue, metadata.get("universe_updated_utc", "")])
    _sheet(book, "Ranking", ["Rank", "ISIN", "Company", "NSE", "BSE", "BSE code", "NSE series",
                             "BSE group", "Yahoo symbol", "Score / 100", "Coverage %", "Adjusted close",
                             "Close date", "Stale price", "Sector", "Industry", "Historical up frequency",
                             "Historical down frequency", "Historical flat frequency", "Overlapping windows",
                             "Up windows", "Down windows", "Flat windows", "History start", "Scanned UTC", "Status"],
           rank_rows)
    _sheet(book, "Indicators", ["ISIN", "Company", "Metric", "Value", "Weight", "Points",
                                "Scanned UTC", "Financial period"], metric_rows)
    _sheet(book, "News", ["ISIN", "Company", "Published", "Publisher", "Headline", "URL", "Retrieved UTC"], news_rows)
    _sheet(book, "Reviewed events", ["ISIN", "Company", "Event date", "Sentiment", "Headline", "URL",
                                      "Scanned UTC"], event_rows)
    _sheet(book, "Issues", ["ISIN", "Company", "Issue", "Recorded UTC"], errors)
    method = [
        ["Universe updated UTC", metadata.get("universe_updated_utc", "unknown")],
        ["Score", "Sum of available weighted points divided by available weight, times 100."],
        ["Minimum coverage", f"{MIN_COVERAGE}% of weight; below this or with stale prices, score is blank."],
        ["Interpretation", "Heuristic ranking, not investment advice, a validated forecast, or a probability."],
        ["Coverage bias", "Missing indicators are omitted. Scores with different coverage are not directly comparable."],
        ["News", "Provider headlines are unverified and unscored. Manually reviewed events from the last 21 days affect the score."],
        ["Historical frequency", "Overlapping 21-calendar-day adjusted-close windows, ending at first close on or after day 21."],
        ["Probability warning", "Historical frequency is not a forecast; no costs, taxes or 5% booking rule."],
        ["Price freshness", "Current IST calendar day excluded; prices older than seven calendar days are stale."],
        ["Fundamentals", "Yahoo fields can be stale, differently dated or missing; verify company filings."],
        ["Universe", "NSE main/SME and BSE active equity lists joined by ISIN; inspect issues and provider coverage."],
        ["Financial services", "Debt/equity omitted for Financial Services; other metrics may also be unsuitable."],
    ]
    for key, (weight, worst, best) in METRICS.items():
        method.append([key, f"Weight {weight}; linear 0 to full points between {worst} and {best}, clipped."])
    _sheet(book, "Methodology", ["Item", "Description"], method)
    book.save(path)
