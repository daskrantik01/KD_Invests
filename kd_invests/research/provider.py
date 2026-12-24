"""Yahoo data collection; provider failures are retained in each result."""

from datetime import datetime, timezone

import requests
import yfinance as yf
from yfinance.exceptions import YFException

from .analysis import analyze

PROVIDER_ERRORS = (YFException, requests.RequestException, ValueError, RuntimeError, KeyError, TypeError)


def _news(items):
    articles = []
    for item in items[:20]:
        content = item.get("content", item)
        if not isinstance(content, dict):
            continue
        link = content.get("canonicalUrl") or content.get("clickThroughUrl") or {}
        provider = content.get("provider") or {}
        articles.append({
            "title": str(content.get("title") or ""),
            "url": str(link.get("url") or "") if isinstance(link, dict) else str(link),
            "publisher": str(provider.get("displayName") or "") if isinstance(provider, dict) else str(provider),
            "published": str(content.get("pubDate") or ""),
        })
    return articles


def collect(company: dict, as_of, events: list[dict] | None = None) -> dict:
    errors = []
    candidates = []
    if company["nse"]:
        candidates.append(company["nse"] + ".NS")
    if company["bse"]:
        candidates.append(company["bse"] + ".BO")
    if not candidates:
        return {"analysis": None, "news": [], "errors": ["No provider symbol for this company."]}

    for symbol in candidates:
        ticker = yf.Ticker(symbol)
        try:
            history = ticker.history(period="3y", interval="1d", auto_adjust=True, raise_errors=True)
            if history.empty:
                raise ValueError("No price history returned.")
        except PROVIDER_ERRORS as exc:
            errors.append(f"{symbol} history: {type(exc).__name__}: {exc}")
            continue
        try:
            info = ticker.info
            if not isinstance(info, dict) or not info:
                raise ValueError("No company fundamentals returned.")
            if info.get("quoteType") and info["quoteType"] != "EQUITY":
                errors.append(f"{symbol} is not classified as equity by Yahoo; identity requires review.")
                continue
        except PROVIDER_ERRORS as exc:
            errors.append(f"{symbol} fundamentals: {type(exc).__name__}: {exc}")
            info = {}
        try:
            result = analyze(info, history, as_of, events)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"{symbol} analysis: {type(exc).__name__}: {exc}")
            continue
        try:
            news = _news(ticker.news)
        except PROVIDER_ERRORS as exc:
            errors.append(f"{symbol} news: {type(exc).__name__}: {exc}")
            news = []
        return {"analysis": result, "news": news, "reviewed_events": events or [],
                "errors": errors, "yahoo_symbol": symbol,
                "retrieved_utc": datetime.now(timezone.utc).isoformat()}
    return {"analysis": None, "news": [], "errors": errors,
            "retrieved_utc": datetime.now(timezone.utc).isoformat()}
