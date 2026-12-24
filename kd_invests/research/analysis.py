"""Transparent heuristic indicators, not a directional prediction model."""

from datetime import date
from copy import deepcopy
import math

import numpy as np
import pandas as pd

# Weights total 100. A missing metric contributes neither points nor coverage.
METRICS = {
    "revenue_growth": (10, -0.10, 0.30),
    "earnings_growth": (10, -0.20, 0.30),
    "operating_margin": (10, 0.0, 0.25),
    "return_on_equity": (10, 0.0, 0.20),
    "free_cashflow_margin": (10, -0.10, 0.20),
    "debt_to_equity": (10, 200.0, 0.0),
    "pe": (10, 80.0, 10.0),
    "momentum_21d": (10, -0.15, 0.15),
    "annual_volatility": (10, 0.80, 0.15),
    "reviewed_news": (10, -1.0, 1.0),
}
MIN_COVERAGE = 70


def number(value):
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _ratio(a, b):
    a, b = number(a), number(b)
    return a / b if a is not None and b is not None and b > 0 else None


def analyze(info: dict, history: pd.DataFrame, as_of: date, events: list[dict] | None = None) -> dict:
    if "Close" not in history:
        raise ValueError("Yahoo history did not contain adjusted close prices.")
    prices = history["Close"].dropna().copy()
    prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
    prices = prices[(prices.index.date < as_of) & (prices > 0)].sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]
    if prices.empty:
        raise ValueError("No completed daily prices available.")
    last_date = prices.index[-1].date()
    stale = (as_of - last_date).days > 7
    momentum = None
    prior = prices.loc[prices.index <= prices.index[-1] - pd.Timedelta(days=21)]
    if not stale and not prior.empty:
        momentum = float(prices.iloc[-1] / prior.iloc[-1] - 1)
    returns = prices.pct_change().dropna().tail(252)
    volatility = float(returns.std() * np.sqrt(252)) if not stale and len(returns) >= 60 else None
    wins = losses = flat = 0
    for i, current in enumerate(prices.index):
        j = prices.index.searchsorted(current + pd.Timedelta(days=21))
        if j >= len(prices):
            break
        delta = prices.iloc[j] - prices.iloc[i]
        wins += int(delta > 0)
        losses += int(delta < 0)
        flat += int(delta == 0)
    windows = wins + losses + flat
    sector = str(info.get("sector") or "")
    recent_events = [event for event in (events or [])
                     if 0 <= (as_of - date.fromisoformat(event["date"])).days <= 21]
    values = {
        "revenue_growth": number(info.get("revenueGrowth")),
        "earnings_growth": number(info.get("earningsGrowth")),
        "operating_margin": number(info.get("operatingMargins")),
        "return_on_equity": number(info.get("returnOnEquity")),
        "free_cashflow_margin": _ratio(info.get("freeCashflow"), info.get("totalRevenue")),
        "debt_to_equity": number(info.get("debtToEquity")) if sector != "Financial Services" else None,
        "pe": number(info.get("trailingPE")),
        "momentum_21d": momentum,
        "annual_volatility": volatility,
        "reviewed_news": (sum(event["sentiment"] for event in recent_events) / len(recent_events)
                          if recent_events else None),
    }
    if values["pe"] is not None and values["pe"] <= 0:
        values["pe"] = None
    if values["debt_to_equity"] is not None and values["debt_to_equity"] < 0:
        values["debt_to_equity"] = None
    available = sum(weight for key, (weight, _, _) in METRICS.items() if values[key] is not None)
    points = 0.0
    components = {}
    for key, (weight, worst, best) in METRICS.items():
        value = values[key]
        contribution = None if value is None else weight * max(0.0, min(1.0, (value - worst) / (best - worst)))
        components[key] = {"value": value, "weight": weight, "points": contribution}
        if contribution is not None:
            points += contribution
    score = round(points / available * 100, 2) if available >= MIN_COVERAGE and not stale else None
    return {
        "score": score, "coverage": available, "components": components,
        "sector": sector, "industry": str(info.get("industry") or ""),
        "currency": str(info.get("currency") or ""),
        "financial_currency": str(info.get("financialCurrency") or ""),
        "price": float(prices.iloc[-1]), "price_date": last_date.isoformat(), "stale_price": stale,
        "history_start": prices.index[0].date().isoformat(),
        "windows": windows, "wins": wins, "losses": losses, "flat": flat,
        "up_frequency": wins / windows if windows else None,
        "down_frequency": losses / windows if windows else None,
        "flat_frequency": flat / windows if windows else None,
        "fundamental_period": "Provider did not establish a common reporting period; verify filings.",
    }


def effective_result(result: dict, as_of: date) -> dict:
    """Re-evaluate time-sensitive rank eligibility without changing cached data."""
    updated = deepcopy(result)
    analysis = updated.get("analysis")
    if not analysis:
        return updated
    last_date = date.fromisoformat(analysis["price_date"])
    stale = (as_of - last_date).days > 7 or last_date >= as_of
    analysis["stale_price"] = stale
    components = analysis["components"]
    recent = [event for event in updated.get("reviewed_events", [])
              if 0 <= (as_of - date.fromisoformat(event["date"])).days <= 21]
    news = components["reviewed_news"]
    news["value"] = sum(event["sentiment"] for event in recent) / len(recent) if recent else None
    news["points"] = (news["weight"] * (news["value"] + 1) / 2
                      if news["value"] is not None else None)
    available = sum(component["weight"] for component in components.values() if component["points"] is not None)
    points = sum(component["points"] for component in components.values() if component["points"] is not None)
    analysis["coverage"] = available
    analysis["score"] = round(points / available * 100, 2) if available >= MIN_COVERAGE and not stale else None
    return updated
