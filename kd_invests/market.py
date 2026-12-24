"""Retrieve Yahoo Finance prices for research and portfolio valuation."""

from dataclasses import dataclass
from datetime import date, datetime
import re
import sys
from typing import TextIO
import warnings

import pandas as pd
import yfinance as yf


SYMBOL_PATTERN = re.compile(r"^[A-Za-z0-9^][A-Za-z0-9.^=-]*$")


class MarketDataError(ValueError):
    pass


@dataclass(frozen=True)
class Quote:
    price: float
    time: datetime


def yahoo_symbol(symbol: str) -> str:
    """NSE trading symbols need Yahoo's .NS suffix; indices and suffixed symbols pass through."""
    return symbol if symbol.startswith("^") or "." in symbol else f"{symbol}.NS"


def _download(symbols: list[str], field: str, **options) -> pd.DataFrame:
    tickers = {yahoo_symbol(symbol): symbol for symbol in symbols}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        data = yf.download(list(tickers), auto_adjust=False, progress=False, threads=False, **options)
    if data.empty or field not in data.columns.get_level_values(0):
        raise MarketDataError("Yahoo Finance returned no price data.")
    frame = data[field].rename(columns=tickers).reindex(columns=symbols)
    missing = [symbol for symbol in symbols if frame[symbol].isna().all()]
    if missing:
        raise MarketDataError(f"Yahoo Finance has no price data for: {', '.join(missing)}.")
    return frame


def daily_prices(symbols: list[str], start: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily close and dividend-adjusted close since ``start``, one column per symbol."""
    options = {"start": start.isoformat(), "interval": "1d"}
    return _download(symbols, "Close", **options), _download(symbols, "Adj Close", **options)


def latest_quotes(symbols: list[str]) -> dict[str, Quote]:
    """Most recent traded price and its time, from Yahoo's one-minute bars."""
    minutes = _download(symbols, "Close", period="5d", interval="1m")
    quotes = {}
    for symbol in symbols:
        series = minutes[symbol].dropna()
        quotes[symbol] = Quote(float(series.iloc[-1]), series.index[-1].to_pydatetime())
    return quotes


def write_history(symbol: str, start: date, end: date, output: TextIO) -> None:
    """Write one symbol's daily provider-supplied OHLCV history as CSV."""
    if not SYMBOL_PATTERN.fullmatch(symbol):
        raise ValueError("Invalid Yahoo Finance symbol.")
    if start >= end:
        raise ValueError("The start date must be earlier than the exclusive end date.")

    ticker = yf.Ticker(symbol)
    history = ticker.history(
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=False,
        actions=True,
        raise_errors=True,
    )
    if history.empty:
        raise ValueError(f"No historical data returned for {symbol} in the requested period.")

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in history.columns]
    if missing:
        raise ValueError(f"Historical data is missing columns: {', '.join(missing)}.")
    if history[required].isna().any().any():
        raise ValueError("Historical data contains missing OHLCV values.")

    print(
        "Research data only: verify prices and corporate actions independently before trading.",
        file=sys.stderr,
    )
    history.to_csv(output, index_label="Date", date_format="%Y-%m-%d")
