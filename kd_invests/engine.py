"""Assemble the portfolio's current state from the ledger and market data."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from . import kite as kite_api
from . import market
from .config import Config
from .ledger import Book, Ledger, Trade, build_book, now
from .market import MarketDataError, Quote
from .risk import BUY


@dataclass
class Snapshot:
    today: date
    trades: list[Trade]
    book: Book
    quotes: dict[str, Quote]
    closes: pd.DataFrame
    adjusted: pd.DataFrame
    history: pd.Series
    nav: float
    peak: float

    @property
    def prices(self) -> dict[str, float]:
        return {symbol: quote.price for symbol, quote in self.quotes.items()}

    @property
    def drawdown_pct(self) -> float:
        return (self.peak - self.nav) / self.peak * 100


def nav_history(starting_cash: float, created: date, trades: list[Trade], closes: pd.DataFrame) -> pd.Series:
    """Daily portfolio value since creation: cash plus holdings at each day's close."""
    dates = closes.index[closes.index >= pd.Timestamp(created)]
    cash_changes: dict = defaultdict(float)
    quantity_changes: dict = defaultdict(lambda: defaultdict(float))
    for trade in trades:
        day = pd.Timestamp(trade.executed_at.date())
        sign = 1 if trade.side == BUY else -1
        cash_changes[day] -= sign * trade.quantity * trade.price + trade.charges
        quantity_changes[trade.symbol][day] += sign * trade.quantity

    def running(changes: dict) -> pd.Series:
        series = pd.Series(changes, dtype=float)
        return series.reindex(dates.union(series.index), fill_value=0.0).cumsum().reindex(dates)

    nav = starting_cash + running(cash_changes)
    prices = closes.ffill()
    for symbol, changes in quantity_changes.items():
        quantity = running(changes)
        nav = nav + (quantity * prices.loc[dates, symbol]).where(quantity != 0, 0.0)
    if nav.isna().any():
        raise MarketDataError("Price history has gaps on days the portfolio held shares.")
    return nav


def snapshot(config: Config, ledger: Ledger, kite=None) -> Snapshot:
    today = now().date()
    trades = ledger.trades()
    book = build_book(ledger.starting_cash, trades)
    tradable = sorted(set(config.universe) | set(book.positions))
    symbols = sorted(set(tradable) | {trade.symbol for trade in trades} | {config.benchmark})
    lookback = today - timedelta(days=config.optimizer.lookback_days)
    closes, adjusted = market.daily_prices(symbols, min(ledger.created_at.date(), lookback) - timedelta(days=7))
    if config.execution.price_source == "kite":
        quotes = kite_api.quotes(kite, tradable)
    else:
        quotes = market.latest_quotes(tradable)
    history = nav_history(ledger.starting_cash, ledger.created_at.date(), trades, closes)
    nav = book.cash + sum(position.quantity * quotes[symbol].price for symbol, position in book.positions.items())
    peak = max([ledger.starting_cash, nav] + ([float(history.max())] if len(history) else []))
    return Snapshot(today, trades, book, quotes, closes, adjusted, history, nav, peak)


def summary(config: Config, ledger: Ledger, snap: Snapshot) -> dict[str, float | None]:
    """Headline results. The benchmark is measured over the same days as the portfolio."""
    result = {
        "return_pct": (snap.nav / ledger.starting_cash - 1) * 100,
        "benchmark_pct": None,
        "max_drawdown_pct": 0.0,
    }
    if len(snap.history) >= 2:
        benchmark = snap.closes[config.benchmark].ffill().loc[snap.history.index].dropna()
        if len(benchmark) >= 2:
            result["benchmark_pct"] = (benchmark.iloc[-1] / benchmark.iloc[0] - 1) * 100
        result["max_drawdown_pct"] = float((1 - snap.history / snap.history.cummax()).max() * 100)
    return result


def _trailing_return(series: pd.Series, days: int) -> float | None:
    series = series.dropna()
    past = series[series.index <= series.index[-1] - pd.Timedelta(days=days)]
    return None if past.empty else round((series.iloc[-1] / past.iloc[-1] - 1) * 100, 1)


def agent_state(config: Config, snap: Snapshot, targets: dict[str, float] | None) -> dict:
    """What the model sees: holdings, ideas, target weights and the limits it must respect."""
    risk = config.risk

    def weights(symbol: str) -> dict:
        position = snap.book.positions.get(symbol)
        value = position.quantity * snap.prices[symbol] if position else 0.0
        return {
            "weight_pct": round(value / snap.nav * 100, 1),
            "target_weight_pct": round(targets.get(symbol, 0.0) * 100, 1) if targets is not None else None,
        }

    positions = []
    for symbol, position in snap.book.positions.items():
        price = snap.prices[symbol]
        stopped = price <= position.average_cost * (1 - risk.stop_loss_pct / 100)
        positions.append({
            "symbol": symbol,
            "quantity": position.quantity,
            "average_cost": round(position.average_cost, 2),
            "price": round(price, 2),
            "gain_pct": round((price / position.average_cost - 1) * 100, 1),
            "sellable_quantity": (
                position.quantity if stopped else position.aged_quantity(snap.today, risk.min_holding_days)
            ),
            **weights(symbol),
        })
    ideas = [
        {
            "symbol": idea.symbol,
            "thesis": idea.thesis,
            "price": round(snap.prices[idea.symbol], 2),
            "return_1m_pct": _trailing_return(snap.adjusted[idea.symbol], 30),
            "return_3m_pct": _trailing_return(snap.adjusted[idea.symbol], 91),
            **weights(idea.symbol),
        }
        for idea in config.ideas
    ]
    return {
        "date": snap.today.isoformat(),
        "portfolio_value": round(snap.nav, 2),
        "cash": round(snap.book.cash, 2),
        "drawdown_from_peak_pct": round(snap.drawdown_pct, 1),
        "limits": {
            "max_position_pct": risk.max_position_pct,
            "max_order_value": risk.max_order_value,
            "min_cash_pct": risk.min_cash_pct,
            "max_positions": risk.max_positions,
            "max_orders_per_run": risk.max_orders_per_run,
            "min_holding_days": risk.min_holding_days,
            "buying_halts_at_drawdown_pct": risk.max_drawdown_pct,
        },
        "positions": positions,
        "ideas": ideas,
    }
