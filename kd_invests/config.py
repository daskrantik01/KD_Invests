"""Load and validate the investor's portfolio configuration."""

import dataclasses
from dataclasses import dataclass
import math
from pathlib import Path
import re
import tomllib


SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9&-]*$")
PRICE_SOURCES = ("yahoo", "kite")
SECTIONS = {"portfolio", "risk", "profit_booking", "costs", "execution", "optimizer", "agent", "ideas"}


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Portfolio:
    starting_cash: float
    benchmark: str = "NIFTYBEES.NS"
    database: str = "data/ledger.db"


@dataclass(frozen=True)
class Risk:
    max_position_pct: float
    max_order_value: float
    min_cash_pct: float
    max_positions: int
    min_holding_days: int
    stop_loss_pct: float
    max_drawdown_pct: float
    max_orders_per_run: int


@dataclass(frozen=True)
class ProfitBooking:
    min_position_value: float
    trigger_pct: float


@dataclass(frozen=True)
class Costs:
    buy_pct: float = 0.12
    sell_pct: float = 0.105
    sell_flat: float = 15.93


@dataclass(frozen=True)
class Execution:
    price_source: str = "yahoo"
    limit_offset_pct: float = 0.3
    max_quote_age_minutes: int = 15
    fill_timeout_seconds: int = 60


@dataclass(frozen=True)
class Optimizer:
    target_return_pct: float
    lookback_days: int = 365


@dataclass(frozen=True)
class Agent:
    guidelines: str
    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:4b"
    auto_approve: bool = False


@dataclass(frozen=True)
class Idea:
    symbol: str
    thesis: str
    expected_return_pct: float | None = None


@dataclass(frozen=True)
class Config:
    database: Path
    starting_cash: float
    benchmark: str
    risk: Risk
    profit_booking: ProfitBooking
    costs: Costs
    execution: Execution
    optimizer: Optimizer
    agent: Agent
    ideas: tuple[Idea, ...]

    @property
    def universe(self) -> tuple[str, ...]:
        return tuple(idea.symbol for idea in self.ideas)


def _value(value, expected, name: str):
    if expected is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if type(value) is not expected:
        raise ConfigError(f"{name} must be a {expected.__name__}.")
    if expected in (int, float) and (not math.isfinite(value) or value < 0):
        raise ConfigError(f"{name} must be a non-negative number.")
    return value


def _build(cls, table, name: str):
    if not isinstance(table, dict):
        raise ConfigError(f"[{name}] must be a table.")
    fields = {field.name: field for field in dataclasses.fields(cls)}
    unknown = sorted(set(table) - set(fields))
    if unknown:
        raise ConfigError(f"[{name}] has unknown keys: {', '.join(unknown)}.")
    missing = sorted(
        key for key, field in fields.items()
        if key not in table and field.default is dataclasses.MISSING
    )
    if missing:
        raise ConfigError(f"[{name}] is missing required keys: {', '.join(missing)}.")
    return cls(**{key: _value(value, fields[key].type, f"{name}.{key}") for key, value in table.items()})


def _idea(table, index: int) -> Idea:
    name = f"ideas[{index}]"
    if not isinstance(table, dict):
        raise ConfigError(f"{name} must be a table.")
    table = dict(table)
    expected = table.pop("expected_return_pct", None)
    if expected is not None:
        if isinstance(expected, bool) or not isinstance(expected, (int, float)) or not math.isfinite(expected):
            raise ConfigError(f"{name}.expected_return_pct must be a number.")
        expected = float(expected)
    idea = _build(Idea, table, name)
    if not SYMBOL_PATTERN.fullmatch(idea.symbol):
        raise ConfigError(f"{name}.symbol must be an NSE trading symbol such as INFY or M&M.")
    if not idea.thesis.strip():
        raise ConfigError(f"{name}.thesis must not be empty.")
    return dataclasses.replace(idea, expected_return_pct=expected)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def load(path: str | Path) -> Config:
    path = Path(path)
    try:
        with path.open("rb") as file:
            raw = tomllib.load(file)
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Config file not found: {path}. Copy portfolio.example.toml to portfolio.toml and edit it."
        ) from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc

    unknown = sorted(set(raw) - SECTIONS)
    _check(not unknown, f"Unknown sections: {', '.join(unknown)}.")
    for required in ("portfolio", "risk", "profit_booking", "optimizer", "agent", "ideas"):
        _check(required in raw, f"Missing required section [{required}].")

    portfolio = _build(Portfolio, raw["portfolio"], "portfolio")
    risk = _build(Risk, raw["risk"], "risk")
    profit = _build(ProfitBooking, raw["profit_booking"], "profit_booking")
    costs = _build(Costs, raw.get("costs", {}), "costs")
    execution = _build(Execution, raw.get("execution", {}), "execution")
    optimizer = _build(Optimizer, raw["optimizer"], "optimizer")
    agent = _build(Agent, raw["agent"], "agent")
    _check(isinstance(raw["ideas"], list) and raw["ideas"], "Add at least one [[ideas]] entry.")
    ideas = tuple(_idea(table, index) for index, table in enumerate(raw["ideas"]))

    _check(portfolio.starting_cash > 0, "portfolio.starting_cash must be positive.")
    _check(0 < risk.max_position_pct <= 100, "risk.max_position_pct must be between 0 and 100.")
    _check(risk.max_order_value > 0, "risk.max_order_value must be positive.")
    _check(risk.min_cash_pct < 100, "risk.min_cash_pct must be below 100.")
    _check(risk.max_positions >= 1, "risk.max_positions must be at least 1.")
    _check(0 < risk.stop_loss_pct <= 100, "risk.stop_loss_pct must be between 0 and 100.")
    _check(0 < risk.max_drawdown_pct <= 100, "risk.max_drawdown_pct must be between 0 and 100.")
    _check(risk.max_orders_per_run >= 1, "risk.max_orders_per_run must be at least 1.")
    _check(profit.trigger_pct > 0, "profit_booking.trigger_pct must be positive.")
    _check(
        execution.price_source in PRICE_SOURCES,
        f"execution.price_source must be one of: {', '.join(PRICE_SOURCES)}.",
    )
    _check(execution.limit_offset_pct <= 5, "execution.limit_offset_pct must be at most 5.")
    _check(execution.max_quote_age_minutes >= 1, "execution.max_quote_age_minutes must be at least 1.")
    _check(execution.fill_timeout_seconds >= 5, "execution.fill_timeout_seconds must be at least 5.")
    _check(optimizer.lookback_days >= 90, "optimizer.lookback_days must be at least 90.")
    _check(agent.guidelines.strip() != "", "agent.guidelines must not be empty.")
    symbols = [idea.symbol for idea in ideas]
    _check(len(set(symbols)) == len(symbols), "Each idea must use a different symbol.")

    return Config(
        database=path.parent / portfolio.database,
        starting_cash=portfolio.starting_cash,
        benchmark=portfolio.benchmark,
        risk=risk,
        profit_booking=profit,
        costs=costs,
        execution=execution,
        optimizer=optimizer,
        agent=agent,
        ideas=ideas,
    )
