"""SQLite ledger of the portfolio's orders and fills, and the positions they imply."""

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo


IST = ZoneInfo("Asia/Kolkata")
MODES = ("paper", "live")
UNRESOLVED = ("submitting", "open", "unknown")
SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    limit_price REAL NOT NULL,
    source TEXT NOT NULL,
    reason TEXT NOT NULL,
    tag TEXT NOT NULL UNIQUE,
    broker_order_id TEXT,
    status TEXT NOT NULL,
    message TEXT NOT NULL DEFAULT ''
);
CREATE TABLE trades (
    id INTEGER PRIMARY KEY,
    executed_at TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    price REAL NOT NULL,
    charges REAL NOT NULL,
    source TEXT NOT NULL,
    reason TEXT NOT NULL,
    order_id INTEGER REFERENCES orders(id)
);
"""


class LedgerError(RuntimeError):
    pass


def now() -> datetime:
    return datetime.now(IST).replace(microsecond=0)


@dataclass(frozen=True)
class Trade:
    executed_at: datetime
    symbol: str
    side: str
    quantity: int
    price: float
    charges: float
    source: str
    reason: str


@dataclass
class Lot:
    bought: date
    quantity: int
    price: float


@dataclass
class Position:
    symbol: str
    lots: list[Lot] = field(default_factory=list)
    booked_at: float | None = None

    @property
    def quantity(self) -> int:
        return sum(lot.quantity for lot in self.lots)

    @property
    def average_cost(self) -> float:
        return sum(lot.quantity * lot.price for lot in self.lots) / self.quantity

    @property
    def reference_price(self) -> float:
        """Price that profit booking measures gains from."""
        return self.booked_at if self.booked_at is not None else self.average_cost

    def aged_quantity(self, today: date, min_days: int) -> int:
        return sum(lot.quantity for lot in self.lots if (today - lot.bought).days >= min_days)


@dataclass
class Book:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    realised: float = 0.0
    charges: float = 0.0


def build_book(starting_cash: float, trades: list[Trade]) -> Book:
    """Replay trades in order, matching sells against the oldest lots first."""
    book = Book(cash=starting_cash)
    for trade in trades:
        value = trade.quantity * trade.price
        book.charges += trade.charges
        if trade.side == "BUY":
            book.cash -= value + trade.charges
            position = book.positions.setdefault(trade.symbol, Position(trade.symbol))
            position.lots.append(Lot(trade.executed_at.date(), trade.quantity, trade.price))
            continue
        position = book.positions.get(trade.symbol)
        if position is None or position.quantity < trade.quantity:
            raise LedgerError(f"Ledger sells more {trade.symbol} than it holds.")
        book.cash += value - trade.charges
        remaining = trade.quantity
        while remaining:
            lot = position.lots[0]
            used = min(lot.quantity, remaining)
            book.realised += used * (trade.price - lot.price)
            lot.quantity -= used
            remaining -= used
            if not lot.quantity:
                position.lots.pop(0)
        if not position.lots:
            del book.positions[trade.symbol]
        elif trade.source == "profit_booking":
            position.booked_at = trade.price
    return book


class Ledger:
    def __init__(self, connection: sqlite3.Connection):
        self.db = connection
        self.db.row_factory = sqlite3.Row
        meta = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
        self.mode = meta["mode"]
        self.starting_cash = float(meta["starting_cash"])
        self.created_at = datetime.fromisoformat(meta["created_at"])

    @classmethod
    def create(cls, path: Path, mode: str, starting_cash: float, created: datetime | None = None) -> "Ledger":
        if mode not in MODES:
            raise LedgerError(f"Mode must be one of: {', '.join(MODES)}.")
        if path.exists():
            raise LedgerError(f"A ledger already exists at {path}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
        with connection:
            connection.executescript(SCHEMA)
            connection.executemany(
                "INSERT INTO meta VALUES (?, ?)",
                [
                    ("mode", mode),
                    ("starting_cash", repr(float(starting_cash))),
                    ("created_at", (created or now()).isoformat()),
                ],
            )
        return cls(connection)

    @classmethod
    def open(cls, path: Path) -> "Ledger":
        if not path.exists():
            raise LedgerError(f"No ledger at {path}. Run 'kd-invests portfolio init' first.")
        return cls(sqlite3.connect(path))

    def close(self) -> None:
        self.db.close()

    def trades(self) -> list[Trade]:
        rows = self.db.execute("SELECT * FROM trades ORDER BY executed_at, id").fetchall()
        return [
            Trade(
                datetime.fromisoformat(row["executed_at"]), row["symbol"], row["side"], row["quantity"],
                row["price"], row["charges"], row["source"], row["reason"],
            )
            for row in rows
        ]

    def _insert_trade(self, symbol, side, quantity, price, charges, source, reason, order_id, when) -> None:
        self.db.execute(
            "INSERT INTO trades (executed_at, symbol, side, quantity, price, charges, source, reason, order_id)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ((when or now()).isoformat(), symbol, side, quantity, price, charges, source, reason, order_id),
        )

    def record_trade(self, symbol, side, quantity, price, charges, source, reason, when=None) -> None:
        with self.db:
            self._insert_trade(symbol, side, quantity, price, charges, source, reason, None, when)

    def add_order(self, symbol, side, quantity, limit_price, source, reason, tag) -> int:
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO orders (created_at, symbol, side, quantity, limit_price, source, reason, tag, status)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'submitting')",
                (now().isoformat(), symbol, side, quantity, limit_price, source, reason, tag),
            )
        return cursor.lastrowid

    def update_order(self, order_id: int, status: str, message: str = "", broker_order_id: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "UPDATE orders SET status = ?, message = ?, broker_order_id = COALESCE(?, broker_order_id)"
                " WHERE id = ?",
                (status, message, broker_order_id, order_id),
            )

    def settle_order(self, order_id: int, filled: int, price: float | None, charges: float, message: str) -> None:
        """Close an order and record its fill, if any, in one transaction."""
        order = self.order(order_id)
        if order["status"] not in UNRESOLVED:
            raise LedgerError(f"Order #{order_id} is already settled.")
        if not 0 <= filled <= order["quantity"]:
            raise LedgerError(f"Filled quantity must be between 0 and {order['quantity']}.")
        if filled and (price is None or price <= 0):
            raise LedgerError("A fill needs a positive price.")
        with self.db:
            if filled:
                self._insert_trade(
                    order["symbol"], order["side"], filled, price, charges,
                    order["source"], order["reason"], order_id, None,
                )
            self.db.execute("UPDATE orders SET status = 'done', message = ? WHERE id = ?", (message, order_id))

    def order(self, order_id: int) -> sqlite3.Row:
        row = self.db.execute("SELECT * FROM orders WHERE id = ?", (order_id,)).fetchone()
        if row is None:
            raise LedgerError(f"No order #{order_id} in the ledger.")
        return row

    def unresolved_orders(self) -> list[sqlite3.Row]:
        marks = ", ".join("?" for _ in UNRESOLVED)
        return self.db.execute(f"SELECT * FROM orders WHERE status IN ({marks}) ORDER BY id", UNRESOLVED).fetchall()
