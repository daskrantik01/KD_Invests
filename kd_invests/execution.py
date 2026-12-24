"""Turn approved decisions into fills, on paper or through Kite.

Live orders are delivery (CNC) limit orders on NSE. Each one is written to the
ledger with a unique tag before it is sent, so an order whose fate is unclear
can be found again instead of being placed twice. Nothing is left resting at
the exchange: an order that has not finished within the timeout is cancelled
and whatever part filled is recorded.
"""

from dataclasses import dataclass
import math
import time
import uuid

from kiteconnect.exceptions import InputException, KiteException, PermissionException, TokenException
from requests.exceptions import RequestException

from . import kite as kite_api
from .config import Config
from .ledger import Ledger
from .risk import BUY, Decision, charges


FINAL = {"COMPLETE", "REJECTED", "CANCELLED"}
NOT_PLACED = (InputException, PermissionException, TokenException)
POLL_SECONDS = 2
CANCEL_WAIT_SECONDS = 10


class Unresolved(RuntimeError):
    """An order's outcome is unknown; trading stops until it is reconciled."""


@dataclass(frozen=True)
class Outcome:
    status: str
    filled: int
    price: float | None
    message: str


def tick_price(price: float, tick: float, side: str) -> float:
    """Round to the exchange tick without making the limit worse than approved."""
    ticks = math.floor(price / tick + 1e-9) if side == BUY else math.ceil(price / tick - 1e-9)
    return round(ticks * tick, 4)


def paper_fill(ledger: Ledger, config: Config, decision: Decision) -> Outcome:
    """Simulate a complete fill at the limit price."""
    proposal = decision.proposal
    price = round(decision.price, 2)
    fee = charges(config.costs, proposal.side, proposal.quantity * price)
    ledger.record_trade(
        proposal.symbol, proposal.side, proposal.quantity, price, fee, proposal.source, proposal.reason
    )
    return Outcome("COMPLETE", proposal.quantity, price, "paper fill")


class LiveBroker:
    def __init__(self, kite, ledger: Ledger, config: Config, sleep=None):
        self.kite = kite
        self.ledger = ledger
        self.config = config
        self.sleep = sleep or time.sleep
        self._ticks: dict[str, float] | None = None

    def execute(self, decision: Decision) -> Outcome:
        pending = self.ledger.unresolved_orders()
        if pending:
            raise Unresolved(
                f"Order #{pending[0]['id']} is unresolved. Run 'kd-invests reconcile' before trading again."
            )
        proposal = decision.proposal
        if self._ticks is None:
            self._ticks = kite_api.tick_sizes(self.kite)
        tick = self._ticks.get(proposal.symbol)
        if tick is None:
            return Outcome("REJECTED", 0, None, f"{proposal.symbol} is not an NSE equity on Kite")
        price = tick_price(decision.price, tick, proposal.side)
        tag = "kd" + uuid.uuid4().hex[:16]
        order_id = self.ledger.add_order(
            proposal.symbol, proposal.side, proposal.quantity, price, proposal.source, proposal.reason, tag
        )
        try:
            broker_id = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR,
                exchange=self.kite.EXCHANGE_NSE,
                tradingsymbol=proposal.symbol,
                transaction_type=proposal.side,
                quantity=proposal.quantity,
                product=self.kite.PRODUCT_CNC,
                order_type=self.kite.ORDER_TYPE_LIMIT,
                price=price,
                validity=self.kite.VALIDITY_DAY,
                tag=tag,
            )
        except NOT_PLACED as exc:
            self.ledger.settle_order(order_id, 0, None, 0.0, f"not placed: {exc}")
            return Outcome("REJECTED", 0, None, str(exc))
        except (KiteException, RequestException) as exc:
            # The request may still have reached Kite, so look for it rather than retry.
            self.ledger.update_order(order_id, "unknown", str(exc))
            self.sleep(POLL_SECONDS)
            return self.resolve(order_id, self.config.execution.fill_timeout_seconds)
        self.ledger.update_order(order_id, "open", broker_order_id=str(broker_id))
        return self.resolve(order_id, self.config.execution.fill_timeout_seconds)

    def resolve(self, order_id: int, wait_seconds: int = 0) -> Outcome:
        """Find the order at Kite, wait for it to finish (cancelling if it does not), and book the fill."""
        order = self.ledger.order(order_id)
        label = f"Order #{order_id} ({order['side']} {order['quantity']} {order['symbol']})"
        broker_id = order["broker_order_id"]
        if not broker_id:
            try:
                matches = [row for row in self.kite.orders() if row.get("tag") == order["tag"]]
            except (KiteException, RequestException) as exc:
                raise Unresolved(f"{label}: could not check Kite's order book ({exc}).") from exc
            if not matches:
                raise Unresolved(
                    f"{label} may not have reached Kite and is not in today's order book. Check Kite, then "
                    f"settle it with 'kd-invests reconcile --order {order_id} --filled N [--price P]'."
                )
            broker_id = str(matches[-1]["order_id"])
            self.ledger.update_order(order_id, "open", order["message"], broker_order_id=broker_id)

        state = self._wait(broker_id, wait_seconds)
        if state is None:
            try:
                self.kite.cancel_order(self.kite.VARIETY_REGULAR, broker_id)
            except (KiteException, RequestException):
                pass
            state = self._wait(broker_id, CANCEL_WAIT_SECONDS)
        if state is None:
            raise Unresolved(
                f"{label}, Kite order {broker_id}, has no final status. Check Kite, then run "
                f"'kd-invests reconcile', or settle it with --order {order_id} --filled N [--price P]."
            )

        filled = int(state.get("filled_quantity") or 0)
        price = float(state.get("average_price") or 0) if filled else None
        fee = charges(self.config.costs, order["side"], filled * price) if filled else 0.0
        message = state.get("status_message") or ""
        self.ledger.settle_order(order_id, filled, price, fee, f"{state['status']} {message}".strip())
        return Outcome(state["status"], filled, price, message)

    def _wait(self, broker_id: str, seconds: int) -> dict | None:
        """Poll until the order reaches a final status; None if it has not by the deadline."""
        polls = max(1, seconds // POLL_SECONDS)
        for attempt in range(polls):
            try:
                history = self.kite.order_history(broker_id)
            except (KiteException, RequestException):
                history = None
            if history and history[-1].get("status") in FINAL:
                return history[-1]
            if attempt < polls - 1:
                self.sleep(POLL_SECONDS)
        return None
