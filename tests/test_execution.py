from pathlib import Path
import tempfile
import unittest

from kiteconnect.exceptions import InputException, NetworkException

from kd_invests.execution import LiveBroker, Unresolved, paper_fill, tick_price
from kd_invests.ledger import Ledger
from kd_invests.risk import BUY, SELL, Decision, Proposal

from support import make_config


def state(status, filled=0, price=0.0, message=None):
    return {"status": status, "filled_quantity": filled, "average_price": price, "status_message": message}


class FakeKite:
    VARIETY_REGULAR = "regular"
    EXCHANGE_NSE = "NSE"
    PRODUCT_CNC = "CNC"
    ORDER_TYPE_LIMIT = "LIMIT"
    VALIDITY_DAY = "DAY"

    def __init__(self, working=None, after_cancel=None, place_error=None, book=()):
        self.working = working
        self.after_cancel = after_cancel
        self.place_error = place_error
        self.book = book
        self.placed = []
        self.cancelled = []

    def instruments(self, exchange):
        return [
            {"tradingsymbol": "AAA", "tick_size": 0.05, "instrument_type": "EQ"},
            {"tradingsymbol": "AAA26JANFUT", "tick_size": 0.05, "instrument_type": "FUT"},
        ]

    def place_order(self, **order):
        self.placed.append(order)
        if self.place_error:
            raise self.place_error
        return "B1"

    def order_history(self, order_id):
        current = self.after_cancel if self.cancelled else self.working
        if isinstance(current, Exception):
            raise current
        return [state("OPEN"), current] if current else []

    def cancel_order(self, variety, order_id):
        self.cancelled.append(order_id)

    def orders(self):
        if isinstance(self.book, Exception):
            raise self.book
        return [dict(row, tag=self.placed[-1]["tag"]) if row.get("tag") == "SAME" else row for row in self.book]


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = make_config(self)
        self.ledger = Ledger.create(Path(directory.name) / "ledger.db", "live", 150000)
        self.addCleanup(self.ledger.close)
        self.buy = Decision(Proposal("AAA", BUY, 5, "agent", "why"), 100.337)

    def broker(self, kite):
        return LiveBroker(kite, self.ledger, self.config, sleep=lambda seconds: None)

    def test_tick_rounding_never_worsens_the_approved_limit(self):
        self.assertEqual(tick_price(100.337, 0.05, BUY), 100.30)
        self.assertEqual(tick_price(100.337, 0.05, SELL), 100.35)
        self.assertEqual(tick_price(100.30, 0.05, BUY), 100.30)
        self.assertEqual(tick_price(100.30, 0.05, SELL), 100.30)
        self.assertEqual(tick_price(250.004, 0.01, BUY), 250.0)

    def test_complete_fill_is_placed_as_a_delivery_limit_order_and_booked_at_the_fill_price(self):
        kite = FakeKite(working=state("COMPLETE", 5, 100.2))
        outcome = self.broker(kite).execute(self.buy)
        [order] = kite.placed
        self.assertEqual(
            {key: order[key] for key in ("exchange", "tradingsymbol", "transaction_type", "quantity", "product",
                                         "order_type", "price", "validity", "variety")},
            {"exchange": "NSE", "tradingsymbol": "AAA", "transaction_type": "BUY", "quantity": 5, "product": "CNC",
             "order_type": "LIMIT", "price": 100.30, "validity": "DAY", "variety": "regular"},
        )
        self.assertRegex(order["tag"], r"^kd[0-9a-f]{16}$")
        self.assertEqual((outcome.status, outcome.filled, outcome.price), ("COMPLETE", 5, 100.2))
        [fill] = self.ledger.trades()
        self.assertEqual((fill.symbol, fill.side, fill.quantity, fill.price, fill.source), ("AAA", "BUY", 5, 100.2, "agent"))
        self.assertAlmostEqual(fill.charges, 0.501)
        self.assertEqual(self.ledger.unresolved_orders(), [])
        self.assertEqual(kite.cancelled, [])

    def test_exchange_rejection_books_nothing(self):
        outcome = self.broker(FakeKite(working=state("REJECTED", message="Insufficient funds"))).execute(self.buy)
        self.assertEqual((outcome.status, outcome.filled, outcome.message), ("REJECTED", 0, "Insufficient funds"))
        self.assertEqual(self.ledger.trades(), [])
        self.assertEqual(self.ledger.unresolved_orders(), [])

    def test_request_refused_by_kite_is_closed_without_blocking_later_orders(self):
        kite = FakeKite(place_error=InputException("Invalid price"))
        outcome = self.broker(kite).execute(self.buy)
        self.assertEqual((outcome.status, outcome.filled), ("REJECTED", 0))
        self.assertEqual(self.ledger.unresolved_orders(), [])
        self.assertEqual(self.ledger.trades(), [])

    def test_unfilled_order_is_cancelled_and_only_the_filled_part_is_booked(self):
        kite = FakeKite(working=state("OPEN", 2, 100.25), after_cancel=state("CANCELLED", 2, 100.25))
        outcome = self.broker(kite).execute(self.buy)
        self.assertEqual(kite.cancelled, ["B1"])
        self.assertEqual((outcome.status, outcome.filled, outcome.price), ("CANCELLED", 2, 100.25))
        self.assertEqual([(fill.quantity, fill.price) for fill in self.ledger.trades()], [(2, 100.25)])
        self.assertEqual(self.ledger.unresolved_orders(), [])

    def test_timeout_while_placing_finds_the_order_by_tag_instead_of_placing_again(self):
        kite = FakeKite(
            working=state("COMPLETE", 5, 100.3), place_error=NetworkException("timed out"),
            book=[{"order_id": "OTHER", "tag": "someone-else"}, {"order_id": "B7", "tag": "SAME"}],
        )
        outcome = self.broker(kite).execute(self.buy)
        self.assertEqual(len(kite.placed), 1)
        self.assertEqual((outcome.status, outcome.filled), ("COMPLETE", 5))
        self.assertEqual(len(self.ledger.trades()), 1)
        self.assertEqual(self.ledger.order(1)["broker_order_id"], "B7")

    def test_order_with_unknown_fate_stops_all_further_trading(self):
        kite = FakeKite(place_error=NetworkException("timed out"), book=[])
        broker = self.broker(kite)
        with self.assertRaisesRegex(Unresolved, "may not have reached Kite"):
            broker.execute(self.buy)
        self.assertEqual(self.ledger.trades(), [])
        with self.assertRaisesRegex(Unresolved, "Order #1 is unresolved"):
            broker.execute(self.buy)
        self.assertEqual(len(kite.placed), 1)
        with self.assertRaises(Unresolved):
            self.broker(FakeKite(book=NetworkException("down"))).resolve(1)

    def test_order_that_never_reaches_a_final_status_stays_unresolved_until_reconciled(self):
        kite = FakeKite(working=state("OPEN"), after_cancel=state("OPEN"))
        with self.assertRaisesRegex(Unresolved, "no final status"):
            self.broker(kite).execute(self.buy)
        self.assertEqual([row["status"] for row in self.ledger.unresolved_orders()], ["open"])
        later = FakeKite(working=state("COMPLETE", 5, 100.1))
        outcome = self.broker(later).resolve(1)
        self.assertEqual((outcome.status, outcome.filled), ("COMPLETE", 5))
        self.assertEqual(later.placed, [])
        self.assertEqual(self.ledger.unresolved_orders(), [])

    def test_symbol_kite_does_not_list_as_an_nse_equity_is_never_sent(self):
        kite = FakeKite()
        outcome = self.broker(kite).execute(Decision(Proposal("AAA26JANFUT", BUY, 1, "agent", ""), 100.0))
        self.assertEqual(outcome.status, "REJECTED")
        self.assertEqual(kite.placed, [])
        self.assertEqual(self.ledger.unresolved_orders(), [])

    def test_paper_fill_books_the_whole_order_at_the_limit_with_charges(self):
        outcome = paper_fill(self.ledger, self.config, Decision(Proposal("AAA", SELL, 4, "manual", "x"), 99.337))
        self.assertEqual((outcome.status, outcome.filled, outcome.price), ("COMPLETE", 4, 99.34))
        [fill] = self.ledger.trades()
        self.assertAlmostEqual(fill.charges, 4 * 99.34 * 0.001 + 15)


if __name__ == "__main__":
    unittest.main()
