from datetime import date, datetime
from pathlib import Path
import tempfile
import unittest

from kd_invests.ledger import IST, Ledger, LedgerError, Trade, build_book


def trade(day, symbol, side, quantity, price, charges=0.0, source="manual"):
    return Trade(datetime(2026, 1, day, 10, tzinfo=IST), symbol, side, quantity, price, charges, source, "")


class BookTests(unittest.TestCase):
    def test_sells_consume_oldest_lots_first(self):
        book = build_book(100000, [
            trade(1, "AAA", "BUY", 10, 100, charges=2),
            trade(10, "AAA", "BUY", 10, 120, charges=2),
            trade(25, "AAA", "SELL", 15, 130, charges=5),
        ])
        position = book.positions["AAA"]
        self.assertEqual(position.quantity, 5)
        self.assertEqual(position.average_cost, 120)
        self.assertEqual(book.realised, 10 * 30 + 5 * 10)
        self.assertEqual(book.cash, 100000 - 1002 - 1202 + 1950 - 5)
        self.assertEqual(book.charges, 9)

    def test_only_shares_held_long_enough_count_as_aged(self):
        book = build_book(100000, [trade(1, "AAA", "BUY", 10, 100), trade(20, "AAA", "BUY", 4, 100)])
        position = book.positions["AAA"]
        self.assertEqual(position.aged_quantity(date(2026, 1, 21), 21), 0)
        self.assertEqual(position.aged_quantity(date(2026, 1, 22), 21), 10)
        self.assertEqual(position.aged_quantity(date(2026, 2, 10), 21), 14)

    def test_profit_booking_sale_resets_the_reference_until_the_position_closes(self):
        trades = [trade(1, "AAA", "BUY", 20, 500), trade(25, "AAA", "SELL", 1, 525, source="profit_booking")]
        self.assertEqual(build_book(100000, trades).positions["AAA"].reference_price, 525)
        trades += [trade(26, "AAA", "SELL", 19, 530), trade(27, "AAA", "BUY", 5, 540)]
        self.assertEqual(build_book(100000, trades).positions["AAA"].reference_price, 540)

    def test_selling_more_than_held_is_an_error(self):
        with self.assertRaisesRegex(LedgerError, "more AAA than it holds"):
            build_book(100000, [trade(1, "AAA", "BUY", 1, 100), trade(2, "AAA", "SELL", 2, 100)])


class LedgerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "data" / "ledger.db"

    def test_trades_and_settings_survive_reopening(self):
        ledger = Ledger.create(self.path, "paper", 150000)
        ledger.record_trade("AAA", "BUY", 3, 101.5, 0.4, "agent", "why")
        ledger.close()
        ledger = Ledger.open(self.path)
        self.addCleanup(ledger.close)
        self.assertEqual((ledger.mode, ledger.starting_cash), ("paper", 150000.0))
        [saved] = ledger.trades()
        self.assertEqual((saved.symbol, saved.quantity, saved.price, saved.source), ("AAA", 3, 101.5, "agent"))
        self.assertEqual(saved.executed_at.tzinfo is not None, True)

    def test_refuses_to_overwrite_or_open_a_missing_ledger(self):
        Ledger.create(self.path, "paper", 1000).close()
        with self.assertRaisesRegex(LedgerError, "already exists"):
            Ledger.create(self.path, "live", 1000)
        with self.assertRaisesRegex(LedgerError, "portfolio init"):
            Ledger.open(self.path.with_name("other.db"))

    def test_order_stays_unresolved_until_settled_and_settles_once(self):
        ledger = Ledger.create(self.path, "live", 150000)
        self.addCleanup(ledger.close)
        order_id = ledger.add_order("AAA", "BUY", 5, 100.0, "agent", "why", "kdtag")
        ledger.update_order(order_id, "open", broker_order_id="B1")
        self.assertEqual([row["id"] for row in ledger.unresolved_orders()], [order_id])
        with self.assertRaisesRegex(LedgerError, "between 0 and 5"):
            ledger.settle_order(order_id, 6, 100.0, 0.0, "x")
        with self.assertRaisesRegex(LedgerError, "positive price"):
            ledger.settle_order(order_id, 2, None, 0.0, "x")
        ledger.settle_order(order_id, 2, 99.5, 0.3, "CANCELLED")
        self.assertEqual(ledger.unresolved_orders(), [])
        [fill] = ledger.trades()
        self.assertEqual((fill.quantity, fill.price, fill.source), (2, 99.5, "agent"))
        self.assertEqual(ledger.order(order_id)["broker_order_id"], "B1")
        with self.assertRaisesRegex(LedgerError, "already settled"):
            ledger.settle_order(order_id, 1, 99.0, 0.0, "x")


if __name__ == "__main__":
    unittest.main()
