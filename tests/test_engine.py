from datetime import date, datetime, timezone
import unittest

import pandas as pd

from kd_invests import engine
from kd_invests.ledger import IST, Trade, build_book
from kd_invests.market import MarketDataError, Quote

from support import make_config


def trade(day, symbol, side, quantity, price, charges=0.0):
    return Trade(datetime(2026, 3, day, 11, tzinfo=IST), symbol, side, quantity, price, charges, "manual", "")


# 2 to 6 March 2026 is a Monday-to-Friday week.
DAYS = pd.to_datetime(["2026-03-02", "2026-03-03", "2026-03-04", "2026-03-05", "2026-03-06"])


class NavHistoryTests(unittest.TestCase):
    def setUp(self):
        self.closes = pd.DataFrame(
            {"AAA": [100.0, 110.0, None, 120.0, 90.0], "BBB": [None, 50.0, 55.0, 50.0, 60.0]}, index=DAYS)

    def test_values_cash_plus_holdings_each_day_after_charges(self):
        trades = [trade(3, "AAA", "BUY", 10, 105.0, charges=5.0), trade(5, "AAA", "SELL", 4, 118.0, charges=8.0)]
        history = engine.nav_history(10000.0, date(2026, 3, 2), trades, self.closes)
        cash_after_buy = 10000 - 1050 - 5
        cash_after_sell = cash_after_buy + 472 - 8
        self.assertEqual(list(history.index), list(DAYS))
        self.assertEqual(
            list(history),
            [10000.0, cash_after_buy + 1100, cash_after_buy + 1100, cash_after_sell + 720, cash_after_sell + 540],
        )

    def test_starts_at_creation_and_counts_a_weekend_trade_from_the_next_session(self):
        weekend = Trade(datetime(2026, 2, 28, 11, tzinfo=IST), "AAA", "BUY", 10, 100.0, 0.0, "manual", "")
        history = engine.nav_history(10000.0, date(2026, 2, 28), [weekend], self.closes)
        self.assertEqual(history.iloc[0], 10000.0)
        self.assertEqual(history.iloc[1], 9000.0 + 1100.0)
        later = engine.nav_history(10000.0, date(2026, 3, 4), [], self.closes)
        self.assertEqual(list(later.index), list(DAYS[2:]))
        self.assertEqual(list(later), [10000.0] * 3)

    def test_holding_with_no_price_is_an_error_not_a_zero(self):
        with self.assertRaisesRegex(MarketDataError, "gaps"):
            engine.nav_history(10000.0, date(2026, 3, 2), [trade(2, "BBB", "BUY", 1, 50.0)], self.closes)


class StateTests(unittest.TestCase):
    def snapshot(self, trades, prices, today=date(2026, 3, 30)):
        index = pd.date_range("2025-12-01", "2026-03-30", freq="B")
        adjusted = pd.DataFrame({"AAA": 100.0, "BBB": 50.0, "M&M": 200.0}, index=index)
        adjusted.loc[adjusted.index >= "2026-03-10", "AAA"] = 110.0
        book = build_book(150000.0, trades)
        quotes = {symbol: Quote(price, datetime(2026, 3, 30, 6, tzinfo=timezone.utc)) for symbol, price in prices.items()}
        nav = book.cash + sum(position.quantity * prices[symbol] for symbol, position in book.positions.items())
        return engine.Snapshot(today, trades, book, quotes, adjusted, adjusted, pd.Series(dtype=float), nav, 160000.0)

    def test_model_sees_holdings_targets_limits_and_what_it_may_sell(self):
        config = make_config(self)
        trades = [trade(2, "AAA", "BUY", 100, 100.0), trade(20, "AAA", "BUY", 50, 100.0), trade(20, "BBB", "BUY", 10, 50.0)]
        snap = self.snapshot(trades, {"AAA": 110.0, "BBB": 40.0, "M&M": 200.0})
        state = engine.agent_state(config, snap, {"AAA": 0.19, "BBB": 0.3})
        self.assertEqual(state["cash"], 134500.0)
        self.assertEqual(state["portfolio_value"], 151400.0)
        self.assertEqual(state["drawdown_from_peak_pct"], 5.4)
        self.assertEqual(state["limits"]["max_order_value"], 30000.0)
        aaa, bbb = state["positions"]
        self.assertEqual((aaa["quantity"], aaa["gain_pct"], aaa["sellable_quantity"]), (150, 10.0, 100))
        self.assertEqual((aaa["weight_pct"], aaa["target_weight_pct"]), (10.9, 19.0))
        self.assertEqual((bbb["gain_pct"], bbb["sellable_quantity"]), (-20.0, 10))
        ideas = {idea["symbol"]: idea for idea in state["ideas"]}
        self.assertEqual(ideas["AAA"]["return_1m_pct"], 10.0)
        self.assertEqual(ideas["BBB"]["return_3m_pct"], 0.0)
        self.assertEqual((ideas["M&M"]["weight_pct"], ideas["M&M"]["target_weight_pct"]), (0.0, 0.0))
        self.assertEqual(ideas["M&M"]["thesis"], "Third idea.")

    def test_no_targets_are_shown_when_the_optimiser_has_none(self):
        state = engine.agent_state(make_config(self), self.snapshot([], {"AAA": 1.0, "BBB": 1.0, "M&M": 1.0}), None)
        self.assertIsNone(state["ideas"][0]["target_weight_pct"])
        self.assertEqual(state["positions"], [])


if __name__ == "__main__":
    unittest.main()
