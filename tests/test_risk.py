from datetime import date, datetime, timedelta
import unittest

from kd_invests.ledger import IST, Trade, build_book
from kd_invests.risk import BUY, SELL, Proposal, charges, limit_price, profit_booking, review

from support import make_config


TODAY = date(2026, 3, 1)


def bought(symbol, quantity, price, days_ago, source="manual", side=BUY):
    when = datetime.combine(TODAY - timedelta(days=days_ago), datetime.min.time(), IST)
    return Trade(when, symbol, side, quantity, price, 0.0, source, "")


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(self)
        self.prices = {"AAA": 1000.0, "BBB": 500.0, "M&M": 2000.0, "ZZZ": 100.0}

    def check(self, proposals, trades=(), nav=150000.0, peak=150000.0, prices=None):
        book = build_book(150000.0, list(trades))
        return review(proposals, book, prices or self.prices, nav, peak, self.config, TODAY)

    def violations(self, proposal, **options):
        return "; ".join(self.check([proposal], **options)[0].violations)

    def test_approves_an_order_inside_every_limit_at_a_capped_price(self):
        [decision] = self.check([Proposal("AAA", BUY, 20, "agent", "")])
        self.assertTrue(decision.approved)
        self.assertAlmostEqual(decision.price, 1003.0)
        self.assertAlmostEqual(limit_price(1000, SELL, 0.3), 997.0)

    def test_each_buy_limit_rejects_on_its_own(self):
        self.assertIn("exceeds the 30,000 limit", self.violations(Proposal("BBB", BUY, 61, "agent", "")))
        self.assertIn("exceed 20% of the portfolio", self.violations(
            Proposal("AAA", BUY, 11, "agent", ""), trades=[bought("AAA", 20, 1000, 5)]))
        self.assertIn("not in your ideas", self.violations(Proposal("ZZZ", BUY, 1, "agent", "")))
        self.assertIn("not in your ideas", self.violations(Proposal("QQQ", BUY, 1, "agent", "")))
        self.assertIn("buying halts at 20%", self.violations(
            Proposal("AAA", BUY, 1, "agent", ""), nav=120000.0, peak=150000.0))
        self.assertEqual("", self.violations(Proposal("AAA", BUY, 1, "agent", ""), nav=121000.0, peak=150000.0))

    def test_cash_floor_counts_earlier_orders_in_the_run(self):
        mostly_invested = [bought("ZZZ", 1000, 100, 5)]
        first = Proposal("AAA", BUY, 29, "agent", "")
        decisions = self.check([first, Proposal("BBB", BUY, 28, "agent", "")], trades=mostly_invested)
        self.assertTrue(decisions[0].approved)
        self.assertEqual(decisions[1].violations, ["would leave cash below 5% of the portfolio"])
        decisions = self.check([first, Proposal("BBB", BUY, 26, "agent", "")], trades=mostly_invested)
        self.assertTrue(decisions[1].approved)
        self.assertTrue(self.check([Proposal("BBB", BUY, 28, "agent", "")], trades=mostly_invested)[0].approved)

    def test_position_count_duplicates_and_run_limit(self):
        held = [bought("AAA", 1, 1000, 5), bought("BBB", 1, 500, 5), bought("M&M", 1, 2000, 5)]
        self.assertTrue(self.check([Proposal("AAA", BUY, 1, "agent", "")], trades=held)[0].approved)
        decisions = self.check([Proposal("AAA", BUY, 1, "a", ""), Proposal("AAA", BUY, 1, "a", "")])
        self.assertEqual([d.approved for d in decisions], [True, False])
        self.assertIn("one order per symbol", decisions[1].violations[0])
        many = [Proposal(symbol, SELL, 1, "a", "") for symbol in ("AAA", "BBB", "M&M")]
        aged = [bought("AAA", 1, 1000, 30), bought("BBB", 1, 500, 30), bought("M&M", 1, 2000, 30)]
        decisions = self.check(many + [Proposal("AAA", BUY, 1, "a", "")], trades=aged)
        self.assertEqual([d.approved for d in decisions[:3]], [True, True, True])
        self.assertIn("limit of 3 orders per run", "; ".join(decisions[3].violations))

    def test_a_fourth_position_is_refused(self):
        config = make_config(self)
        book = build_book(150000.0, [bought("AAA", 1, 1000, 5), bought("BBB", 1, 500, 5), bought("ZZZ", 1, 100, 5)])
        [decision] = review([Proposal("M&M", BUY, 1, "a", "")], book, self.prices, 150000.0, 150000.0, config, TODAY)
        self.assertIn("limit of 3 positions", "; ".join(decision.violations))

    def test_sells_wait_21_days_unless_the_stop_loss_is_hit(self):
        young = [bought("AAA", 10, 1000, 20)]
        self.assertIn("held for 21+ days", self.violations(Proposal("AAA", SELL, 1, "agent", ""), trades=young))
        self.assertEqual("", self.violations(Proposal("AAA", SELL, 10, "agent", ""), trades=[bought("AAA", 10, 1000, 21)]))
        mixed = [bought("AAA", 4, 1000, 30), bought("AAA", 6, 1000, 3)]
        self.assertEqual("", self.violations(Proposal("AAA", SELL, 4, "agent", ""), trades=mixed))
        self.assertIn("only 4 share(s)", self.violations(Proposal("AAA", SELL, 5, "agent", ""), trades=mixed))
        fallen = dict(self.prices, AAA=850.0)
        self.assertEqual("", self.violations(Proposal("AAA", SELL, 10, "agent", ""), trades=young, prices=fallen))
        almost = dict(self.prices, AAA=851.0)
        self.assertNotEqual("", self.violations(Proposal("AAA", SELL, 10, "agent", ""), trades=young, prices=almost))

    def test_cannot_sell_what_is_not_held_or_trade_nonsense(self):
        self.assertIn("holds only 0", self.violations(Proposal("AAA", SELL, 1, "agent", "")))
        self.assertIn("positive whole number", self.violations(Proposal("AAA", BUY, 0, "agent", "")))
        self.assertIn("BUY or SELL", self.violations(Proposal("AAA", "SHORT", 1, "agent", "")))

    def test_sells_are_reviewed_first_so_their_cash_can_fund_buys(self):
        decisions = self.check(
            [Proposal("BBB", BUY, 1, "a", ""), Proposal("AAA", SELL, 1, "a", "")], trades=[bought("AAA", 1, 1000, 30)])
        self.assertEqual([d.proposal.side for d in decisions], [SELL, BUY])

    def test_charges_follow_the_configured_rates(self):
        self.assertAlmostEqual(charges(self.config.costs, BUY, 10000), 10.0)
        self.assertAlmostEqual(charges(self.config.costs, SELL, 10000), 25.0)


class ProfitBookingTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(self)

    def proposals(self, trades, price):
        return profit_booking(build_book(150000.0, trades), {"AAA": price}, self.config, TODAY)

    def test_sells_about_the_profit_once_a_large_holding_gains_five_percent(self):
        [proposal] = self.proposals([bought("AAA", 20, 500, 25)], 525.0)
        self.assertEqual((proposal.side, proposal.quantity, proposal.source), (SELL, 1, "profit_booking"))
        [larger] = self.proposals([bought("AAA", 40, 500, 25)], 525.0)
        self.assertEqual(larger.quantity, 2)

    def test_does_nothing_below_the_trigger_the_size_or_the_holding_period(self):
        self.assertEqual(self.proposals([bought("AAA", 20, 500, 25)], 524.9), [])
        self.assertEqual(self.proposals([bought("AAA", 19, 500, 25)], 525.0), [])
        self.assertEqual(self.proposals([bought("AAA", 20, 500, 20)], 525.0), [])

    def test_next_trigger_is_measured_from_the_last_profit_sale(self):
        trades = [bought("AAA", 40, 500, 30), bought("AAA", 2, 525, 2, source="profit_booking", side=SELL)]
        self.assertEqual(self.proposals(trades, 530.0), [])
        [again] = self.proposals(trades, 552.0)
        self.assertEqual(again.quantity, 2)

    def test_proposed_sale_passes_review(self):
        book = build_book(150000.0, [bought("AAA", 20, 500, 25)])
        proposals = profit_booking(book, {"AAA": 525.0}, self.config, TODAY)
        [decision] = review(proposals, book, {"AAA": 525.0}, 150500.0, 150500.0, self.config, TODAY)
        self.assertTrue(decision.approved)


if __name__ == "__main__":
    unittest.main()
