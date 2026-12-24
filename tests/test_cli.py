from contextlib import closing, redirect_stderr, redirect_stdout
from datetime import date, datetime, timedelta, timezone
from io import StringIO
import json
import unittest
from unittest.mock import patch

import pandas as pd
from yfinance.exceptions import YFRateLimitError

from kd_invests.cli import main
from kd_invests.config import load
from kd_invests.ledger import Ledger
from kd_invests.market import Quote
from kd_invests.risk import BUY, Proposal

from support import CONFIG, write_config
from test_execution import FakeKite, state


PRICES = {"AAA": 1000.0, "BBB": 500.0, "M&M": 2000.0, "NIFTYBEES.NS": 250.0}


def daily_prices(symbols, start):
    index = pd.bdate_range(start, date.today())
    frame = pd.DataFrame({symbol: PRICES[symbol] for symbol in symbols}, index=index)
    return frame, frame


def fresh_quotes(symbols):
    return {symbol: Quote(PRICES[symbol], datetime.now(timezone.utc)) for symbol in symbols}


def stale_quotes(symbols):
    return {symbol: Quote(PRICES[symbol], datetime.now(timezone.utc) - timedelta(hours=3)) for symbol in symbols}


class CliTests(unittest.TestCase):
    @patch("kd_invests.cli.kite.read_account")
    def test_account_json(self, read_account):
        read_account.return_value = [{"quantity": 3}]
        output = StringIO()
        with redirect_stdout(output):
            result = main(["kite", "account", "holdings"])
        self.assertEqual(result, 0)
        self.assertEqual(json.loads(output.getvalue()), [{"quantity": 3}])
        read_account.assert_called_once_with("holdings")

    @patch("kd_invests.cli.market.write_history", side_effect=ValueError("provider failed"))
    def test_provider_errors_are_visible(self, _history):
        error = StringIO()
        with redirect_stderr(error):
            result = main(["history", "TEST.NS", "--start", "2024-01-01", "--end", "2024-02-01"])
        self.assertEqual(result, 1)
        self.assertIn("provider failed", error.getvalue())

    def test_rejects_invalid_date(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
            main(["history", "TEST.NS", "--start", "yesterday", "--end", "2024-02-01"])
        self.assertEqual(exc.exception.code, 2)

    @patch("kd_invests.cli.market.write_history", side_effect=YFRateLimitError())
    def test_rate_limit_is_visible(self, _history):
        error = StringIO()
        with redirect_stderr(error):
            result = main(["history", "TEST.NS", "--start", "2024-01-01", "--end", "2024-02-01"])
        self.assertEqual(result, 1)
        self.assertIn("Rate limited", error.getvalue())


@patch("kd_invests.market.daily_prices", daily_prices)
@patch("kd_invests.market.latest_quotes", fresh_quotes)
class PortfolioCliTests(unittest.TestCase):
    def setUp(self):
        self.config_path = write_config(self)

    def run_cli(self, *arguments):
        output, error = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            code = main([*arguments, "--config", str(self.config_path)])
        return code, output.getvalue(), error.getvalue()

    def trades(self):
        with closing(Ledger.open(load(self.config_path).database)) as ledger:
            return [(trade.side, trade.quantity, trade.symbol, trade.source) for trade in ledger.trades()]

    def set_config(self, old, new):
        self.assertIn(old, CONFIG)
        self.config_path.write_text(self.config_path.read_text().replace(old.strip(), new.strip()))

    def test_paper_portfolio_takes_checked_manual_trades(self):
        self.assertEqual(self.run_cli("portfolio", "init")[0], 0)
        code, output, _ = self.run_cli("trade", "buy", "aaa", "10", "--reason", "first")
        self.assertEqual(code, 0)
        self.assertIn("APPROVED", output)
        code, output, _ = self.run_cli("trade", "BUY", "BBB", "100")
        self.assertEqual(code, 1)
        self.assertIn("REJECTED", output)
        self.assertEqual(self.trades(), [("BUY", 10, "AAA", "manual")])
        code, output, _ = self.run_cli("portfolio", "show")
        self.assertEqual(code, 0)
        self.assertIn("AAA", output)
        self.assertIn("Portfolio (paper)", output)

    def test_commands_explain_a_missing_ledger_or_config(self):
        code, _, error = self.run_cli("portfolio", "show")
        self.assertEqual(code, 1)
        self.assertIn("portfolio init", error)
        output = StringIO()
        with redirect_stderr(output):
            self.assertEqual(main(["optimize", "--config", "/nonexistent/portfolio.toml"]), 1)
        self.assertIn("Config file not found", output.getvalue())

    @patch("kd_invests.cli.agent.propose")
    def test_agent_only_trades_approved_orders_and_only_when_told_to(self, propose):
        propose.return_value = (
            [Proposal("AAA", BUY, 5, "agent", "below target"), Proposal("ZZZ", BUY, 1, "agent", "invented")],
            "note",
        )
        self.run_cli("portfolio", "init")
        code, output, _ = self.run_cli("agent", "run")
        self.assertEqual(code, 0)
        self.assertIn("Add --execute", output)
        self.assertEqual(self.trades(), [])
        code, output, error = self.run_cli("agent", "run", "--execute")
        self.assertEqual(code, 0)
        self.assertIn("not in your ideas", output)
        self.assertIn("No target weights", error)
        self.assertEqual(self.trades(), [("BUY", 5, "AAA", "agent")])
        state_sent = propose.call_args.args[1]
        self.assertEqual([idea["symbol"] for idea in state_sent["ideas"]], ["AAA", "BBB", "M&M"])

    @patch("kd_invests.cli.agent.propose")
    def test_live_orders_wait_for_a_typed_yes(self, propose):
        propose.return_value = ([Proposal("AAA", BUY, 5, "agent", "")], "")
        self.run_cli("portfolio", "init", "--mode", "live")
        kite = FakeKite(working=state("COMPLETE", 5, 1002.0))
        with patch("kd_invests.cli.kite.client", return_value=kite):
            with patch("builtins.input", return_value="y"):
                code, output, _ = self.run_cli("agent", "run", "--execute")
            self.assertEqual((code, kite.placed, self.trades()), (0, [], []))
            self.assertIn("Skipped BUY 5 AAA", output)
            with patch("builtins.input", side_effect=EOFError):
                self.run_cli("agent", "run", "--execute")
            self.assertEqual(kite.placed, [])
            with patch("builtins.input", return_value="yes") as asked:
                code, output, _ = self.run_cli("agent", "run", "--execute")
            self.assertIn("Place LIVE order: BUY 5 AAA at limit ₹1,003.00", asked.call_args.args[0])
        self.assertEqual(len(kite.placed), 1)
        self.assertEqual(self.trades(), [("BUY", 5, "AAA", "agent")])
        self.assertIn("COMPLETE, 5 filled at ₹1,002.00", output)

    @patch("kd_invests.cli.agent.propose")
    def test_auto_approve_trades_without_asking_but_manual_trades_always_ask(self, propose):
        propose.return_value = ([Proposal("AAA", BUY, 5, "agent", "")], "")
        self.set_config('guidelines = "Hold for months."', 'guidelines = "Hold for months."\nauto_approve = true')
        self.run_cli("portfolio", "init", "--mode", "live")
        kite = FakeKite(working=state("COMPLETE", 5, 1002.0))
        with patch("kd_invests.cli.kite.client", return_value=kite):
            with patch("builtins.input", side_effect=AssertionError("must not ask")):
                self.assertEqual(self.run_cli("agent", "run", "--execute")[0], 0)
            self.assertEqual(len(kite.placed), 1)
            with patch("builtins.input", return_value="no"):
                self.run_cli("trade", "BUY", "BBB", "2")
            self.assertEqual(len(kite.placed), 1)

    def test_live_order_is_skipped_when_the_price_is_stale(self):
        self.run_cli("portfolio", "init", "--mode", "live")
        kite = FakeKite(working=state("COMPLETE", 5, 1002.0))
        with patch("kd_invests.cli.kite.client", return_value=kite), \
                patch("kd_invests.market.latest_quotes", stale_quotes), \
                patch("builtins.input", return_value="yes"):
            code, output, _ = self.run_cli("trade", "BUY", "AAA", "5")
        self.assertIn("180 minutes old", output)
        self.assertEqual(kite.placed, [])

    def test_unknown_order_blocks_trading_until_settled_by_hand(self):
        from kiteconnect.exceptions import NetworkException
        self.run_cli("portfolio", "init", "--mode", "live")
        kite = FakeKite(place_error=NetworkException("timed out"), book=[])
        with patch("kd_invests.cli.kite.client", return_value=kite), patch("builtins.input", return_value="yes"), \
                patch("kd_invests.execution.time.sleep"):
            code, _, error = self.run_cli("trade", "BUY", "AAA", "5")
            self.assertEqual(code, 1)
            self.assertIn("reconcile --order 1", error)
            code, _, error = self.run_cli("trade", "BUY", "BBB", "1")
            self.assertEqual(code, 1)
            self.assertIn("Order #1 is unresolved", error)
            self.assertEqual(len(kite.placed), 1)
            code, _, error = self.run_cli("reconcile")
            self.assertEqual(code, 1)
            code, _, error = self.run_cli("reconcile", "--order", "1")
            self.assertIn("--filled", error)
            code, output, _ = self.run_cli("reconcile", "--order", "1", "--filled", "5", "--price", "1001.5")
            self.assertEqual(code, 0)
        self.assertEqual(self.trades(), [("BUY", 5, "AAA", "manual")])
        self.assertEqual(self.run_cli("reconcile")[1].strip(), "Nothing to reconcile.")

    def test_report_writes_charts_and_says_what_it_skipped(self):
        self.run_cli("portfolio", "init")
        out = self.config_path.parent / "charts"
        code, output, _ = self.run_cli("report", "--out", str(out))
        self.assertEqual(code, 0)
        self.assertTrue((out / "allocation.png").exists())
        self.assertIn("Skipped: the efficient frontier", output)


if __name__ == "__main__":
    unittest.main()
