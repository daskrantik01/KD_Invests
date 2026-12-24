from datetime import date, datetime, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from kd_invests import engine, optimizer, report
from kd_invests.ledger import IST, Trade, build_book
from kd_invests.market import Quote

from support import CONFIG, make_config


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name) / "reports"
        self.config = make_config(self, CONFIG.replace("max_position_pct = 20", "max_position_pct = 50"))
        random = np.random.default_rng(1)
        index = pd.bdate_range("2025-06-02", periods=260)
        columns = ["AAA", "BBB", "M&M", "NIFTYBEES.NS"]
        moves = random.normal(0.0005, 0.012, size=(len(index), len(columns)))
        self.closes = pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), index=index, columns=columns)

    def snapshot(self, created, trades):
        book = build_book(150000.0, trades)
        last = self.closes.iloc[-1]
        quotes = {symbol: Quote(float(last[symbol]), datetime(2026, 6, 1, tzinfo=timezone.utc)) for symbol in last.index}
        history = engine.nav_history(150000.0, created, trades, self.closes)
        nav = book.cash + sum(position.quantity * last[symbol] for symbol, position in book.positions.items())
        return engine.Snapshot(date(2026, 6, 1), trades, book, quotes, self.closes, self.closes, history, nav, nav)

    def test_writes_every_chart_for_a_portfolio_with_history(self):
        day = self.closes.index[5]
        trades = [Trade(datetime.combine(day.date(), datetime.min.time(), IST), "AAA", "BUY", 200,
                        float(self.closes["AAA"].loc[day]), 20.0, "manual", "")]
        snap = self.snapshot(self.closes.index[0].date(), trades)
        paths, skipped = report.write(self.config, snap, optimizer.plan(self.closes, self.config), self.out)
        self.assertEqual(
            [path.name for path in paths], ["performance.png", "drawdown.png", "allocation.png", "frontier.png"])
        self.assertEqual(skipped, [])
        for path in paths:
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(path.stat().st_size, 5000)

    def test_new_portfolio_without_targets_still_gets_an_allocation_chart(self):
        snap = self.snapshot(self.closes.index[-1].date(), [])
        paths, skipped = report.write(self.config, snap, None, self.out)
        self.assertEqual([path.name for path in paths], ["allocation.png"])
        self.assertEqual(len(skipped), 2)


if __name__ == "__main__":
    unittest.main()
