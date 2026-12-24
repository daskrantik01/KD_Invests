from datetime import date
from io import StringIO
import unittest
from unittest.mock import patch

import pandas as pd

from kd_invests.market import write_history


class MarketHistoryTests(unittest.TestCase):
    def setUp(self):
        self.start = date(2024, 1, 1)
        self.end = date(2024, 2, 1)

    @patch("kd_invests.market.yf.Ticker")
    def test_writes_daily_data_with_explicit_adjustment_policy(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame(
            {
                "Open": [100.0],
                "High": [103.0],
                "Low": [99.0],
                "Close": [102.0],
                "Adj Close": [100.5],
                "Volume": [1000],
                "Dividends": [1.0],
                "Stock Splits": [0.0],
            },
            index=pd.DatetimeIndex(["2024-01-02"]),
        )
        output = StringIO()
        write_history("TEST.NS", self.start, self.end, output)
        ticker.return_value.history.assert_called_once_with(
            start="2024-01-01",
            end="2024-02-01",
            interval="1d",
            auto_adjust=False,
            actions=True,
            raise_errors=True,
        )
        self.assertIn("Date,Open,High,Low,Close,Adj Close,Volume", output.getvalue())
        self.assertIn("2024-01-02,100.0,103.0,99.0,102.0", output.getvalue())

    @patch("kd_invests.market.yf.Ticker")
    def test_rejects_empty_and_incomplete_data(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame()
        with self.assertRaisesRegex(ValueError, "No historical data"):
            write_history("TEST.NS", self.start, self.end, StringIO())
        ticker.return_value.history.return_value = pd.DataFrame({"Open": [1]})
        with self.assertRaisesRegex(ValueError, "missing columns"):
            write_history("TEST.NS", self.start, self.end, StringIO())
        ticker.return_value.history.return_value = pd.DataFrame(
            {"Open": [1], "High": [1], "Low": [1], "Close": [None], "Volume": [1]}
        )
        with self.assertRaisesRegex(ValueError, "missing OHLCV"):
            write_history("TEST.NS", self.start, self.end, StringIO())

    @patch("kd_invests.market.yf.Ticker")
    def test_rejects_invalid_input_without_network(self, ticker):
        for symbol, start, end in [
            ("../invalid", self.start, self.end),
            ("TEST.NS", self.end, self.start),
        ]:
            with self.subTest(symbol=symbol), self.assertRaises(ValueError):
                write_history(symbol, start, end, StringIO())
        ticker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
