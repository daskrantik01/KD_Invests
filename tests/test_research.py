import csv
from datetime import date, datetime, timedelta
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zoneinfo import ZoneInfo

from openpyxl import load_workbook
import pandas as pd

from kd_invests.research.analysis import METRICS, analyze, effective_result
from kd_invests.research.events import load_events
from kd_invests.research.export import export_workbook
from kd_invests.research.provider import collect
from kd_invests.research.store import Store, select_company
from kd_invests.research.universe import UniverseError, fetch_universe


def listing(isin="INE000A01012", nse="TEST", bse="TESTB"):
    return {"isin": isin, "name": "Test Ltd", "nse": nse, "nse_series": "EQ",
            "bse": bse, "bse_code": "500001", "bse_group": "A"}


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2026-01-01", "2026-12-23", freq="B")
        self.history = pd.DataFrame({"Close": range(100, 100 + len(self.dates))}, index=self.dates)
        self.info = {"revenueGrowth": .1, "earningsGrowth": .1, "operatingMargins": .1,
                     "returnOnEquity": .1, "freeCashflow": 10, "totalRevenue": 100,
                     "debtToEquity": 100, "trailingPE": 20}

    def test_scoring_frequencies_and_current_day_exclusion(self):
        self.assertEqual(sum(m[0] for m in METRICS.values()), 100)
        history = pd.concat([self.history, pd.DataFrame({"Close": [9999]},
                                                       index=pd.to_datetime(["2026-12-24"]))])
        result = analyze(self.info, history, date(2026, 12, 24))
        self.assertEqual(result["coverage"], 90)
        self.assertEqual(result["price_date"], "2026-12-23")
        self.assertIsNotNone(result["score"])
        self.assertEqual(result["up_frequency"], 1)
        self.assertEqual(result["wins"] + result["losses"] + result["flat"], result["windows"])

    def test_news_missing_negative_and_expired(self):
        base = analyze(self.info, self.history, date(2026, 12, 24))
        event = {"date": "2026-12-20", "sentiment": -1}
        negative = analyze(self.info, self.history, date(2026, 12, 24), [event])
        self.assertEqual(negative["coverage"], 100)
        self.assertLess(negative["score"], base["score"])
        event["date"] = "2026-11-01"
        self.assertEqual(analyze(self.info, self.history, date(2026, 12, 24), [event])["coverage"], 90)

    def test_cached_news_and_price_expire_at_reporting_time(self):
        event = {"date": "2026-12-03", "sentiment": 1}
        result = {"analysis": analyze(self.info, self.history, date(2026, 12, 24), [event]),
                  "reviewed_events": [event]}
        self.assertEqual(result["analysis"]["coverage"], 100)
        refreshed = effective_result(result, date(2026, 12, 25))
        self.assertEqual(refreshed["analysis"]["coverage"], 90)
        self.assertIsNotNone(refreshed["analysis"]["score"])
        self.assertIsNone(effective_result(result, date(2027, 1, 10))["analysis"]["score"])
        self.assertEqual(result["analysis"]["coverage"], 100)

    def test_stale_and_incomplete_not_ranked(self):
        self.assertIsNone(analyze(self.info, self.history, date(2027, 1, 10))["score"])
        self.assertIsNone(analyze({}, self.history, date(2026, 12, 24))["score"])
        financial = analyze({**self.info, "sector": "Financial Services"}, self.history, date(2026, 12, 24))
        self.assertIsNone(financial["components"]["debt_to_equity"]["value"])

    def test_bad_values_are_missing(self):
        result = analyze({**self.info, "trailingPE": -1, "debtToEquity": float("nan")},
                         self.history, date(2026, 12, 24))
        self.assertIsNone(result["components"]["pe"]["value"])
        self.assertIsNone(result["components"]["debt_to_equity"]["value"])


class StoreAndExportTests(unittest.TestCase):
    def test_universe_resync_and_excel(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(str(Path(tmp) / "research.db"))
            one = listing()
            two = listing("INE000B01010", "OTHER", "OTHERB")
            store.replace_universe([one, two], ["test issue"], "now")
            with self.assertRaises(ValueError):
                store.replace_universe([], [], "later")
            today = datetime.now(ZoneInfo("Asia/Kolkata")).date()
            components = {key: {"weight": weight, "value": .5, "points": 5.5}
                          for key, (weight, _, _) in METRICS.items()}
            components["reviewed_news"].update(value=None, points=None)
            result = {"analysis": {"score": 55, "coverage": 90, "components": components,
                                   "price_date": (today - timedelta(days=1)).isoformat()}, "news": [],
                      "errors": ["not available"], "yahoo_symbol": "TEST.NS"}
            store.save(one["isin"], result, "now")
            self.assertEqual(select_company(store.rows(), "test")["isin"], one["isin"])
            path = str(Path(tmp) / "test.xlsx")
            export_workbook(path, store.rows(), store.metadata())
            book = load_workbook(path)
            self.assertEqual(book["Ranking"]["B2"].value, one["isin"])
            self.assertEqual(book["Ranking"]["J2"].value, 55)
            self.assertIsNone(book["Ranking"]["A3"].value)
            self.assertEqual(book["Issues"].max_row, 3)
            store.replace_universe([{**one, "nse": "NEW"}], [], "later")
            self.assertEqual(len(store.rows()), 1)
            self.assertIsNone(store.rows()[0]["result"])
            store.close()

    def test_excel_formula_injection_escaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = {**listing(), "name": "=CMD()", "result": None, "scanned_at": None}
            path = str(Path(tmp) / "test.xlsx")
            export_workbook(path, [row], {})
            value = load_workbook(path)["Ranking"]["C2"]
            self.assertEqual(value.value, "'=CMD()")
            self.assertNotEqual(value.data_type, "f")

    def test_event_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            with path.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["isin", "date", "sentiment", "headline", "url"])
                writer.writerow(["INE000A01012", "2026-12-20", "-1", "News", "https://example.com"])
            events = load_events(str(path), {"INE000A01012"}, date(2026, 12, 24))
            self.assertEqual(events["INE000A01012"][0]["sentiment"], -1)
            with self.assertRaises(ValueError):
                load_events(str(path), set(), date(2026, 12, 24))
            with self.assertRaises(ValueError):
                load_events(str(path), {"INE000A01012"}, date(2026, 12, 1))


class UniverseTests(unittest.TestCase):
    @patch("kd_invests.research.universe.requests.Session")
    def test_deduplicates_by_isin_and_rejects_nonordinary(self, session):
        main = "SYMBOL,NAME OF COMPANY,SERIES,ISIN NUMBER\nTEST,Test,EQ,INE000A01012\n"
        sme = "SYMBOL,NAME_OF_COMPANY,SERIES,ISIN_NUMBER\nRIGHT-RE,Rights,ST,INE000C01018\n"
        bse = [{"Status": "Active", "Segment": "Equity", "ISIN_NUMBER": "INE000A01012",
                "scrip_id": "TESTB", "SCRIP_CD": "500001", "GROUP": "A"}]
        responses = [Mock(text=main), Mock(text=sme), Mock(json=Mock(return_value=bse))]
        session.return_value.get.side_effect = responses
        companies, issues = fetch_universe()
        self.assertEqual(len(companies), 1)
        self.assertEqual(companies[0]["bse"], "TESTB")
        self.assertEqual(len(issues), 1)

    @patch("kd_invests.research.universe.requests.Session")
    def test_malformed_exchange_list_fails_closed(self, session):
        responses = [Mock(text="error"), Mock(text="error"), Mock(json=Mock(return_value=[]))]
        session.return_value.get.side_effect = responses
        with self.assertRaises(UniverseError):
            fetch_universe()


class ProviderTests(unittest.TestCase):
    @patch("kd_invests.research.provider.yf.Ticker")
    def test_falls_back_to_bse_and_records_failures(self, ticker):
        broken = Mock()
        broken.history.side_effect = ValueError("unavailable")
        good = Mock()
        dates = pd.date_range("2026-01-01", "2026-12-23", freq="B")
        good.history.return_value = pd.DataFrame({"Close": range(100, 100 + len(dates))}, index=dates)
        good.info = {"quoteType": "EQUITY", "revenueGrowth": .1}
        good.news = [{"content": {"title": "Headline", "canonicalUrl": {"url": "https://example.com"},
                                  "provider": {"displayName": "Source"}, "pubDate": "2026-12-20"}}]
        ticker.side_effect = [broken, good]
        result = collect(listing(), date(2026, 12, 24))
        self.assertEqual(result["yahoo_symbol"], "TESTB.BO")
        self.assertIn("unavailable", result["errors"][0])
        self.assertEqual(result["news"][0]["title"], "Headline")
        self.assertIsNone(result["analysis"]["score"])

    @patch("kd_invests.research.provider.yf.Ticker")
    def test_non_equity_provider_match_not_ranked(self, ticker):
        ticker.return_value.history.return_value = pd.DataFrame(
            {"Close": [1]}, index=pd.to_datetime(["2026-12-23"])
        )
        ticker.return_value.info = {"quoteType": "ETF"}
        result = collect(listing(), date(2026, 12, 24))
        self.assertIsNone(result["analysis"])
        self.assertEqual(len(result["errors"]), 2)


if __name__ == "__main__":
    unittest.main()
