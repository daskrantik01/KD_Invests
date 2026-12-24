from datetime import datetime
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from kd_invests import kite


class KiteTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "config" / "session.json"

    @patch("kd_invests.kite.KiteConnect")
    def test_login_saves_only_session_with_private_permissions(self, client):
        client.return_value.generate_session.return_value = {"access_token": "access"}
        kite.save_session("key", "secret", "request", self.path)
        client.return_value.generate_session.assert_called_once_with("request", api_secret="secret")
        self.assertEqual(json.loads(self.path.read_text()), {"api_key": "key", "access_token": "access"})
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        self.assertNotIn("secret", self.path.read_text())
        self.assertNotIn("request", self.path.read_text())

    @patch("kd_invests.kite.KiteConnect")
    def test_account_calls_only_selected_read_endpoint(self, client):
        self.path.parent.mkdir()
        self.path.write_text('{"api_key":"key","access_token":"access"}')
        client.return_value.holdings.return_value = [{"tradingsymbol": "TEST"}]
        self.assertEqual(kite.read_account("holdings", self.path), [{"tradingsymbol": "TEST"}])
        client.return_value.set_access_token.assert_called_once_with("access")
        client.return_value.holdings.assert_called_once_with()
        client.return_value.place_order.assert_not_called()

    @patch("kd_invests.kite.KiteConnect")
    def test_failed_login_does_not_replace_existing_session(self, client):
        self.path.parent.mkdir()
        self.path.write_text('{"api_key":"existing","access_token":"existing"}')
        client.return_value.generate_session.return_value = {}
        with self.assertRaisesRegex(ValueError, "did not return"):
            kite.save_session("key", "secret", "request", self.path)
        self.assertEqual(json.loads(self.path.read_text())["api_key"], "existing")

    def test_missing_corrupt_and_incomplete_session_are_errors(self):
        with self.assertRaisesRegex(ValueError, "No Kite session"):
            kite.read_account("holdings", self.path)
        self.path.parent.mkdir()
        self.path.write_text("invalid json")
        with self.assertRaisesRegex(ValueError, "invalid"):
            kite.read_account("holdings", self.path)
        self.path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "incomplete"):
            kite.read_account("holdings", self.path)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            kite.read_account("place_order", self.path)

    def test_json_date_serialization(self):
        self.assertEqual(kite.json_default(datetime(2024, 1, 2, 3, 4)), "2024-01-02T03:04:00")
        with self.assertRaises(TypeError):
            kite.json_default(object())


if __name__ == "__main__":
    unittest.main()
