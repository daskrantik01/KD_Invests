import json
import os
import unittest
from unittest.mock import MagicMock, patch

import requests

from kd_invests.agent import AgentError, parse, propose

from support import make_config


def reply(content):
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": content}}]}
    return response


class ParseTests(unittest.TestCase):
    def test_reads_orders_and_ignores_the_models_thinking(self):
        content = '<think>{"orders": "not this"}</think>\n{"orders": [{"symbol": " infy ", "side": "buy", ' \
                  '"quantity": 3, "reason": " Below target. "}], "notes": "One order."}'
        proposals, notes = parse(content)
        [proposal] = proposals
        self.assertEqual(
            (proposal.symbol, proposal.side, proposal.quantity, proposal.source, proposal.reason),
            ("INFY", "BUY", 3, "agent", "Below target."),
        )
        self.assertEqual(notes, "One order.")
        self.assertEqual(parse('{"orders": [], "notes": "Nothing to do."}'), ([], "Nothing to do."))

    def test_one_malformed_order_rejects_the_whole_reply(self):
        good = {"symbol": "INFY", "side": "BUY", "quantity": 1, "reason": ""}
        cases = {
            "did not reply with JSON": "I would buy INFY.",
            'no "orders" list': '{"notes": "x"}',
            "not an object": '{"orders": ["BUY INFY"]}',
            "malformed order": json.dumps({"orders": [good, {"symbol": "INFY", "quantity": 1}]}),
            "whole-share quantity": json.dumps({"orders": [dict(good, quantity=1.5)]}),
            "whole-share quantity ": json.dumps({"orders": [dict(good, quantity=-2)]}),
            "whole-share quantity  ": json.dumps({"orders": [dict(good, quantity=True)]}),
            "unknown side": json.dumps({"orders": [dict(good, side="SHORT")]}),
        }
        for message, content in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(AgentError, message.strip()):
                parse(content)


class ProposeTests(unittest.TestCase):
    def setUp(self):
        self.config = make_config(self)

    @patch("kd_invests.agent.requests.post")
    def test_sends_guidelines_state_and_a_strict_schema_to_the_configured_endpoint(self, post):
        post.return_value = reply('{"orders": [], "notes": ""}')
        with patch.dict(os.environ, {"KD_INVESTS_LLM_API_KEY": "secret"}):
            self.assertEqual(propose(self.config, {"cash": 1}), ([], ""))
        url, = post.call_args.args
        request = post.call_args.kwargs
        self.assertEqual(url, "http://localhost:11434/v1/chat/completions")
        self.assertEqual(request["headers"], {"Authorization": "Bearer secret"})
        body = request["json"]
        self.assertEqual(body["model"], "qwen3:4b")
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertIn("Hold for months.", body["messages"][0]["content"])
        self.assertEqual(json.loads(body["messages"][1]["content"]), {"cash": 1})

    @patch("kd_invests.agent.requests.post")
    def test_no_key_means_no_authorization_header(self, post):
        post.return_value = reply('{"orders": [], "notes": ""}')
        with patch.dict(os.environ, {}, clear=True):
            propose(self.config, {})
        self.assertEqual(post.call_args.kwargs["headers"], {})

    @patch("kd_invests.agent.requests.post")
    def test_endpoint_failures_are_reported_not_treated_as_no_orders(self, post):
        post.side_effect = requests.ConnectionError("refused")
        with self.assertRaisesRegex(AgentError, "Could not reach the model"):
            propose(self.config, {})
        post.side_effect = None
        post.return_value = MagicMock(**{"json.return_value": {"error": "overloaded"}})
        with self.assertRaisesRegex(AgentError, "unexpected response"):
            propose(self.config, {})
        post.return_value = reply(None)
        with self.assertRaisesRegex(AgentError, "unexpected response"):
            propose(self.config, {})


if __name__ == "__main__":
    unittest.main()
