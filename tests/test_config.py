from pathlib import Path
import unittest

from kd_invests.config import ConfigError, load

from support import CONFIG, make_config, write_config


class ConfigTests(unittest.TestCase):
    def test_loads_limits_ideas_and_defaults(self):
        config = make_config(self)
        self.assertEqual(config.universe, ("AAA", "BBB", "M&M"))
        self.assertEqual(config.risk.max_positions, 3)
        self.assertEqual(config.ideas[0].expected_return_pct, 14.0)
        self.assertIsNone(config.ideas[1].expected_return_pct)
        self.assertEqual(config.execution.price_source, "yahoo")
        self.assertFalse(config.agent.auto_approve)
        self.assertEqual(config.database.name, "ledger.db")

    def test_shipped_example_is_valid(self):
        config = load(Path(__file__).parent.parent / "portfolio.example.toml")
        self.assertEqual(config.starting_cash, 150000)
        self.assertEqual(config.profit_booking.trigger_pct, 5)

    def test_rejects_mistakes_instead_of_guessing(self):
        cases = {
            "unknown keys: max_postion_pct": CONFIG.replace("max_position_pct", "max_postion_pct"),
            "missing required keys: stop_loss_pct": CONFIG.replace("stop_loss_pct = 15\n", ""),
            "risk.max_positions must be a int": CONFIG.replace("max_positions = 3", "max_positions = 3.5"),
            "max_drawdown_pct must be between": CONFIG.replace("max_drawdown_pct = 20", "max_drawdown_pct = 0"),
            "NSE trading symbol": CONFIG.replace('symbol = "BBB"', 'symbol = "bbb.ns"'),
            "different symbol": CONFIG.replace('symbol = "BBB"', 'symbol = "AAA"'),
            "Unknown sections": CONFIG + "\n[riskk]\nx = 1\n",
            "price_source must be one of": CONFIG + '\n[execution]\nprice_source = "nse"\n',
            "not valid TOML": "[portfolio",
        }
        for message, text in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ConfigError, message):
                load(write_config(self, text))

    def test_missing_file_explains_what_to_do(self):
        with self.assertRaisesRegex(ConfigError, "portfolio.example.toml"):
            load("/nonexistent/portfolio.toml")


if __name__ == "__main__":
    unittest.main()
