"""Shared fixtures: a small valid configuration."""

from pathlib import Path
import tempfile
import textwrap

from kd_invests.config import load


CONFIG = """
[portfolio]
starting_cash = 150000

[risk]
max_position_pct = 20
max_order_value = 30000
min_cash_pct = 5
max_positions = 3
min_holding_days = 21
stop_loss_pct = 15
max_drawdown_pct = 20
max_orders_per_run = 3

[profit_booking]
min_position_value = 10000
trigger_pct = 5

[costs]
buy_pct = 0.1
sell_pct = 0.1
sell_flat = 15

[optimizer]
target_return_pct = 12

[agent]
guidelines = "Hold for months."

[[ideas]]
symbol = "AAA"
thesis = "First idea."
expected_return_pct = 14

[[ideas]]
symbol = "BBB"
thesis = "Second idea."

[[ideas]]
symbol = "M&M"
thesis = "Third idea."
expected_return_pct = 10
"""


def write_config(test, text: str = CONFIG) -> Path:
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    path = Path(directory.name) / "portfolio.toml"
    path.write_text(textwrap.dedent(text))
    return path


def make_config(test, text: str = CONFIG):
    return load(write_config(test, text))
