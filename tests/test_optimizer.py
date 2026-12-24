import unittest

import numpy as np
import pandas as pd

from kd_invests import optimizer
from kd_invests.optimizer import OptimizationError, frontier, minimum_variance

from support import CONFIG, make_config


# Worked example: equities, gold and bonds with a 7.5% return requirement.
MU = np.array([0.10, 0.06, 0.03])
VOLATILITY = np.array([0.18, 0.15, 0.06])
CORRELATION = np.array([[1, 0.15, 0.10], [0.15, 1, 0.05], [0.10, 0.05, 1]])
COV = CORRELATION * np.outer(VOLATILITY, VOLATILITY)


class MinimumVarianceTests(unittest.TestCase):
    def test_unconstrained_cap_matches_the_worked_example(self):
        solution = minimum_variance(MU, COV, 0.075, [1.0, 1.0, 1.0])
        np.testing.assert_allclose(solution.weights, [0.521, 0.285, 0.194], atol=5e-4)
        self.assertAlmostEqual(solution.expected_return, 0.075, places=9)
        self.assertAlmostEqual(solution.variance, 0.01222, places=5)
        self.assertAlmostEqual(solution.volatility, 0.1105, places=4)
        self.assertGreater(solution.eta, 0)
        np.testing.assert_allclose(solution.cap_multipliers, 0, atol=1e-9)

    def test_binding_equity_cap_has_the_published_shadow_price(self):
        solution = minimum_variance(MU, COV, 0.075, [0.43, 1.0, 1.0])
        np.testing.assert_allclose(solution.weights, [0.430, 0.497, 0.073], atol=5e-4)
        self.assertAlmostEqual(solution.variance, 0.01339, places=5)
        self.assertAlmostEqual(solution.volatility, 0.1157, places=4)
        self.assertAlmostEqual(solution.cap_multipliers[0], 0.025847, places=6)
        self.assertLess(solution.residual, 1e-9)

    def test_multiplier_is_the_slope_of_minimum_variance_in_the_cap(self):
        value = lambda cap: minimum_variance(MU, COV, 0.075, [cap, 1.0, 1.0]).variance
        slope = (value(0.43 + 1e-5) - value(0.43 - 1e-5)) / 2e-5
        self.assertAlmostEqual(slope, -minimum_variance(MU, COV, 0.075, [0.43, 1.0, 1.0]).cap_multipliers[0], places=6)
        self.assertAlmostEqual(value(0.44) - value(0.43), -0.000244, places=6)

    def test_reports_infeasible_requests_with_the_reachable_return(self):
        self.assertAlmostEqual(minimum_variance(MU, COV, 0.075, [0.375, 1.0, 1.0]).weights[2], 0.0, places=6)
        with self.assertRaisesRegex(OptimizationError, "most these ideas and caps allow is 7.48%"):
            minimum_variance(MU, COV, 0.075, [0.37, 1.0, 1.0])
        with self.assertRaisesRegex(OptimizationError, "add up to 90.0%"):
            minimum_variance(MU, COV, 0.03, [0.3, 0.3, 0.3])

    def test_fully_pinned_portfolio_is_still_certified(self):
        solution = minimum_variance(MU, COV, 0.01, [0.5, 0.25, 0.25])
        np.testing.assert_allclose(solution.weights, [0.5, 0.25, 0.25])

    def test_random_problems_all_satisfy_the_kkt_conditions(self):
        random = np.random.default_rng(7)
        for _ in range(200):
            n = int(random.integers(2, 10))
            factors = random.normal(size=(n + 3, n))
            cov = factors.T @ factors / (n + 3) * 0.05
            mu = random.uniform(-0.05, 0.30, n)
            caps = random.uniform(1 / n, 1.0, n)
            target = random.uniform(mu.min() - 0.02, optimizer.best_return(mu, caps))
            solution = minimum_variance(mu, cov, target, caps)
            self.assertAlmostEqual(solution.weights.sum(), 1.0, places=6)
            self.assertGreaterEqual(solution.expected_return, target - 1e-6)
            self.assertTrue((solution.weights <= caps + 1e-6).all() and (solution.weights >= -1e-6).all())

    def test_frontier_trades_more_risk_for_more_return(self):
        curve = frontier(MU, COV, np.ones(3), points=12)
        returns = [point.expected_return for point in curve]
        risks = [point.volatility for point in curve]
        self.assertEqual(returns, sorted(returns))
        self.assertEqual(risks, sorted(risks))
        self.assertAlmostEqual(returns[-1], 0.10)


class PlanTests(unittest.TestCase):
    def prices(self, days=300, seed=3):
        random = np.random.default_rng(seed)
        moves = random.normal(0.0004, [0.012, 0.02, 0.015], size=(days, 3))
        index = pd.bdate_range("2025-01-01", periods=days)
        return pd.DataFrame(100 * np.exp(moves.cumsum(axis=0)), index=index, columns=["AAA", "BBB", "M&M"])

    def test_uses_views_where_given_and_history_otherwise(self):
        config = make_config(self, CONFIG.replace("max_position_pct = 20", "max_position_pct = 50"))
        prices = self.prices()
        plan = optimizer.plan(prices, config)
        np.testing.assert_allclose(plan.caps, 0.5 / 0.95)
        self.assertEqual(plan.views, (True, False, True))
        self.assertAlmostEqual(plan.mu[0], 0.14)
        self.assertAlmostEqual(plan.mu[2], 0.10)
        self.assertAlmostEqual(plan.mu[1], prices["BBB"].pct_change().dropna().mean() * 252)
        self.assertAlmostEqual(sum(plan.targets.values()), 0.95)
        self.assertGreaterEqual(plan.solution.expected_return, 0.12 - 1e-9)

    def test_three_ideas_capped_at_a_fifth_each_cannot_hold_all_the_money(self):
        with self.assertRaisesRegex(OptimizationError, "Add ideas or raise"):
            optimizer.plan(self.prices(), make_config(self))

    def test_short_history_is_an_error_not_a_guess(self):
        with self.assertRaisesRegex(OptimizationError, "Only 39 days"):
            optimizer.plan(self.prices(days=40), make_config(self))


if __name__ == "__main__":
    unittest.main()
