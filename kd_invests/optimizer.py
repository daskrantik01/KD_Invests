"""Minimum-variance portfolio construction, certified with the KKT conditions.

    minimise    w'Sw
    subject to  1'w = 1,   mu'w >= r,   0 <= w_i <= cap_i

    L = w'Sw + nu (1'w - 1) + eta (r - mu'w) + lam'(w - cap) - alpha'w

A solution is accepted only if it satisfies all four conditions: stationarity
(2Sw + nu 1 - eta mu + lam - alpha = 0), primal feasibility, dual feasibility
(eta, lam, alpha >= 0) and complementary slackness. The problem is convex, so a
point that passes is a global minimum. Each multiplier is the shadow price of
its constraint: minimum variance changes by -lam_i per unit of extra cap on
asset i, and by +eta per unit of extra required return.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize

from .config import Config


ACTIVE = 1e-6
TOLERANCE = 1e-6
TRADING_DAYS = 252
MIN_OBSERVATIONS = 60


class OptimizationError(ValueError):
    pass


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    expected_return: float
    variance: float
    nu: float
    eta: float
    cap_multipliers: np.ndarray
    floor_multipliers: np.ndarray
    residual: float

    @property
    def volatility(self) -> float:
        return float(np.sqrt(self.variance))


@dataclass(frozen=True)
class Plan:
    symbols: tuple[str, ...]
    mu: np.ndarray
    cov: np.ndarray
    views: tuple[bool, ...]
    caps: np.ndarray
    invested: float
    solution: Solution

    @property
    def targets(self) -> dict[str, float]:
        """Target weights as fractions of the whole portfolio, cash included."""
        return {symbol: float(weight) * self.invested for symbol, weight in zip(self.symbols, self.solution.weights)}


def best_return(mu: np.ndarray, caps: np.ndarray) -> float:
    """Highest expected return any fully invested portfolio can reach under the caps."""
    remaining, total = 1.0, 0.0
    for index in np.argsort(-mu):
        weight = min(caps[index], remaining)
        total += weight * mu[index]
        remaining -= weight
    return float(total)


def _multipliers(gradient, mu, at_cap, at_floor, return_active):
    """Non-negative multipliers that best cancel the objective gradient on the active set."""
    n = len(mu)
    columns = [np.ones(n)]
    lower = [-np.inf]
    if return_active:
        columns.append(-mu)
        lower.append(0.0)
    for index in np.flatnonzero(at_cap):
        columns.append(np.eye(n)[index])
        lower.append(0.0)
    for index in np.flatnonzero(at_floor):
        columns.append(-np.eye(n)[index])
        lower.append(0.0)
    fit = lsq_linear(np.column_stack(columns), -gradient, bounds=(lower, np.inf), method="bvls")
    values = list(fit.x)
    nu = values.pop(0)
    eta = values.pop(0) if return_active else 0.0
    lam, alpha = np.zeros(n), np.zeros(n)
    lam[at_cap] = values[: at_cap.sum()]
    alpha[at_floor] = values[at_cap.sum():]
    return float(nu), float(eta), lam, alpha


def minimum_variance(mu, cov, target_return: float, caps) -> Solution:
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    caps = np.minimum(np.asarray(caps, dtype=float), 1.0)
    n = len(mu)
    if cov.shape != (n, n) or caps.shape != (n,) or not np.allclose(cov, cov.T):
        raise OptimizationError("Expected returns, covariance and caps do not describe the same assets.")
    if not (np.isfinite(mu).all() and np.isfinite(cov).all() and (caps > ACTIVE).all()):
        raise OptimizationError("Inputs must be finite and every cap must be positive.")
    if caps.sum() < 1 - 1e-12:
        raise OptimizationError(
            f"Position caps add up to {caps.sum():.1%} of the invested money, so it cannot all be invested. "
            "Add ideas or raise risk.max_position_pct."
        )
    reachable = best_return(mu, caps)
    if target_return > reachable + 1e-12:
        raise OptimizationError(
            f"A {target_return:.2%} expected return is out of reach: the most these ideas and caps "
            f"allow is {reachable:.2%}. Lower optimizer.target_return_pct or revise the ideas."
        )

    ones = np.ones(n)
    start = minimize(
        lambda w: w @ cov @ w,
        caps / caps.sum(),
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=list(zip(np.zeros(n), caps)),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: ones},
            {"type": "ineq", "fun": lambda w: mu @ w - target_return, "jac": lambda w: mu},
        ],
        options={"ftol": 1e-13, "maxiter": 1000},
    ).x

    at_cap = start >= caps - ACTIVE
    at_floor = (start <= ACTIVE) & ~at_cap
    return_active = bool(mu @ start <= target_return + ACTIVE)
    free = ~(at_cap | at_floor)

    # Solve the equality-constrained problem on the active set exactly.
    weights = np.where(at_cap, caps, 0.0)
    if free.any():
        rows = np.vstack([ones, mu]) if return_active else ones[None, :]
        rhs = np.array([1.0, target_return]) if return_active else np.array([1.0])
        k, m = int(free.sum()), len(rhs)
        system = np.zeros((k + m, k + m))
        system[:k, :k] = 2 * cov[np.ix_(free, free)]
        system[:k, k:] = rows[:, free].T
        system[k:, :k] = rows[:, free]
        right = np.concatenate([-2 * cov[free] @ weights, rhs - rows @ weights])
        weights[free] = np.linalg.lstsq(system, right, rcond=None)[0][:k]

    gradient = 2 * cov @ weights
    nu, eta, lam, alpha = _multipliers(gradient, mu, at_cap, at_floor, return_active)
    residual = float(np.abs(gradient + nu - eta * mu + lam - alpha).max())
    scale = max(1.0, float(np.abs(gradient).max()))
    expected = float(mu @ weights)

    failures = []
    if residual > TOLERANCE * scale:
        failures.append(f"stationarity (residual {residual:.2e})")
    if (
        abs(weights.sum() - 1) > TOLERANCE
        or (weights < -TOLERANCE).any()
        or (weights > caps + TOLERANCE).any()
        or expected < target_return - TOLERANCE
    ):
        failures.append("primal feasibility")
    if eta < -TOLERANCE or (lam < -TOLERANCE).any() or (alpha < -TOLERANCE).any():
        failures.append("dual feasibility")
    slack = max(
        abs(eta * (target_return - expected)),
        float(np.abs(lam * (weights - caps)).max()),
        float(np.abs(alpha * weights).max()),
    )
    if slack > TOLERANCE:
        failures.append("complementary slackness")
    if failures:
        raise OptimizationError(f"The solver did not reach a KKT point: {', '.join(failures)} failed.")

    weights = np.clip(weights, 0.0, caps)
    return Solution(
        weights=weights,
        expected_return=float(mu @ weights),
        variance=float(weights @ cov @ weights),
        nu=nu,
        eta=eta,
        cap_multipliers=lam,
        floor_multipliers=alpha,
        residual=residual,
    )


def frontier(mu, cov, caps, points: int = 30) -> list[Solution]:
    """Efficient branch: least variance for each return from the minimum-variance portfolio upward."""
    mu = np.asarray(mu, dtype=float)
    caps = np.minimum(np.asarray(caps, dtype=float), 1.0)
    lowest = minimum_variance(mu, cov, float(mu.min()) - 1.0, caps)
    targets = np.linspace(lowest.expected_return, best_return(mu, caps), points)
    return [lowest] + [minimum_variance(mu, cov, float(target), caps) for target in targets[1:]]


def estimate(adjusted: pd.DataFrame, config: Config) -> tuple[np.ndarray, np.ndarray, tuple[bool, ...]]:
    """Annualised covariance from daily returns; expected returns from the investor's views.

    An idea without ``expected_return_pct`` falls back to its historical mean
    return, which is a weak estimate and is reported as such.
    """
    symbols = list(config.universe)
    returns = adjusted[symbols].pct_change(fill_method=None).dropna(how="any")
    if len(returns) < MIN_OBSERVATIONS:
        counts = adjusted[symbols].notna().sum()
        raise OptimizationError(
            f"Only {len(returns)} days of shared price history (need {MIN_OBSERVATIONS}); "
            f"shortest: {counts.idxmin()} with {counts.min()} days."
        )
    cov = returns.cov().to_numpy() * TRADING_DAYS
    historical = returns.mean().to_numpy() * TRADING_DAYS
    views = tuple(idea.expected_return_pct is not None for idea in config.ideas)
    mu = np.array([
        idea.expected_return_pct / 100 if view else historical[index]
        for index, (idea, view) in enumerate(zip(config.ideas, views))
    ])
    return mu, cov, views


def plan(adjusted: pd.DataFrame, config: Config) -> Plan:
    mu, cov, views = estimate(adjusted, config)
    invested = 1 - config.risk.min_cash_pct / 100
    caps = np.full(len(mu), min(1.0, config.risk.max_position_pct / 100 / invested))
    solution = minimum_variance(mu, cov, config.optimizer.target_return_pct / 100, caps)
    return Plan(config.universe, mu, cov, views, caps, invested, solution)
