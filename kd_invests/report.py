"""Charts of portfolio performance, risk and allocation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from . import optimizer
from .config import Config
from .engine import Snapshot


PORTFOLIO = "#1f5fa8"
BENCHMARK = "#8a8a8a"
LOSS = "#b5483f"
INK = "#222222"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
PERCENT = FuncFormatter(lambda value, _: f"{value:g}%")


def _axes(title: str, subtitle: str, size=(9, 5)):
    figure, axes = plt.subplots(figsize=size, dpi=150)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#b0b0b0")
    axes.tick_params(colors=MUTED, length=0)
    axes.set_axisbelow(True)
    axes.set_title(title, loc="left", fontsize=13, fontweight="bold", color=INK, pad=24)
    axes.text(0, 1.03, subtitle, transform=axes.transAxes, fontsize=9.5, color=MUTED)
    return figure, axes


def _save(figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path


def _dates(axes) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=8)
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def performance(config: Config, snap: Snapshot, path: Path) -> Path:
    portfolio = snap.history / snap.history.iloc[0] * 100
    benchmark = snap.closes[config.benchmark].ffill().loc[snap.history.index]
    benchmark = benchmark / benchmark.dropna().iloc[0] * 100
    figure, axes = _axes(
        "Portfolio value against the benchmark",
        f"Both start at 100 on {snap.history.index[0]:%d %b %Y}. Portfolio is after estimated charges.",
    )
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.axhline(100, color="#b0b0b0", linewidth=0.8)
    axes.plot(benchmark.index, benchmark, color=BENCHMARK, linewidth=1.6)
    axes.plot(portfolio.index, portfolio, color=PORTFOLIO, linewidth=2.2)

    # Label each line at its end, nudged apart when the two finish close together.
    ends = sorted(
        [(float(portfolio.iloc[-1]), "Portfolio", PORTFOLIO), (float(benchmark.iloc[-1]), config.benchmark, BENCHMARK)]
    )
    low, high = axes.get_ylim()
    gap = (high - low) * 0.06
    positions = [ends[0][0], max(ends[1][0], ends[0][0] + gap)]
    for (value, name, colour), y in zip(ends, positions):
        axes.annotate(
            f"{name}  {value - 100:+.1f}%", (portfolio.index[-1], y), xytext=(6, 0),
            textcoords="offset points", va="center", fontsize=9.5, color=colour, fontweight="bold",
            annotation_clip=False,
        )
    _dates(axes)
    figure.subplots_adjust(right=0.8)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    return path


def drawdown(config: Config, snap: Snapshot, path: Path) -> Path:
    decline = (snap.history / snap.history.cummax() - 1) * 100
    limit = config.risk.max_drawdown_pct
    figure, axes = _axes(
        "Decline from the portfolio's highest value",
        f"Worst so far {decline.min():.1f}%. New buying halts at -{limit:g}%.",
        size=(9, 4),
    )
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.fill_between(decline.index, decline, 0, color=LOSS, alpha=0.25, linewidth=0)
    axes.plot(decline.index, decline, color=LOSS, linewidth=1.6)
    if -decline.min() >= limit / 2:
        axes.axhline(-limit, color=INK, linewidth=1, linestyle="--")
        axes.annotate(
            "Buying halts", (decline.index[0], -limit), xytext=(4, 4),
            textcoords="offset points", fontsize=9, color=INK,
        )
    axes.set_ylim(top=0)
    axes.yaxis.set_major_formatter(PERCENT)
    _dates(axes)
    return _save(figure, path)


def allocation(config: Config, snap: Snapshot, targets: dict[str, float] | None, path: Path) -> Path:
    current = {
        symbol: position.quantity * snap.prices[symbol] / snap.nav * 100
        for symbol, position in snap.book.positions.items()
    }
    symbols = sorted(
        set(config.universe) | set(current),
        key=lambda symbol: (-(targets or {}).get(symbol, 0.0), -current.get(symbol, 0.0), symbol),
    )
    labels = symbols + ["Cash"]
    held = [current.get(symbol, 0.0) for symbol in symbols] + [snap.book.cash / snap.nav * 100]
    figure, axes = _axes(
        "Where the money is, against the target",
        "Share of portfolio value. Targets are the minimum-variance weights within your limits."
        if targets is not None else "Share of portfolio value. No target: the optimiser found no feasible portfolio.",
        size=(9, 0.42 * len(labels) + 1.8),
    )
    rows = np.arange(len(labels))
    goal = held
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.barh(rows, held, height=0.55, color=PORTFOLIO, label="Current")
    if targets is not None:
        goal = [targets.get(symbol, 0.0) * 100 for symbol in symbols] + [config.risk.min_cash_pct]
        axes.scatter(goal, rows, marker="|", s=420, linewidths=2.4, color=INK, zorder=3, label="Target")
    for row, value, aim in zip(rows, held, goal):
        label = f"{value:.1f}%" if targets is None else f"{value:.1f}%  (target {aim:.1f}%)"
        axes.annotate(
            label, (max(value, aim), row), xytext=(7, 0), textcoords="offset points",
            va="center", fontsize=8.5, color=MUTED,
        )
    axes.set_yticks(rows, labels)
    axes.invert_yaxis()
    axes.xaxis.set_major_formatter(PERCENT)
    axes.set_xlim(left=0)
    axes.margins(x=0.3 if targets is not None else 0.12)
    axes.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=MUTED)
    return _save(figure, path)


def frontier(plan: optimizer.Plan, path: Path) -> Path:
    curve = optimizer.frontier(plan.mu, plan.cov, plan.caps)
    chosen = plan.solution
    figure, axes = _axes(
        "Least risk for each level of expected return",
        "Efficient frontier of the invested money under your position cap. Returns are your views where given.",
    )
    axes.grid(color=GRID, linewidth=0.8)
    axes.plot(
        [point.volatility * 100 for point in curve], [point.expected_return * 100 for point in curve],
        color=PORTFOLIO, linewidth=2.2,
    )
    volatility = np.sqrt(np.diag(plan.cov)) * 100
    axes.scatter(volatility, plan.mu * 100, s=22, color=BENCHMARK, zorder=3)
    for symbol, x, y in zip(plan.symbols, volatility, plan.mu * 100):
        axes.annotate(symbol, (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8.5, color=MUTED)
    axes.scatter(
        [chosen.volatility * 100], [chosen.expected_return * 100], s=70, color=INK, zorder=4,
    )
    axes.annotate(
        f"Target portfolio\n{chosen.expected_return:.1%} return, {chosen.volatility:.1%} volatility",
        (chosen.volatility * 100, chosen.expected_return * 100), xytext=(12, -8), textcoords="offset points",
        ha="left", va="top", fontsize=9, color=INK, fontweight="bold",
    )
    axes.set_xlabel("Annual volatility", color=MUTED)
    axes.set_ylabel("Expected annual return", color=MUTED)
    axes.xaxis.set_major_formatter(PERCENT)
    axes.yaxis.set_major_formatter(PERCENT)
    return _save(figure, path)


def write(config: Config, snap: Snapshot, plan: optimizer.Plan | None, directory: Path) -> tuple[list[Path], list[str]]:
    """Write every chart the data allows; say which ones were skipped and why."""
    directory.mkdir(parents=True, exist_ok=True)
    paths, skipped = [], []
    if len(snap.history) >= 2:
        paths.append(performance(config, snap, directory / "performance.png"))
        paths.append(drawdown(config, snap, directory / "drawdown.png"))
    else:
        skipped.append("performance and drawdown need at least two trading days of history")
    paths.append(allocation(config, snap, plan.targets if plan else None, directory / "allocation.png"))
    if plan is not None:
        paths.append(frontier(plan, directory / "frontier.png"))
    else:
        skipped.append("the efficient frontier needs a feasible optimiser result")
    return paths, skipped
