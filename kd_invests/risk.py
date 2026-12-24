"""Hard limits every order must pass, and the investor's profit-booking rule."""

from dataclasses import dataclass, field
from datetime import date

from .config import Config, Costs
from .ledger import Book


BUY, SELL = "BUY", "SELL"


@dataclass(frozen=True)
class Proposal:
    symbol: str
    side: str
    quantity: int
    source: str
    reason: str


@dataclass
class Decision:
    proposal: Proposal
    price: float | None
    violations: list[str] = field(default_factory=list)

    @property
    def approved(self) -> bool:
        return not self.violations


def limit_price(reference: float, side: str, offset_pct: float) -> float:
    """Worst price the order may trade at: a little through the reference price."""
    return reference * (1 + offset_pct / 100 if side == BUY else 1 - offset_pct / 100)


def charges(costs: Costs, side: str, value: float) -> float:
    if side == BUY:
        return value * costs.buy_pct / 100
    return value * costs.sell_pct / 100 + costs.sell_flat


def profit_booking(book: Book, prices: dict[str, float], config: Config, today: date) -> list[Proposal]:
    """Sell roughly the profit amount once a large enough holding has gained the trigger."""
    rule = config.profit_booking
    proposals = []
    for symbol, position in book.positions.items():
        price = prices.get(symbol)
        if price is None:
            continue
        reference = position.reference_price
        if position.quantity * price < rule.min_position_value:
            continue
        if price < reference * (1 + rule.trigger_pct / 100):
            continue
        profit = (price - reference) * position.quantity
        available = position.aged_quantity(today, config.risk.min_holding_days)
        quantity = min(available, max(1, round(profit / price)))
        if quantity > 0:
            gain = (price / reference - 1) * 100
            proposals.append(Proposal(
                symbol, SELL, quantity, "profit_booking",
                f"Up {gain:.1f}% from {reference:,.2f}; booking about {profit:,.0f} of profit.",
            ))
    return proposals


def review(
    proposals: list[Proposal],
    book: Book,
    prices: dict[str, float],
    nav: float,
    peak: float,
    config: Config,
    today: date,
) -> list[Decision]:
    """Check proposals in order, sells first, against the limits and what earlier ones used up."""
    risk = config.risk
    cash = book.cash
    open_positions = set(book.positions)
    seen: set[str] = set()
    approved = 0
    drawdown = (peak - nav) / peak * 100 if peak > 0 else 0.0
    decisions = []

    for proposal in sorted(proposals, key=lambda item: item.side != SELL):
        reference = prices.get(proposal.symbol)
        if reference is None:
            outside = proposal.side == BUY and proposal.symbol not in config.universe
            decisions.append(Decision(proposal, None, ["symbol is not in your ideas" if outside else "no price available"]))
            continue
        price = limit_price(reference, proposal.side, config.execution.limit_offset_pct)
        value = proposal.quantity * price
        fee = charges(config.costs, proposal.side, value)
        position = book.positions.get(proposal.symbol)
        held = position.quantity if position else 0
        violations = []

        if proposal.quantity <= 0:
            violations.append("quantity must be a positive whole number")
        if proposal.symbol in seen:
            violations.append("only one order per symbol per run")
        if approved >= risk.max_orders_per_run:
            violations.append(f"limit of {risk.max_orders_per_run} orders per run reached")

        if proposal.side == BUY:
            if proposal.symbol not in config.universe:
                violations.append("symbol is not in your ideas")
            if drawdown >= risk.max_drawdown_pct:
                violations.append(
                    f"portfolio is {drawdown:.1f}% below its peak; buying halts at {risk.max_drawdown_pct:g}%"
                )
            if value > risk.max_order_value:
                violations.append(f"order value {value:,.0f} exceeds the {risk.max_order_value:,.0f} limit")
            if cash - value - fee < nav * risk.min_cash_pct / 100:
                violations.append(f"would leave cash below {risk.min_cash_pct:g}% of the portfolio")
            if (held + proposal.quantity) * reference > nav * risk.max_position_pct / 100:
                violations.append(f"position would exceed {risk.max_position_pct:g}% of the portfolio")
            if not held and len(open_positions) >= risk.max_positions:
                violations.append(f"already at the limit of {risk.max_positions} positions")
        elif proposal.side == SELL:
            if proposal.quantity > held:
                violations.append(f"holds only {held} share(s)")
            elif position is not None:
                stopped = reference <= position.average_cost * (1 - risk.stop_loss_pct / 100)
                aged = position.aged_quantity(today, risk.min_holding_days)
                if not stopped and proposal.quantity > aged:
                    violations.append(
                        f"only {aged} share(s) held for {risk.min_holding_days}+ days "
                        f"(earlier exit needs a {risk.stop_loss_pct:g}% loss)"
                    )
        else:
            violations.append("side must be BUY or SELL")

        decisions.append(Decision(proposal, price, violations))
        seen.add(proposal.symbol)
        if violations:
            continue
        approved += 1
        if proposal.side == BUY:
            cash -= value + fee
            open_positions.add(proposal.symbol)
        else:
            cash += value - fee
            if proposal.quantity == held:
                open_positions.discard(proposal.symbol)
    return decisions
