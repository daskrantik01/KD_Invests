"""Command-line entry point."""

import argparse
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
import getpass
import json
from pathlib import Path
import sys

from kiteconnect.exceptions import KiteException
import numpy as np
from requests.exceptions import RequestException
from yfinance.exceptions import YFException

from . import agent, engine, execution, kite, market, optimizer, report, risk
from .config import Config, load
from .ledger import MODES, Ledger, LedgerError


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use a date in YYYY-MM-DD format.") from exc


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="kd-invests")
    commands = root.add_subparsers(dest="command", required=True)
    configured = argparse.ArgumentParser(add_help=False)
    configured.add_argument("--config", default="portfolio.toml", help="Portfolio configuration file")

    history = commands.add_parser("history", help="Download daily Yahoo Finance research data as CSV")
    history.add_argument("symbol", help="Yahoo symbol, e.g. RELIANCE.NS")
    history.add_argument("--start", type=parse_date, required=True, help="Inclusive date (YYYY-MM-DD)")
    history.add_argument("--end", type=parse_date, required=True, help="Exclusive date (YYYY-MM-DD)")

    kite_parser = commands.add_parser("kite", help="Kite login and account data")
    kite_commands = kite_parser.add_subparsers(dest="kite_command", required=True)
    kite_commands.add_parser("login", help="Authenticate interactively and save a local session")
    account = kite_commands.add_parser("account", help="Print account data as JSON")
    account.add_argument("resource", choices=sorted(kite.RESOURCES))

    portfolio = commands.add_parser("portfolio", help="Create or inspect the portfolio")
    portfolio_commands = portfolio.add_subparsers(dest="portfolio_command", required=True)
    init = portfolio_commands.add_parser("init", parents=[configured], help="Create the portfolio ledger")
    init.add_argument("--mode", choices=MODES, default="paper", help="paper simulates fills; live trades through Kite")
    portfolio_commands.add_parser("show", parents=[configured], help="Show value, holdings and open issues")

    commands.add_parser("optimize", parents=[configured], help="Compute minimum-variance target weights")

    trade = commands.add_parser("trade", parents=[configured], help="Place one risk-checked order yourself")
    trade.add_argument("side", choices=[risk.BUY, risk.SELL], type=str.upper)
    trade.add_argument("symbol", type=str.upper, help="NSE trading symbol, e.g. INFY")
    trade.add_argument("quantity", type=int)
    trade.add_argument("--reason", default="", help="Why you are making this trade, for the ledger")

    agent_parser = commands.add_parser("agent", help="Let the model propose orders within your limits")
    agent_commands = agent_parser.add_subparsers(dest="agent_command", required=True)
    run = agent_commands.add_parser("run", parents=[configured], help="Propose orders; add --execute to trade")
    run.add_argument("--execute", action="store_true", help="Execute approved orders instead of only listing them")

    reconcile = commands.add_parser("reconcile", parents=[configured], help="Resolve live orders with unknown outcomes")
    reconcile.add_argument("--order", type=int, help="Ledger order number to settle by hand")
    reconcile.add_argument("--filled", type=int, help="Shares that actually filled, from Kite")
    reconcile.add_argument("--price", type=float, help="Average fill price, from Kite")

    charts = commands.add_parser("report", parents=[configured], help="Write performance and allocation charts")
    charts.add_argument("--out", default="reports", help="Directory for the PNG files")
    return root


def money(value: float) -> str:
    return f"₹{value:,.2f}"


def confirmed(prompt: str) -> bool:
    try:
        return input(prompt).strip().lower() == "yes"
    except EOFError:
        return False


def kite_for(config: Config, ledger: Ledger, trading: bool):
    """Kite is needed for its prices, or to trade a live portfolio."""
    if config.execution.price_source == "kite" or (trading and ledger.mode == "live"):
        return kite.client()
    return None


def try_plan(config: Config, adjusted) -> optimizer.Plan | None:
    try:
        return optimizer.plan(adjusted, config)
    except optimizer.OptimizationError as exc:
        print(f"No target weights: {exc}", file=sys.stderr)
        return None


def print_portfolio(config: Config, ledger: Ledger, snap: engine.Snapshot) -> None:
    stats = engine.summary(config, ledger, snap)
    benchmark = stats["benchmark_pct"]
    print(f"Portfolio ({ledger.mode}), started {ledger.created_at:%d %b %Y} with {money(ledger.starting_cash)}")
    print(f"  Value            {money(snap.nav)}  ({stats['return_pct']:+.2f}%)")
    if benchmark is not None:
        print(f"  {config.benchmark:<16} {benchmark:+.2f}% over the same days")
    print(f"  Cash             {money(snap.book.cash)}")
    print(f"  Below peak       {snap.drawdown_pct:.1f}%  (worst {stats['max_drawdown_pct']:.1f}%)")
    print(f"  Realised profit  {money(snap.book.realised)} before charges; charges paid {money(snap.book.charges)}")
    if snap.book.positions:
        print(f"\n  {'Symbol':<12}{'Qty':>6}{'Avg cost':>12}{'Price':>12}{'Value':>14}{'Gain':>9}{'Weight':>9}{'Held':>8}")
    for symbol, position in snap.book.positions.items():
        price = snap.prices[symbol]
        value = position.quantity * price
        days = (snap.today - position.lots[0].bought).days
        print(
            f"  {symbol:<12}{position.quantity:>6}{position.average_cost:>12,.2f}{price:>12,.2f}{value:>14,.2f}"
            f"{(price / position.average_cost - 1) * 100:>+8.1f}%{value / snap.nav * 100:>8.1f}%{days:>7}d"
        )
    for order in ledger.unresolved_orders():
        print(
            f"\n  Unresolved order #{order['id']}: {order['side']} {order['quantity']} {order['symbol']} "
            f"({order['status']}). Run 'kd-invests reconcile'."
        )


def print_plan(config: Config, plan: optimizer.Plan) -> None:
    solution = plan.solution
    print(
        f"Minimum-variance weights for a {config.optimizer.target_return_pct:g}% expected return, "
        f"each idea capped at {plan.caps[0]:.1%} of invested money"
    )
    print(f"\n  {'Symbol':<12}{'Invested':>10}{'Portfolio':>11}{'Exp. return':>13}{'Volatility':>12}  Return from")
    volatility = np.sqrt(np.diag(plan.cov))
    for index, symbol in enumerate(plan.symbols):
        print(
            f"  {symbol:<12}{solution.weights[index]:>10.1%}{plan.targets[symbol]:>11.1%}{plan.mu[index]:>13.1%}"
            f"{volatility[index]:>12.1%}  {'your view' if plan.views[index] else 'past year (weak estimate)'}"
        )
    print(
        f"\n  Expected return {solution.expected_return:.2%}, annual volatility {solution.volatility:.2%} "
        f"(variance {solution.variance:.5f}); {1 - plan.invested:.0%} of the portfolio stays in cash."
    )
    print(f"  KKT conditions hold (stationarity residual {solution.residual:.1e}), so this is the global minimum.")
    print("\n  What each binding limit costs (shadow prices, in variance):")
    binding = False
    if solution.eta > 1e-9:
        binding = True
        print(
            f"    Return floor: eta = {solution.eta:.4f}. Asking for one more point of return "
            f"adds about {solution.eta * 0.01:.5f} to variance."
        )
    for index, symbol in enumerate(plan.symbols):
        if solution.cap_multipliers[index] > 1e-9:
            binding = True
            print(
                f"    Cap on {symbol}: lambda = {solution.cap_multipliers[index]:.4f}. One more point of room "
                f"would cut variance by about {solution.cap_multipliers[index] * 0.01:.5f}."
            )
    if not binding:
        print("    None: no limit is holding this portfolio back.")


def print_decisions(decisions: list[risk.Decision]) -> None:
    if not decisions:
        print("No orders proposed.")
    for decision in decisions:
        proposal = decision.proposal
        price = f" at limit {money(decision.price)}" if decision.price is not None else ""
        verdict = "APPROVED" if decision.approved else "REJECTED: " + "; ".join(decision.violations)
        print(f"  [{proposal.source}] {proposal.side} {proposal.quantity} {proposal.symbol}{price} -> {verdict}")
        if proposal.reason:
            print(f"      {proposal.reason}")


def run_orders(config: Config, ledger: Ledger, snap: engine.Snapshot, decisions, confirm: bool, client) -> None:
    approved = [decision for decision in decisions if decision.approved]
    if not approved:
        print("Nothing to execute.")
        return
    broker = execution.LiveBroker(client, ledger, config) if ledger.mode == "live" else None
    freshness = timedelta(minutes=config.execution.max_quote_age_minutes)
    for decision in approved:
        proposal = decision.proposal
        label = f"{proposal.side} {proposal.quantity} {proposal.symbol}"
        if broker is None:
            outcome = execution.paper_fill(ledger, config, decision)
        else:
            age = datetime.now(timezone.utc) - snap.quotes[proposal.symbol].time
            if age > freshness:
                print(f"  Skipped {label}: its last price is {age.total_seconds() / 60:.0f} minutes old.")
                continue
            value = money(proposal.quantity * decision.price)
            question = f"Place LIVE order: {label} at limit {money(decision.price)} (about {value})? Type 'yes': "
            if confirm and not confirmed(question):
                print(f"  Skipped {label}.")
                continue
            outcome = broker.execute(decision)
        filled = f"{outcome.filled} filled at {money(outcome.price)}" if outcome.filled else "nothing filled"
        print(f"  {label}: {outcome.status}, {filled}. {outcome.message}".rstrip())


def command_history(args) -> int:
    market.write_history(args.symbol, args.start, args.end, sys.stdout)
    return 0


def command_kite(args) -> int:
    if args.kite_command == "login":
        api_key = input("Kite API key: ").strip()
        if not api_key:
            raise ValueError("Kite API key is required.")
        print(f"Open this URL in your browser and log in:\n{kite.login_url(api_key)}")
        print("Copy request_token from the redirect URL; do not share it.")
        request_token = getpass.getpass("Request token: ").strip()
        api_secret = getpass.getpass("API secret: ").strip()
        if not request_token or not api_secret:
            raise ValueError("Request token and API secret are required.")
        kite.save_session(api_key, api_secret, request_token)
        print(f"Kite session saved to {kite.SESSION_PATH}.")
    else:
        json.dump(kite.read_account(args.resource), sys.stdout, default=kite.json_default, indent=2)
        print()
    return 0


def command_portfolio(args) -> int:
    config = load(args.config)
    if args.portfolio_command == "init":
        with closing(Ledger.create(config.database, args.mode, config.starting_cash)):
            print(f"Created a {args.mode} portfolio with {money(config.starting_cash)} at {config.database}.")
        if args.mode == "live":
            print("Live orders need a static IP registered in the Kite developer console and a current login.")
        return 0
    with closing(Ledger.open(config.database)) as ledger:
        print_portfolio(config, ledger, engine.snapshot(config, ledger, kite_for(config, ledger, False)))
    return 0


def command_optimize(args) -> int:
    config = load(args.config)
    start = date.today() - timedelta(days=config.optimizer.lookback_days + 7)
    print_plan(config, optimizer.plan(market.daily_prices(list(config.universe), start)[1], config))
    return 0


def command_trade(args) -> int:
    config = load(args.config)
    with closing(Ledger.open(config.database)) as ledger:
        client = kite_for(config, ledger, True)
        snap = engine.snapshot(config, ledger, client)
        proposal = risk.Proposal(args.symbol, args.side, args.quantity, "manual", args.reason)
        decisions = risk.review([proposal], snap.book, snap.prices, snap.nav, snap.peak, config, snap.today)
        print_decisions(decisions)
        run_orders(config, ledger, snap, decisions, True, client)
        return 0 if decisions[0].approved else 1


def command_agent(args) -> int:
    config = load(args.config)
    with closing(Ledger.open(config.database)) as ledger:
        client = kite_for(config, ledger, args.execute)
        snap = engine.snapshot(config, ledger, client)
        plan = try_plan(config, snap.adjusted)
        proposals = risk.profit_booking(snap.book, snap.prices, config, snap.today)
        suggested, notes = agent.propose(config, engine.agent_state(config, snap, plan.targets if plan else None))
        decisions = risk.review(proposals + suggested, snap.book, snap.prices, snap.nav, snap.peak, config, snap.today)
        print(f"Portfolio {money(snap.nav)}, cash {money(snap.book.cash)}, {snap.drawdown_pct:.1f}% below peak.")
        if notes:
            print(f"Model's note: {notes if len(notes) <= 400 else notes[:400].rstrip() + '...'}")
        print_decisions(decisions)
        if args.execute:
            run_orders(config, ledger, snap, decisions, not config.agent.auto_approve, client)
        elif any(decision.approved for decision in decisions):
            print("Nothing was traded. Add --execute to place the approved orders.")
    return 0


def command_reconcile(args) -> int:
    config = load(args.config)
    with closing(Ledger.open(config.database)) as ledger:
        if args.order is not None:
            if args.filled is None:
                raise ValueError("Give --filled (use 0 if the order never traded).")
            order = ledger.order(args.order)
            fee = risk.charges(config.costs, order["side"], args.filled * args.price) if args.filled else 0.0
            ledger.settle_order(args.order, args.filled, args.price, fee, "settled by hand")
            print(f"Order #{args.order} settled with {args.filled} share(s) filled.")
            return 0
        pending = ledger.unresolved_orders()
        if not pending:
            print("Nothing to reconcile.")
            return 0
        broker = execution.LiveBroker(kite.client(), ledger, config)
        failed = False
        for order in pending:
            try:
                outcome = broker.resolve(order["id"])
                print(f"Order #{order['id']}: {outcome.status}, {outcome.filled} share(s) filled.")
            except execution.Unresolved as exc:
                failed = True
                print(exc, file=sys.stderr)
        return 1 if failed else 0


def command_report(args) -> int:
    config = load(args.config)
    with closing(Ledger.open(config.database)) as ledger:
        snap = engine.snapshot(config, ledger, kite_for(config, ledger, False))
        paths, skipped = report.write(config, snap, try_plan(config, snap.adjusted), Path(args.out))
        print_portfolio(config, ledger, snap)
    print()
    for path in paths:
        print(f"Wrote {path}")
    for reason in skipped:
        print(f"Skipped: {reason}.")
    return 0


COMMANDS = {
    "history": command_history,
    "kite": command_kite,
    "portfolio": command_portfolio,
    "optimize": command_optimize,
    "trade": command_trade,
    "agent": command_agent,
    "reconcile": command_reconcile,
    "report": command_report,
}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except (
        ValueError, OSError, KiteException, RequestException, YFException,
        LedgerError, agent.AgentError, execution.Unresolved,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
