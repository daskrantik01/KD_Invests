# KD_Invests

Tools for running your own equity portfolio on NSE through Zerodha Kite:

- a portfolio ledger with hard risk limits that every order must pass
- minimum-variance target weights, certified with the KKT conditions
- an agent that proposes orders from your ideas and guidelines
- delivery limit orders through Kite, on paper or live
- charts of performance, drawdown, allocation and the efficient frontier

Nothing here is investment advice, and no setting makes a strategy profitable.
Run on paper first.

For the independent NSE/BSE company scanner and Excel exports, see
[RESEARCH.md](RESEARCH.md).

## Setup

Requires Python 3.11 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

## Historical research

```sh
kd-invests history RELIANCE.NS --start 2023-01-01 --end 2024-01-01 > reliance.csv
kd-invests history '^NSEI' --start 2023-01-01 --end 2024-01-01 > nifty50.csv
```

The start is inclusive and the end is **exclusive**. Output is daily CSV, with
Yahoo-supplied OHLC (`auto_adjust=False`), adjusted close when provided, and
corporate action columns when returned by Yahoo. `auto_adjust=False` does not
guarantee that the provider's OHLC is unadjusted for every corporate action.
Yahoo and `yfinance` are not exchange-authoritative:
verify coverage, dates, missing sessions and corporate actions independently.
Do not double-count dividends or splits when working with adjusted prices.
The NIFTY 50 price index is not NIFTY 50 TRI. Today's symbols and constituents
do not include all delisted or historical constituents.

`yfinance` is an unofficial library intended for research and educational use;
check Yahoo's terms before use. Data availability and rate limits may change.
Use Kite to check current prices before making manual trades.

## Kite login and account data

Create a Kite Connect Personal app and configure its redirect URL on the
[developer console](https://developers.kite.trade/). Run:

```sh
kd-invests kite login
```

Enter the API key, open the printed login URL, complete Zerodha authentication,
and copy **only** the `request_token` query parameter from the redirect URL.
Enter that token and the API secret at the hidden prompts. Never put secrets in
commands, commit them, or share them in chat.

The short-lived access token and API key are stored in
`~/.config/kd-invests/kite-session.json`, outside the repository, with file
permissions restricted to the current user. The API secret and request token
are not stored. Repeat login when the session expires or is invalidated; remove
that session file when no longer needed. Protect the file and your computer:
anyone with the session token can read the account and place orders.

```sh
kd-invests kite account holdings
kd-invests kite account positions
kd-invests kite account margins
kd-invests kite account orders
kd-invests kite account trades
```

Results are JSON printed to the terminal and may contain sensitive financial
information. Orders and trades are the broker's **current trading-day** records,
not a complete historical ledger. Retain broker statements separately for
historical reconciliation. The free Personal API does not include historical
or live market data. If a Kite request fails, check your session and broker
access; errors are not treated as empty account data.

## Portfolio

```sh
cp portfolio.example.toml portfolio.toml    # then edit: ideas, limits, guidelines
kd-invests portfolio init                   # paper portfolio; add --mode live for real orders
kd-invests portfolio show
kd-invests optimize
kd-invests trade BUY INFY 5 --reason "why"
kd-invests agent run                        # lists proposals, trades nothing
kd-invests agent run --execute
kd-invests report                           # writes PNG charts to reports/
```

`portfolio.toml`, `data/` and `reports/` are git-ignored. The ledger is a SQLite
file at `data/ledger.db`; it tracks only trades made through this tool, not the
rest of your Kite account.

### Limits

Every order, yours or the agent's, is checked against `[risk]` and rejected
with the reason if it breaks a limit: position size, order value, cash floor,
number of positions, orders per run, and a halt on buying once the portfolio is
`max_drawdown_pct` below its peak. Shares cannot be sold before
`min_holding_days` unless the position is down `stop_loss_pct` from its average
cost. Buys are limited to the symbols in your `[[ideas]]`.

Profit booking runs before the agent on every `agent run`: once a holding worth
at least `min_position_value` is up `trigger_pct`, it sells about the profit
amount. The next trigger is measured from that sale price.

### Target weights

`optimize` solves

    minimise w'Sw   subject to   1'w = 1,   mu'w >= r,   0 <= w_i <= cap

where `r` is `optimizer.target_return_pct` and the cap comes from
`max_position_pct`. The answer is accepted only if it satisfies stationarity,
primal feasibility, dual feasibility and complementary slackness; the problem
is convex, so such a point is the global minimum. The multipliers are printed
as shadow prices: what each binding cap, and the return floor, costs in
variance.

Risk is estimated from the past year of daily returns. Expected returns are
your own `expected_return_pct` per idea; an idea without one falls back to its
past-year average, which is a weak guide. The weights are only as good as those
inputs.

### Agent

The agent sends your guidelines, holdings, ideas, target weights and limits to
an OpenAI-compatible endpoint (`[agent] base_url` and `model`; the default is a
local Ollama model) and reads back proposed orders. It can only propose: the
risk checks decide. Set `KD_INVESTS_LLM_API_KEY` if the endpoint needs a key. A
hosted endpoint receives your holdings and ideas.

A small local model is slow and reasons poorly about portfolios. Read its
proposals before using `--execute`.

### Live trading

1. Create the portfolio with `kd-invests portfolio init --mode live`.
2. Register a static IP for your app in the Kite developer console; Zerodha
   requires it for orders placed through the API.
3. Run `kd-invests kite login` each trading day.

Live orders are NSE delivery (CNC) limit orders, priced `limit_offset_pct`
through the last price. Each one asks you to type `yes` first. Setting
`agent.auto_approve = true` removes that question for agent orders; manual
`trade` orders always ask. An order is skipped if its price is older than
`max_quote_age_minutes`, and cancelled if it has not filled within
`fill_timeout_seconds`; any part that filled is recorded.

If an order's outcome is unknown (for example the request timed out), trading
stops until you run `kd-invests reconcile`. If Kite no longer lists the order,
check Kite yourself and settle it with
`kd-invests reconcile --order N --filled Q --price P`.

Prices come from Yahoo by default, which is not an exchange feed. Set
`execution.price_source = "kite"` to use Kite quotes (paid Kite Connect plan).
Selling delivery shares may need CDSL TPIN authorisation in Kite first. Charges
in `[costs]` are estimates; taxes are not modelled.

## Tests

```sh
python -m unittest discover -s tests
```

Tests use fake providers and never contact Kite or place orders.
