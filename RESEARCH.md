# Listed-company research scanner

This is an independent research module. It never reads the portfolio ledger,
sends holdings to Yahoo, changes risk limits, places orders, or feeds results to
the agent or optimizer. It does not use NSE MCP. Scores are heuristic research
priorities, **not forecasts, calibrated probabilities or recommendations**.

## Setup

From the project directory:

```sh
source .venv/bin/activate
python -m pip install -e .
python -m pip install -r requirements-research.txt
```

Yahoo is an unofficial third-party source with variable coverage and rate
limits. Check provider and exchange terms before use; obtain appropriate
licences for commercial use. Public company symbols are sent to Yahoo, not
your portfolio. Verify all financial information, news and ticker mappings
against exchange announcements and company filings before relying on them.

## Build and run the universe

```sh
# Downloads the current NSE main-board and Emerge SME lists and BSE's active
# equity list, joining entries by ISIN. Save in data/research.db.
python -m kd_invests.research sync

# Test one company first, then scan remaining companies. This can take hours,
# may hit provider limits and is intentionally resumable.
python -m kd_invests.research scan --symbol CIPLA
python -m kd_invests.research scan --limit 50 --delay 1
python -m kd_invests.research scan --delay 1

# Re-attempt all companies with recorded provider errors, or refresh one.
python -m kd_invests.research scan --retry-errors --delay 2
python -m kd_invests.research scan --symbol CIPLA --refresh

# Show descending scores, plus counts of scanned and unscanned securities.
python -m kd_invests.research rank
```

Each result is saved immediately; rerun `scan` after interruption to continue.
Scans complete the remaining companies rather than starting over. Provider
errors are recorded, printed and cause a nonzero exit status even if some data
was saved. `--retry-errors` includes partial results such as news failures;
`--refresh` re-fetches all selected companies. A new sync preserves existing
results unless a company's exchange symbol changes; results can therefore have
different retrieval times. Refresh regularly and inspect the timestamps.
Ranks and exports recheck price staleness and reviewed-event expiry at the time
of reporting; other fundamentals remain as cached until refreshed.

The lists cover listed **securities**, deduplicated by ISIN rather than
corporate entity; different share classes can appear separately. Rights and
partly paid NSE symbols with `-RE`, `-RR` or `-PP` suffixes are excluded.
Exchange lists can contain other non-ordinary instruments or omit suspended
securities; coverage is not guaranteed. Invalid/missing ISINs and duplicates
are recorded as list issues. Yahoo may lack SME or BSE-only symbols or map a
symbol incorrectly; the module attempts NSE then BSE and does not independently
verify that Yahoo's identifier matches the exchange ISIN. A present-day list
excludes delisted securities and cannot be used for an unbiased backtest.

## Excel on demand

```sh
# All active securities, sorted descending; unscored and unscanned rows last.
python -m kd_invests.research export --out data/research-ranking.xlsx

# Individual company; scan it first. ISINs and BSE codes also work.
python -m kd_invests.research export --symbol CIPLA --out data/cipla-research.xlsx
open data/research-ranking.xlsx
```

The workbook contains ranking, raw indicator values and component scores,
provider headlines, reviewed events, issues and methodology. Blank scores mean
insufficient coverage or stale prices, not zero quality. Use the Issues sheet
and timestamps to see what is incomplete. An individual-company workbook has
the same sheets. `--out` overwrites an existing file.

## How scoring works

Each indicator is linearly scaled from zero to full points between the bounds
below and clipped outside them. A score is the sum of available points divided
by their available weight, multiplied by 100. At least **70%** of weight and a
price no more than seven calendar days old are required for a rank. The current
India calendar day is always excluded, even after market close, to avoid
inadvertently using an incomplete daily bar. A weekend or holiday can therefore
make the latest completed close older than necessary.

| Indicator | Weight | Zero points | Full points |
|---|---:|---:|---:|
| Revenue growth | 10 | -10% | 30% |
| Earnings growth | 10 | -20% | 30% |
| Operating margin | 10 | 0% | 25% |
| Return on equity | 10 | 0% | 20% |
| Free cash flow / revenue | 10 | -10% | 20% |
| Debt/equity, Yahoo percentage units | 10 | 200 | 0 |
| Trailing P/E | 10 | 80 | 10 |
| 21-calendar-day price momentum | 10 | -15% | 15% |
| Annualized daily-return volatility | 10 | 80% | 15% |
| Manually reviewed recent news | 10 | -1 | +1 |

These are illustrative thresholds, not fitted or validated. Missing metrics
are excluded from both numerator and denominator, not treated as zero. This
can advantage companies with missing unfavorable data; compare coverage before
scores. Financial institutions use different accounting: debt/equity is omitted
when Yahoo identifies the sector as Financial Services, but other metrics may
still be inappropriate. Negative/nonmeaningful P/E is missing, not favorable.
Yahoo's fundamentals can refer to different reporting periods and may be stale;
the provider does not establish a common as-of date here.

Provider headlines are shown but **not automatically sentiment-scored**.
Optionally supply a manually reviewed CSV of events. Each row needs an exchange
ISIN, ISO date, sentiment `-1`, `0` or `1`, headline, and source URL:

```csv
isin,date,sentiment,headline,url
INE059A01026,2026-12-20,1,Example reviewed announcement,https://example.com/announcement
```

```sh
python -m kd_invests.research scan --symbol CIPLA --refresh --events events.csv
```

Only events within the prior 21 calendar days including today contribute; the
mean sentiment is scored. This is a subjective user assessment, not verified
by the program. Include all reviewed events you want to retain each time you
refresh: rescanning without the CSV removes the previous events from that
company's cached result. Expired events remain visible in the workbook but do
not affect the score. News absence means missing coverage, not neutral news.

The historical up/down/flat frequencies use three years of available adjusted
close history in **overlapping** 21-calendar-day windows; each ends at the first
trading close on or after day 21. They do not account for costs, taxes, the
profit-booking rule or benchmark-relative performance. They are descriptive
historical frequencies, **not probabilities for the next trade**. A validated
forecast would require point-in-time financial and news data, delisted stocks,
chronological out-of-sample testing and calibration against baselines.
