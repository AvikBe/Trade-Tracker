# Trade Tracker

Ingests corporate-insider (SEC Form 4) trades, and later congressional PTRs, and ranks
the ones still worth acting on, weighted by how promptly each was disclosed. Every
signal is measured from the filing date, never the trade date.

This is milestone 1, the data foundation, on a free stack:

| Data | Source | Cost |
| --- | --- | --- |
| Form 4 history, 2015 onward | SEC quarterly Insider Transactions Data Sets | free |
| Form 4 live | EDGAR latest-filings feed + filing XML | free |
| CIK to ticker | ticker printed on each filing, then SEC `company_tickers.json` | free |
| Daily prices incl. delisted | Tiingo free tier (50 req/hour, 1,000/day, 500 symbols/month) | free |
| Congress trades | deferred until the insider backtest shows the signal holds | n/a |

## Setup

```sh
cp .env.example .env        # fill in EDGAR_USER_AGENT and TIINGO_API_KEY; never commit .env
make install
make db                     # local Postgres 16 in Docker
set -a; . ./.env; set +a
tt migrate
```

## Commands

```sh
tt load-bulk --quarters 2015q1:2026q2   # download and load SEC insider data sets
tt poll-edgar                           # new Form 4s from the live feed (run every 10 min)
tt map-tickers                          # fill tickers missing on filings from today's SEC map
tt load-prices                          # price backfill/update, stays inside Tiingo's quota
tt validate                             # spec validation rules -> rejects table
tt report                               # exit check: coverage per year, lag histogram
tt features [--all]                     # milestone 2: fill trade_features (see below)
tt feature-report                       # feature coverage and distributions
tt fetch-sic --out sic.csv              # milestone 3: issuer SIC codes, for sector benchmarks
tt fetch-yahoo --cache prices-yahoo     # research prices (Tiingo cache layout), see below
tt backtest --prices DIR|db --sic sic.csv --out results/   # the first study
tt score-backtest --prices DIR --sic sic.csv --out results/   # milestone 4: fit and test the score
tt rank --model results/model.json --prices DIR [--as-of DATE]  # top 20 recent buys, with reasons
tt fetch-shares --out shares.csv        # SEC share counts, for the market-cap floor
tt insider-history --quarters 2012q1:2026q2 --out history.csv.gz   # routine vs opportunistic
tt score-backtest ... --shares shares.csv --min-cap 50 --horizon 60 --bench beta --vol-target 0.4 --variants cap
tt ml-study --prices DIR --sic sic.csv --shares shares.csv --insiders history.csv.gz --out results/ml
tt skill-study --prices DIR --sic sic.csv --shares shares.csv --insiders history.csv.gz --out results/skill
```

`load-prices` spends at most the remaining hourly and daily Tiingo quota per run and
queues backfills before updates, so run it hourly until the backlog clears.

## Price cache (hourly backfill without a shared database)

Tiingo's free plan allows only **500 unique symbols a month**, besides 50 requests an
hour and 1,000 a day, so a quarter's ~2,700 tickers take months, not days. The backfill
therefore runs as an hourly job that keeps its state in a directory (`--cache` or
`$TT_PRICE_CACHE`) rather than in Postgres, so any session can resume it:

```sh
tt price-universe --cache DIR     # from the trades table: quarter,ticker,buys,trades
tt fetch-prices --cache DIR       # hourly: fetch what the quotas allow, write coverage.txt
tt price-coverage --cache DIR     # tickers and trades covered per quarter
tt import-prices --cache DIR      # copy the cache into daily_prices (idempotent)
```

- Each ticker is fetched once, as CSV from 2014-01-01 (about 280 KB), and serves every
  quarter it appears in.
- Order: SPY and the sector ETFs, then quarters by `--order` (default 2024q1 back to
  2023q1, then 2026q2, 2022q4, 2020q1, 2018q3, 2015q1), and within a quarter by buy
  count, so the monthly symbol quota covers as many buys as possible.
- Budgets keep headroom: 45 calls an hour, 950 a day and 480 new symbols per calendar
  month (UTC), counted from `calls.csv` (a paid plan raises them with `TT_TIINGO_HOURLY`,
  `TT_TIINGO_DAILY` and `TT_TIINGO_SYMBOLS`). A quota refusal from Tiingo stops the run and
  sets a cooldown (55 minutes, 6 hours, or 24 hours for the symbol quota).
- Unknown tickers are marked `not_found`, tickers with no bars since 2014 `empty`, and
  network or server errors are retried an hour apart, three attempts in all.
- Coverage counts a ticker for a quarter only when its bars span that quarter, which
  catches tickers delisted earlier or reused by a later company.
- `fetch-prices` and `load-prices` share one API key but not one call log, so don't run
  `load-prices` while the hourly job is active.

## What gets stored

- Only Form 4 open-market purchases (`P`) and sales (`S`). Grants, exercises, gifts and
  tax withholding are dropped at parse time.
- 10b5-1 plan trades are stored with `is_10b5_1 = true` (checkbox, footnote or remarks)
  so the backtest can compare them; ranking will exclude them, as the spec says.
- Amendments (4/A) are stored as their own filings with `amends_filing_id` pointing at
  the original; nothing is overwritten.
- `filed_at` is the filing date (midnight Eastern) for bulk history, and `accepted_at`
  the exact EDGAR acceptance time when the live feed supplies it.

## Features (milestone 2)

`tt features` writes one `trade_features` row per trade (`latest_trade_features` is the
newest per trade). Everything is point in time: history features only see trades whose
filing date is before (z-score, size) or on (clusters) this trade's filing date.

| Column | Definition |
| --- | --- |
| `lag_days` | SEC business days from trade date to filing date (federal holidays skipped, Good Friday counted) |
| `lag_ratio` | `lag_days` / deadline: 2 for Form 4, 31 for PTRs |
| `drift_pct` | % change from the trade-date close to the filing-date close, sign flipped for sells; the last close within 5 days stands in for non-trading days |
| `days_since_filing` | NYSE trading days from filing date to `--as-of` |
| `filer_lag_zscore` | lag vs the filer's earlier filings (one lag per filing, 3+ needed, std floored at 0.5) |
| `role_weight` | CEO/CFO 1.0, officer 0.75, director 0.5, 10% owner 0.25 |
| `size_score` | dollar size percentile vs the filer's own earlier same-side trades (5+), else vs all same-side trades of the past year (`size_basis`) |
| `cluster_count` | distinct insiders trading the same ticker and side within 14 days, known by this filing date |

Amendment lines that repeat or correct an original line, and exact repeats of a trade the
same filer already disclosed in another Form 4 (joint filers filing separately), keep the
first filing date, point at the first line through `duplicate_of_trade_id`, and never
count twice in any history.
`flags` records why a value is missing (`no_prices`, `no_trade_price`, `trade_after_filing`, ...)
and marks `10b5_1` and amendment trades.

## Backtest (milestone 3)

`tt backtest` answers the spec's first question: does the forward return from the
filing date depend on disclosure lag and pre-disclosure drift? It writes `report.md`
and one row per event to `events.csv.gz`.

- **Event:** one insider's trades in one stock on one side disclosed on one filing
  date. Amendment lines and repeat filings (`duplicate_of_trade_id`) are left out, so
  nothing counts twice; so are other 4/A lines, whose dates describe the correction.
- **Entry:** the open of the first trading day after the filing date. Form 4s count as
  filed that day until 10 pm, so a same-day open could precede the filing. With an
  EDGAR acceptance time, entry is that day's open if accepted before 9:30, else the
  next day's.
- **Exit:** the close h trading days after entry (h = 5, 20, 60), held h sessions.
  A stock whose history ends first exits at its last close (`ended_early`).
- **Returns:** adjusted open to adjusted close, minus SPY (primary), the sector SPDR
  from the issuer's SIC code (`tt fetch-sic`), and IWM over the same days. Signed so a
  positive number means the insider was right, for sells too. Net returns subtract
  10 bps per side plus a half-spread of 2 to 150 bps tiered by dollar volume.
- **Point in time:** drift ends at the last close before entry; the ticker check
  (Form 4 price within 0.5x to 2x of the vendor's raw close, which catches reused
  tickers) and the liquidity estimate use only bars before entry.
- **Statistics:** t-stats are reported plain and clustered by entry month (quarter for
  60 days). The walk-forward fits bucket means on all earlier years, drops training
  events that exit inside the test year, and tests on the next year.

Prices are pluggable (`--prices`): `db` or `db:<source>` reads `daily_prices`; a
directory reads `bars/<T>.csv.gz` in the Tiingo cache layout, which both the hourly
Tiingo routine and `tt fetch-yahoo` write. Yahoo is free and broad but has no
delisted symbols, so the report shows coverage per year and the Tiingo subset is the
survivorship cross-check. `scripts/crosscheck_backtest.py` recomputes a run
independently (pandas and `exchange_calendars`).

## Scoring (milestone 4)

`tt score-backtest` fits the spec's v1 score on the backtest's events and tests it
walk-forward; `tt rank` applies the fitted `model.json` to recent filings.

    score = Q x exp(-lambda x d) x max(0, 1 - beta x drift)      (P = 1: lag is not used)

- **Sample (what the tracker shows):** open-market buys, no 10b5-1 plan, entry at least
  $2, median dollar volume at least $100k, drift at most 20%, filed within 30 sessions,
  and with `--min-cap` the spec's market-cap floor (below).
- **Q components**, each bucketed at fixed round-number edges: insider role; trade value;
  stake change (shares bought over shares held before, per account, from the Form 4's
  "owned following" column, stored as `trades.shares_owned_after` by migration 005);
  cluster size; repeat buys by the same insider in the stock over the past two years;
  the stock's distance from its 52-week high; the insider's track record (mean 20-day
  excess of earlier buys that had exited); and dollar volume.
- **Fit:** each bucket's value is its mean training return (20-day excess over SPY, net
  of costs, winsorized at 1%/99%) minus the overall mean, shrunk by n / (n + 500).
  Weights come from least squares bounded to [0, 1]; beta is the grid value with the
  best training top-decile return. Q is scaled to 0 to 1 by the best and worst possible
  bucket combinations. Weights, tables and beta are all in `model.json`.
- **Walk-forward:** each year from 2017 is scored by a model fitted only on earlier
  events whose exits fell before 1 January. "Above cutoff" means a score at or above the
  training top-decile score, which is what a live alert would use. One stock bought by
  several insiders on a day counts once (the best-scored insider).
- **Report:** the spec's four go-live criteria, results by year and period, 5/20/60 days
  against SPY, the sector ETF and IWM, a top-20 portfolio (equal slots, 20-session holds,
  costs at entry and exit, idle slots in SPY), the edge when entry is late (which sets
  lambda when the edge is significant), component weights per fold, and an ablation
  dropping one component at a time.

`scripts/crosscheck_scoring.py` recomputes a run without `tradetracker.scoring`: stake
change from SQL, repeat buys, track records and drawdowns with pandas, every score from
its fold's model, each fold's tables and weights (scipy), and the portfolio. With
`--shares` it also rebuilds market caps, betas and volatilities from the raw bars, and
with `--insiders` it reclassifies every insider with pandas.

### Market cap, longer holds and volatility control

Phase 4's score failed the spec's go-live criteria, so the backtest also tests setups
around the same model (`--variants` compares five of them in one report):

- **Market-cap floor** (`--shares`, `--min-cap 50`): `tt fetch-shares --out FILE` pulls
  `dei:EntityCommonStockSharesOutstanding` for every filer from the SEC XBRL frames API
  (one call per quarter, cached in a CSV). A count dated E is used only from E + 100 days,
  after any 10-K or 10-Q deadline, so the backtest never sees one before it was public.
  Market cap = that count x the last raw close before entry, scaled by any split since
  the count (from the raw/adjusted close ratio). Events with an unknown cap are hidden
  when a floor is set. `tt rank --shares FILE` applies the floor as of the ranking day.
- **Longer holds** (`--horizon 60`): the model is fitted and judged on 60-session
  returns, purged by the 60-session exit. The spec's 1% bar is per 20 days, so a 60-day
  mean is scaled by 20/60 before it's compared.
- **Beta hedge** (`--bench beta`): returns are the stock minus beta x SPY, with beta from
  up to 250 daily returns before entry (at least 60; clipped to 0-3, 1 when unknown).
- **Volatility-scaled positions** (`--vol-target 0.4`): in the top-20 portfolio a
  position is vol_target / its annualized volatility of a slot, at most 2 slots.

### Routine vs opportunistic insiders

`tt insider-history` reads every open-market buy and sale from the SEC data sets
(further back than the database, so 2015 trades can be classified). With
`--insiders history.csv.gz`, each event gets Cohen, Malloy and Pomorski's (2012) type:
an insider who traded in each of the previous three calendar years (trades filed by 1
January) is routine if one calendar month had a trade in all three, else opportunistic.
`--insider-component` adds the type to Q, `--only-type opportunistic` shows only those
buys, and `--variants insider` compares five such setups (with a routine-only control).

### Two-input score

`--two-inputs` strips Q down to the 52-week drawdown alone (the fitted run-up penalty
stays), the two inputs that carried the edge in phases 4 to 4c. `--variants two` runs
it at 20 and 60 days, with and without the $50M cap floor and the beta hedge, and the
report adds a fixed rule with nothing fitted (25%+ below the high, no rise since the
trade) year by year, as a check on how much of the result comes from fitting.

## Paper trading (milestone 5)

`tt paper-trade` runs the best setup so far on new filings, once a morning before the
open: the two-input score (52-week drawdown and the run-up penalty), 60-session holds,
the $50M market-cap floor, buys only. It never touches real money: the Alpaca broker
only talks to `https://paper-api.alpaca.markets` and refuses any other address.

```sh
tt paper-trade --state DIR --model models/two-inputs-60-days-cap-floor.json \
    --shares shares.csv --filings DIR/filings [--broker dry-run|alpaca] [--today DATE]
scripts/paper-daily.sh       # what the routine runs: the dry-run book, plus Alpaca when keys are set
```

Each run:

1. **Reconciles** earlier orders with the broker. A filled buy opens a position; a buy
   that died frees its slot; a sell that died is tried again at the next open.
2. **Reads EDGAR's daily form index** for every business day since the last run, and
   each Form 4's full submission text (acceptance time and ownership XML in one request).
   A day is cached as JSON in `--filings`, so books share it and reruns are free.
3. **Scores each buy as the backtest did at entry**, with the backtest's own functions
   on bars that end before today's open: drift since the trade, 52-week drawdown, median
   dollar volume, the Form 4 price check, market cap. Hidden: 10b5-1 plans, under $2 or
   $100k a day, drift above 20%, cap under $50M or unknown. A buy at or above the model's
   cutoff (score 1.0: 45%+ below the 52-week high and no rise since the trade) is a
   candidate; one per stock.
4. **Sells** positions on their 60th session at the close (a closing-auction order), and
   **buys** candidates at today's open (opening-auction orders, falling back to day
   orders if Alpaca refuses), best score first, into 40 slots (`--slots`) of 1/40 of equity each,
   never the same stock twice. This is the backtest's top-N portfolio rule. The book ran
   20 slots until 2026-11-09; the switch keeps held positions at their size and sizes
   new buys at 1/40, because PR #11's book-size study put the 40-slot IR at 0.28
   against 0.09.
5. Writes `state.json`, `decisions.csv` (every buy seen and why it was or wasn't
   bought), `orders.csv`, `runs.log` and `report.md` in `--state`.

Brokers: `dry-run` places nothing; it logs orders and fills them from Yahoo bars (at
the session's open or close, with the backtest's cost estimate charged on top), so it
is a shadow book. `alpaca` uses a free Alpaca paper account. Its keys come from
`ALPACA_API_KEY` and `ALPACA_SECRET_KEY`, or, in a cloud session, from two network
secrets on host `paper-api.alpaca.markets` (headers `APCA-API-KEY-ID` and
`APCA-API-SECRET-KEY`, no prefix) that the agent proxy adds to each request.
`tt alpaca-check` says whether the account is reachable; the daily script runs the
Alpaca book only when it is. Prices for scoring come from Yahoo, the backtest's own source, so
the shared Tiingo budget is untouched.

Differences from the backtest, by design: the $2 floor uses the last close (the entry
open isn't known before the open); a buy found late (a missed run) is still bought up
to 5 sessions late and is flagged; a day's index that isn't out yet is read next run.

Checks: `scripts/crosscheck_paper.py` rescores every 2017-2026 backtest buy with the
paper code and compares every input; `scripts/replay_paper.py` replays the book day by
day over past years and compares its positions and returns with the backtest's
portfolio; `scripts/crosscheck_ingest.py` compares the EDGAR ingest with the SEC's
quarterly data sets.

## Gradient-boosted models (milestone 4e)

`tt ml-study` asks whether a flexible model over every per-trade feature finds buys the
hand-built scores missed. It trains LightGBM on 44 point-in-time features
(`tradetracker/ml/features.py`: the score's signals, the filing, the stock's own price
history, the market, and other insiders' trades filed on earlier days) and tests it on the
phase 4 sample with the phase 4 metrics and go-live criteria, against the two-input score
rerun on the same pool.

- **Walk-forward by year, purged and embargoed.** A fold for year y trains only on buys
  that exit at least 14 days before 1 January of y. Early stopping uses the last training
  year as validation, split the same way, and the rounds found there are refitted on
  the whole training set. Hyperparameters are fixed and conservative (15 leaves, depth 4,
  300 buys per leaf, subsampling, L2), never tuned on test years. Three seeds averaged.
- **Two targets.** "net" is the net excess return over SPY (winsorized 1%/99%); "rank" is
  its percentile within the entry month, so the model can't profit from timing the market.
- **Eight setups** (20/60 days x cap floor x target), each with shuffled-label placebos
  (training labels permuted within each year; 20 for the two 60-day cap-floor setups,
  10 for the rest).
- **Explanations.** SHAP values (LightGBM `pred_contrib`) on every test buy, pooled over
  folds: importance, direction, stability by year, quintile tables of SHAP against the
  realized return, and SHAP interaction values (`shap.TreeExplainer`) with tercile grids.
- **Ablations** drop or keep one feature group at a time, hedge beta, or drop the embargo.

`--cache pool.pkl` saves the loaded events and signals, so later runs skip the database.
Set `TT_ML_THREADS` to at most the idle cores: oversubscribed OpenMP threads make LightGBM
around 100x slower. `scripts/crosscheck_ml.py --run results/ml --prices DIR` rebuilds the
features with pandas from the raw bars and events and rechecks fold sizes and means.

## Insider skill (milestone 4f)

`tt skill-study` asks whether insiders whose earlier buys beat SPY keep beating it
(`tradetracker/skill.py`, `scoring/skill_study.py`). For each buy, the insider's record is
taken as it stood the day before the filing:

- **Episodes**: every earlier open-market buy by the same reporting owner at any
  company, not under a 10b5-1 plan; buys of one stock filed in the same month count once.
  The outcome is the 20- or 60-session excess return over SPY (gross, clipped to +-100%),
  and it counts only once its exit is before the new filing date. The database's own
  events supply 2015 on; `--insiders` adds 2014 buys from the SEC data sets, priced from
  the same bars (Yahoo bars start in 2014).
- **Record**: at least 3 known episodes, shrunk toward the average insider's episodes
  known by then, with k (episodes needed for half weight) estimated from records known
  before 2017.
- **Study**: persistence by record bucket with no model, year by year; then the record in
  the paper-traded setup (`SKILL_VARIANTS`): as a third input in Q, as a gate on what the
  model flags ("proven" or "losers hidden"), and alone, with the same walk-forward and
  go-live criteria, plus 40-slot book IRs. Each gate is checked against random gates
  that keep the same number of flagged buys each year.

`tt paper-trade ... --skill-episodes results/skill/episodes.csv.gz` runs a shadow book
with the proven-insider gate (`paper/skill_gate.py`): candidates whose insider has no
positive 60-day record are logged as `unproven_insider`. Records come from the study's
episodes plus buys from the book's cached daily filings, priced once their 60 sessions
are over and saved in `skill-live.csv`; k stays the study's.

`scripts/crosscheck_skill.py --run results/skill --prices DIR --insiders history.csv.gz`
rebuilds the episodes, k and a sample of records with pandas from the run's event list,
the history file and the raw bars, and checks the records are point in time.

## CFO boost, stake size and an avoid filter (`tt cfo-stake-study`)

After the correlation study (PR #13), `tt cfo-stake-study` adds its buy traits to the
paper-traded two-input score: a `cfo` component (CFO buys against the rest), the
existing `stake` component (buy size vs the insider's holdings), a weight scale that
halves the drawdown term (`Config.scale`), and an "avoid" gate from
`tradetracker.sell_pressure`: hide a buy when, in the 90 days before entry, insiders at
the same company sold at least $100k (open market, no 10b5-1) while the stock was 24%+
below its 52-week high, and at least as much as insiders bought there. Eight setups at 60
and 20 days (`study.CFO_STAKE_VARIANTS`), all with the $50M floor, run with the same
walk-forward and go-live criteria, within-year shuffles of the new inputs (40 reruns
each, forked over `TT_WORKERS` processes, default 2), random-gate placebos for the avoid
filter and a 40-slot book next to the 20-slot one.

```sh
tt cfo-stake-study --prices DIR --sic sic.csv --shares shares.csv --out results/cfo-stake \
    [--cache pool.pkl] [--shuffles 40] [--gates 200]
python scripts/crosscheck_cfo_stake.py --run results/cfo-stake --prices DIR [--db URL]
python scripts/cfo_gate_check.py --cache pool.pkl --prices DIR --out cfo-gate.md
```

The cross-check re-sums every buy's sell pressure with pandas, recomputes sell drawdowns
from the raw bars, compares issuer-day dollars with SQL on the trades table, refits every
fold with scipy and rescores every buy. `cfo_gate_check.py` is a follow-up on one gate
picked after the run (CFO buys among the flagged ones), with random-gate and 2015-2016
checks. A full run takes about 35 minutes and 9 GB of memory with 3 workers.

## Tests

```sh
pytest                                          # parser, client and CLI tests
TT_TEST_DATABASE_URL=postgresql://... pytest    # plus database tests (drops the schema!)
TT_LIVE=1 pytest -m live                        # smoke tests against live SEC and Tiingo
```

CI runs everything except the live tests, against Postgres 16.

`tests/fixtures/real/` holds real SEC filings: an eight-filing cut of the 2024q1 data set
and the matching XML documents. The bulk and XML parsers are tested to agree on them.
The other fixtures are synthetic.

## Known data quirks

Found by loading 2015q1, 2018q3, 2020q1, 2022q4, 2023q4, 2024q1 and 2026q2 and
cross-checking 260 filings against their XML:

- The data sets round shares and prices to two decimals (half up). The XML keeps
  full precision, so live-feed rows are more exact than bulk rows.
- Within a data set, an amendment can be listed before its original. `load-bulk` and
  `poll-edgar` finish with a relink pass that matches on owner, issuer and period,
  or on the original's filing date that each 4/A states. With 2023q4 and 2024q1
  loaded, 1,109 of 1,122 2024q1 amendments are linked or amend a pre-October 2023
  filing. Amendments of filings older than the loaded history stay unlinked, and
  `tt report` shows how many.
- Joint filings list their owners in a different order in the two sources, so both
  parsers pick the most senior owner, then the lowest CIK. Every joint owner is kept
  in `filing_owners`, because a joint 4/A can add or drop owners (Mithaq Capital's
  Children's Place filings, Feb 2024), and amendments match originals on any
  shared owner.
- Row order in the data sets is not document order, and the ownership nature
  (spouse, trust) is sometimes on the wrong row. Side, date, shares and price agree.
- Filers type tickers like `NONE`, `(SIRI)`, `NYSE: SCS` or `Z AND ZG`; they are
  normalized, and placeholders are left for `tt map-tickers`.
