"""Insider selling at the same company before a buy, for the "avoid" filter.

The correlation study (PR #13) found its most stable pattern in sells: discretionary
insider sells in stocks at least 24% below their 52-week high trail SPY by about 2% over
60 days, negative in 9 to 11 of 12 years. A buy-only tracker can use that as a filter:
skip a buy when the company's insiders have been selling heavily into a beaten-down
stock.

For each buy, over the `WINDOW_DAYS` calendar days up to its entry, at the same issuer
(issuer CIK, or the ticker when the CIK is missing):

- `sold_dd`: dollars of open-market, non-10b5-1 sells whose stock was at least
  `DD_CUT` below its 52-week high at the sell's own entry (the last close before it);
- `sold_all`: dollars of all open-market, non-10b5-1 sells;
- `bought`: dollars of open-market, non-10b5-1 buys (this buy included).

A sell or buy counts only if it was tradable by the buy's entry open (its own entry
date is on or before the buy's), so nothing here was unknown at entry. The filter rule
`heavy` was fixed before any run: beaten-down selling of at least `HEAVY_MIN` dollars and
at least as much as insiders bought in the same window (net sellers).
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta

WINDOW_DAYS = 90
DD_CUT = -0.24          # the correlation study's deepest-fifth edge for sells
HEAVY_MIN = 100e3


def issuer_key(issuer_cik: str | None, ticker: str | None) -> str | None:
    if issuer_cik:
        return "cik:" + issuer_cik.lstrip("0")
    return f"ticker:{ticker}" if ticker else None


@dataclass
class _Series:
    dates: list[date]
    values: list[float]

    def between(self, lo: date, hi: date) -> float:
        """Sum of values with lo < date <= hi. Summed exactly (fsum) rather than as a
        difference of running totals: a 10% owner's running total of sales reaches tens
        of billions, where the difference would lose cents."""
        a = bisect.bisect_right(self.dates, lo)
        b = bisect.bisect_right(self.dates, hi)
        return math.fsum(self.values[a:b])


def _series(items: list[tuple[date, float]]) -> _Series:
    items.sort(key=lambda t: t[0])
    return _Series([d for d, _ in items], [v for _, v in items])


class SellBook:
    """Per-issuer series of dated sell and buy dollars, for window lookups."""

    def __init__(self, sold_dd: dict, sold_all: dict, bought: dict):
        self._dd = {k: _series(v) for k, v in sold_dd.items()}
        self._all = {k: _series(v) for k, v in sold_all.items()}
        self._buy = {k: _series(v) for k, v in bought.items()}

    def lookup(self, key: str | None, entry: date) -> tuple[float, float, float]:
        if key is None:
            return 0.0, 0.0, 0.0
        lo = entry - timedelta(days=WINDOW_DAYS)
        out = []
        for book in (self._dd, self._all, self._buy):
            s = book.get(key)
            out.append(s.between(lo, entry) if s else 0.0)
        return out[0], out[1], out[2]


def discretionary(e) -> bool:
    return not e.is_10b5_1 and (e.value or 0) > 0


def build(events, prices, drawdown_fn=None) -> SellBook:
    """`events`: backtest `Event`s of both sides. `drawdown_fn(prices, ticker, entry)`
    defaults to the score's own 52-week drawdown (`scoring.signals.drawdown`)."""
    if drawdown_fn is None:
        from .scoring.signals import drawdown as drawdown_fn
    sold_dd, sold_all, bought = defaultdict(list), defaultdict(list), defaultdict(list)
    for e in events:
        if not discretionary(e):
            continue
        k = issuer_key(e.issuer_cik, e.ticker)
        if k is None:
            continue
        d = e.entry_date
        if e.side == "buy":
            bought[k].append((d, e.value))
        elif e.side == "sell":
            sold_all[k].append((d, e.value))
            dd = drawdown_fn(prices, e.ticker, d) if e.ticker else None
            if dd is not None and dd <= DD_CUT:
                sold_dd[k].append((d, e.value))
    return SellBook(sold_dd, sold_all, bought)


def attach(signals, results, book: SellBook):
    """Copies of `signals` with the sell-pressure fields filled, aligned with `results`."""
    out = []
    for x, s in zip(results, signals):
        entry = x.outcome.entry or x.event.entry_date
        dd, al, b = book.lookup(issuer_key(x.event.issuer_cik, x.event.ticker), entry)
        out.append(replace(s, sold_dd=dd, sold_all=al, bought=b))
    return out


def heavy(s) -> bool:
    """Net beaten-down selling: the filter rule fixed before the run."""
    if s.sold_dd is None:
        return False
    return s.sold_dd >= HEAVY_MIN and s.sold_dd >= (s.bought or 0.0)


def any_dd(s) -> bool:
    """Looser control: any beaten-down discretionary sell in the window."""
    return (s.sold_dd or 0.0) > 0
