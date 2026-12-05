"""`tt cfo-stake-study`: run the CFO / stake / avoid setups and write the outputs."""

from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path

from .. import sell_pressure as SP
from ..backtest.study import pct
from . import cfo_stake_study as CS
from . import study as S

POOL_COLUMNS = ["filer_id", "issuer_cik", "ticker", "filing_date", "entry", "year", "role",
                "stake_change", "drawdown", "drift", "market_cap", "sold_dd", "sold_all",
                "bought", "cost", "net_20", "net_60", "exit_20", "exit_60"]
# Which component sets get the within-year shuffle check (what is shuffled).
SHUFFLED = {"+ CFO": ("cfo",), "+ stake": ("stake",), "+ CFO + stake": ("cfo", "stake"),
            "+ CFO + stake, drawdown x0.5": ("cfo", "stake")}


def _v(v) -> str:
    return "" if v is None else repr(v)


def write_pool(results, signals, path: Path, cfg: S.Config) -> int:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(POOL_COLUMNS)
    n = 0
    for x, s in zip(results, signals):
        if not S.shown(x, s, cfg):
            continue
        e, o = x.event, x.outcome
        w.writerow([e.filer_id, e.issuer_cik or "", e.ticker, e.filing_date, o.entry,
                    o.entry.year, s.role or "", _v(s.stake_change), _v(s.drawdown),
                    _v(s.drift), _v(s.market_cap), _v(s.sold_dd), _v(s.sold_all),
                    _v(s.bought), _v(o.cost), _v(x.r(20, "spy", True)),
                    _v(x.r(60, "spy", True)), (o.legs.get(20) or {}).get("exit", ""),
                    (o.legs.get(60) or {}).get("exit", "")])
        n += 1
    path.write_bytes(gzip.compress(buf.getvalue().encode()))
    return n


def write_flow(events, prices, path: Path) -> int:
    """Every discretionary buy and sell event the sell book saw, with the sell's own
    drawdown, for the independent recomputation."""
    from .signals import drawdown
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["side", "key", "ticker", "filing_date", "entry", "value", "drawdown"])
    n = 0
    for e in events:
        if not SP.discretionary(e) or e.side not in ("buy", "sell"):
            continue
        k = SP.issuer_key(e.issuer_cik, e.ticker)
        if k is None:
            continue
        dd = drawdown(prices, e.ticker, e.entry_date) if e.side == "sell" and e.ticker else None
        w.writerow([e.side, k, e.ticker, e.filing_date, e.entry_date, repr(e.value), _v(dd)])
        n += 1
    path.write_bytes(gzip.compress(buf.getvalue().encode()))
    return n


def run(results, signals, events, prices, out: Path, shuffle_draws: int = CS.SHUFFLE_DRAWS,
        gate_draws: int = CS.GATE_DRAWS, configs=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    book = SP.build(events, prices)
    sigs = SP.attach(signals, results, book)
    S.add_beta_legs(results, sigs)
    configs = configs or S.CFO_STAKE_VARIANTS
    summary: dict = {"setups": {}, "shuffles": [], "gates": [], "traits": {}}

    rows, by_name = [], {}
    for cfg in configs:
        r, folds, pooled, books = CS.evaluate(results, sigs, prices, cfg)
        rows.append(r)
        by_name[cfg.name] = (cfg, r, folds, pooled, books)
        summary["setups"][cfg.name] = r
        slug = cfg.name.replace(":", "").replace("+ ", "plus-").replace(",", "") \
            .replace(" ", "-").replace(".", "")
        S.write_scored(folds, out / f"scored-{slug}.csv.gz", cfg)

    # The checks below only ever look at shown buys (every setup has the cap floor), so
    # hand them that subset: same numbers, a fraction of the memory per worker.
    keep = [i for i, (x, s) in enumerate(zip(results, sigs))
            if any(S.shown(x, s, c) for c in configs)]
    results, sigs = [results[i] for i in keep], [sigs[i] for i in keep]
    for cfg in configs:
        stem = cfg.name.rsplit(",", 1)[0]
        if stem in SHUFFLED and shuffle_draws:
            summary["shuffles"].append(CS.shuffle_check(
                results, sigs, prices, cfg, by_name[cfg.name][1], SHUFFLED[stem],
                draws=shuffle_draws))
        if cfg.avoid and gate_draws:
            summary["gates"].append(CS.gate_check(results, sigs, prices, cfg, draws=gate_draws))

    trait_texts = {}
    for h in sorted({c.h for c in configs}):
        base = next(c for c in configs if c.h == h and c.components == S.TWO_INPUTS
                    and not c.avoid)
        t_all, summary["traits"][f"all shown, {h} days"] = CS.trait_table(results, sigs, base)
        flagged = [x for x in by_name[base.name][3]["top"]]
        t_flag, summary["traits"][f"baseline flagged, {h} days"] = CS.trait_table(
            results, sigs, base, only=flagged)
        trait_texts[h] = (t_all, t_flag)
    cov_text, summary["coverage"] = CS.coverage(results, sigs, configs[0])

    (out / "report.md").write_text(render(rows, summary, trait_texts, cov_text, by_name))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    base60 = S.Config("cap floor", h=60, min_cap=50e6)
    summary["pool_rows"] = write_pool(results, sigs, out / "pool.csv.gz", base60)
    summary["flow_rows"] = write_flow(events, prices, out / "flow.csv.gz")
    return summary


def _verdict(rows: list[dict]) -> list[str]:
    lines = []
    for h in sorted({r["h"] for r in rows}, reverse=True):
        rs = [r for r in rows if r["h"] == h]
        base = rs[0]
        best = max(rs, key=lambda r: r["books"][CS.BOOK_SLOTS]["ir"] or -9)
        lines.append(
            f"- **{h} days.** Baseline: {pct(base['mean'])} net on {base['flagged']} "
            f"flagged buys, 40-slot IR {base['books'][CS.BOOK_SLOTS]['ir']:.2f}, "
            f"{base['criteria_met']} of 4 criteria. Best 40-slot IR: **{best['name']}** "
            f"({pct(best['mean'])} on {best['flagged']}, 40-slot IR "
            f"{best['books'][CS.BOOK_SLOTS]['ir']:.2f}, {best['criteria_met']} of 4).")
    return lines


def render(rows, summary, trait_texts, cov_text, by_name) -> str:
    lines = [
        "# CFO boost, stake size and an avoid filter on the paper-traded score",
        "",
        "Every number is out of sample: each test year is scored by a model fitted only on "
        "earlier years whose exits fell before it, the same walk-forward, costs and "
        "go-live criteria as PRs #9, #11 and #12. Shown buys are liquid open-market buys, "
        "no 10b5-1, drift <= 20%, market cap >= $50M. Returns are net of costs over SPY. "
        "\"Flagged\" means a score at or above the training top-decile cutoff (and not "
        "hidden by a filter).",
        "",
        "## Headline", "",
    ] + _verdict(rows) + [
        "",
        "## All setups", "",
        "The 20-slot book is the spec's go-live portfolio; the 40-slot book is what the "
        "paper account runs since 2026-11-08. Return criteria for 60 days are scaled to "
        "20 days (x 1/3) before comparing with 1%.", "",
        CS.variants_text(rows), "",
        "## Net mean of flagged buys by test year", "",
        CS.yearly_text(rows), "",
        "## Within-year shuffles of the new inputs", "",
        "Each draw permutes the named inputs among each year's shown buys and reruns the "
        "whole walk-forward. p is the share of shuffled draws at least as good as the "
        "real data (with +1 smoothing); a real trait should give a small p. Adding any "
        "column breaks the baseline's ties at its top bucket and changes which buys are "
        "flagged, so this is the fair comparison, not the baseline row.", "",
        CS.shuffle_text(summary["shuffles"]), "",
        "## Avoid filter against random gates", "",
        "The filter hides a flagged buy when, in the 90 days before entry, insiders at "
        "the same company sold at least $100k (open market, no 10b5-1) while the stock "
        "was 24% or more below its 52-week high, and at least as much as insiders bought "
        "there in the same window. Random gates drop the same number of buys each year "
        "from what the ungated model flags.", "",
        CS.gate_text(summary["gates"]), "",
        "## Coverage", "", cov_text, "",
    ]
    for h, (t_all, t_flag) in sorted(trait_texts.items(), reverse=True):
        lines += [f"## Traits with no model, {h} days", "",
                  "All shown buys:", "", t_all, "",
                  "Only the baseline's flagged buys (deep drawdown, no rise since the trade):",
                  "", t_flag, ""]
    for name in by_name:
        cfg, r, *_ = by_name[name]
        if cfg.components and ("cfo" in cfg.components or "stake" in cfg.components):
            lines += [f"### Fitted weights by fold: {name}", "", CS.weights_text(r), ""]
    return "\n".join(lines)
