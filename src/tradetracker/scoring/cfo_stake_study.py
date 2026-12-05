"""Do the correlation study's buy traits improve the paper-traded score?

avik, 2026-12-05, after the correlation study (PR #13): add a CFO boost and buy size vs
the insider's holdings to the two-input score (52-week drawdown + run-up penalty, 60
days, $50M floor), keep the run-up penalty, and test as variants a downweighted drawdown
term and an "avoid" filter on heavy insider selling into a beaten-down stock
(`tradetracker.sell_pressure`). Everything is out of sample, with the same yearly
walk-forward, costs and go-live criteria as PRs #9, #11 and #12 (`study.cfo_stake_variants`).

Overfitting checks:

1. **Within-year shuffles.** A new input is permuted among the shown buys of each year
   (training and test alike) and the walk-forward rerun. Adding any column changes which
   buys clear the top-decile cutoff (the baseline's ties at its top bucket break), so a
   real trait has to beat the same model fed a shuffled copy of that trait, not just
   the baseline.
2. **Random gates.** The avoid filter's flagged buys against random gates that drop
   the same number of buys each year from what the ungated model flags.
3. **No model.** CFO, stake and selling buckets among all shown buys and among the
   baseline's flagged buys, year by year.
4. **The 40-slot book** the paper account runs, next to the spec's 20-slot one.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from .. import sell_pressure as SP
from ..backtest.study import num, pct, table
from . import model as M
from . import study as S

SHUFFLE_DRAWS = 40
GATE_DRAWS = 200
BOOK_SLOTS = 40
# Which Signals fields carry each component's input (what a shuffle permutes).
FIELDS = {"cfo": ("role",), "stake": ("stake_change",), "drawdown": ("drawdown",)}


def _median(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def _shown(results, signals, cfg):
    return [S.Scored(x, s, 0.0, 0.0, x.outcome.entry.year, False)
            for x, s in zip(results, signals) if S.shown(x, s, cfg)]


# ---------------------------------------------------------------- one setup


def evaluate(results, signals, prices, cfg: S.Config, slots=(S.PORTFOLIO_SLOTS, BOOK_SLOTS)):
    """Walk-forward, pooled stats, criteria and books for one setup."""
    folds, pooled, pf = S.run_config(results, signals, prices, cfg)
    s = S._summ(pooled["top"], cfg.h, cfg.bench)
    yearly = [v for v in pooled["yearly"] if v is not None]
    _, ok = S.criteria(pooled, pf, cfg)
    books = {S.PORTFOLIO_SLOTS: pf}
    for k in slots:
        if k not in books:
            books[k] = S.simulate(pooled["top"], prices, cfg.h, slots=k,
                                  hedged=cfg.bench == "beta", vol_target=cfg.vol_target)
    out = {
        "name": cfg.name, "label": cfg.label(), "h": cfg.h,
        "shown": len(pooled["all"]), "all_mean": S._summ(pooled["all"], cfg.h, cfg.bench).mean,
        "flagged": s.n, "mean": s.mean, "t": s.t_cluster,
        "years_pos": sum(v > 0 for v in yearly), "years": len(yearly),
        "yearly": {f.year: v for f, v in zip(folds, pooled["yearly"])},
        "hit": S.hit_rate(pooled["top"], cfg.h, cfg.bench),
        "criteria": ok, "criteria_met": sum(ok),
        "books": {k: {"ir": b.ir(), "annual_excess": b.annual_excess(),
                      "mdd": b.mdd(), "spy_mdd": b.spy_mdd(),
                      "mdd_ratio": b.mdd() / b.spy_mdd() if b.spy_mdd() < 0 else None,
                      "trades": b.trades,
                      "avg_positions": sum(b.positions) / len(b.positions) if b.positions else 0}
                  for k, b in books.items()},
        "weights": {f.year: {c: f.model.weights[c] for c in f.model.weights} for f in folds},
        "betas": {f.year: f.model.beta for f in folds},
    }
    return out, folds, pooled, books


def variants_text(rows: list[dict]) -> str:
    body = []
    for r in rows:
        b20, b40 = r["books"][S.PORTFOLIO_SLOTS], r["books"][BOOK_SLOTS]
        body.append([r["name"], r["flagged"], pct(r["mean"]), num(r["t"]),
                     f"{r['years_pos']} of {r['years']}", pct(r["hit"], 1),
                     num(b20["ir"]), num(b20["mdd_ratio"]), f"{r['criteria_met']} of 4",
                     num(b40["ir"]), pct(b40["annual_excess"]), num(b40["mdd_ratio"]),
                     num(b40["avg_positions"], 1)])
    return table(["setup", "flagged", "net mean", "t (clustered)", "years positive",
                  "hit rate", "20-slot IR", "20-slot drawdown vs SPY", "criteria met",
                  "40-slot IR", "40-slot excess/yr", "40-slot drawdown vs SPY",
                  "40-slot avg held"], body)


def yearly_text(rows: list[dict]) -> str:
    years = sorted({y for r in rows for y in r["yearly"]})
    body = [[r["name"]] + [pct(r["yearly"].get(y)) for y in years] for r in rows]
    return table(["setup"] + [str(y) for y in years], body)


def weights_text(r: dict) -> str:
    comps = sorted({c for w in r["weights"].values() for c in w})
    body = [[y] + [num(r["weights"][y].get(c), 3) for c in comps] + [num(r["betas"][y], 1)]
            for y in sorted(r["weights"])]
    return table(["test year"] + comps + ["beta"], body)


# ---------------------------------------------------------------- shuffles


def shuffle_fields(results, signals, cfg: S.Config, fields: tuple[str, ...], rng) -> list:
    """Copies of `signals` with `fields` permuted (jointly) among each year's shown buys.
    Buys that aren't shown keep their values, so the pool and its returns don't change."""
    by_year = defaultdict(list)
    for i, (x, s) in enumerate(zip(results, signals)):
        if S.shown(x, s, cfg):
            by_year[x.outcome.entry.year].append(i)
    out = list(signals)
    for _, idx in sorted(by_year.items()):
        vals = [tuple(getattr(signals[i], f) for f in fields) for i in idx]
        rng.shuffle(vals)
        for i, v in zip(idx, vals):
            out[i] = replace(signals[i], **dict(zip(fields, v)))
    return out


_JOB = None      # (results, signals, prices, cfg, fields) for forked shuffle workers


def _shuffle_draw(seed: int):
    results, signals, prices, cfg, fields = _JOB
    sh = shuffle_fields(results, signals, cfg, fields, random.Random(seed))
    r, *_ = evaluate(results, sh, prices, cfg)
    return r["mean"], r["books"][S.PORTFOLIO_SLOTS]["ir"], r["books"][BOOK_SLOTS]["ir"]


def shuffle_check(results, signals, prices, cfg: S.Config, actual: dict,
                  comps: tuple[str, ...], draws: int = SHUFFLE_DRAWS, seed: int = 11):
    """The setup against itself with `comps`' inputs shuffled within year."""
    fields = tuple(f for c in comps for f in FIELDS[c])
    global _JOB
    _JOB = (results, signals, prices, cfg, fields)
    seeds = [seed * 100_003 + i for i in range(draws)]
    workers = min(draws, int(os.environ.get("TT_WORKERS", 2)))
    if workers > 1:
        # Forked workers share the parent's memory until they write to it. Freezing the
        # heap keeps the children's garbage collector from touching (and so copying)
        # every object; a worker killed for memory raises instead of hanging.
        gc.collect()
        gc.freeze()
        try:
            with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
                draws_out = list(ex.map(_shuffle_draw, seeds))
        finally:
            gc.unfreeze()
    else:
        draws_out = [_shuffle_draw(sd) for sd in seeds]
    _JOB = None
    means = [d[0] for d in draws_out]
    irs20 = [d[1] for d in draws_out]
    irs40 = [d[2] for d in draws_out]

    def p(vals, a):
        vals = [v for v in vals if v is not None]
        return (sum(v >= a for v in vals) + 1) / (len(vals) + 1) if a is not None and vals else None

    out = {"setup": cfg.name, "shuffled": list(comps), "draws": draws,
           "actual_mean": actual["mean"], "median_mean": _median(means),
           "p_mean": p(means, actual["mean"]),
           "actual_ir20": actual["books"][S.PORTFOLIO_SLOTS]["ir"], "median_ir20": _median(irs20),
           "p_ir20": p(irs20, actual["books"][S.PORTFOLIO_SLOTS]["ir"]),
           "actual_ir40": actual["books"][BOOK_SLOTS]["ir"], "median_ir40": _median(irs40),
           "p_ir40": p(irs40, actual["books"][BOOK_SLOTS]["ir"])}
    return out


def shuffle_text(checks: list[dict]) -> str:
    body = [[c["setup"], " + ".join(c["shuffled"]), c["draws"],
             pct(c["actual_mean"]), pct(c["median_mean"]), num(c["p_mean"], 3),
             num(c["actual_ir40"]), num(c["median_ir40"]), num(c["p_ir40"], 3),
             num(c["actual_ir20"]), num(c["median_ir20"]), num(c["p_ir20"], 3)]
            for c in checks]
    return table(["setup", "shuffled", "draws", "net mean", "shuffled median",
                  "p (mean)", "40-slot IR", "shuffled median", "p (40-slot IR)",
                  "20-slot IR", "shuffled median", "p (20-slot IR)"], body)


# ---------------------------------------------------------------- avoid gate


def gate_check(results, signals, prices, cfg: S.Config, draws: int = GATE_DRAWS,
               seed: int = 7) -> dict:
    """The avoid filter against random gates of the same size each year, drawn from what
    the ungated model flags."""
    base = replace(cfg, avoid=None)
    folds = S.walk_forward(results, signals, cfg=base)
    by_year = {f.year: [x for x in f.scored if x.above] for f in folds}
    gated = {y: [x for x in xs if S.avoid_ok(x.signals, cfg)] for y, xs in by_year.items()}
    h = cfg.h

    def mean(sets):
        return S._summ([x for xs in sets.values() for x in xs], h, cfg.bench).mean

    def ir(sets, slots):
        return S.simulate([x for xs in sets.values() for x in xs], prices, h, slots=slots).ir()

    actual = {"mean": mean(gated), "ir40": ir(gated, BOOK_SLOTS), "ir20": ir(gated, S.PORTFOLIO_SLOTS)}
    dropped = [x for y in by_year for x in by_year[y] if not S.avoid_ok(x.signals, cfg)]
    rng = random.Random(seed)
    means, irs = [], []
    for i in range(draws):
        pick = {y: rng.sample(xs, len(gated[y])) for y, xs in by_year.items()}
        means.append(mean(pick))
        if i < 100:
            irs.append(ir(pick, BOOK_SLOTS))
    means = [m for m in means if m is not None]
    irs = [v for v in irs if v is not None]
    return {
        "setup": cfg.name, "n_base": sum(map(len, by_year.values())),
        "n_gated": sum(map(len, gated.values())), "n_dropped": len(dropped),
        "base_mean": mean(by_year), "gated_mean": actual["mean"],
        "dropped_mean": S._summ(dropped, h, cfg.bench).mean,
        "base_ir40": ir(by_year, BOOK_SLOTS), "gated_ir40": actual["ir40"],
        "placebo_median_mean": _median(means), "placebo_median_ir40": _median(irs),
        "p_mean": (sum(m >= actual["mean"] for m in means) + 1) / (len(means) + 1)
        if actual["mean"] is not None else None,
        "p_ir40": (sum(v >= actual["ir40"] for v in irs) + 1) / (len(irs) + 1)
        if actual["ir40"] is not None else None,
        "draws": len(means), "draws_ir": len(irs),
    }


def gate_text(checks: list[dict]) -> str:
    body = []
    for c in checks:
        body.append([c["setup"], c["n_base"], c["n_dropped"], pct(c["dropped_mean"]),
                     pct(c["base_mean"]), pct(c["gated_mean"]), pct(c["placebo_median_mean"]),
                     num(c["p_mean"], 3), num(c["base_ir40"]), num(c["gated_ir40"]),
                     num(c["placebo_median_ir40"]), num(c["p_ir40"], 3)])
    return table(["setup", "flagged without filter", "dropped", "dropped buys' net mean",
                  "net mean without", "net mean with", "random gates (median)", "p (mean)",
                  "40-slot IR without", "40-slot IR with", "random gates (median)",
                  "p (40-slot IR)"], body)


# ---------------------------------------------------------------- no model


def trait_groups(s) -> dict[str, str]:
    return {
        "role": "CFO" if s.role == "CFO" else "other role",
        "stake": M.bucket("stake", s),
        "selling": ("heavy beaten-down selling" if SP.heavy(s)
                    else "some beaten-down selling" if SP.any_dd(s)
                    else "no beaten-down selling"),
    }


def trait_table(results, signals, cfg: S.Config, only=None) -> tuple[str, dict]:
    """Net mean by trait bucket and year among shown buys (or the `only` subset)."""
    rows_ = only if only is not None else _shown(results, signals, cfg)
    years = sorted({x.year for x in rows_})
    groups = defaultdict(list)
    for x in rows_:
        for trait, g in trait_groups(x.signals).items():
            groups[(trait, g)].append(x)
    order = [("role", g) for g in ("CFO", "other role")] + \
        [("stake", g) for g in M.COMPONENTS["stake"][1]] + \
        [("selling", g) for g in ("no beaten-down selling", "some beaten-down selling",
                                  "heavy beaten-down selling")]
    body, out = [], {}
    for key in order:
        xs = groups.get(key, [])
        if not xs:
            continue
        s = S._summ(xs, cfg.h, cfg.bench)
        by_year = [S._summ([x for x in xs if x.year == y], cfg.h, cfg.bench) for y in years]
        body.append([key[0], key[1], s.n, pct(s.mean), num(s.t_cluster),
                     pct(S.hit_rate(xs, cfg.h, cfg.bench), 1)]
                    + [pct(b.mean) if b.n >= 10 else "" for b in by_year])
        out[f"{key[0]}: {key[1]}"] = {"n": s.n, "mean": s.mean, "t": s.t_cluster,
                                      "yearly": {y: b.mean for y, b in zip(years, by_year)}}
    return table(["trait", "bucket", "n", f"net mean, {cfg.h} days", "t (clustered)",
                  "hit rate"] + [str(y) for y in years], body), out


def coverage(results, signals, cfg: S.Config) -> tuple[str, dict]:
    rows_ = _shown(results, signals, cfg)
    years = sorted({x.year for x in rows_})
    body, out = [], {}
    for y in years:
        xs = [x.signals for x in rows_ if x.year == y]
        n = len(xs)
        cfo = sum(s.role == "CFO" for s in xs)
        stake = sum(s.stake_change is not None for s in xs)
        heavy = sum(SP.heavy(s) for s in xs)
        anyd = sum(SP.any_dd(s) for s in xs)
        out[y] = {"shown": n, "cfo": cfo, "stake_known": stake, "heavy": heavy, "any_dd": anyd}
        body.append([y, n, f"{cfo} ({pct(cfo / n, 1)})", f"{stake} ({pct(stake / n, 0)})",
                     f"{anyd} ({pct(anyd / n, 1)})", f"{heavy} ({pct(heavy / n, 1)})"])
    return table(["year", "shown", "CFO buys", "stake known", "any beaten-down selling",
                  "heavy (filter hides)"], body), out
