"""Follow-up to `tt cfo-stake-study`: the paper model's flagged buys, CFO buys only.

    python scripts/cfo_gate_check.py --cache pool.pkl --prices DIR --out cfo-gate.md

This gate was NOT one of the setups fixed before the run. It comes from the study's
no-model table (CFO buys among the baseline's flagged buys), so every number here is a
lead found after seeing 2017-2026, not an out-of-sample test of the choice. Checks:

1. Flagged buys by role (is CFO the only role that stands out, or does any small gate?).
2. The spec's four go-live criteria for the CFO-only gate, and its 20- and 40-slot books.
3. Random gates of the same size each year, drawn from the flagged buys (100 draws).
4. 2015-2016, which no fold tested: the fixed rule (52-week drawdown <= -45%, no rise
   since the trade) with and without the CFO gate.
"""

from __future__ import annotations

import argparse
import pickle
import random
from collections import defaultdict
from pathlib import Path

from tradetracker.backtest import prices as bp
from tradetracker.backtest.study import num, pct, table
from tradetracker.scoring import study as S


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=100)
    a = ap.parse_args(argv)
    results, sigs, _ = pickle.loads(Path(a.cache).read_bytes())
    src = bp.open_source(a.prices, None)
    S.add_beta_legs(results, sigs)
    lines = ["# Follow-up: CFO buys only, among the paper model's flagged buys", "",
             "Not a pre-registered setup: this gate was picked after seeing the study's "
             "tables, on the same years the correlation study found the CFO effect in. "
             "Treat it as a lead.", ""]
    for h in (20, 60):
        cfg = S.Config(h=h, min_cap=50e6, components=S.TWO_INPUTS)
        folds = S.walk_forward(results, sigs, cfg=cfg)
        top = [x for f in folds for x in f.scored if x.above]
        by_role = defaultdict(list)
        for x in top:
            by_role[x.signals.role or "none"].append(x)
        rows = []
        for role, xs in sorted(by_role.items(), key=lambda kv: -len(kv[1])):
            s = S._summ(xs, h)
            yrs = defaultdict(list)
            for x in xs:
                if (v := x.r(h, "spy", True)) is not None:
                    yrs[x.year].append(v)
            pos = sum(sum(v) / len(v) > 0 for v in yrs.values())
            rows.append([role, len(xs), pct(s.mean), num(s.t_cluster),
                         pct(S.hit_rate(xs, h), 1), f"{pos} of {len(yrs)}"])
        cfo = [x for x in top if x.signals.role == "CFO"]
        yearly = [S._summ([x for x in f.scored if x.above and x.signals.role == "CFO"], h).mean
                  for f in folds]
        pf20, pf40 = S.simulate(cfo, src, h), S.simulate(cfo, src, h, slots=40)
        crit, _ = S.criteria({"top": cfo, "yearly": yearly}, pf20, cfg)
        n_by = defaultdict(int)
        for x in cfo:
            n_by[x.year] += 1
        yr = defaultdict(list)
        for x in top:
            yr[x.year].append(x)
        rng = random.Random(3)
        means, i20, i40 = [], [], []
        for _ in range(a.draws):
            pick = [x for y, n in n_by.items() for x in rng.sample(yr[y], n)]
            means.append(S._summ(pick, h).mean)
            i20.append(S.simulate(pick, src, h).ir() or -9)
            i40.append(S.simulate(pick, src, h, slots=40).ir() or -9)
        mean = S._summ(cfo, h).mean

        def p(v, x):
            return (sum(t >= x for t in v) + 1) / (len(v) + 1)

        pre = [S.Scored(x, s, 0, 0, x.outcome.entry.year, False) for x, s in zip(results, sigs)
               if S.shown(x, s, cfg) and x.outcome.entry.year <= 2016
               and s.drawdown is not None and s.drawdown <= -0.45
               and s.drift is not None and s.drift <= 0]
        pre_c = [x for x in pre if x.signals.role == "CFO"]
        lines += [f"## {h} days", "", "Flagged buys by insider role:", "",
                  table(["role", "flagged", f"net mean, {h} days", "t (clustered)", "hit rate",
                         "years positive"], rows), "",
                  "Go-live criteria, CFO buys only (20-slot book):", "", crit, "",
                  f"40-slot book: IR {num(pf40.ir())}, excess {pct(pf40.annual_excess())}/yr, "
                  f"average {num(sum(pf40.positions) / len(pf40.positions), 1)} positions held, "
                  f"drawdown {num(pf40.mdd() / pf40.spy_mdd() if pf40.spy_mdd() < 0 else None)}x SPY's.", "",
                  table(["random gates, same size each year", "real", "median of draws", "p"], [
                      ["net mean", pct(mean), pct(sorted(means)[len(means) // 2]), num(p(means, mean), 3)],
                      ["20-slot IR", num(pf20.ir()), num(sorted(i20)[len(i20) // 2]), num(p(i20, pf20.ir()), 3)],
                      ["40-slot IR", num(pf40.ir()), num(sorted(i40)[len(i40) // 2]), num(p(i40, pf40.ir()), 3)],
                  ]), "",
                  "2015-2016 (no fold tested them), fixed rule: drawdown <= -45%, no rise since "
                  "the trade:", "",
                  table(["", "buys", f"net mean, {h} days"], [
                      ["all", len(pre), pct(S._summ(pre, h).mean)],
                      ["CFO only", len(pre_c), pct(S._summ(pre_c, h).mean)]]), ""]
    Path(a.out).write_text("\n".join(lines))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
