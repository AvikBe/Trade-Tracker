"""Recompute a `tt cfo-stake-study` run independently, with pandas, scipy and SQL.

    python scripts/crosscheck_cfo_stake.py --run results/cfo-stake --prices DIR \
        [--db postgresql://...] [--sample 3000]

Independent of `tradetracker.scoring` and `tradetracker.sell_pressure` on purpose. Checks:

1. Sell pressure: every shown buy's sold_dd, sold_all and bought, re-summed with pandas
   from flow.csv.gz (90-day window ending at entry, same issuer, sells 24%+ below the
   52-week high), against pool.csv.gz.
2. Sell drawdowns: a sample of sells' 52-week drawdown, from the raw bar files with a
   pandas rolling max (last close before entry, 250 sessions, at least 60).
3. SQL: for a sample of issuers, discretionary sell and buy dollars per issuer and
   filing date, summed straight from the trades table, against flow.csv.gz.
4. Point in time: for a sample of buys, the sums from a flow cut at entry (everything
   later deleted) equal the full-flow sums.
5. Refit: every fold of the CFO/stake setups refitted from pool.csv.gz with pandas and
   scipy (bucket tables, bounded least squares, the beta grid, the top-decile cutoff),
   and every test-year buy rescored, against the scored CSVs (score, flag, dedupe pick).
6. Headline numbers: flagged count, net mean, years positive and hit rate from the
   scored CSVs, against summary.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

WINDOW = pd.Timedelta(days=90)
DD_CUT = -0.24
HEAVY_MIN = 100e3
SHRINK_N = 500
BETA_GRID = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0)
DRIFT_FLOOR = -0.20
NEW_STAKE = 10.0
RTOL = 1e-9

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def close(a, b, rtol=RTOL, atol=1e-6) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    return both_nan | (np.abs(a - b) <= atol + rtol * np.abs(b))


# ---------------------------------------------------------------- 1, 4: sell pressure

def key_of(cik, ticker):
    if isinstance(cik, str) and cik:
        return "cik:" + cik.lstrip("0")
    return f"ticker:{ticker}" if isinstance(ticker, str) and ticker else None


def sums_for(flow_by_key, key, entry):
    f = flow_by_key.get(key)
    if f is None:
        return 0.0, 0.0, 0.0
    w = f[(f.entry > entry - WINDOW) & (f.entry <= entry)]
    sells = w[w.side == "sell"]
    dd = sells[sells.drawdown <= DD_CUT].value.sum()
    return float(dd), float(sells.value.sum()), float(w[w.side == "buy"].value.sum())


def check_sell_pressure(pool, flow, rng, sample):
    flow_by_key = {k: g for k, g in flow.groupby("key")}
    got = np.array([sums_for(flow_by_key, key_of(c, t), e)
                    for c, t, e in zip(pool.issuer_cik, pool.ticker, pool.entry)])
    for i, col in enumerate(["sold_dd", "sold_all", "bought"]):
        ok = close(got[:, i], pool[col].astype(float).values, rtol=1e-9, atol=1e-3)
        check(f"sell pressure: {col}", ok.all(),
              f"{ok.sum()} of {len(ok)} buys match ({(~ok).sum()} differ)")
    heavy = (pool.sold_dd >= HEAVY_MIN) & (pool.sold_dd >= pool.bought)
    check("sell pressure: heavy share", True,
          f"{heavy.sum()} of {len(pool)} shown buys ({100 * heavy.mean():.1f}%) would be hidden")

    # 4. Point in time: delete everything after entry and recompute.
    idx = rng.choice(len(pool), size=min(sample, len(pool)), replace=False)
    bad = 0
    for i in idx:
        r = pool.iloc[i]
        k = key_of(r.issuer_cik, r.ticker)
        f = flow_by_key.get(k)
        cut = {k: f[f.entry <= r.entry]} if f is not None else {}
        if sums_for(cut, k, r.entry) != sums_for(flow_by_key, k, r.entry):
            bad += 1
    check("point in time: flow cut at entry", bad == 0, f"{len(idx)} buys, {bad} changed")


# ---------------------------------------------------------------- 2: drawdowns

def load_bars(prices: Path, ticker: str, cache: dict):
    if ticker not in cache:
        p = prices / "bars" / (re.sub(r"[^A-Za-z0-9.\-]", "_", ticker) + ".csv.gz")
        if not p.exists():
            cache[ticker] = None
        else:
            df = pd.read_csv(p, parse_dates=["date"])
            df = df[df.adjClose > 0].sort_values("date").reset_index(drop=True)
            df["peak"] = df.adjClose.rolling(250, min_periods=1).max()
            cache[ticker] = df
    return cache[ticker]


def check_drawdowns(flow, prices, rng, sample):
    sells = flow[flow.side == "sell"]
    idx = rng.choice(len(sells), size=min(sample, len(sells)), replace=False)
    cache, n, bad, both_none = {}, 0, 0, 0
    for i in idx:
        r = sells.iloc[i]
        df = load_bars(prices, r.ticker, cache) if isinstance(r.ticker, str) else None
        mine = None
        if df is not None:
            j = df.date.searchsorted(r.entry) - 1      # last bar before entry
            if j >= 0 and j + 1 >= 60:
                mine = df.adjClose.iloc[j] / df.peak.iloc[j] - 1
        theirs = None if pd.isna(r.drawdown) else r.drawdown
        n += 1
        if mine is None and theirs is None:
            both_none += 1
        elif mine is None or theirs is None or abs(mine - theirs) > 1e-9:
            bad += 1
    check("sell drawdowns from raw bars", bad == 0,
          f"{n} sampled sells, {bad} differ ({both_none} without enough bars on both sides)")


# ---------------------------------------------------------------- 3: SQL

SQL = """
SELECT f.issuer_cik, x.filing_date, t.side, sum(t.shares * t.price) AS dollars
FROM trades t
JOIN filings f USING (filing_id)
JOIN latest_trade_features x USING (trade_id)
WHERE f.source = 'edgar' AND NOT t.is_10b5_1 AND t.side IN ('buy', 'sell')
  AND x.duplicate_of_trade_id IS NULL AND coalesce(f.document_type, '') <> '4/A'
  AND t.trade_date <= x.filing_date AND t.ticker IS NOT NULL AND t.ticker <> ''
  AND f.issuer_cik = ANY(%s)
GROUP BY 1, 2, 3
"""


def check_sql(flow, db_url, rng, n_issuers=300):
    import psycopg
    ciks = flow[flow.key.str.startswith("cik:")].key.str[4:].unique()
    pick = list(rng.choice(ciks, size=min(n_issuers, len(ciks)), replace=False))
    with psycopg.connect(db_url) as conn:
        raw = conn.execute("SELECT DISTINCT issuer_cik FROM filings").fetchall()
        full = [c for (c,) in raw if c and c.lstrip("0") in set(pick)]
        rows = conn.execute(SQL, (full,)).fetchall()
    sql = pd.DataFrame(rows, columns=["cik", "filing_date", "side", "dollars"])
    sql["key"] = "cik:" + sql.cik.str.lstrip("0")
    sql["filing_date"] = pd.to_datetime(sql.filing_date)
    sql = sql.groupby(["key", "filing_date", "side"]).dollars.sum().astype(float)
    mine = flow[flow.key.isin("cik:" + pd.Series(pick))]
    mine = mine.groupby(["key", "filing_date", "side"]).value.sum()
    j = pd.concat([sql.rename("sql"), mine.rename("flow")], axis=1).fillna(0.0)
    ok = close(j.sql.values, j.flow.values, rtol=1e-6, atol=1.0)
    # Events drop lines the backtest can't use (e.g. trade dates after the filing date,
    # lines without features); report the share that agree exactly and the dollar gap.
    gap = (j.sql - j.flow).abs().sum() / max(j.sql.abs().sum(), 1.0)
    check("SQL: issuer-day dollars vs flow", ok.mean() >= 0.99 and gap < 0.01,
          f"{len(pick)} issuers, {ok.sum()} of {len(ok)} issuer-days agree, dollar gap {100 * gap:.3f}%")


# ---------------------------------------------------------------- 5: refit

def b_drawdown(x):
    if pd.isna(x):
        return "unknown"
    return "<=-45%" if x < -0.45 else "-45 to -25%" if x < -0.25 else \
        "-25 to -10%" if x < -0.10 else "within 10%"


def b_stake(x):
    if pd.isna(x):
        return "unknown"
    if x >= NEW_STAKE:
        return "new stake"
    return "<5%" if x < 0.05 else "5-20%" if x < 0.20 else "20-100%" if x < 1.0 else ">=100%"


def b_cfo(x):
    return "CFO" if x == "CFO" else "other"


BUCKETS = {"drawdown": ("drawdown", b_drawdown), "stake": ("stake_change", b_stake),
           "cfo": ("role", b_cfo)}


def wins(y):
    s = np.sort(y)
    a, b = s[int(0.01 * (len(s) - 1))], s[int(0.99 * (len(s) - 1))]
    return np.clip(y, a, b)


def refit(train, comps, scale):
    y = wins(train.target.values)
    overall = y.mean()
    tables, X = {}, []
    for c in comps:
        col, fn = BUCKETS[c]
        b = train[col].map(fn) if c != "cfo" else train[col].fillna("").map(fn)
        g = pd.DataFrame({"b": b.values, "y": y}).groupby("b").y.agg(["sum", "count"])
        t = g["count"] / (g["count"] + SHRINK_N) * (g["sum"] / g["count"] - overall)
        tables[c] = t.to_dict()
        X.append(b.map(tables[c]).values)
    X = np.column_stack(X)
    w = lsq_linear(X, y - overall, bounds=(0, 1), method="bvls", tol=1e-14).x
    w = dict(zip(comps, w))
    for c, k in (scale or {}).items():
        w[c] *= k
    return tables, w, overall


def quality(df, comps, tables, w):
    raw = sum(w[c] * df[BUCKETS[c][0]].pipe(
        lambda s, c=c: (s.fillna("") if c == "cfo" else s).map(BUCKETS[c][1])).map(tables[c])
        .fillna(0.0) for c in comps)
    lo = sum(w[c] * min(tables[c].values()) for c in comps)
    hi = sum(w[c] * max(tables[c].values()) for c in comps)
    return (raw - lo) / (hi - lo) if hi > lo else pd.Series(0.5, index=df.index)


def drift_factor(drift, beta):
    d = drift.fillna(-np.inf)
    f = np.maximum(0.0, 1.0 - beta * np.maximum(d, DRIFT_FLOOR))
    return np.where(drift.isna(), 1.0, f)


def top_mean(scores, y, frac=0.10):
    k = max(1, int(len(scores) * frac))
    order = np.argsort(-scores, kind="stable")[:k]
    return y[order].mean()


def check_refit(run: Path, pool: pd.DataFrame, summary: dict):
    mism_score = mism_flag = mism_pick = total = 0
    worst = 0.0
    for name, s in summary["setups"].items():
        cfg = s["config"] if "config" in s else None
        comps = None
        label = s["label"]
        if "drawdown and run-up only" in label:
            comps = ["drawdown"]
        else:
            m = re.search(r"([a-z +]+) in Q", label)
            comps = [c.strip() for c in m.group(1).split("+")] if m else None
        if not comps or not set(comps) <= set(BUCKETS):
            continue
        scale = {"drawdown": 0.5} if "drawdown weight x0.5" in label else None
        avoid = "heavy sells" in label
        h = s["h"]
        slug = name.replace(":", "").replace("+ ", "plus-").replace(",", "") \
            .replace(" ", "-").replace(".", "")
        scored = pd.read_csv(run / f"scored-{slug}.csv.gz", dtype={"issuer_cik": str},
                             parse_dates=["entry", "exit", "filing_date"])
        p = pool.copy()
        p["target"] = p[f"net_{h}"]
        p["exitd"] = p[f"exit_{h}"]
        for y in sorted(scored.year.unique()):
            train = p[p.target.notna() & (p.exitd < pd.Timestamp(y, 1, 1))]
            tables, w, _ = refit(train, comps, scale)
            yt = wins(train.target.values)
            qtr = quality(train, comps, tables, w).values
            best = None
            for b in BETA_GRID:
                sc = qtr * drift_factor(train.drift, b)
                t = top_mean(sc, yt)
                if best is None or t > best[0] + 1e-12:
                    best = (t, b)
            beta = best[1]
            sc_tr = np.sort(qtr * drift_factor(train.drift, beta))[::-1]
            thr = sc_tr[max(0, int(len(sc_tr) * 0.10) - 1)]
            test = p[p.year == y].copy()
            test["score2"] = quality(test, comps, tables, w).values * drift_factor(test.drift, beta)
            heavy = (test.sold_dd >= HEAVY_MIN) & (test.sold_dd >= test.bought)
            test["above2"] = (test.score2 >= thr) & (~heavy if avoid else True)
            sy = scored[scored.year == y]
            # One insider can file twice for the same entry (e.g. Thursday and Friday
            # before a holiday), so the filing date is part of the key.
            j = sy.merge(test[["filer_id", "ticker", "filing_date", "entry", "score2", "above2"]],
                         on=["filer_id", "ticker", "filing_date", "entry"], how="left",
                         validate="one_to_one")
            total += len(j)
            d = (j.score - j.score2).abs()
            worst = max(worst, float(d.max()))
            mism_score += int((d > 1e-9).sum())
            mism_flag += int((j.above.astype(bool) != j.above2.astype(bool)).sum())
            # Dedupe: the kept row per (ticker, entry) is the best (flag, score) one.
            test["rank"] = list(zip(test.above2, test.score2))
            bestk = test.groupby(["ticker", "entry"])["rank"].max()
            kept = j.set_index(["ticker", "entry"])
            mism_pick += int(sum(bestk.loc[k] != (bool(r.above2), r.score2)
                                 for k, r in kept.iterrows() if k in bestk.index
                                 and not (abs(bestk.loc[k][1] - r.score2) < 1e-12
                                          and bestk.loc[k][0] == bool(r.above2))))
    check("refit: scores", mism_score == 0, f"{total} scored buys, {mism_score} differ (worst {worst:.2e})")
    check("refit: flags", mism_flag == 0, f"{mism_flag} flags differ")
    check("refit: dedupe pick", mism_pick == 0, f"{mism_pick} kept rows aren't the best of their stock-day")


# ---------------------------------------------------------------- 6: headline

def check_headline(run: Path, summary: dict):
    bad = []
    for name, s in summary["setups"].items():
        slug = name.replace(":", "").replace("+ ", "plus-").replace(",", "") \
            .replace(" ", "-").replace(".", "")
        df = pd.read_csv(run / f"scored-{slug}.csv.gz")
        top = df[(df.above == 1) & df.target.notna()]
        n, mean = len(top), top.target.mean()
        yearly = top.groupby("year").target.mean()
        pos = int((yearly > 0).sum())
        g = df[(df.above == 1) & df.gross.notna()]
        hit = (g.gross > 0).mean()
        if n != s["flagged"] or not math.isclose(mean, s["mean"], rel_tol=1e-9) \
                or pos != s["years_pos"] or not math.isclose(hit, s["hit"], rel_tol=1e-9):
            bad.append(name)
    check("headline numbers from scored CSVs", not bad,
          f"{len(summary['setups'])} setups, mismatched: {bad or 'none'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--db")
    ap.add_argument("--sample", type=int, default=3000)
    a = ap.parse_args(argv)
    run, prices = Path(a.run), Path(a.prices)
    rng = np.random.default_rng(20261205)
    summary = json.loads((run / "summary.json").read_text())
    pool = pd.read_csv(run / "pool.csv.gz", dtype={"issuer_cik": str, "role": str, "ticker": str},
                       parse_dates=["entry", "exit_20", "exit_60", "filing_date"],
                       keep_default_na=False, na_values=[""])
    flow = pd.read_csv(run / "flow.csv.gz", dtype={"key": str, "ticker": str},
                       parse_dates=["entry", "filing_date"], keep_default_na=False, na_values=[""])
    check("inputs", len(pool) > 0 and len(flow) > 0,
          f"{len(pool)} shown buys, {len(flow)} flow events ({(flow.side == 'sell').sum()} sells)")
    check_sell_pressure(pool, flow, rng, a.sample)
    check_drawdowns(flow, prices, rng, a.sample)
    if a.db:
        check_sql(flow, a.db, rng)
    check_refit(run, pool, summary)
    check_headline(run, summary)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
