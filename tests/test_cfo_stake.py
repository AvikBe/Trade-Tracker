"""CFO boost, stake size, drawdown downweight and the sell-pressure avoid filter."""

import gzip
import json
import random
from dataclasses import replace
from datetime import date as D
from datetime import timedelta
from pathlib import Path

import pytest

from tradetracker import sell_pressure as SP
from tradetracker.features.calendar import NYSE
from tradetracker.scoring import cfo_stake_run as CR
from tradetracker.scoring import cfo_stake_study as CS
from tradetracker.scoring import model as M
from tradetracker.scoring import study as ST

from test_scoring import bars_from, ev, sig
from test_skill import flat_source, res

# ---------------------------------------------------------------- components


@pytest.mark.parametrize("role, expected", [
    ("CFO", "CFO"), ("CEO", "other"), ("director", "other"), (None, "other"),
    ("cfo", "other"),           # roles are normalized upstream; only the exact label counts
])
def test_cfo_bucket(role, expected):
    assert M.bucket("cfo", sig(role=role)) == expected


def _training(n=4000, seed=3, cfo_edge=0.03):
    rng = random.Random(seed)
    ss, ys = [], []
    for i in range(n):
        role = "CFO" if i % 8 == 0 else "CEO"
        dd = rng.uniform(-0.7, 0)
        y = (cfo_edge if role == "CFO" else 0) + (0.02 if dd <= -0.45 else 0) + rng.gauss(0, 0.03)
        ss.append(sig(role=role, drawdown=dd, stake_change=rng.choice([0.01, 0.1, 0.5, None]),
                      drift=rng.uniform(-0.05, 0.1)))
        ys.append(y)
    return ss, ys


def test_fit_scale_multiplies_the_fitted_weight_and_nothing_else():
    ss, ys = _training()
    a = M.fit(ss, ys, components=["drawdown", "cfo"], beta=2.0)
    b = M.fit(ss, ys, components=["drawdown", "cfo"], beta=2.0, scale={"drawdown": 0.5})
    assert a.weights["drawdown"] > 0 and a.weights["cfo"] > 0
    assert b.weights["drawdown"] == pytest.approx(0.5 * a.weights["drawdown"])
    assert b.weights["cfo"] == a.weights["cfo"]
    assert a.tables == b.tables
    assert b.notes == {"scale": {"drawdown": 0.5}} and a.notes == {}
    # Halving the drawdown term moves CFO buys up relative to deep-drawdown buys.
    cfo_shallow = sig(role="CFO", drawdown=-0.05)
    ceo_deep = sig(role="CEO", drawdown=-0.6)
    assert (b.quality(cfo_shallow) - b.quality(ceo_deep)) > (a.quality(cfo_shallow) - a.quality(ceo_deep))


def test_fit_scale_rejects_an_unknown_component():
    ss, ys = _training(n=600)
    with pytest.raises(ValueError):
        M.fit(ss, ys, components=["drawdown"], scale={"cfo": 0.5})


def test_cfo_component_finds_a_planted_cfo_edge_and_ignores_none():
    ss, ys = _training(cfo_edge=0.03)
    m = M.fit(ss, ys, components=["drawdown", "cfo"])
    assert m.tables["cfo"]["CFO"] > 0.01 and m.weights["cfo"] > 0.5
    ss, ys = _training(cfo_edge=0.0, seed=4)
    m = M.fit(ss, ys, components=["drawdown", "cfo"])
    assert abs(m.weights["cfo"] * m.tables["cfo"]["CFO"]) < 0.005


def test_variant_list_is_fixed_and_paired():
    names = [c.name for c in ST.CFO_STAKE_VARIANTS]
    assert len(names) == 16 and len(set(names)) == 16
    for h in (20, 60):
        cs = [c for c in ST.CFO_STAKE_VARIANTS if c.h == h]
        assert len(cs) == 8 and all(c.min_cap == 50e6 and c.bench == "spy" for c in cs)
        assert cs[0].components == ST.TWO_INPUTS and cs[0].avoid is None and cs[0].scale is None
    assert ST.Config(scale=(("drawdown", 0.5),)).scale_dict() == {"drawdown": 0.5}
    assert "drawdown weight x0.5" in ST.CFO_STAKE_VARIANTS[4].label()
    assert "skip after heavy sells" in ST.CFO_STAKE_VARIANTS[6].label()


# ---------------------------------------------------------------- sell pressure


def flow_event(side, filing_date, value=200e3, cik="0000123", ticker="ABC", plan=False,
               filer_id=9):
    d = NYSE.on_or_before(filing_date)
    return ev(side=side, filing_date=d, first_trade_date=d, last_trade_date=d, value=value,
              issuer_cik=cik, ticker=ticker, is_10b5_1=plan, filer_id=filer_id)


def deep(_p, _t, _d):
    return -0.30


def test_issuer_key():
    assert SP.issuer_key("0000123", "ABC") == "cik:123"
    assert SP.issuer_key("123", "XYZ") == "cik:123"
    assert SP.issuer_key(None, "ABC") == "ticker:ABC"
    assert SP.issuer_key("", "") is None


def test_window_counts_only_what_was_tradable_by_entry():
    buy = flow_event("buy", D(2024, 6, 12), value=50e3)
    entry = buy.entry_date
    evs = [
        flow_event("sell", D(2024, 6, 3), value=100e3),                 # in the window
        flow_event("sell", D(2024, 3, 1), value=1e6),                   # > 90 days before
        flow_event("sell", D(2024, 6, 12), value=7e3),                  # same day: same entry
        flow_event("sell", D(2024, 6, 13), value=5e6),                  # after: unknown
        flow_event("sell", D(2024, 6, 4), value=9e6, plan=True),        # 10b5-1: not counted
        flow_event("sell", D(2024, 6, 5), value=3e5, cik="999"),        # another issuer
        buy,
    ]
    book = SP.build(evs, None, drawdown_fn=deep)
    dd, al, b = book.lookup("cik:123", entry)
    assert dd == al == pytest.approx(107e3)
    assert b == pytest.approx(50e3)
    # A sell whose entry is exactly WINDOW_DAYS before is out; one day later is in.
    lo = entry - timedelta(days=SP.WINDOW_DAYS)
    s = SP._series([(lo, 1.0), (lo + timedelta(days=1), 2.0), (entry, 4.0)])
    assert s.between(lo, entry) == 6.0


def test_drawdown_cut_and_ticker_fallback():
    evs = [flow_event("sell", D(2024, 6, 3), value=100e3, cik=None, ticker="AAA"),
           flow_event("sell", D(2024, 6, 4), value=200e3, cik=None, ticker="BBB")]
    cut = {"AAA": SP.DD_CUT, "BBB": SP.DD_CUT + 0.01}
    book = SP.build(evs, None, drawdown_fn=lambda p, t, d: cut[t])
    entry = NYSE.add(D(2024, 6, 10), 1)
    assert book.lookup("ticker:AAA", entry)[:2] == (pytest.approx(100e3), pytest.approx(100e3))
    assert book.lookup("ticker:BBB", entry)[:2] == (0.0, pytest.approx(200e3))
    assert book.lookup(None, entry) == (0.0, 0.0, 0.0)


def test_reused_ticker_does_not_mix_companies():
    evs = [flow_event("sell", D(2024, 6, 3), value=500e3, cik="111", ticker="COR")]
    book = SP.build(evs, None, drawdown_fn=deep)
    entry = NYSE.add(D(2024, 6, 10), 1)
    assert book.lookup(SP.issuer_key("222", "COR"), entry) == (0.0, 0.0, 0.0)
    assert book.lookup(SP.issuer_key("111", "COR"), entry)[0] == pytest.approx(500e3)


def test_lookup_is_point_in_time_whatever_happens_later():
    evs = [flow_event("sell", D(2024, 6, 3), value=150e3)]
    entry = NYSE.add(D(2024, 6, 10), 1)
    before = SP.build(evs, None, drawdown_fn=deep).lookup("cik:123", entry)
    later = evs + [flow_event("sell", D(2024, 6, 20), value=9e6),
                   flow_event("buy", D(2024, 7, 1), value=9e6)]
    assert SP.build(later, None, drawdown_fn=deep).lookup("cik:123", entry) == before


@pytest.mark.parametrize("sold_dd, bought, heavy", [
    (100e3, 50e3, True),
    (100e3, 100e3, True),       # ties count as net selling
    (99e3, 10e3, False),        # below the $100k floor
    (200e3, 300e3, False),      # insiders bought more than they sold
    (0.0, 0.0, False),
    (None, None, False),
])
def test_heavy_rule(sold_dd, bought, heavy):
    s = sig(sold_dd=sold_dd, bought=bought)
    assert SP.heavy(s) is heavy
    assert ST.avoid_ok(s, ST.Config(avoid="heavy sells")) is (not heavy)
    assert ST.avoid_ok(s, ST.Config()) is True


def test_any_sells_rule_and_unknown_filter():
    assert not ST.avoid_ok(sig(sold_dd=1.0), ST.Config(avoid="any sells"))
    assert ST.avoid_ok(sig(sold_dd=0.0), ST.Config(avoid="any sells"))
    with pytest.raises(ValueError):
        ST.avoid_ok(sig(), ST.Config(avoid="nope"))


def test_attach_uses_each_results_entry_and_issuer():
    buy = flow_event("buy", D(2024, 6, 12), value=50e3)
    evs = [flow_event("sell", D(2024, 6, 3), value=100e3), buy]
    book = SP.build(evs, None, drawdown_fn=deep)
    r = res(buy, {20: 0.0})
    (s,) = SP.attach([sig()], [r], book)
    assert (s.sold_dd, s.sold_all, s.bought) == (pytest.approx(100e3), pytest.approx(100e3),
                                                 pytest.approx(50e3))
    assert SP.heavy(s)


# ---------------------------------------------------------------- synthetic studies


def planted(seed=5, cfo_edge=0.05, sell_drag=0.06, years=range(2015, 2022), n=900):
    """Buys in deep and shallow drawdowns; CFO buys earn `cfo_edge` more, and buys after
    heavy beaten-down selling `sell_drag` less (at both holds)."""
    rng = random.Random(seed)
    rs, ss, evs = [], [], []
    for y in years:
        for i in range(n):
            d = NYSE.on_or_before(D(y, 1, 5) + timedelta(days=(i * 13) % 350))
            t = f"T{i % 400}"
            e = ev(filer_id=i, issuer_cik=str(1000 + i % 400), ticker=t, filing_date=d,
                   first_trade_date=d, last_trade_date=d, value=50e3)
            cfo = rng.random() < 0.15
            selling = rng.random() < 0.15
            dd = rng.uniform(-0.7, 0)
            r = (0.01 + (cfo_edge if cfo else 0) - (sell_drag if selling else 0)
                 + (0.02 if dd <= -0.45 else 0) + rng.gauss(0, 0.05))
            rs.append(res(e, {20: r / 2, 60: r}))
            ss.append(sig(role="CFO" if cfo else "director", drawdown=dd,
                          stake_change=rng.choice([0.02, 0.1, 0.5, 2.0]),
                          drift=rng.uniform(-0.05, 0.05), market_cap=1e9))
            evs.append(e)
            if selling:
                evs.append(ev(side="sell", filer_id=10_000 + i, issuer_cik=str(1000 + i % 400),
                              ticker=t, filing_date=NYSE.add(d, -5), first_trade_date=NYSE.add(d, -6),
                              last_trade_date=NYSE.add(d, -6), value=400e3))
    book = SP.build(evs, None, drawdown_fn=deep)
    return rs, SP.attach(ss, rs, book), evs


@pytest.fixture(scope="module")
def world():
    rs, ss, evs = planted()
    return rs, ss, evs, flat_source(rs)


@pytest.fixture(scope="module")
def null_world():
    rs, ss, evs = planted(seed=6, cfo_edge=0.0, sell_drag=0.0)
    return rs, ss, evs, flat_source(rs)


def test_attach_marks_the_planted_sellers(world):
    rs, ss, _, _ = world
    heavy = sum(SP.heavy(s) for s in ss)
    assert 0.1 * len(ss) < heavy < 0.25 * len(ss)


def test_avoid_gate_flags_a_subset_with_identical_models(world):
    rs, ss, _, _ = world
    base = ST.Config(h=60, min_cap=50e6, components=ST.TWO_INPUTS)
    gated = replace(base, avoid="heavy sells")
    fb, fg = ST.walk_forward(rs, ss, cfg=base), ST.walk_forward(rs, ss, cfg=gated)
    assert len(fb) == len(fg) > 0
    for a, b in zip(fb, fg):
        assert a.model.tables == b.model.tables and a.model.threshold == b.model.threshold
        flagged = {(x.result.event.ticker, x.result.outcome.entry) for x in a.scored if x.above}
        got = [x for x in b.scored if x.above]
        assert got and all((x.result.event.ticker, x.result.outcome.entry) in flagged
                           and not SP.heavy(x.signals) for x in got)


def test_scaled_config_halves_every_folds_drawdown_weight(world):
    rs, ss, _, _ = world
    a = ST.walk_forward(rs, ss, cfg=ST.Config(h=60, min_cap=50e6, components=ST.CFO_STAKE))
    b = ST.walk_forward(rs, ss, cfg=ST.Config(h=60, min_cap=50e6, components=ST.CFO_STAKE,
                                              scale=(("drawdown", 0.5),)))
    for fa, fb in zip(a, b):
        assert fb.model.weights["drawdown"] == pytest.approx(0.5 * fa.model.weights["drawdown"])
        assert fb.model.weights["cfo"] == fa.model.weights["cfo"]


def test_shuffle_fields_permutes_within_year_only(world):
    rs, ss, _, _ = world
    cfg = ST.Config(h=60, min_cap=50e6)
    sh = CS.shuffle_fields(rs, ss, cfg, ("role", "stake_change"), random.Random(1))
    assert len(sh) == len(ss)
    changed = 0
    for y in range(2015, 2022):
        idx = [i for i, x in enumerate(rs) if x.outcome.entry.year == y]
        a = sorted((ss[i].role, ss[i].stake_change) for i in idx)
        b = sorted((sh[i].role, sh[i].stake_change) for i in idx)
        assert a == b
        changed += sum((ss[i].role, ss[i].stake_change) != (sh[i].role, sh[i].stake_change)
                       for i in idx)
        assert all(sh[i].drawdown == ss[i].drawdown and sh[i].drift == ss[i].drift for i in idx)
    assert changed > len(ss) // 4


def test_planted_cfo_edge_beats_its_shuffles(world):
    rs, ss, _, src = world
    cfg = ST.Config("+ CFO", h=60, min_cap=50e6, components=("drawdown", "cfo"))
    r, *_ = CS.evaluate(rs, ss, src, cfg)
    base, *_ = CS.evaluate(rs, ss, src, ST.Config(h=60, min_cap=50e6, components=ST.TWO_INPUTS))
    assert r["mean"] > base["mean"]
    c = CS.shuffle_check(rs, ss, src, cfg, r, ("cfo",), draws=12)
    assert c["p_mean"] < 0.1 and c["actual_mean"] > c["median_mean"]


def test_no_cfo_edge_does_not_beat_its_shuffles(null_world):
    rs, ss, _, src = null_world
    cfg = ST.Config("+ CFO", h=60, min_cap=50e6, components=("drawdown", "cfo"))
    r, *_ = CS.evaluate(rs, ss, src, cfg)
    c = CS.shuffle_check(rs, ss, src, cfg, r, ("cfo",), draws=12)
    assert c["p_mean"] > 0.05


def test_planted_sell_drag_beats_random_gates(world):
    rs, ss, _, src = world
    cfg = ST.Config("avoid", h=60, min_cap=50e6, components=ST.TWO_INPUTS, avoid="heavy sells")
    g = CS.gate_check(rs, ss, src, cfg, draws=40)
    assert 0 < g["n_gated"] < g["n_base"] and g["n_dropped"] == g["n_base"] - g["n_gated"]
    assert g["dropped_mean"] < g["base_mean"] < g["gated_mean"]
    assert g["p_mean"] < 0.05


def test_no_sell_drag_does_not_beat_random_gates(null_world):
    rs, ss, _, src = null_world
    cfg = ST.Config("avoid", h=60, min_cap=50e6, components=ST.TWO_INPUTS, avoid="heavy sells")
    g = CS.gate_check(rs, ss, src, cfg, draws=40)
    assert g["p_mean"] > 0.02


def test_trait_table_and_coverage(world):
    rs, ss, _, _ = world
    cfg = ST.Config(h=60, min_cap=50e6, components=ST.TWO_INPUTS)
    text, out = CS.trait_table(rs, ss, cfg)
    assert out["role: CFO"]["mean"] > out["role: other role"]["mean"] + 0.03
    assert out["selling: heavy beaten-down selling"]["mean"] < out["selling: no beaten-down selling"]["mean"]
    assert "CFO" in text
    ctext, cov = CS.coverage(rs, ss, cfg)
    assert sum(v["shown"] for v in cov.values()) == sum(ST.shown(x, s, cfg) for x, s in zip(rs, ss))


def test_run_writes_the_outputs(world, tmp_path):
    rs, ss, evs, src = world
    configs = ST.cfo_stake_variants(60)[:2] + [ST.cfo_stake_variants(60)[6]]
    s = CR.run(rs, ss, evs, src, tmp_path, shuffle_draws=2, gate_draws=3, configs=configs)
    for f in ("report.md", "summary.json", "pool.csv.gz", "flow.csv.gz"):
        assert (tmp_path / f).exists()
    assert len(list(tmp_path.glob("scored-*.csv.gz"))) == 3
    summ = json.loads((tmp_path / "summary.json").read_text())
    assert set(summ["setups"]) == {c.name for c in configs}
    assert len(summ["shuffles"]) == 1 and len(summ["gates"]) == 1
    pool = gzip.decompress((tmp_path / "pool.csv.gz").read_bytes()).decode().splitlines()
    assert pool[0].split(",") == CR.POOL_COLUMNS and len(pool) - 1 == s["pool_rows"]
    flow = gzip.decompress((tmp_path / "flow.csv.gz").read_bytes()).decode().splitlines()
    assert sum(1 for line in flow if line.startswith("sell,")) == sum(e.side == "sell" for e in evs)
    report = (tmp_path / "report.md").read_text()
    assert "Within-year shuffles" in report and "random gates" in report


def test_cli_runs_from_a_cached_pool(world, tmp_path, monkeypatch, capsys):
    import pickle

    from tradetracker import cli
    from tradetracker.backtest import prices as bt_prices
    rs, ss, evs, src = world
    pkl = tmp_path / "pool.pkl"
    pkl.write_bytes(pickle.dumps((rs, ss, evs)))
    monkeypatch.setattr(bt_prices, "open_source", lambda path, conn: src)
    monkeypatch.setattr(ST, "CFO_STAKE_VARIANTS", ST.cfo_stake_variants(60)[:1])
    out = tmp_path / "out"
    assert cli.main(["cfo-stake-study", "--prices", "P", "--shares", "S", "--out", str(out),
                     "--cache", str(pkl), "--shuffles", "0", "--gates", "0"]) == 0
    assert (out / "report.md").exists()
    assert "shown with the cap floor" in capsys.readouterr().out


def test_window_sums_keep_cents_next_to_huge_running_totals():
    big = [(D(2016, 1, 4) + timedelta(days=i), 3.7e9) for i in range(30)]
    s = SP._series(big + [(D(2024, 6, 3), 154810.59), (D(2024, 6, 4), 0.01)])
    assert s.between(D(2024, 6, 1), D(2024, 6, 10)) == 154810.6


def test_cfo_gate_followup_script_finds_the_planted_cfo_edge(world, tmp_path, monkeypatch):
    import importlib.util
    import pickle

    from tradetracker.backtest import prices as bt_prices
    rs, ss, evs, src = world
    pkl = tmp_path / "pool.pkl"
    pkl.write_bytes(pickle.dumps((rs, ss, evs)))
    monkeypatch.setattr(bt_prices, "open_source", lambda path, conn: src)
    path = Path(__file__).parents[1] / "scripts" / "cfo_gate_check.py"
    spec = importlib.util.spec_from_file_location("cfo_gate_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "gate.md"
    assert mod.main(["--cache", str(pkl), "--prices", "P", "--out", str(out), "--draws", "20"]) == 0
    text = out.read_text()
    assert "## 20 days" in text and "## 60 days" in text and "| CFO |" in text
    # The planted CFO edge clears the random gates.
    row = next(line for line in text.splitlines() if line.startswith("| net mean |"))
    assert float(row.split("|")[-2]) < 0.1
