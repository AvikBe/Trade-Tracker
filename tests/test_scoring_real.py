"""Scoring signals on real SEC filings and real prices, checked by hand.

Same fixtures as test_backtest_real.py. Every expected number is typed from the rows of
tests/fixtures/real/2024q1_features_form345.zip (NONDERIV_TRANS.TSV: shares, price,
SHRS_OWND_FOLWNG_TRANS) or tests/fixtures/real/backtest_bars, not produced by the code.
"""

from datetime import date
from pathlib import Path

import pytest

from tradetracker import store
from tradetracker.backtest import events, prices, sectors, study
from tradetracker.edgar.bulk import parse_quarter
from tradetracker.features import job
from tradetracker.scoring import model as M
from tradetracker.scoring import rank as R
from tradetracker.scoring import signals

REAL = Path(__file__).parent / "fixtures" / "real"


@pytest.fixture
def scored(conn):
    for f in parse_quarter(REAL / "2024q1_features_form345.zip"):
        store.save_filing(conn, f)
    store.link_amendments(conn)
    conn.commit()
    job.run(conn, as_of=date(2024, 3, 28))
    evs, _ = events.load_events(conn)
    src = prices.CachePrices(REAL / "backtest_bars")
    res = study.run_study(evs, src, sectors.load_sic(REAL / "backtest_sic.csv"))
    return res, signals.build(res, src), src


def _one(scored, ticker, filing_date):
    res, sigs, _ = scored
    (out,) = [(x, s) for x, s in zip(res, sigs)
              if x.event.ticker == ticker and x.event.filing_date == filing_date
              and x.event.side == "buy"]
    return out


def test_plce_stake_from_lines_filed_out_of_order(scored):
    # Filed 15 Feb (4, 0001104659-24-024492), three buys on 13 Feb, listed out of trade
    # order: 547,172 sh -> 6,614,237 owned; 282,022 -> 6,067,065; 137,150 -> 6,751,387.
    # Held before: 6,067,065 - 282,022 = 5,785,043. Bought 966,344.
    x, s = _one(scored, "PLCE", date(2024, 2, 15))
    assert x.event.shares == 966_344
    assert x.event.shares_held_before == 5_785_043
    assert s.stake_change == pytest.approx(966_344 / 5_785_043)
    assert s.role == "10% owner"
    assert s.repeat_buys == 2          # filed 13 and 14 Feb
    assert M.bucket("stake", s) == "5-20%"


def test_plce_first_buy_more_than_doubled_the_stake(scored):
    # Filed 13 Feb: four buys on 9 Feb. Smallest owned-after minus shares:
    # 1,837,119 - 589,248 = 1,247,871 held before; bought 589,248 + 167,906 + 615,095
    # + 477,148 = 1,849,397.
    x, s = _one(scored, "PLCE", date(2024, 2, 13))
    assert s.stake_change == pytest.approx(1_849_397 / 1_247_871)
    assert s.repeat_buys == 0
    assert M.bucket("stake", s) == ">=100%"


def test_plce_drawdown_from_the_52_week_high(scored):
    # Filed 14 Feb, entry 15 Feb. PLCE adjClose peaked at 28.56 on 15 Nov 2023 (the file
    # starts 1 Nov, 72 sessions before entry); last close before entry 14.515 (14 Feb).
    _, s = _one(scored, "PLCE", date(2024, 2, 14))
    assert s.drawdown == pytest.approx(14.515 / 28.56 - 1)
    assert M.bucket("drawdown", s) == "<=-45%"


def test_rmcf_holdings_are_per_account(scored):
    # Filed 14 Feb by a director through an investment firm (indirect): bought 38,280
    # shares, and the account held 1,016,696 before the first line.
    x, s = _one(scored, "RMCF", date(2024, 2, 14))
    assert x.event.held_before == {"indirect": 1_016_696}
    assert s.stake_change == pytest.approx(38_280 / 1_016_696)


def test_ctbi_new_stake_and_too_little_price_history(scored):
    res, sigs, _ = scored
    ctbi = [(x, s) for x, s in zip(res, sigs)
            if x.event.ticker == "CTBI" and x.event.filing_date == date(2024, 1, 25)]
    assert len(ctbi) == 11
    new = [s for _, s in ctbi if s.stake_change == signals.NEW_STAKE]
    assert len(new) == 2               # two officers held no shares before
    # CTBI bars start 1 Nov 2023: 58 sessions before the 26 Jan entry, under 60.
    assert all(s.drawdown is None for _, s in ctbi)
    assert all(s.cluster_count == 11 and s.track_record is None for _, s in ctbi)


def test_rank_on_real_filings(scored):
    res, sigs, src = scored
    sigs_by = list(zip(res, sigs))
    m = M.Model(tables={"role": {"CEO": 0.01, "CFO": 0.01, "officer": 0.0, "director": 0.0,
                                 "10% owner": 0.005, "none": 0.0}},
                counts={}, weights={"role": 1.0}, beta=3.0, half_life=10)
    out, hidden = R.rank([x for x, _ in sigs_by], [s for _, s in sigs_by], src, m,
                         as_of=date(2024, 2, 16))
    tickers = [r.result.event.ticker for r in out]
    # PLCE ran up 133% after the 13 Feb buys: hidden. RMCF trades ~$40-70k a day: hidden.
    # CTBI's January buys are within 30 sessions and liquid.
    assert "PLCE" not in tickers and "RMCF" not in tickers
    assert tickers == ["CTBI"]
    assert hidden["drift"] >= 1 and hidden["illiquid"] >= 1
    assert out[0].result.event.role in ("CEO", "CFO")


def test_cli_score_backtest_and_rank(scored, tmp_path, monkeypatch, capsys):
    import os

    from tradetracker import cli

    monkeypatch.setenv("DATABASE_URL", os.environ["TT_TEST_DATABASE_URL"])
    out = tmp_path / "run"
    args = ["--prices", str(REAL / "backtest_bars"), "--sic", str(REAL / "backtest_sic.csv")]
    assert cli.main(["score-backtest", *args, "--out", str(out), "--no-ablation"]) == 0
    for name in ("report.md", "model.json", "summary.json", "scored.csv.gz", "pool.csv.gz",
                 "events.csv.gz"):
        assert (out / name).exists()
    # One quarter is too little history for a test year, but the final model still fits.
    m = M.Model.from_json((out / "model.json").read_text())
    assert m.n_train > 0 and set(m.weights) == set(M.BASE_COMPONENTS)
    capsys.readouterr()
    assert cli.main(["rank", *args, "--model", str(out / "model.json"),
                     "--as-of", "2024-02-16"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("Top 1 buys as of 2024-02-16")
    assert " 1. CTBI" in text


def test_independent_recomputation_agrees(scored, tmp_path, monkeypatch):
    """scripts/crosscheck_scoring.py rebuilds stake, repeat buys, track record and
    drawdown with SQL and pandas, without tradetracker.scoring."""
    import importlib.util
    import os

    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from tradetracker import cli

    monkeypatch.setenv("DATABASE_URL", os.environ["TT_TEST_DATABASE_URL"])
    out = tmp_path / "run"
    assert cli.main(["score-backtest", "--prices", str(REAL / "backtest_bars"), "--sic",
                     str(REAL / "backtest_sic.csv"), "--out", str(out), "--no-ablation"]) == 0
    path = Path(__file__).parents[1] / "scripts" / "crosscheck_scoring.py"
    spec = importlib.util.spec_from_file_location("crosscheck_scoring", path)
    xc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xc)
    assert xc.run_checks(out, REAL / "backtest_bars", os.environ["TT_TEST_DATABASE_URL"]) == []


def test_cli_cap_floor_hedged_run_and_its_cross_check(scored, tmp_path, monkeypatch):
    """The new-approach flags on real filings: RMCF ($26.5M on 15 Feb 2024) falls under
    the $50M floor, and the cross-check rebuilds every market cap, beta and volatility."""
    import csv
    import json
    import gzip
    import importlib.util
    import os

    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from tradetracker import cli

    monkeypatch.setenv("DATABASE_URL", os.environ["TT_TEST_DATABASE_URL"])
    out = tmp_path / "run"
    shares = REAL / "shares_outstanding.csv"
    assert cli.main(["score-backtest", "--prices", str(REAL / "backtest_bars"), "--sic",
                     str(REAL / "backtest_sic.csv"), "--out", str(out), "--no-ablation",
                     "--shares", str(shares), "--min-cap", "50", "--bench", "beta",
                     "--vol-target", "0.4", "--name", "cap floor, vol control"]) == 0
    rows = list(csv.DictReader(gzip.open(out / "pool.csv.gz", "rt")))
    tickers = {r["ticker"] for r in rows}
    assert "RMCF" not in tickers and {"PLCE", "CTBI"} <= tickers
    assert all(float(r["market_cap"]) >= 50e6 for r in rows)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["config"] == {"name": "cap floor, vol control", "h": 20, "bench": "beta",
                                 "min_cap": 50e6, "vol_target": 0.4, "only_type": None, "skill_filter": None,
                                 "components": None, "scale": None, "avoid": None}
    assert "cap >= $50M" in (out / "report.md").read_text()
    path = Path(__file__).parents[1] / "scripts" / "crosscheck_scoring.py"
    spec = importlib.util.spec_from_file_location("crosscheck_scoring", path)
    xc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xc)
    assert xc.run_checks(out, REAL / "backtest_bars", os.environ["TT_TEST_DATABASE_URL"],
                         shares=shares) == []


def test_real_insiders_classified_by_hand():
    """From the SEC data sets, typed from tests/fixtures/real/insider_history.csv.gz.

    RMCF director Jeffrey Geygan (CIK 1733547) bought in May, Aug and Nov 2021 (Crimson
    Wine and RMCF), Jan, Jun, Aug, Oct and Nov 2022, and May, Jul, Aug and Nov 2023:
    August and November repeat in all three years, so his 2024 buys are routine.
    CTBI's James Draughn (1215235) sold in Apr, May and Nov 2021, Oct 2022 and Dec 2023:
    every year, no repeated month, so opportunistic. Andy Waters (1509839) didn't trade
    in 2023: unclassified."""
    from tradetracker.insiders import Classifier

    c = Classifier.load(REAL / "insider_history.csv.gz")
    assert c.kind_in_year("1733547", 2024) == "routine"
    assert c.kind_in_year("1215235", 2024) == "opportunistic"
    assert c.kind_in_year("1509839", 2024) is None
    assert c.kind_in_year("1215235", 2023) is None        # the fixture starts in 2020


def test_cli_insider_run_and_its_cross_check(scored, tmp_path, monkeypatch, capsys):
    import csv
    import gzip
    import importlib.util
    import os

    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from tradetracker import cli

    monkeypatch.setenv("DATABASE_URL", os.environ["TT_TEST_DATABASE_URL"])
    out = tmp_path / "run"
    hist = REAL / "insider_history.csv.gz"
    args = ["--prices", str(REAL / "backtest_bars"), "--sic", str(REAL / "backtest_sic.csv"),
            "--insiders", str(hist)]
    assert cli.main(["score-backtest", *args, "--out", str(out), "--no-ablation",
                     "--insider-component", "--variants", "insider",
                     "--name", "insider type in Q"]) == 0
    rows = list(csv.DictReader(gzip.open(out / "pool.csv.gz", "rt")))
    # RMCF (routine Geygan) is too illiquid to be shown; Draughn's CTBI buys are.
    types = {(r["ticker"], r["insider_type"]) for r in rows}
    assert types == {("CTBI", "opportunistic"), ("CTBI", ""), ("PLCE", "")}
    report = (out / "report.md").read_text()
    assert "## Routine vs opportunistic insiders" in report and "## Variants" in report
    m = M.Model.from_json((out / "model.json").read_text())
    assert "insider type" in m.weights
    capsys.readouterr()
    assert cli.main(["rank", *args, "--model", str(out / "model.json"),
                     "--as-of", "2024-02-16"]) == 0
    assert " 1. CTBI" in capsys.readouterr().out
    path = Path(__file__).parents[1] / "scripts" / "crosscheck_scoring.py"
    spec = importlib.util.spec_from_file_location("crosscheck_scoring", path)
    xc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xc)
    assert xc.run_checks(out, REAL / "backtest_bars", os.environ["TT_TEST_DATABASE_URL"],
                         insiders=hist) == []


def test_cli_two_input_run_and_its_cross_check(scored, tmp_path, monkeypatch):
    import importlib.util
    import os

    pytest.importorskip("pandas")
    pytest.importorskip("scipy")
    from tradetracker import cli

    monkeypatch.setenv("DATABASE_URL", os.environ["TT_TEST_DATABASE_URL"])
    out = tmp_path / "run"
    assert cli.main(["score-backtest", "--prices", str(REAL / "backtest_bars"), "--sic",
                     str(REAL / "backtest_sic.csv"), "--out", str(out), "--two-inputs",
                     "--horizon", "60", "--variants", "two", "--name", "two inputs"]) == 0
    m = M.Model.from_json((out / "model.json").read_text())
    assert set(m.weights) == {"drawdown"}
    report = (out / "report.md").read_text()
    assert "## Fixed rule, nothing fitted" in report and "drawdown and run-up only" in report
    assert "without drawdown" not in report
    path = Path(__file__).parents[1] / "scripts" / "crosscheck_scoring.py"
    spec = importlib.util.spec_from_file_location("crosscheck_scoring", path)
    xc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(xc)
    assert xc.run_checks(out, REAL / "backtest_bars", os.environ["TT_TEST_DATABASE_URL"]) == []


def test_real_insider_skill_episode_by_hand(scored, conn):
    """RMCF director Jeffrey Geygan (CIK 1733547) bought RMCF on five filings in November
    2023 (filed 6, 8, 13, 16 and 21 Nov, tests/fixtures/real/insider_history.csv.gz): one
    episode, the 6 Nov filing's. Bought at the 7 Nov open (4.03), sold at the 20th
    session's close, 5 Dec (4.11); SPY adjusted 420.19234243116415 -> 440.35856584743635
    (tests/fixtures/real/backtest_bars). His 2024 RMCF buys in the database all see it."""
    from tradetracker import skill as SK

    res, _, src = scored
    keys = dict(conn.execute("SELECT filer_id, source_key FROM filers").fetchall())
    books = SK.build_books(res, src, keys, history=REAL / "insider_history.csv.gz",
                           tickers={"1616262": "RMCF"}, db_start=date(2024, 1, 1),
                           horizons=(20,))
    nov = [e for e in books[20].episodes if e.owner == "1733547" and e.filed.year == 2023]
    assert len(nov) == 1
    (e,) = nov
    assert (e.issuer, e.filed, e.known) == ("1616262", date(2023, 11, 6), date(2023, 12, 5))
    assert e.excess == pytest.approx((4.11 / 4.03 - 1)
                                     - (440.35856584743635 / 420.19234243116415 - 1))
    geygan = [x for x in res if keys.get(x.event.filer_id) == "1733547"
              and x.event.side == "buy" and x.event.ticker == "RMCF"]
    assert geygan
    for x in geygan:
        r = books[20].record("1733547", x.event.filing_date)
        assert r.n >= 1
        assert r.n == sum(1 for ep in books[20].episodes
                          if ep.owner == "1733547" and ep.known < x.event.filing_date)
