"""Phase 5 promotion gate (intel/thesis_promotion.py): eligibility from shadow signals, never promotion."""
from __future__ import annotations

import ast
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from trading_live_claude import intel
from trading_live_claude.intel import thesis_promotion as tp
from trading_live_claude.intel.thesis_promotion import (
    PromotionBars,
    bh_qvalues,
    evaluate,
    evaluate_book,
    observations,
)
from trading_live_claude.intel.thesis_signal import (
    DIRECTION_TABLE_VERSION,
    THEME_DIRECTIONS,
    ThesisBook,
    ThesisSignal,
)

H = 5
FAST = PromotionBars(n_perm=400)
NOW = datetime(2026, 6, 30, 23, 0, tzinfo=UTC)


def _closes(n: int = 320, seed: int = 3) -> dict[str, pd.Series]:
    """Two random-walk daily close series on business days, ending before ``NOW``."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-06-26", periods=n, tz="UTC")
    return {s: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, n))), index=idx) for s in ("AAA", "BBB")}


def _fwd(series: pd.Series) -> pd.Series:
    """Forward H-bar return keyed by the date of the bar the window opens on."""
    s = pd.Series(series.to_numpy(), index=[d.date() for d in series.index])
    return (s.shift(-H) / s - 1).dropna()


def _row(symbol: str, signal_day: date, action: str = "confirm", thesis: str = "T", *, replay: bool = False,
         recorded: date | None = None, horizon: int = H) -> dict[str, Any]:
    at = datetime.combine(signal_day, datetime.min.time(), tzinfo=UTC) + timedelta(hours=15)
    rec = at if recorded is None else datetime.combine(recorded, datetime.min.time(), tzinfo=UTC)
    return {"signal_id": f"{thesis}|{symbol}|{action}|{at.isoformat()}", "thesis": thesis, "symbol": symbol,
            "action": action, "as_of": at.isoformat(), "horizon_days": horizon, "replay": replay,
            "recorded_at": rec.isoformat(), "direction_table": DIRECTION_TABLE_VERSION}


def _signal_day_before(start: date, closes: pd.Series) -> date:
    """The previous bar's date: a signal then opens its window on ``start`` (the next close after it)."""
    days = [d.date() for d in closes.index]
    return days[days.index(start) - 1]


def _oracle(closes: dict[str, pd.Series], n: int, action: str = "confirm", *, best: bool = True,
            thesis: str = "T") -> list[dict[str, Any]]:
    """Signals placed where the window that follows them moved the right way: a thesis that called it."""
    rows = []
    for sym, s in closes.items():
        f = _fwd(s).iloc[:-2]
        f = f.iloc[1:]
        pick = f.sort_values(ascending=(tp.FAVOURABLE[action] < 0) != (not best)).index[: n // 2]
        rows += [_row(sym, _signal_day_before(d, s), action, thesis) for d in pick]
    return rows


def _random(closes: dict[str, pd.Series], n: int, action: str = "confirm", thesis: str = "R",
            seed: int = 11) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    rows = []
    for sym, s in closes.items():
        days = list(_fwd(s).index[1:-2])
        for i in rng.choice(len(days), n // 2, replace=False):
            rows.append(_row(sym, _signal_day_before(days[int(i)], s), action, thesis))
    return rows


def _by_pair(rep: tp.GateReport) -> dict[tuple[str, str], tp.PairResult]:
    return {(r.thesis, r.action): r for r in rep.results}


OK = (True, "ok")


# ---------------------------------------------------------------- the verdicts


def test_a_thesis_that_called_the_moves_is_eligible_and_a_random_one_is_not() -> None:
    closes = _closes()
    rep = evaluate(_oracle(closes, 30) + _random(closes, 30), closes, now=NOW, chain=OK, bars=FAST)
    got = _by_pair(rep)
    assert got[("T", "confirm")].eligible, got[("T", "confirm")].why
    assert got[("T", "confirm")].p is not None and got[("T", "confirm")].p < 0.05
    assert not got[("R", "confirm")].eligible
    assert rep.n_tested == 2


def test_a_thesis_that_called_the_moves_backwards_is_not_eligible() -> None:
    closes = _closes()
    rep = evaluate(_oracle(closes, 30, best=False), closes, now=NOW, chain=OK, bars=FAST)
    r = _by_pair(rep)[("T", "confirm")]
    assert r.mean_signed < 0 and not r.eligible and "not favourable" in r.why


def test_adverse_actions_are_right_when_the_price_falls() -> None:
    closes = _closes()
    rows = _oracle(closes, 30, "veto") + _oracle(closes, 30, "exit")
    rep = evaluate(rows, closes, now=NOW, chain=OK, bars=FAST)
    for action in ("veto", "exit"):
        r = _by_pair(rep)[("T", action)]
        assert r.mean_signed > 0 and r.eligible, r.why
        assert all(o.signed_return == -o.forward_return
                   for o in observations(rows, closes, now=NOW)[0] if o.action == action)


def test_entry_is_held_to_the_strictest_bar() -> None:
    closes = _closes()
    rows = _oracle(closes, 30, "confirm") + _oracle(closes, 30, "entry")
    got = _by_pair(evaluate(rows, closes, now=NOW, chain=OK, bars=FAST))
    assert got[("T", "confirm")].eligible
    entry = got[("T", "entry")]
    assert entry.p is not None and not entry.eligible and "dates < 40" in entry.why
    rows = _oracle(closes, 50, "entry")
    assert _by_pair(evaluate(rows, closes, now=NOW, chain=OK, bars=FAST))[("T", "entry")].eligible


def test_entry_needs_a_favourable_later_half_too() -> None:
    closes = _closes()
    good = _oracle(closes, 50, "entry")
    bad = _oracle(closes, 50, "entry", best=False)
    # the early half of dates called right, the later half called wrong
    cut = sorted(r["as_of"] for r in good + bad)[50]
    rows = [r for r in good if r["as_of"] < cut] + [r for r in bad if r["as_of"] >= cut]
    r = _by_pair(evaluate(rows, closes, now=NOW, chain=OK, bars=FAST))[("T", "entry")]
    assert r.later_half_mean is not None and r.later_half_mean < 0
    assert not r.eligible and "later half" in r.why


def test_too_few_dates_are_not_tested_and_stay_out_of_the_bh_family() -> None:
    closes = _closes()
    rep = evaluate(_oracle(closes, 10) + _oracle(closes, 30, thesis="U"), closes, now=NOW, chain=OK, bars=FAST)
    t = _by_pair(rep)[("T", "confirm")]
    assert t.p is None and t.q is None and not t.eligible and "too few dates" in t.why
    assert rep.n_tested == 1


def test_watch_is_never_scored() -> None:
    closes = _closes()
    rows = [dict(r, action="watch") for r in _oracle(closes, 30)]
    rep = evaluate(rows, closes, now=NOW, chain=OK, bars=FAST)
    assert rep.results == () and rep.counts["watch"] == len(rows)


# ---------------------------------------------------------------- what counts as evidence


def test_replay_rows_are_never_evidence() -> None:
    closes = _closes()
    rows = [dict(r, replay=True) for r in _oracle(closes, 30)]
    fwd = evaluate(rows, closes, now=NOW, chain=OK, bars=FAST)
    assert fwd.results == () and fwd.counts["replay_excluded"] == len(rows)
    rep = evaluate(rows, closes, now=NOW, chain=OK, bars=FAST, source="replay")
    r = _by_pair(rep)[("T", "confirm")]
    assert r.p is not None and r.p < 0.05 and not r.eligible and "replay" in r.why
    assert rep.eligible == ()


def test_a_row_recorded_after_its_window_opened_is_late() -> None:
    closes = _closes()
    rows = _oracle(closes, 30)
    late = [dict(r, recorded_at=(datetime.fromisoformat(r["as_of"]) + timedelta(days=4)).isoformat()) for r in rows]
    rep = evaluate(late, closes, now=NOW, chain=OK, bars=FAST)
    assert rep.results == () and rep.counts["late"] == len(rows)
    missing = [{k: v for k, v in r.items() if k != "recorded_at"} for r in rows]
    assert evaluate(missing, closes, now=NOW, chain=OK, bars=FAST).counts["late"] == len(rows)


def test_the_window_opens_at_the_next_close_after_the_signal() -> None:
    closes = _closes()
    s = closes["AAA"]
    days = [d.date() for d in s.index]
    signal_day = days[100]
    obs, _ = observations([_row("AAA", signal_day)], closes, now=NOW)
    assert obs[0].start == days[101]
    assert obs[0].forward_return == pytest.approx(float(s.iloc[101 + H] / s.iloc[101] - 1))


def test_a_window_still_open_at_now_is_immature_and_later_prices_change_nothing() -> None:
    closes = _closes()
    rows = _oracle(closes, 30) + _random(closes, 30)
    now = datetime.combine([d.date() for d in closes["AAA"].index][-4], datetime.min.time(), tzinfo=UTC)
    before = evaluate(rows, closes, now=now, chain=OK, bars=FAST)
    assert before.counts["immature"] > 0
    rng = np.random.default_rng(5)
    future = {s: pd.concat([c, pd.Series(c.iloc[-1] * np.exp(np.cumsum(rng.normal(0, 0.05, 30))),
                                         index=pd.bdate_range(c.index[-1] + timedelta(days=1), periods=30, tz="UTC"))])
              for s, c in closes.items()}
    after = evaluate(rows, future, now=now, chain=OK, bars=FAST)
    assert after.counts == before.counts and after.results == before.results


def test_repeats_of_one_thesis_in_one_window_count_once() -> None:
    closes = _closes()
    rows = _oracle(closes, 30)
    again = [dict(r, signal_id=r["signal_id"] + "-again",
                  as_of=(datetime.fromisoformat(r["as_of"]) + timedelta(hours=2)).isoformat()) for r in rows]
    rep = evaluate(rows + again, closes, now=NOW, chain=OK, bars=FAST)
    assert rep.counts["duplicate_window"] == len(rows)
    assert _by_pair(rep)[("T", "confirm")].n_obs == len(rows)


def test_rows_from_another_direction_table_are_never_pooled() -> None:
    """A table change can flip what a thesis said about a theme, so its rows may not mix with the new table's."""
    closes = _closes()
    rows = _oracle(closes, 30)
    old = [dict(r, direction_table="draft-2026-11-04") for r in _oracle(closes, 30, thesis="Old")]
    unstamped = [{k: v for k, v in r.items() if k != "direction_table"} for r in _oracle(closes, 30, thesis="None")]
    rep = evaluate(rows + old + unstamped, closes, now=NOW, chain=OK, bars=FAST)
    assert rep.counts["other_table"] == len(old) + len(unstamped)
    assert {r.thesis for r in rep.results} == {"T"}
    kept = evaluate(old, closes, now=NOW, chain=OK, bars=FAST, table="draft-2026-11-04")
    assert {r.thesis for r in kept.results} == {"Old"}


def test_the_reviewed_direction_table_is_pinned() -> None:
    """The user's v1 review, 2026-12-06. A change is a new version, not an edit: rows are scored by it."""
    assert DIRECTION_TABLE_VERSION == "v1"
    usd, weak = "Dollar strength divergence — risk-on into a strong USD", "Dollar weakness divergence — demand rather than currency"
    assert dict(THEME_DIRECTIONS) == {
        ("Complacency divergence", "volatility_convexity"): "constructive",
        ("Complacency divergence", "safe_haven"): "adverse",
        ("Energy event concentration", "energy"): "constructive",
        ("Energy event concentration", "materials"): "adverse",
        ("Conflict escalation watch", "defense_geopolitical"): "constructive",
        ("Conflict escalation watch", "safe_haven"): "unsigned",
        ("Sentiment stretch — greed", "volatility_convexity"): "adverse",
        ("Commodity carry-inversion proxy", "energy"): "constructive",
        ("Commodity carry-inversion proxy", "materials"): "unsigned",
        (usd, "dollar"): "constructive", (usd, "materials"): "constructive", (usd, "emerging_markets"): "constructive",
        (weak, "dollar"): "constructive", (weak, "materials"): "adverse",
    }


def test_a_symbol_with_no_prices_is_counted_not_scored() -> None:
    closes = _closes()
    rows = [_row("ZZZ", date(2026, 3, 2))]
    rep = evaluate(rows, closes, now=NOW, chain=OK, bars=FAST)
    assert rep.counts["no_prices"] == 1 and rep.results == ()


def test_a_broken_chain_judges_nothing() -> None:
    closes = _closes()
    rep = evaluate(_oracle(closes, 30), closes, now=NOW, chain=(False, "row 3 was modified"), bars=FAST)
    assert not rep.chain_ok and rep.results == () and "failed verification" in tp.report_markdown(rep)


# ---------------------------------------------------------------- the multiple-testing control


def test_bh_qvalues_match_the_step_up_procedure() -> None:
    p = [0.01, 0.04, 0.03, 0.20, 0.50]
    q = bh_qvalues(p)
    # sorted p 0.01 0.03 0.04 0.20 0.50 -> p*m/rank 0.05 0.075 0.0667 0.25 0.50 -> monotone from the top
    assert q == pytest.approx([0.05, 0.0667, 0.0667, 0.25, 0.50], abs=1e-4)
    assert bh_qvalues([]) == []


def test_q_is_corrected_over_every_pair_tested() -> None:
    closes = _closes()
    rows = _oracle(closes, 30)
    alone = _by_pair(evaluate(rows, closes, now=NOW, chain=OK, bars=FAST))[("T", "confirm")]
    noise = [r for i in range(6) for r in _random(closes, 30, thesis=f"R{i}", seed=20 + i)]
    crowd = _by_pair(evaluate(rows + noise, closes, now=NOW, chain=OK, bars=FAST))[("T", "confirm")]
    assert alone.p == crowd.p and crowd.q is not None and alone.q is not None and crowd.q >= alone.q


def test_the_bars_refuse_an_entry_bar_looser_than_the_rest() -> None:
    with pytest.raises(ValueError, match="stricter"):
        PromotionBars(fdr=0.1, entry_fdr=0.2)
    with pytest.raises(ValueError, match="min_dates"):
        PromotionBars(min_dates=50, entry_min_dates=40)


def test_the_default_bars_are_the_users_decisions() -> None:
    b = PromotionBars()
    assert (b.fdr, b.entry_fdr, b.min_dates, b.entry_min_dates, b.entry_later_half) == (0.20, 0.10, 20, 40, True)


# ---------------------------------------------------------------- the real book


def _signal(symbol: str, at: datetime) -> ThesisSignal:
    return ThesisSignal(signal_id=f"x{symbol}{at.isoformat()}", thesis="T", origin="rule", symbol=symbol,
                        action="confirm", direction="constructive", strength=0.5, as_of=at.isoformat(),
                        expires_at=(at + timedelta(days=H)).isoformat(), horizon_days=H, symbol_source="theme",
                        direction_table=DIRECTION_TABLE_VERSION)


def test_a_backfill_written_today_for_past_moments_counts_as_late(tmp_path: Path) -> None:
    """Rows the book writes now carry today's ledger time, so past moments cannot pose as forward evidence."""
    closes = _closes()
    book = ThesisBook(tmp_path / "ledger")
    days = [d.date() for d in closes["AAA"].index][50:80]
    book.record([_signal("AAA", datetime.combine(d, datetime.min.time(), tzinfo=UTC)) for d in days])
    rep = evaluate_book(book, closes, now=datetime.now(UTC), bars=FAST)
    assert rep.chain_ok and rep.results == () and rep.counts["late"] == len(days)


def test_a_tampered_book_judges_nothing(tmp_path: Path) -> None:
    closes = _closes()
    book = ThesisBook(tmp_path / "ledger")
    book.record([_signal("AAA", NOW - timedelta(days=i)) for i in range(3)])
    path = next((tmp_path / "ledger").glob("*.thesis.jsonl"))
    lines = path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["payload"]["action"] = "entry"
    lines[1] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = evaluate_book(book, closes, now=NOW, bars=FAST)
    assert not rep.chain_ok and rep.results == ()


def test_nothing_on_the_order_path_reads_the_gate() -> None:
    root = Path(intel.__file__).resolve().parents[1]
    for folder in ("execution", "monitor", "risk", "brokers", "strategies"):
        for path in (root / folder).rglob("*.py"):
            assert "thesis_promotion" not in path.read_text(encoding="utf-8"), path
    tree = ast.parse(Path(tp.__file__).read_text(encoding="utf-8"))
    imported = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    imported += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    banned = [m for m in imported if any(f".{x}" in m for x in ("execution", "brokers", "monitor", "risk", "strategies"))]
    assert not banned, banned
    src = Path(tp.__file__).read_text(encoding="utf-8")
    for name in ("place_order", "submit(", "Router", "OrderIntent"):
        assert name not in src, name
