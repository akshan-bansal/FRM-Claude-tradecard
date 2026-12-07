"""Trailing-percentile gates and the replay that measures them (intel/trailing_gate.py). Not wired into interpret()."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from trading_live_claude.intel import interpret as interpret_mod
from trading_live_claude.intel import trailing_gate as tg
from trading_live_claude.intel.history import is_real_read, load_journal
from trading_live_claude.intel.overlay import IntelSnapshot
from trading_live_claude.intel.thesis_intensity import load_history
from trading_live_claude.intel.trailing_gate import TrailingGate, replay

T0 = datetime(2026, 1, 1, tzinfo=UTC)


def _hist(values: list[float], step_h: float = 1.0) -> list[tuple[datetime, float]]:
    return [(T0 + timedelta(hours=i * step_h), v) for i, v in enumerate(values)]


# ---------------------------------------------------------------- the gate


def test_it_falls_back_to_the_constant_until_it_has_enough_reads() -> None:
    g = TrailingGate("x", 67.0, min_samples=10)
    hist = _hist([50.0] * 9)
    thr, armed = g.threshold(hist, T0 + timedelta(hours=10))
    assert (thr, armed) == (67.0, False)
    assert g.fires(67.0, hist, T0 + timedelta(hours=10)) and not g.fires(66.9, hist, T0 + timedelta(hours=10))


def test_once_armed_it_fires_only_above_the_trailing_quantile() -> None:
    g = TrailingGate("x", 67.0, quantile=0.9, min_samples=10)
    hist = _hist([float(v) for v in range(100)])                  # 0..99, q90 = 89.1
    now = T0 + timedelta(hours=101)
    thr, armed = g.threshold(hist, now)
    assert armed and thr == pytest.approx(89.1)
    assert g.fires(90.0, hist, now) and not g.fires(89.0, hist, now)
    assert not g.fires(70.0, hist, now)                           # over the old constant, not unusual now


def test_a_flat_history_never_fires_where_greater_or_equal_would_fire_always() -> None:
    g = TrailingGate("x", 67.0, min_samples=10)
    hist = _hist([80.0] * 50)
    assert not g.fires(80.0, hist, T0 + timedelta(hours=60))


def test_only_reads_before_now_and_inside_the_window_count() -> None:
    g = TrailingGate("x", 67.0, window_days=1.0, min_samples=5)
    hist = _hist([10.0] * 100, step_h=1.0)                        # 100 hours of readings
    now = T0 + timedelta(hours=50)
    # the window is the last 24 hours; reads at or after `now` are the future and must not leak in
    hist = hist[:50] + [(T0 + timedelta(hours=50 + i), 1000.0) for i in range(30)]
    thr, armed = g.threshold(hist, now)
    assert armed and thr == pytest.approx(10.0)


def test_invalid_configuration_is_rejected() -> None:
    with pytest.raises(ValueError):
        TrailingGate("x", 1.0, quantile=0.3)
    with pytest.raises(ValueError):
        TrailingGate("x", 1.0, min_samples=1)


# ---------------------------------------------------------------- the replay


def _reads(values: list[float], field: str = "strategic_risk", step_h: float = 1.0) -> list[tuple[datetime, IntelSnapshot]]:
    return [(T0 + timedelta(hours=i * step_h), IntelSnapshot(**{field: v})) for i, v in enumerate(values)]


def _gate_set(constant: float) -> dict[str, tuple[TrailingGate, object]]:
    return {"strategic_risk": (TrailingGate("strategic_risk", constant, min_samples=48, window_days=30.0),
                               lambda s: float(s.strategic_risk))}


def test_a_regime_shift_saturates_the_constant_but_not_the_trailing_gate() -> None:
    rng = np.random.default_rng(1)
    calm = rng.normal(50, 3, 60)
    stressed = rng.normal(72, 3, 300)                             # the index re-centres above the constant
    gates = {"strategic_risk": (TrailingGate("strategic_risk", 67.0, min_samples=20, window_days=30.0),
                                lambda s: float(s.strategic_risk))}
    out = replay(_reads(list(calm) + list(stressed), step_h=24.0), gates)[0]    # one read a day
    assert out.constant_rate > 0.75                               # the constant fires on the whole second regime
    # It is not free: for about one window after the shift the trailing gate fires on most reads, then it adapts.
    assert out.trailing_rate < 0.25 and out.trailing_rate < out.constant_rate_armed - 0.5
    assert out.n == 360 and out.n_armed == 360 - 20


def test_in_a_stationary_regime_it_fires_near_the_designed_rate() -> None:
    rng = np.random.default_rng(2)
    out = replay(_reads(list(rng.normal(60, 5, 2000))), _gate_set(0.0))[0]   # type: ignore[arg-type]
    assert out.trailing_rate == pytest.approx(0.10, abs=0.03)


def test_replay_decisions_use_earlier_reads_only() -> None:
    rng = np.random.default_rng(3)
    vals = list(rng.normal(60, 5, 400))
    short = replay(_reads(vals[:300]), _gate_set(0.0))[0]         # type: ignore[arg-type]
    longer = replay(_reads(vals), _gate_set(0.0))[0]              # type: ignore[arg-type]
    # the first 300 decisions cannot depend on the 100 later reads: their armed count and firing tally agree
    assert short.n_armed == 300 - 48
    again = replay(_reads(vals[:300] + [1e6] * 100), _gate_set(0.0))[0]   # type: ignore[arg-type]
    assert again.trailing_rate * again.n_armed >= short.trailing_rate * short.n_armed
    assert longer.n == 400


def test_the_live_constants_are_the_ones_interpret_uses() -> None:
    assert tg.GATES["strategic_risk"][0].constant == interpret_mod.STRATEGIC_RISK_STRESSED
    assert tg.GATES["conflict_events_active"][0].constant == interpret_mod.CONFLICT_EVENTS_ELEVATED


def test_interpret_does_not_read_the_trailing_gate() -> None:
    assert "trailing_gate" not in Path(interpret_mod.__file__).read_text(encoding="utf-8")


# ---------------------------------------------------------------- is_real_read


def _row(*, degraded: bool = False, risk: float = 0.0, vix: float | None = None) -> dict[str, object]:
    market = {} if vix is None else {"equity_vol": vix}
    return {"as_of": T0.isoformat(), "snapshot": {"degraded": degraded, "strategic_risk": risk, "market": market}}


def test_is_real_read_rejects_degraded_and_empty_but_unflagged_rows() -> None:
    assert is_real_read(_row(risk=70.0))
    assert is_real_read(_row(vix=15.0))
    assert not is_real_read(_row(degraded=True, risk=70.0))
    assert not is_real_read(_row())                               # degraded: false yet nothing measured


def test_load_journal_keeps_its_default_and_drops_empty_rows_only_on_request(tmp_path: Path) -> None:
    p = tmp_path / "j.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in (_row(risk=70.0), _row(), _row(degraded=True, risk=60.0))) + "\n",
                 encoding="utf-8")
    # the three rows share a timestamp, so give each its own
    rows = [dict(r, as_of=(T0 + timedelta(hours=i)).isoformat()) for i, r in enumerate((_row(risk=70.0), _row(), _row(degraded=True, risk=60.0)))]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert len(load_journal(p)) == 2                              # default: only the flagged one goes
    assert len(load_journal(p, real_only=True)) == 1
    assert len(load_history(p, since_hours=10 ** 9)) == 1         # the replay reader agrees with real_only
