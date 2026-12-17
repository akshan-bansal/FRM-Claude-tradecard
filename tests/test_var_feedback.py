"""Breach feedback for the spectral VaR gate (risk/var_feedback.py, risk/spectral_var.py)."""
from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.test_router import _intent, _StubBroker
from trading_live_claude.audit.ledger import Ledger
from trading_live_claude.audit.replay import replay
from trading_live_claude.brokers.models import Candle
from trading_live_claude.execution.router import Router
from trading_live_claude.risk.spectral_var import (
    SpectralVarGate,
    attach_spectral_gate,
    dated_closes_from_broker,
    load_engine,
)
from trading_live_claude.risk.var_feedback import FORECAST, MATURED, STREAM, VarFeedback

ENGINE = load_engine()


def _fb(ledger: Ledger | None = None, *, venue: str = "kraken", model: str = "m1", horizon: int = 1) -> VarFeedback:
    return VarFeedback(venue=venue, model=model, level=0.99, horizon_days=horizon, engine=ENGINE, ledger=ledger)


def _shared(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger", stream=STREAM, mode="feedback", shared=True)


def _days(n: int, start: date = date(2026, 1, 1)) -> list[str]:
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def _run(fb: VarFeedback, moves: list[float], *, loss: float = 0.05, symbol: str = "BTC") -> list[dict[str, Any]]:
    """Feed one completed bar at a time: bar i closes at 100 * prod(1 - moves[:i]) and is forecast at `loss`."""
    closes = [100.0]
    for m in moves:
        closes.append(closes[-1] * (1.0 - m))
    dates, out = _days(len(closes)), []
    for i in range(1, len(closes) + 1):
        out += fb.observe(symbol, dates[:i], closes[:i], loss)
    return out


# --------------------------------------------------------------------------- the controller

def test_a_clean_record_holds_near_one_and_eases_down_without_breaches() -> None:
    fb = _fb()
    _run(fb, [0.0] * 60)
    assert fb.snapshot("BTC")["breaches"] == 0 and fb.snapshot("BTC")["matured"] == 60
    # 60 clean outcomes at a 1% target: log factor = -0.5 * 0.01 * 60 - kp * 0.01
    assert fb.factor("BTC") == pytest.approx(math.exp(-0.5 * 0.6 - 0.2 * 0.01), rel=1e-9)
    _run(fb, [0.0] * 400)
    assert fb.factor("BTC") == pytest.approx(0.5, rel=1e-2)   # the floor (anti-windup holds it just above)


def test_one_breach_raises_the_factor_about_64_percent_then_it_fades() -> None:
    fb = _fb()
    out = _run(fb, [0.10] + [0.0] * 3)                        # the first outcome is a 10% loss vs a 5% VaR
    first = next(p for p in out if "breach" in p)
    assert first["breach"] and first["raw_breach"] and not first["alarm"]
    assert first["factor_after"] == pytest.approx(2.0, rel=1e-3)   # kp's one-step kick reaches the ceiling
    after = [p["factor_after"] for p in out if "breach" in p]
    assert after[1] == pytest.approx(math.exp(0.5 * 0.98 - 0.2 * 0.01), rel=1e-9)   # ~1.63
    assert after[1] > after[2] > after[3] > 1.0


def test_the_next_forecast_uses_the_factor_and_breaches_are_judged_against_it() -> None:
    fb = _fb()
    out = _run(fb, [0.10, 0.06])
    forecasts = [p for p in out if "breach" not in p]
    assert forecasts[1]["factor"] == pytest.approx(2.0, rel=1e-3)
    assert forecasts[1]["effective_loss"] == pytest.approx(0.10, rel=1e-3)
    second = [p for p in out if "breach" in p][1]
    assert second["raw_breach"] and not second["breach"]      # 6% beats the plain 5%, not the scaled 10%


def test_a_cusum_alarm_jumps_to_the_ceiling_and_the_pid_brings_it_down() -> None:
    fb = _fb()
    # Breaches against whatever VaR is in force: each move is larger than 2x the 5% forecast.
    out = _run(fb, [0.12] * 4 + [0.0] * 40)
    alarm = next(p for p in out if p.get("alarm"))
    assert alarm["factor_after"] == pytest.approx(2.0) and alarm["cusum"] == 0.0
    assert fb.snapshot("BTC")["alarms"] == 1
    trail = [p["factor_after"] for p in out if "breach" in p][4:]
    assert trail[0] < 2.0 and all(a > b for a, b in pairwise(trail))
    # ~139 clean outcomes take it from 2x to 1x at these gains; 40 leave it well above 1x
    assert trail[-1] > 1.4


def test_each_symbol_learns_its_own_factor() -> None:
    fb = _fb()
    _run(fb, [0.10] + [0.0] * 5, symbol="BTC")
    _run(fb, [0.0] * 6, symbol="ETH")
    assert fb.factor("BTC") > 1.0 > fb.factor("ETH")
    assert fb.factor("SOL") == 1.0


def test_a_multi_day_forecast_matures_after_its_horizon() -> None:
    fb = _fb(horizon=5)
    out = _run(fb, [0.02] * 5)                                # 5 x 2% down: a 9.6% loss vs 5%
    matured = [p for p in out if "breach" in p]
    assert len(matured) == 1 and matured[0]["breach"]
    assert matured[0]["realised_loss"] == pytest.approx(1 - 0.98 ** 5)
    assert matured[0]["end_date"] == _days(6)[5]


def test_no_forecast_without_a_loss_but_pending_ones_still_mature() -> None:
    fb = _fb()
    dates, closes = _days(3), [100.0, 100.0, 90.0]
    fb.observe("BTC", dates[:2], closes[:2], 0.05)
    out = fb.observe("BTC", dates, closes, None)
    assert [p["breach"] for p in out] == [True] and fb.snapshot("BTC")["pending"] == 0


# --------------------------------------------------------------------------- the record

def test_factors_rebuild_from_the_shared_stream(tmp_path: Path) -> None:
    fb = _fb(_shared(tmp_path))
    _run(fb, [0.10, 0.0, 0.0, 0.12, 0.0])
    rebuilt = _fb(_shared(tmp_path))
    assert rebuilt.factor("BTC") == pytest.approx(fb.factor("BTC"), rel=1e-12)
    assert rebuilt.snapshot("BTC") == fb.snapshot("BTC")
    events = [r["event"] for r in _shared(tmp_path).rows()]
    assert events.count(FORECAST) == 6 and events.count(MATURED) == 5
    assert _shared(tmp_path).verify()[0]


def test_a_duplicate_outcome_counts_once_and_other_models_and_venues_are_ignored(tmp_path: Path) -> None:
    a, b = _fb(_shared(tmp_path)), _fb(_shared(tmp_path))        # paper and money on one venue
    _run(a, [0.10, 0.0])
    _run(b, [0.10, 0.0])                                           # the same bars, written twice
    _run(_fb(_shared(tmp_path), model="other"), [0.10] * 4)
    _run(_fb(_shared(tmp_path), venue="ib"), [0.10] * 4)
    rebuilt = _fb(_shared(tmp_path))
    assert rebuilt.snapshot("BTC")["matured"] == 2 and rebuilt.snapshot("BTC")["breaches"] == 1
    assert rebuilt.factor("BTC") == pytest.approx(a.factor("BTC"), rel=1e-12)
    assert rebuilt.snapshot("BTC")["alarms"] == 0                 # the other model's alarms stay its own


def test_a_failed_write_never_breaks_the_cycle() -> None:
    class _Broken:
        def rows(self) -> list[dict[str, Any]]:
            return []

        def append(self, *_a: Any, **_k: Any) -> None:
            raise OSError("disk full")

    fb = _fb(_Broken())  # type: ignore[arg-type]
    _run(fb, [0.10, 0.0])
    assert fb.snapshot("BTC")["matured"] == 2


# --------------------------------------------------------------------------- the gate

def _closes(n: int = 700, vol: float = 0.03, seed: int = 7) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100.0 * np.exp(np.cumsum(rng.standard_t(4, n) * vol / np.sqrt(2))))


def _gate_with(fb_factor: float, tmp_path: Path) -> tuple[SpectralVarGate, VarFeedback]:
    closes = _closes()
    gate = SpectralVarGate(lambda _s: closes, cap_pct=0.002)
    fb = VarFeedback(venue="paper", model=gate.model(), level=0.99, horizon_days=1, engine=ENGINE)
    sym = fb._state("AAPL")
    sym.pid.log_scale = math.log(fb_factor)
    gate.feedback = fb
    gate.dated_closes_for = lambda _s: (_days(len(closes)), closes)
    return gate, fb


def test_the_gate_scales_its_var_by_the_symbols_factor(tmp_path: Path) -> None:
    plain = SpectralVarGate(lambda _s: _closes(), cap_pct=0.002).check("AAPL", shares=100, entry=100.0,
                                                                         equity=100_000.0)
    for f in (2.0, 0.5):
        gate, _ = _gate_with(f, tmp_path)
        c = gate.check("AAPL", shares=100, entry=100.0, equity=100_000.0)
        assert c.observed["raw_loss_fraction"] == pytest.approx(plain.observed["loss_fraction"])
        assert c.observed["loss_fraction"] == pytest.approx(f * plain.observed["loss_fraction"])
        assert c.max_shares == pytest.approx(plain.max_shares / f)
        assert c.observed["feedback"]["factor"] == pytest.approx(f) and f"x{f:.2f}" in c.summary


def test_a_scaled_trim_is_recorded_and_replays(tmp_path: Path) -> None:
    gate, _ = _gate_with(2.0, tmp_path)
    led = Ledger(tmp_path / "ledger", stream="t", fsync=False)
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path, ledger=led)
    router.spectral_gate = gate
    intent = _intent(shares=100, entry=100.0)
    router.submit(intent, equity=100_000.0, existing_risk=0.0, open_positions=0)
    trim = next(r for r in led.rows() if r["event"] == "RISK_TRIMMED")
    assert trim["payload"]["cap"] == "spectral_var" and "feedback x2.00" in trim["payload"]["summary"]
    assert [r["status"] for r in replay(led.rows())] == ["match"]


def test_turning_feedback_on_moves_the_risk_check_version(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    router.spectral_gate = SpectralVarGate(lambda _s: _closes(), cap_pct=0.002)
    before = router.risk_check_version()
    router.spectral_gate, _ = _gate_with(1.0, tmp_path)
    assert router.risk_check_version() != before


def test_feedback_from_another_model_is_refused() -> None:
    fb = VarFeedback(venue="paper", model="not-this-one", level=0.99, horizon_days=1, engine=ENGINE)
    with pytest.raises(ValueError, match="another model"):
        SpectralVarGate(lambda _s: _closes(), cap_pct=0.002, feedback=fb,
                        dated_closes_for=lambda _s: ([], []))


# --------------------------------------------------------------------------- the daily poll

class _CandleBroker(_StubBroker):
    def __init__(self, closes: list[float], end: date) -> None:
        super().__init__()
        self.series = closes
        self.end = end
        self.calls = 0

    def candles(self, symbol: str, start: datetime, end: datetime, interval: str) -> list[Candle]:
        self.calls += 1
        out = []
        for i, c in enumerate(self.series):
            d = datetime.combine(self.end - timedelta(days=len(self.series) - 1 - i), datetime.min.time(), UTC)
            out.append(Candle(start=d, end=d + timedelta(days=1), low=c, high=c, open=c, close=c))
        return out


def test_completed_bars_only() -> None:
    broker = _CandleBroker([1.0, 2.0, 3.0], end=date(2026, 3, 3))
    dates, closes = dated_closes_from_broker(broker, today=lambda: date(2026, 3, 3))("X")
    assert dates == ["2026-03-01", "2026-03-02"] and closes == [1.0, 2.0]   # today's bar may still be forming


def test_poll_forecasts_each_bar_once_then_matures_it(tmp_path: Path) -> None:
    closes = _closes(600)
    broker = _CandleBroker(closes, end=date(2026, 3, 3))
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    gate = attach_spectral_gate(router, broker, cap_pct=0.002, feedback_ledger_dir=tmp_path / "ledger",
                                venue="kraken")
    assert gate is not None and gate.feedback is not None
    gate.poll_seconds = 0.0
    gate.dated_closes_for = dated_closes_from_broker(broker, today=lambda: date(2026, 3, 4))
    gate.poll("BTC")
    gate.poll("BTC")                                  # same bar: nothing new
    rows = _shared(tmp_path).rows()
    assert [r["event"] for r in rows] == [FORECAST]
    assert rows[0]["payload"]["bar_date"] == "2026-03-03" and rows[0]["payload"]["model"] == gate.model()
    broker.series = [*closes, closes[-1] * 0.5]       # a new bar, down 50%
    broker.end = date(2026, 3, 4)
    gate.dated_closes_for = dated_closes_from_broker(broker, today=lambda: date(2026, 3, 5))
    gate.poll("BTC")
    events = [(r["event"], r["payload"]["bar_date"]) for r in _shared(tmp_path).rows()]
    assert events == [(FORECAST, "2026-03-03"), (MATURED, "2026-03-03"), (FORECAST, "2026-03-04")]
    assert gate.feedback.snapshot("BTC")["breaches"] == 1


def test_poll_is_throttled_and_never_raises(tmp_path: Path) -> None:
    broker = _CandleBroker(_closes(600), end=date(2026, 3, 3))
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    gate = attach_spectral_gate(router, broker, cap_pct=0.002, feedback_ledger_dir=tmp_path / "ledger",
                                venue="kraken")
    assert gate is not None
    gate.poll("BTC")
    gate.poll("BTC")
    assert broker.calls == 1                          # within the hour: no second fetch
    gate.poll_seconds = 0.0
    gate.dated_closes_for = lambda _s: (_ for _ in ()).throw(RuntimeError("feed down"))
    gate.poll("BTC")                                  # logged, not raised


def test_attach_without_feedback_leaves_the_gate_as_it_was(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    gate = attach_spectral_gate(router, _StubBroker(), cap_pct=0.002)
    assert gate is not None and gate.feedback is None and "feedback" not in gate.thresholds()
    gate.poll("BTC")                                  # a no-op
    assert not (tmp_path / "ledger").exists()
