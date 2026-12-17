"""The spectral VaR gate with the tail index and breach feedback together (two branches met in one gate).

The feedback factors are learned against one VaR. Change the tail index and that VaR changes, so the
record must start again: a factor learned on Hill must never scale a k = 10 VaR.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tests.test_router import _StubBroker
from trading_live_claude.execution.router import Router
from trading_live_claude.risk.spectral_var import SpectralVarGate, attach_spectral_gate, load_engine
from trading_live_claude.risk.var_feedback import VarFeedback, model_key

ENGINE = load_engine()


def _closes(n: int = 700, vol: float = 0.03, seed: int = 7) -> list[float]:
    rng = np.random.default_rng(seed)
    return list(100.0 * np.exp(np.cumsum(rng.standard_t(4, n) * vol / np.sqrt(2))))


def _gate(tail_k: float | None = None, **kw: object) -> SpectralVarGate:
    closes = _closes()
    return SpectralVarGate(lambda _s: closes, cap_pct=0.002, tail_k=tail_k, **kw)  # type: ignore[arg-type]


def _feedback_for(gate: SpectralVarGate, factor: float = 1.0) -> VarFeedback:
    fb = VarFeedback(venue="paper", model=gate.model(), level=0.99, horizon_days=1, engine=ENGINE)
    fb._state("AAPL").pid.log_scale = math.log(factor)
    return fb


def test_the_tail_index_is_part_of_the_feedback_fingerprint() -> None:
    hill, k10, k6 = _gate(None), _gate(10.0), _gate(6.0)
    assert len({hill.model(), k10.model(), k6.model()}) == 3
    assert k10.model() == _gate(10.0).model()                       # stable for the same setting


def test_the_hill_fingerprint_is_the_one_it_always_had() -> None:
    """Feedback recorded before the tail index existed was on Hill: its rows must still feed a Hill gate."""
    g = _gate(None)
    assert g.model() == model_key(g._engine_version, level=g.level, horizon_days=g.horizon_days,
                                  tail_frac=g.tail_frac, min_returns=g.min_returns)


def test_feedback_learned_on_hill_is_refused_by_a_k10_gate() -> None:
    hill_fb = _feedback_for(_gate(None), factor=2.0)
    with pytest.raises(ValueError, match="another model"):
        SpectralVarGate(lambda _s: _closes(), cap_pct=0.002, tail_k=10.0, feedback=hill_fb,
                        dated_closes_for=lambda _s: ([], []))


def test_both_scale_the_one_var_in_the_right_order_and_both_are_recorded() -> None:
    plain_k10 = _gate(10.0).check("AAPL", shares=100, entry=100.0, equity=100_000.0)
    gate = _gate(10.0)
    gate.feedback = _feedback_for(gate, factor=2.0)
    gate.dated_closes_for = lambda _s: ([], [])
    c = gate.check("AAPL", shares=100, entry=100.0, equity=100_000.0)
    # the factor scales the k = 10 estimate, not some other one
    assert c.observed["raw_loss_fraction"] == pytest.approx(plain_k10.observed["loss_fraction"])
    assert c.observed["loss_fraction"] == pytest.approx(2.0 * plain_k10.observed["loss_fraction"])
    thr = gate.thresholds()
    assert thr["tail_k"] == 10.0 and "feedback" in thr


def test_the_gate_still_only_trims_or_rejects_with_both_on() -> None:
    gate = _gate(10.0)
    gate.feedback = _feedback_for(gate, factor=0.5)             # the lowest factor the record allows
    gate.dated_closes_for = lambda _s: ([], [])
    c = gate.check("AAPL", shares=100, entry=100.0, equity=100_000.0)
    assert c.max_shares is None or c.max_shares >= 0
    assert c.reason is None or isinstance(c.reason, str)


def test_attach_wires_the_tail_index_and_the_feedback_record_together(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    gate = attach_spectral_gate(router, _StubBroker(), cap_pct=0.002, tail_k=10.0,
                                feedback_ledger_dir=tmp_path / "ledger", venue="ib")
    assert gate is not None and router.spectral_gate is gate
    assert gate.tail_k == 10.0
    assert gate.feedback is not None and gate.feedback.model == gate.model()
    assert gate.feedback.venue == "ib"


def test_attach_refuses_feedback_without_a_venue(tmp_path: Path) -> None:
    router = Router.build_default(mode="paper", broker=_StubBroker(), state_dir=tmp_path)
    with pytest.raises(ValueError, match="venue"):
        attach_spectral_gate(router, _StubBroker(), cap_pct=0.002, tail_k=10.0,
                             feedback_ledger_dir=tmp_path / "ledger")
