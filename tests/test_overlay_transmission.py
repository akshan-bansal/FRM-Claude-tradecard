from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.intel.overlay_transmission import (
    CLASS_HORIZON_S,
    MIN_SOURCE_CHANGES,
    class_scalars,
    from_journal,
    pair_transmission,
    transmission_matrix,
)
from trading_live_claude.models.transmission import transmission_weight

STEP = 900.0          # the overlay's default refresh cadence


def _frame(n: int = 600, every: int = 12, follow: int = 4, gain: float = 0.5, seed: int = 7,
           coincident: bool = False) -> pd.DataFrame:
    """equity moves every ``every`` reads; crypto repeats ``gain`` of it ``follow`` reads later."""
    rng = np.random.default_rng(seed)
    eq, cr, fi = np.ones(n), np.ones(n), np.ones(n)
    for i in range(every, n - follow, every):
        d = rng.choice([-0.05, 0.05])
        eq[i:] += d
        cr[i + follow:] += gain * d
        if coincident:
            fi[i:] += d            # same read: mechanical, not transmission
    idx = pd.to_datetime(np.arange(n) * STEP, unit="s", utc=True)
    return pd.DataFrame({"equity": eq, "crypto": cr, "fixed_income": fi}, index=idx)


def test_a_clean_lagged_follower_is_recovered_through_the_kernel() -> None:
    p = pair_transmission(_frame(), "equity", "crypto", max_lag_s=2 * 3600)
    expected = 0.5 * float(transmission_weight(4 * STEP, CLASS_HORIZON_S["crypto"]))
    assert pytest.approx(expected, rel=1e-9) == p.T
    assert p.n_sources >= MIN_SOURCE_CHANGES and p.coincident_share == 0.0


def test_the_follower_does_not_lead() -> None:
    p = pair_transmission(_frame(), "crypto", "equity", max_lag_s=2 * 3600)
    assert p.T is not None and abs(p.T) < 0.02


def test_same_read_moves_are_not_counted_as_transmission() -> None:
    p = pair_transmission(_frame(coincident=True), "equity", "fixed_income", max_lag_s=2 * 3600)
    assert p.coincident_share == 1.0
    assert p.n_pairs == 0 and p.T is None        # nothing lagged to go on: no estimate, not zero


def test_a_finer_resolution_target_discounts_the_same_lag_harder() -> None:
    df = _frame()
    coarse = pair_transmission(df, "equity", "crypto", max_lag_s=2 * 3600,
                               horizon_s={**CLASS_HORIZON_S, "crypto": 10 * 365.25 * 86400})
    fine = pair_transmission(df, "equity", "crypto", max_lag_s=2 * 3600,
                             horizon_s={**CLASS_HORIZON_S, "crypto": 6.5 * 3600})
    assert coarse.T is not None and fine.T is not None and fine.T < coarse.T


def test_too_little_history_returns_none_not_a_number() -> None:
    p = pair_transmission(_frame(n=60), "equity", "crypto", max_lag_s=2 * 3600)
    assert p.n_sources < MIN_SOURCE_CHANGES and p.T is None


def test_matrix_covers_every_ordered_pair_present() -> None:
    pairs = transmission_matrix(_frame())
    assert {(p.source, p.target) for p in pairs} == {
        (a, b) for a in ("equity", "fixed_income", "crypto") for b in ("equity", "fixed_income", "crypto") if a != b}


def test_reads_the_real_journal_format_and_drops_degraded_reads(tmp_path: Path) -> None:
    df = _frame()
    path = tmp_path / "intel_overlay.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for i, (ts, row) in enumerate(df.iterrows()):
            degraded = i == 100
            rec = {"as_of": ts.isoformat(), "snapshot": {"degraded": degraded},
                   "decisions": {c: {"scalar": (0.0 if degraded else float(v)), "halt": False, "reasons": []}
                                 for c, v in row.items()}}
            fh.write(json.dumps(rec) + "\n")
    from trading_live_claude.intel.history import load_journal
    sc = class_scalars(load_journal(path))
    assert len(sc) == len(df) - 1 and sc.min().min() > 0.0      # the degraded read is gone
    pairs = {(p.source, p.target): p for p in from_journal(path, max_lag_s=2 * 3600)}
    assert pairs[("equity", "crypto")].T is not None and pairs[("equity", "crypto")].T > 0


def test_no_journal_means_no_estimate(tmp_path: Path) -> None:
    assert from_journal(tmp_path / "missing.jsonl") == []
