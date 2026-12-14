"""Spectral VaR scored by calendar window (BSM_Spectral/var_windows.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "BSM_Spectral"))
import bsm_event as be
import var_windows as vw


def test_windows_cover_2000_2026_in_five_year_blocks() -> None:
    labels = [w[0] for w in vw.windows()]
    assert labels == ["2000-2004", "2005-2009", "2010-2014", "2015-2019", "2020-2024", "2025-2026"]
    assert [w[0] for w in vw.windows(step=1)][:2] == ["2000-2004", "2001-2005"]


def test_scored_dates_match_the_engine_windows() -> None:
    dates, S = vw.synthetic(n=900)
    for H in (1, 5):
        when = vw.scored_dates(dates, H)
        n_ret = len(S) - 1
        assert len(when) == len(range(vw.MIN_TRAIN, n_ret - H + 1, H))
        # the first score is realised H days after the 504-day training span
        assert when[0] == dates[vw.MIN_TRAIN + H]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    dates, S = vw.synthetic(n=1400)
    wins = vw.windows(1998, 2003, years=2, step=2)
    return vw.run(dates, S, "synthetic", horizons=(1, 5), wins=wins, n_paths=2000, log=lambda *_: None)


def test_windows_partition_the_pooled_score(rows: list[dict]) -> None:
    for H, model, lev in {(r["horizon"], r["model"], r["level"]) for r in rows}:
        sel = [r for r in rows if (r["horizon"], r["model"], r["level"]) == (H, model, lev)]
        pooled = next(r for r in sel if r["window"] == "all")
        parts = [r for r in sel if r["window"] != "all"]
        assert sum(r["n"] for r in parts) == pooled["n"]
        assert sum(r["breaches"] for r in parts) == pooled["breaches"]
        weighted = sum(r["pinball"] * r["n"] for r in parts) / pooled["n"]
        assert weighted == pytest.approx(pooled["pinball"], rel=1e-9)


def test_pooled_row_matches_run_horizon_backtest(rows: list[dict]) -> None:
    dates, S = vw.synthetic(n=1400)
    out = be.run_horizon_backtest(dates, S, H=5, n_paths=2000, log=lambda *_: None)
    for li, lev in enumerate(vw.LEVELS):
        hits = out["hits"][lev]["path"]
        pooled = next(r for r in rows if (r["window"], r["horizon"], r["model"], r["level"]) == ("all", 5, "path", lev))
        assert pooled["breaches"] == int(hits.sum())
        assert pooled["pinball"] == pytest.approx(float(be.pinball(out["real"], out["var"]["path"][:, li], lev).mean()))


def test_one_day_reports_one_model_and_error_is_nonnegative(rows: list[dict]) -> None:
    assert {r["model"] for r in rows if r["horizon"] == 1} == {"scaled"}
    assert {r["model"] for r in rows if r["horizon"] == 5} == {"scaled", "path"}
    assert all(r["pinball"] >= 0 and r["excess_on_breach"] >= 0 for r in rows)
    assert all(np.isfinite(r["kupiec_p"]) for r in rows)
