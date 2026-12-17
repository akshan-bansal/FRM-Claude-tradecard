from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trading_live_claude.analysis.feed_diff import cached_bars, compare, group_of, summarise


def _bars(n: int = 60, *, scale: float = 1.0, shift_days: int = 0, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    idx = pd.bdate_range("2026-01-05", periods=n + shift_days)[shift_days:]
    return pd.DataFrame({"time": idx.tz_localize("UTC"), "open": close * scale, "high": close * 1.01 * scale,
                         "low": close * 0.99 * scale, "close": close * scale, "volume": 1})


def test_identical_feeds_agree_exactly() -> None:
    r = compare(_bars(), _bars())
    assert (r["overlap"], r["only_a"], r["only_b"], r["close_over"]) == (60, 0, 0, 0)
    assert r["close_max_abs_bps"] == 0 and r["return_corr"] > 0.999999


def test_a_constant_offset_moves_closes_but_not_returns() -> None:
    r = compare(_bars(), _bars(scale=1.002))
    assert 19 < r["close_offset_bps"] < 21 and r["close_over"] == 60
    assert r["return_diff_std_bps"] < 1e-6 and abs(r["adjustment_drift_bps"]) < 1e-6


def test_missing_sessions_are_counted_inside_the_overlap_only() -> None:
    a, b = _bars(), _bars(shift_days=5)
    b = b.drop(b.index[10])
    r = compare(a, b)
    # A runs 55 sessions into B's window; B lacks one of them, so A has one session B does not.
    assert (r["only_a"], r["only_b"], r["overlap"]) == (1, 0, 54)


def test_a_drifting_ratio_reads_as_an_adjustment_difference() -> None:
    b = _bars()
    b[["open", "high", "low", "close"]] = b[["open", "high", "low", "close"]].mul(np.linspace(1.0, 1.03, len(b)), axis=0)
    assert compare(_bars(), b)["adjustment_drift_bps"] > 200


def test_no_overlap_is_a_row_not_a_crash(tmp_path: Path) -> None:
    assert compare(_bars(), pd.DataFrame())["overlap"] == 0
    assert cached_bars(tmp_path, "XIU.TO").empty


def test_shards_are_found_by_the_underscored_name_and_merged(tmp_path: Path) -> None:
    full = _bars()
    full.iloc[:30].to_parquet(tmp_path / "XIU_TO_1d_aaaa.parquet")
    full.iloc[25:].to_parquet(tmp_path / "XIU_TO_1d_bbbb.parquet")
    assert len(compare(cached_bars(tmp_path, "XIU.TO"), full)) and compare(cached_bars(tmp_path, "XIU.TO"), full)["overlap"] == 60


def test_groups_split_tsx_from_us_and_summary_is_per_group() -> None:
    assert (group_of("XIU.TO"), group_of("SPY"), group_of("VOD.L")) == ("TSX", "US", "LSE")
    rows = [{"symbol": "A", "group": "TSX", **compare(_bars(), _bars(scale=1.001))},
            {"symbol": "B", "group": "US", **compare(_bars(), _bars())}]
    s = summarise(rows)
    assert s.loc["TSX", "close_mean_abs_bps"] > s.loc["US", "close_mean_abs_bps"] == 0
