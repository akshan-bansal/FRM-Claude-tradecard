"""VPIN: bucketing, the three classifiers, degenerate tapes, and no lookahead by default."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.microstructure.vpin import (
    bucket_trades,
    classify_buckets,
    default_bucket_size,
    student_t_cdf,
    tick_rule_signs,
    trades_from_bars,
    vpin_from_trades,
)


def _tape(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    side = rng.choice(["b", "s"], n)
    step = np.where(side == "b", 1, -1) * rng.choice([0.0, 0.01], n, p=[0.4, 0.6])
    return pd.DataFrame({
        "time": pd.date_range("2026-01-01", periods=n, freq="s", tz="UTC"),
        "price": 100.0 + np.cumsum(step),
        "volume": rng.exponential(5.0, n),
        "side": side,
    })


def test_student_t_cdf_known_values() -> None:
    assert student_t_cdf([1.0], 3.0)[0] == pytest.approx(0.8044988905221148, abs=1e-12)
    assert student_t_cdf([0.0], 0.25)[0] == pytest.approx(0.5)
    assert student_t_cdf([1.959963984540054], None)[0] == pytest.approx(0.975, abs=1e-12)
    x = np.linspace(-6, 6, 101)
    c = student_t_cdf(x, 4.0)
    assert np.all(np.diff(c) > 0) and np.allclose(c + c[::-1], 1.0)
    with pytest.raises(ValueError):
        student_t_cdf([0.0], 0.0)


def test_buckets_conserve_volume_and_split_straddles() -> None:
    tape = pd.DataFrame({"price": [10.0, 11.0, 12.0], "volume": [7.0, 6.0, 9.0]})
    b = bucket_trades(tape, 5.0)
    # 22 units -> four full buckets of 5, two units dropped.
    assert list(b["volume"]) == [5.0] * 4
    assert list(b["open_price"]) == [10.0, 10.0, 11.0, 12.0]
    assert list(b["close_price"]) == [10.0, 11.0, 12.0, 12.0]
    assert list(b["n_trades"]) == [1, 1, 1, 0]


def test_empty_and_bad_inputs() -> None:
    tape = pd.DataFrame({"price": [1.0], "volume": [1.0]})
    assert bucket_trades(tape, 5.0).empty
    with pytest.raises(ValueError, match="no complete bucket"):
        vpin_from_trades(tape, 5.0)
    with pytest.raises(ValueError):
        bucket_trades(pd.DataFrame({"price": [1.0], "volume": [-1.0]}), 1.0)
    with pytest.raises(ValueError):
        bucket_trades(pd.DataFrame({"price": [1.0]}), 1.0)
    with pytest.raises(ValueError, match="side"):
        classify_buckets(bucket_trades(pd.DataFrame({"price": [1.0, 2.0], "volume": [3.0, 3.0]}), 1.0), "side")


def test_flat_tape_is_not_toxic() -> None:
    """No price change carries no information: VPIN 0, not the 1 a buy-first tick rule gives."""
    tape = pd.DataFrame({"price": [50.0] * 400, "volume": [1.0] * 400})
    assert (tick_rule_signs(tape["price"]) == 0).all()
    tick = vpin_from_trades(tape, 4.0, window=20, method="tick")
    assert tick.latest == pytest.approx(0.0)
    bvc = vpin_from_trades(tape, 4.0, window=20, method="bvc", sigma_window=10)
    assert bvc.latest == pytest.approx(0.0)


def test_steady_one_way_tape_is_fully_toxic() -> None:
    tape = pd.DataFrame({"price": np.arange(1, 401, dtype=float), "volume": [1.0] * 400})
    assert vpin_from_trades(tape, 4.0, window=20, method="tick").latest == pytest.approx(1.0, abs=0.01)
    assert vpin_from_trades(tape, 4.0, window=20, method="bvc", sigma_window=10).latest == pytest.approx(1.0)


def test_side_method_reads_the_aggressor_flag() -> None:
    tape = _tape()
    all_buy = tape.assign(side="b")
    assert vpin_from_trades(all_buy, 200.0, method="side").latest == pytest.approx(1.0)
    balanced = vpin_from_trades(tape, 200.0, method="side")
    assert balanced.latest < 0.3


def test_informed_burst_raises_vpin() -> None:
    """One-sided aggressive flow in the middle of the tape lifts VPIN there, on every classifier."""
    tape = _tape(30_000, seed=4)
    side = tape["side"].to_numpy().copy()
    price = tape["price"].to_numpy().copy()
    side[12_000:18_000] = "b"
    price[12_000:18_000] = price[12_000] + 0.002 * np.arange(6_000)
    price[18_000:] += price[17_999] - price[18_000]
    tape = tape.assign(side=side, price=price)
    for method in ("side", "tick", "bvc"):
        res = vpin_from_trades(tape, 300.0, window=30, method=method)  # type: ignore[arg-type]
        v = res.buckets["vpin"]
        n = len(v)
        assert v.iloc[int(n * 0.55)] > v.iloc[int(n * 0.30)] + 0.2, method


def test_trailing_sigma_has_no_lookahead() -> None:
    tape = _tape()
    full = vpin_from_trades(tape, 150.0, window=40).buckets["vpin"]
    part = vpin_from_trades(tape.iloc[:12_000], 150.0, window=40).buckets["vpin"]
    k = len(part) - 1
    pd.testing.assert_series_equal(full.iloc[:k], part.iloc[:k])
    # The paper's full-sample sigma reads the future, which is why it is not the default.
    paper = vpin_from_trades(tape.iloc[:12_000], 150.0, window=40, sigma_window=0).buckets["vpin"]
    paper_full = vpin_from_trades(tape, 150.0, window=40, sigma_window=0).buckets["vpin"]
    a, b = paper.iloc[:k], paper_full.iloc[:k]
    both = a.notna() & b.notna()
    assert both.any() and not np.allclose(a[both], b[both])


def test_vpin_bounds_and_cdf() -> None:
    res = vpin_from_trades(_tape(), 150.0, window=40)
    v = res.buckets["vpin"].dropna()
    c = res.buckets["vpin_cdf"].dropna()
    assert ((v >= 0) & (v <= 1)).all() and ((c > 0) & (c <= 1)).all()
    assert math.isfinite(res.latest)


def test_bars_and_bucket_sizing() -> None:
    bars = pd.DataFrame({"time": pd.date_range("2026-01-01", periods=3, freq="min"),
                         "close": [1.0, 2.0, 3.0], "volume": [5.0, 5.0, 5.0]})
    t = trades_from_bars(bars)
    assert list(t.columns) == ["price", "volume", "time"]
    assert default_bucket_size(1_000_000, 2, 50) == pytest.approx(10_000)
    with pytest.raises(ValueError):
        default_bucket_size(0, 1)
