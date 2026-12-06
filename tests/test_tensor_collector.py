"""Section 18's done-means: a dated row, nothing added on rerun, and no later bar can change an earlier row."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from trading_live_claude.analysis import tensor_collector as tc

FAST = {"noise_draws": 2}


def _bars(symbol: str, days: int, seed: int, *, hour: int = 20, start: str = "2022-01-03") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = pd.bdate_range(start, periods=days, tz="UTC") + pd.Timedelta(hours=hour)
    close = 100 * np.exp(np.cumsum(rng.standard_t(5, days) * 0.01))
    return pd.DataFrame({"time": t, "open": close, "high": close, "low": close, "close": close,
                         "volume": rng.integers(1, 1000, days).astype(float)})


def _book(days: int = 420) -> dict[str, pd.DataFrame]:
    return {"SPY": _bars("SPY", days, 1), "TLT": _bars("TLT", days, 2),
            "STW.AX": _bars("STW.AX", days, 3, hour=5)}


@pytest.fixture(scope="module")
def et():
    return tc.load_tensor_engine()


def test_a_sydney_bar_stamped_the_previous_utc_evening_gets_its_own_date() -> None:
    bars = pd.DataFrame({"time": [pd.Timestamp("2026-11-03 22:59", tz="UTC")], "close": [1.0]})
    assert tc.session_dates(bars, "STW.AX").iloc[0] == date(2026, 11, 4)
    assert tc.session_dates(bars, "SPY").iloc[0] == date(2026, 11, 3)


def test_sydney_meets_the_next_us_session_and_london_does_not() -> None:
    on = date(2026, 11, 4)
    assert tc.reacts_next_session("STW.AX", on) and tc.reacts_next_session("7203.T", on)
    assert not tc.reacts_next_session("VOD.L", on) and not tc.reacts_next_session("SPY", on)
    assert not tc.reacts_next_session("BTC/USD", on)


def test_aligned_pairing_recovers_a_planted_lag_that_same_date_misses() -> None:
    days = pd.bdate_range("2024-01-01", periods=300)
    rng = np.random.default_rng(0)
    us = rng.normal(0, 0.01, 300)
    au = np.r_[0.0, us[:-1]] + rng.normal(0, 0.002, 300)   # Sydney reacts the session after
    closes = {"SPY": pd.Series(100 * np.exp(np.cumsum(us)), index=days.date),
              "STW.AX": pd.Series(100 * np.exp(np.cumsum(au)), index=days.date)}
    same, aligned, join = tc.joined_returns(closes, days[-1].date())
    assert join["next_session"] == ["STW.AX"]
    assert abs(tc._cross(same, ["STW.AX"])) < 0.2 and tc._cross(aligned, ["STW.AX"]) > 0.9


def test_coverage_counts_gaps_zero_volume_and_duplicates() -> None:
    b = _bars("SPY", 10, 1)
    b = pd.concat([b.drop(index=4), b.iloc[[2]]]).reset_index(drop=True)
    b.loc[0, "volume"] = 0.0
    c = tc.coverage(b, "SPY", date(2030, 1, 1))
    assert (c["expected"], c["received"], c["missing"], c["zero_volume"], c["duplicates"]) == (10, 9, 1, 1, 1)


def test_a_stored_bar_is_never_rewritten(tmp_path: Path) -> None:
    store = tc.TensorStore(tmp_path)
    b = _bars("SPY", 5, 1)
    assert store.add_bars("SPY", b) == (5, 0)
    revised = b.copy()
    revised.loc[2, "close"] += 1.0
    assert store.add_bars("SPY", revised) == (0, 1)
    assert store.bars("SPY")["close"].iloc[2] == b["close"].iloc[2]


def test_too_many_symbols_or_too_short_a_window_is_refused(et) -> None:
    with pytest.raises(ValueError, match="at most 8"):
        tc.build_row({f"S{i}": _bars("SPY", 5, i) for i in range(9)}, date(2030, 1, 1), et=et)
    with pytest.raises(ValueError, match="under 252"):
        tc.build_row(_book(), date(2030, 1, 1), window=100, et=et)


def test_short_history_writes_no_row(et) -> None:
    assert tc.build_row(_book(200), date(2030, 1, 1), et=et, **FAST) is None


def test_a_run_writes_a_dated_row_and_a_rerun_adds_nothing(tmp_path: Path, et) -> None:
    store = tc.TensorStore(tmp_path)
    book = _book()
    row = tc.build_row(book, date(2030, 1, 1), et=et, **FAST)
    # Sydney's reaction to the newest US session is not in yet, so the key is the session before it
    assert row is not None and row["key"] == sorted(tc.closes_by_session(book["SPY"], "SPY").index)[-2].isoformat()
    assert row["join"]["next_session"] == ["STW.AX"] and set(row["coverage"]) == set(book)
    assert len(row["coskew"]["vector"]) == 3 and row["retention"]["cokurt"]["noise_rank1"] is not None
    assert store.append(row) is True
    assert store.append(tc.build_row(book, date(2030, 1, 1), et=et, **FAST)) is False
    assert len(store.rows()) == 1


def test_a_later_bar_cannot_change_an_earlier_row(et) -> None:
    book = _book()
    key = sorted(tc.closes_by_session(book["SPY"], "SPY").index)[-30]
    before = tc.build_row(book, key, et=et, **FAST)
    for s, b in book.items():                                       # move every bar after the key
        later = tc.session_dates(b, s) > key
        b.loc[later.to_numpy(), "close"] *= 1.7
    after = tc.build_row(book, key, et=et, **FAST)
    assert before is not None and after is not None
    for field in ("key", "returns_digest", "kappa", "coskew", "cokurt", "matrix", "join", "coverage"):
        assert before[field] == after[field], field


def test_the_next_row_compares_itself_with_the_previous_one(et) -> None:
    book = _book(440)
    first = tc.build_row(book, sorted(tc.closes_by_session(book["SPY"], "SPY").index)[-21], et=et, **FAST)
    second = tc.build_row(book, date(2030, 1, 1), previous=first, et=et, **FAST)
    assert first is not None and first["vs_previous"] is None
    assert second is not None and set(second["vs_previous"]) == {"matrix", "coskew", "cokurt"}
    assert 0.0 <= second["vs_previous"]["matrix"]["fidelity"] <= 1.0 + 1e-9


def test_the_previous_row_is_the_latest_one_before_the_key(tmp_path: Path) -> None:
    store = tc.TensorStore(tmp_path)
    for key in ("2026-01-02", "2026-01-05", "2026-01-09"):
        store.append({"key": key, "window": 252, "symbols": ["A", "B"]})
    assert store.previous(["A", "B"], 252, "2026-01-08")["key"] == "2026-01-05"
    assert store.previous(["A", "C"], 252, "2026-01-08") is None
