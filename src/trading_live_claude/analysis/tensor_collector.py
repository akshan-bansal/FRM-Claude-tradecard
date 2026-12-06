"""Eigentensor data collector (NEXT_SESSION section 18). Research only: nothing on the order path reads it.

Each run keeps the bars it was given and appends one point-in-time row per window, keyed by the last
completed session date, under ``state/tensor/``:

* **Returns by local session date.** A bar is dated in its venue's own time zone, so a Sydney session
  stamped on the previous UTC evening lands on its own day. Returns are then paired so that a venue whose
  session ends before the US opens (Sydney, Tokyo, Hong Kong) meets the US session it reacts to, the
  next one, with the same-date figure kept beside it so the loss from same-date pairing stays measured.
* **Coverage.** Per symbol, the sessions its venue calendar expects against those received, the gaps,
  zero-volume rows, and the rows lost when the calendars are joined. Holidays are not modelled, so
  "expected" counts a holiday as a missing bar.
* **Tensor figures** on the aligned window: kappa, the leading Z-eigenpairs of coskew and anisotropic
  cokurt with residuals, the leading correlation eigenvector and the horizon share; eigenfidelity and
  moment capture against the previous row; rank-1 and rank-2 retention beside elliptical noise of the
  same size and tails.

Bars are kept, not running totals, so windows can be re-cut. A stored bar is never rewritten: a later
fetch that disagrees with it is counted as a revision and the first value stands, which is what makes a
row a function of the bars on or before its key alone.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..risk.spectral_var import ENGINE_DIR, load_engine
from ..venues import venue_for

MAX_SYMBOLS = 8          # fourth moments: unique cokurt entries grow as C(N+3, 4)
MIN_WINDOW = 252
SOLVER = {"n_starts": 8, "max_iter": 1000}
NOISE_DRAWS = 20
REFERENCE = "US"         # the session every other venue is paired against
_TENSOR_MODULE = "bsm_eigentensor"


def load_tensor_engine(engine_dir: Path = ENGINE_DIR) -> ModuleType:
    """``bsm_eigentensor.py`` beside the engine it imports by bare name."""
    load_engine(engine_dir)
    if _TENSOR_MODULE in sys.modules:
        return sys.modules[_TENSOR_MODULE]
    spec = importlib.util.spec_from_file_location(_TENSOR_MODULE, engine_dir / f"{_TENSOR_MODULE}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"{_TENSOR_MODULE} not found in {engine_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_TENSOR_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_TENSOR_MODULE, None)
        raise
    return module


# ---------------------------------------------------------------------------- bars

def safe_name(symbol: str) -> str:
    return symbol.replace(".", "_").replace("/", "_")


def merge_bars(stored: pd.DataFrame | None, incoming: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Add bars not seen before. A stored bar keeps its first value; disagreements are counted, not applied."""
    incoming = incoming.assign(time=pd.to_datetime(incoming["time"], utc=True))
    if stored is None or stored.empty:
        return incoming.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True), 0
    stored = stored.assign(time=pd.to_datetime(stored["time"], utc=True))
    both = incoming.merge(stored[["time", "close"]], on="time", how="inner", suffixes=("", "_stored"))
    revisions = int((~np.isclose(both["close"], both["close_stored"], rtol=0.0, atol=1e-9)).sum())
    new = incoming[~incoming["time"].isin(stored["time"])]
    merged = pd.concat([stored, new]).drop_duplicates(subset="time").sort_values("time")
    return merged.reset_index(drop=True), revisions


def session_dates(bars: pd.DataFrame, symbol: str) -> pd.Series:
    """Each bar's session date in its venue's own time zone."""
    tz = ZoneInfo(venue_for(symbol)[0].tz)
    return pd.to_datetime(bars["time"], utc=True).dt.tz_convert(tz).dt.date


def closes_by_session(bars: pd.DataFrame, symbol: str) -> pd.Series:
    s = pd.Series(bars["close"].astype(float).to_numpy(), index=session_dates(bars, symbol).to_numpy())
    return s[~s.index.duplicated(keep="last")].sort_index()


def coverage(bars: pd.DataFrame, symbol: str, until: date) -> dict[str, Any]:
    """Sessions expected by the venue's weekday calendar against those received, up to ``until``."""
    venue = venue_for(symbol)[0]
    days = session_dates(bars, symbol)
    keep = days <= until
    got = sorted(set(days[keep]))
    if not got:
        return {"expected": 0, "received": 0, "missing": 0, "zero_volume": 0, "duplicates": 0}
    weekdays = set(range(7)) if venue.always_open else set(venue.weekdays)
    span = (got[-1] - got[0]).days + 1
    expected = [got[0] + timedelta(days=i) for i in range(span) if (got[0] + timedelta(days=i)).weekday() in weekdays]
    volume = bars.loc[keep.to_numpy(), "volume"] if "volume" in bars else pd.Series(dtype=float)
    return {"first": got[0].isoformat(), "expected": len(expected), "received": len(got),
            "missing": len(set(expected) - set(got)), "zero_volume": int((volume.fillna(0) <= 0).sum()),
            "duplicates": int(keep.sum()) - len(got)}


def reacts_next_session(symbol: str, on: date) -> bool:
    """True when the venue's last session that day ends before the US opens, so it meets the US a day later."""
    venue = venue_for(symbol)[0]
    us = venue_for("SPY")[0]
    if venue.always_open or not venue.sessions or venue.code == REFERENCE:
        return False
    close = datetime.combine(on, venue.sessions[-1][1], ZoneInfo(venue.tz)).astimezone(UTC)
    opening = datetime.combine(on, us.sessions[0][0], ZoneInfo(us.tz)).astimezone(UTC)
    return close <= opening


def joined_returns(closes: Mapping[str, pd.Series], until: date) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Same-date and aligned log returns over the sessions every symbol traded, and what the join dropped."""
    prices = pd.DataFrame({s: c[c.index <= until] for s, c in closes.items()}).dropna()
    same = np.log(prices).diff().dropna()
    later = [s for s in same.columns if reacts_next_session(s, until)]
    aligned = same.copy()
    if later:
        aligned[later] = same[later].shift(-1)
        aligned = aligned.dropna()
    longest = max((int((c.index <= until).sum()) for c in closes.values()), default=0)
    join = {"longest": longest, "joined": len(prices), "lost_share": 1.0 - len(prices) / longest if longest else 0.0,
            "next_session": later}
    return same, aligned, join


# ---------------------------------------------------------------------------- figures

def _cross(frame: pd.DataFrame, later: Sequence[str]) -> float | None:
    """Mean correlation between the venues paired a day later and the rest."""
    rest = [c for c in frame.columns if c not in later]
    if not later or not rest:
        return None
    corr = frame.corr()
    return float(corr.loc[list(later), rest].to_numpy().mean())


def _retention(et: ModuleType, A: np.ndarray, rank: int) -> float:
    norm = float(np.linalg.norm(A))
    return float(np.linalg.norm(et.low_rank(A, rank, **SOLVER)) / norm) if norm > 0 else 0.0


def tensor_figures(R: np.ndarray, et: ModuleType, *, seed: int = 0, noise_draws: int = NOISE_DRAWS) -> dict[str, Any]:
    Z = et.devolatilize(R)[0]
    x = et.whiten(Z)
    S = et.coskewness(x)
    K, kappa = et.excess_cokurtosis(x)
    out: dict[str, Any] = {"kappa": kappa, "horizon_share": et.horizon_share(R)}
    C = np.corrcoef(Z, rowvar=False)
    vals, vecs = np.linalg.eigh((C + C.T) / 2)
    out["matrix"] = {"lambda": [float(vals[-1])], "vector": vecs[:, -1].tolist()}
    for kind, A in (("coskew", S), ("cokurt", K)):
        lam, V, res = et.z_eigenpairs(A, **SOLVER)
        out[kind] = {"lambda": [float(v) for v in lam[:2]], "residual": [float(v) for v in res[:2]],
                     "vector": V[0].tolist()}
    rng = np.random.default_rng(seed)
    noise: dict[str, list[list[float]]] = {"coskew": [], "cokurt": []}
    for _ in range(noise_draws):
        n = et.elliptical_sample(rng, len(x), x.shape[1], kappa)
        noise["coskew"].append([_retention(et, et.coskewness(n), r) for r in (1, 2)])
        noise["cokurt"].append([_retention(et, et.excess_cokurtosis(n)[0], r) for r in (1, 2)])
    out["retention"] = {}
    for kind, A in (("coskew", S), ("cokurt", K)):
        nm = np.mean(noise[kind], axis=0) if noise[kind] else [None, None]
        out["retention"][kind] = {"rank1": _retention(et, A, 1), "rank2": _retention(et, A, 2),
                                  "noise_rank1": None if nm[0] is None else float(nm[0]),
                                  "noise_rank2": None if nm[1] is None else float(nm[1])}
    out["_objects"] = {"matrix": C, "coskew": S, "cokurt": K}
    return out


def versus_previous(et: ModuleType, previous: Mapping[str, Any] | None, now: Mapping[str, Any],
                    symbols: Sequence[str]) -> dict[str, Any] | None:
    """Eigenfidelity of the earlier row's direction, and the share of today's largest moment it still finds."""
    if not previous or list(previous.get("symbols", [])) != list(symbols):
        return None
    out: dict[str, Any] = {}
    n = len(symbols)
    for kind in ("matrix", "coskew", "cokurt"):
        v = np.asarray(previous[kind]["vector"], dtype=float)
        u = np.asarray(now[kind]["vector"], dtype=float)
        f = et.fidelity(v, u)
        obj = now["_objects"][kind]
        top = et.largest_moment(kind, obj, **({} if kind == "matrix" else SOLVER))
        out[kind] = {"fidelity": f, "excess": et.excess_fidelity(f, n), "capture": et.moment_capture(kind, v, obj, top)}
    return out


def build_row(bars: Mapping[str, pd.DataFrame], until: date, *, window: int = MIN_WINDOW,
              previous: Mapping[str, Any] | None = None, et: ModuleType | None = None,
              noise_draws: int = NOISE_DRAWS) -> dict[str, Any] | None:
    """One row from bars on or before ``until``. None when the joined history is shorter than the window."""
    if len(bars) > MAX_SYMBOLS:
        raise ValueError(f"{len(bars)} symbols: at most {MAX_SYMBOLS}, fourth moments get too noisy beyond that")
    if window < MIN_WINDOW:
        raise ValueError(f"window {window} is under {MIN_WINDOW}")
    et = et or load_tensor_engine()
    symbols = sorted(bars)
    closes = {s: closes_by_session(bars[s], s) for s in symbols}
    same, aligned, join = joined_returns(closes, until)
    # devolatilizing spends its warm-up, so the window is counted after it
    need = window + 60
    if len(aligned) < need:
        return None
    key = aligned.index[-1]
    win, same_win = aligned.iloc[-need:], same.loc[same.index <= key].iloc[-need:]
    digest = hashlib.sha256(np.ascontiguousarray(win.to_numpy()).tobytes()).hexdigest()[:16]
    figures = tensor_figures(win.to_numpy(), et, noise_draws=noise_draws)
    row = {"key": key.isoformat(), "window": window, "symbols": symbols, "returns_digest": digest,
           "coverage": {s: coverage(bars[s], s, key) for s in symbols}, "join": join,
           "pairing": {"same_date_cross": _cross(same_win, join["next_session"]),
                       "aligned_cross": _cross(win, join["next_session"])},
           **{k: v for k, v in figures.items() if k != "_objects"}}
    row["vs_previous"] = versus_previous(et, previous, figures, symbols)
    return row


# ---------------------------------------------------------------------------- store

class TensorStore:
    """``state/tensor/``: bars per symbol, and rows appended to ``rows.jsonl``. Nothing is ever rewritten."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.rows_path = root / "rows.jsonl"
        (root / "bars").mkdir(parents=True, exist_ok=True)

    def bars(self, symbol: str) -> pd.DataFrame | None:
        path = self.root / "bars" / f"{safe_name(symbol)}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def add_bars(self, symbol: str, incoming: pd.DataFrame) -> tuple[int, int]:
        """Returns (new bars, revisions refused)."""
        stored = self.bars(symbol)
        merged, revisions = merge_bars(stored, incoming)
        added = len(merged) - (0 if stored is None else len(stored))
        if added:
            path = self.root / "bars" / f"{safe_name(symbol)}.parquet"
            tmp = path.with_suffix(".tmp")
            merged.to_parquet(tmp, index=False)
            tmp.replace(path)
        return added, revisions

    def rows(self) -> list[dict[str, Any]]:
        if not self.rows_path.exists():
            return []
        return [json.loads(line) for line in self.rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def append(self, row: Mapping[str, Any]) -> bool:
        """False when a row for this key, window and set of symbols is already there."""
        same = [r for r in self.rows() if (r["key"], r["window"], r["symbols"]) == (row["key"], row["window"], row["symbols"])]
        if same:
            return False
        with self.rows_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({**row, "written_at": datetime.now(UTC).isoformat()}, default=str) + "\n")
        return True

    def previous(self, symbols: Sequence[str], window: int, before: str) -> dict[str, Any] | None:
        earlier = [r for r in self.rows() if r["symbols"] == list(symbols) and r["window"] == window and r["key"] < before]
        return max(earlier, key=lambda r: r["key"]) if earlier else None
