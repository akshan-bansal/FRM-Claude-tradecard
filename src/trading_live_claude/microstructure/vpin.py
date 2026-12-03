"""VPIN: volume-synchronised probability of informed trading (Easley, López de Prado & O'Hara, 2012).

Order-flow toxicity. When one side keeps lifting or hitting, market makers are being picked off
and widen or withdraw. VPIN measures that imbalance on a volume clock:

1. **Equal-volume buckets.** The tape is cut every ``bucket_size`` units of volume, not every N
   minutes, so each observation carries the same amount of trading. A print that straddles a
   boundary is split pro rata (linear interpolation of cumulative volume), so no volume is lost.
   A trailing partial bucket is dropped: it is not comparable to a full one.
2. **Buy/sell split per bucket.** Three ways, so the classifiers can be judged:

   * ``"bvc"``: bulk volume classification. The buy fraction is ``T(dP / sigma_dP; dof)`` with
     ``T`` the Student-t CDF (``dof=None`` uses the normal CDF of the 2012 paper). ``sigma_dP`` is
     estimated on **trailing** buckets by default (``sigma_window``), so the value at bucket t
     uses nothing after t. ``sigma_window=0`` uses the whole sample, as the paper does for
     research replication. That is lookahead, and it is labelled as such.
   * ``"tick"``: the tick rule per print (up-tick buy, down-tick sell, unchanged inherits).
     Prints before the first price change carry no sign and split evenly. Signing them as buys,
     as some references do, reads a flat tape as maximally toxic.
   * ``"side"``: the venue's own aggressor flag (Kraken's public trades carry ``b``/``s``). This
     is ground truth where it exists, and the yardstick for the other two.

3. **VPIN** over the last ``window`` buckets: ``sum |V_buy - V_sell| / sum V``, in [0, 1].
   :func:`vpin_cdf` gives each reading's trailing percentile, which is what the original paper
   alerts on (CDF above 0.9) because raw VPIN levels are not comparable across instruments or
   bucket sizes.

Daily bars cannot give a VPIN. Intraday bars can (BVC was designed for 1-minute bars): pass them
to :func:`trades_from_bars`, which treats each bar as one print at its close.

Contract: a measurement. No order path imports it; the ``trading vpin`` command prints it. Gating
the market maker on it would be a new gate, which needs its own ledger event and replay inputs
first (CLAUDE.md, audit trail).

Cross-checked against QuantMedia's MIT reference (``vpin-order-flow-toxicity/vpin.py``) on
bucketing and the BVC formula, with two deliberate differences: trailing sigma by default, and
the extra ``side`` classifier.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

Method = Literal["bvc", "tick", "side"]
FloatArray = npt.NDArray[np.float64]

__all__ = [
    "VPINResult",
    "bucket_trades",
    "classify_buckets",
    "default_bucket_size",
    "student_t_cdf",
    "tick_rule_signs",
    "trades_from_bars",
    "vpin",
    "vpin_cdf",
    "vpin_from_trades",
]


# --------------------------------------------------------------------------- Student-t CDF


def _betacf(a: float, b: float, x: FloatArray, iters: int = 300, eps: float = 1e-14) -> FloatArray:
    """Continued fraction for the regularised incomplete beta (modified Lentz), vectorised in x."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(x)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < tiny, tiny, d)
    d = 1.0 / d
    h = d.copy()
    for m in range(1, iters + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < tiny, tiny, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < tiny, tiny, c)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if np.all(np.abs(delta - 1.0) < eps):
            break
    return h


def _betainc(a: float, b: float, x: FloatArray) -> FloatArray:
    """Regularised incomplete beta I_x(a, b) for x in [0, 1]."""
    x = np.clip(x, 0.0, 1.0)
    out = np.zeros_like(x)
    inner = (x > 0.0) & (x < 1.0)
    out[x >= 1.0] = 1.0
    if not inner.any():
        return out
    xi = x[inner]
    ln_front = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                + a * np.log(xi) + b * np.log1p(-xi))
    front = np.exp(ln_front)
    direct = xi < (a + 1.0) / (a + b + 2.0)
    res = np.empty_like(xi)
    if direct.any():
        res[direct] = front[direct] * _betacf(a, b, xi[direct]) / a
    if (~direct).any():
        res[~direct] = 1.0 - front[~direct] * _betacf(b, a, 1.0 - xi[~direct]) / b
    out[inner] = res
    return out


def student_t_cdf(t: npt.ArrayLike, dof: float | None) -> FloatArray:
    """CDF of Student's t with ``dof`` degrees of freedom; ``None`` gives the standard normal."""
    x = np.asarray(t, dtype=float)
    if dof is None:
        return np.asarray(0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0))), dtype=float)
    if dof <= 0:
        raise ValueError("dof must be positive")
    out = np.full_like(x, np.nan)
    ok = np.isfinite(x)
    xv = x[ok]
    tail = 0.5 * _betainc(dof / 2.0, 0.5, dof / (dof + xv * xv))
    out[ok] = np.where(xv >= 0, 1.0 - tail, tail)
    out[np.isposinf(x)] = 1.0
    out[np.isneginf(x)] = 0.0
    return out


# --------------------------------------------------------------------------- tape preparation


def tick_rule_signs(price: npt.ArrayLike) -> FloatArray:
    """+1 up-tick, -1 down-tick, unchanged inherits; 0 before the first price change."""
    p = pd.Series(np.asarray(price, dtype=float))
    s = np.sign(p.diff()).replace(0.0, np.nan).ffill().fillna(0.0)
    out: FloatArray = s.to_numpy(dtype=float)
    return out


def trades_from_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Treat each intraday bar as one print at its close (the BVC convention for bar data)."""
    out = pd.DataFrame({"price": bars["close"].astype(float).to_numpy(),
                        "volume": bars["volume"].astype(float).to_numpy()})
    if "time" in bars.columns:
        out["time"] = bars["time"].to_numpy()
    return out


def default_bucket_size(total_volume: float, days: float, buckets_per_day: int = 50) -> float:
    """The paper's sizing: average daily volume / ``buckets_per_day``."""
    if days <= 0 or buckets_per_day <= 0 or not total_volume > 0:
        raise ValueError("need positive volume, days and buckets_per_day")
    return total_volume / days / buckets_per_day


# --------------------------------------------------------------------------- buckets


def bucket_trades(trades: pd.DataFrame, bucket_size: float) -> pd.DataFrame:
    """Cut a tape (``price``, ``volume``; optional ``time``, ``side``) into equal-volume buckets.

    Columns out: ``open_price``, ``close_price``, ``volume``, ``n_trades`` (prints that start in
    the bucket), ``tick_signed`` (tick-rule signed volume), ``side_signed`` when the tape carries
    ``side`` (``b``/``buy``/+1 versus ``s``/``sell``/-1), and ``start_time``/``end_time`` when it
    carries ``time``. Signed volume is split pro rata across a boundary, like volume itself.
    """
    if not bucket_size > 0:
        raise ValueError("bucket_size must be positive")
    for col in ("price", "volume"):
        if col not in trades.columns:
            raise ValueError(f"trades is missing required column {col!r}")
    vol_all = trades["volume"].astype(float).to_numpy()
    if (vol_all < 0).any():
        raise ValueError("negative volume in trades")
    keep = vol_all > 0
    t = trades.loc[keep].reset_index(drop=True)
    price = t["price"].astype(float).to_numpy()
    vol = t["volume"].astype(float).to_numpy()
    cum = np.concatenate([[0.0], np.cumsum(vol)])
    n_b = math.floor(cum[-1] / bucket_size + 1e-9)
    cols: dict[str, object] = {}
    if n_b == 0:
        return pd.DataFrame(columns=["open_price", "close_price", "volume", "n_trades", "tick_signed"])
    edges = bucket_size * np.arange(n_b + 1, dtype=float)
    edges[-1] = min(edges[-1], cum[-1])
    # The print containing the volume just after an edge opens a bucket; the one containing
    # the volume just before the next edge closes it.
    first = np.searchsorted(cum, edges[:-1], side="right") - 1
    last = np.searchsorted(cum, edges[1:], side="left") - 1
    first = np.clip(first, 0, len(price) - 1)
    last = np.clip(last, 0, len(price) - 1)
    cols["open_price"] = price[first]
    cols["close_price"] = price[last]
    cols["volume"] = np.diff(edges)
    starts = np.floor(cum[:-1] / bucket_size + 1e-12).astype(int)
    counts = np.bincount(starts[starts < n_b], minlength=n_b)
    cols["n_trades"] = counts[:n_b]

    def signed(sign: FloatArray) -> FloatArray:
        cum_s = np.concatenate([[0.0], np.cumsum(sign * vol)])
        at = np.interp(edges, cum, cum_s)
        out: FloatArray = np.diff(at)
        return out

    cols["tick_signed"] = signed(tick_rule_signs(price))
    if "side" in t.columns:
        cols["side_signed"] = signed(_side_signs(t["side"]))
    if "time" in t.columns:
        times = t["time"].to_numpy()
        cols["start_time"] = times[first]
        cols["end_time"] = times[last]
    return pd.DataFrame(cols)


def _side_signs(side: pd.Series) -> FloatArray:
    s = side.astype(str).str.strip().str.lower()
    out = np.where(s.isin(["b", "buy", "1", "+1", "1.0"]), 1.0,
                   np.where(s.isin(["s", "sell", "-1", "-1.0"]), -1.0, 0.0))
    return np.asarray(out, dtype=float)


def classify_buckets(buckets: pd.DataFrame, method: Method = "bvc", *, dof: float | None = 3.0,
                     sigma_window: int = 50) -> pd.DataFrame:
    """Add ``buy_volume``, ``sell_volume`` and ``imbalance`` (= |buy - sell|) per bucket.

    BVC buckets without a sigma estimate yet (the first ``sigma_window`` - 1 changes when
    trailing) get NaN, never a guessed 50/50. A sigma of exactly zero means a perfectly steady
    tape: the fraction is then 1 or 0 by the sign of the change (0.5 if flat), not an even split.
    """
    out = buckets.copy()
    v = out["volume"].astype(float)
    if method == "bvc":
        dp = out["close_price"].astype(float).diff()
        if sigma_window == 0:
            sigma = pd.Series(float(dp.std(ddof=1)), index=dp.index)
        elif sigma_window >= 2:
            sigma = dp.rolling(sigma_window, min_periods=sigma_window).std(ddof=1)
        else:
            raise ValueError("sigma_window must be 0 (full sample) or >= 2")
        z = (dp / sigma).to_numpy(dtype=float)
        frac = student_t_cdf(np.where(np.isfinite(z), z, 0.0), dof)
        steady = (sigma == 0).to_numpy()
        frac = np.where(steady, np.where(dp > 0, 1.0, np.where(dp < 0, 0.0, 0.5)), frac)
        frac = np.where(sigma.isna().to_numpy() | dp.isna().to_numpy(), np.nan, frac)
        buy = v * frac
    elif method in ("tick", "side"):
        col = "tick_signed" if method == "tick" else "side_signed"
        if col not in out.columns:
            raise ValueError(f"buckets lack {col!r}; the tape had no {'side' if method == 'side' else 'price'} data")
        buy = (v + out[col].astype(float)) / 2.0
    else:
        raise ValueError(f"unknown method {method!r}")
    out["buy_volume"] = buy
    out["sell_volume"] = v - buy
    out["imbalance"] = (out["buy_volume"] - out["sell_volume"]).abs()
    return out


def vpin(classified: pd.DataFrame, window: int = 50) -> pd.Series:
    """Rolling ``sum |buy - sell| / sum volume`` over ``window`` buckets; NaN until full."""
    if window < 1:
        raise ValueError("window must be >= 1")
    imb = classified["imbalance"].rolling(window, min_periods=window).sum()
    tot = classified["volume"].astype(float).rolling(window, min_periods=window).sum()
    return (imb / tot).clip(0.0, 1.0).rename("vpin")


def vpin_cdf(series: pd.Series, lookback: int = 250) -> pd.Series:
    """Trailing percentile of each VPIN reading among the last ``lookback`` (itself included)."""
    def pct(a: FloatArray) -> float:
        a = a[np.isfinite(a)]
        return float(np.mean(a <= a[-1])) if a.size and np.isfinite(a[-1]) else math.nan
    return series.rolling(lookback, min_periods=2).apply(pct, raw=True).rename("vpin_cdf")


@dataclass(frozen=True)
class VPINResult:
    buckets: pd.DataFrame  # classified buckets with ``vpin`` and ``vpin_cdf``
    method: str
    bucket_size: float
    window: int

    @property
    def latest(self) -> float:
        s = self.buckets["vpin"].dropna()
        return float(s.iloc[-1]) if len(s) else math.nan


def vpin_from_trades(trades: pd.DataFrame, bucket_size: float, *, window: int = 50,
                     method: Method = "bvc", dof: float | None = 3.0, sigma_window: int = 50,
                     cdf_lookback: int = 250) -> VPINResult:
    """Tape to VPIN in one call. Raises if the tape does not fill a single bucket."""
    b = bucket_trades(trades, bucket_size)
    if b.empty:
        raise ValueError(f"no complete bucket: total volume is below bucket_size={bucket_size}")
    c = classify_buckets(b, method, dof=dof, sigma_window=sigma_window)
    c["vpin"] = vpin(c, window)
    c["vpin_cdf"] = vpin_cdf(c["vpin"], cdf_lookback)
    return VPINResult(c, method, bucket_size, window)
