#!/usr/bin/env python3
"""bsm_voldyn.py -- the post-GBM dynamics queue (NEXT_SESSION.md 12.2): measure it, then forecast with it.

`var_snapshot` moves the vol index v as an arithmetic random walk with a floor. This module checks that against the
data and scores the alternatives walk-forward, without touching the frozen journal config:

  measure   mean_reversion (half-life), variance_ratio, volvol_exponent       12.2 item 1, vol-index dynamics
            weekday_variance_ratio, operational_year_frac                     12.2 item 2, the clock
            abs_acf, gjr_acf_band, hurst_variogram                            12.2 item 3, long memory
  forecast  models 'arith' (today), 'logrw', 'logou', 'three_half', 'har'     scored by pinball loss on windows
            that were not used to fit them (expanding-window fits, refreshed every `block` days).

12.2 item 4 (WTI, two-factor Schwartz-Smith) is blocked on daily front-month futures, which FRED does not carry.

Nothing here is wired into a journal, a gate or an order path. A model that wins is a proposal for a dated amendment,
which is the user's call.

    python bsm_voldyn.py --data data --refresh         # fetch FRED series into data/ and run everything
    python bsm_voldyn.py --data data --horizons 1,5,21
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from collections.abc import Callable, Sequence
from datetime import date

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bsm_event as be

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
VOL_INDICES = {"VIX": "VIXCLS", "VXN": "VXNCLS", "VXD": "VXDCLS", "OVX": "OVXCLS"}
CRYPTO = {"BTC": "CBBTCUSD", "ETH": "CBETHUSD"}
PRICES = {"SPX": "SP500", "NDX": "NASDAQ100", "DJIA": "DJIA", "WTI": "DCOILWTICO", "BTC": "CBBTCUSD",
          "ETH": "CBETHUSD", "EURUSD": "DEXUSEU", "USDJPY": "DEXJPUS"}
LEVELS = (0.05, 0.25, 0.50, 0.75, 0.95)
VOL_FLOOR = 2.0            # index points: the `vol_floor` of 0.02 in the journal config, on the index's own scale
MODELS = ("arith", "logrw", "logou", "three_half", "har")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def refresh(series: Sequence[str], data_dir: str, log: Callable[[str], None] = print) -> None:
    """Fetch FRED series (no key) into ``data_dir/<id>.csv``. A failed fetch leaves the old file alone."""
    import httpx

    os.makedirs(data_dir, exist_ok=True)
    with httpx.Client(timeout=60.0, follow_redirects=True) as c:    # FRED drops some custom User-Agents
        for sid in series:
            r = c.get(FRED_URL.format(sid))
            r.raise_for_status()
            tmp = os.path.join(data_dir, f"{sid}.csv.tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(r.text)
            os.replace(tmp, os.path.join(data_dir, f"{sid}.csv"))
            log(f"  FRED {sid}: {r.text.count(chr(10)) - 1} rows")


def load(data_dir: str, sid: str) -> tuple[np.ndarray, np.ndarray]:
    d, v = be.load_series(os.path.join(data_dir, f"{sid}.csv"))
    ok = v > 0
    return d[ok], v[ok]


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def mean_reversion(x: np.ndarray) -> dict[str, float]:
    """AR(1) on ``x``: phi, the long-run level, and the half-life in observations (inf if phi >= 1)."""
    x = np.asarray(x, dtype=float)
    a, b = x[:-1], x[1:]
    phi = float(np.cov(a, b, bias=True)[0, 1] / np.var(a))
    mu = float(np.mean(b) - phi * np.mean(a)) / (1.0 - phi) if abs(1.0 - phi) > 1e-12 else float("nan")
    half = -math.log(2.0) / math.log(phi) if 0.0 < phi < 1.0 else float("inf")
    return {"phi": phi, "mean": mu, "half_life": half}


def variance_ratio(dx: np.ndarray, q: int) -> float:
    """Var of q-step overlapping sums over q times the 1-step variance. 1 for a random walk, below 1 for reversion."""
    dx = np.asarray(dx, dtype=float)
    c = np.cumsum(np.insert(dx, 0, 0.0))
    sums = c[q:] - c[:-q]
    return float(np.var(sums) / (q * np.var(dx)))


def volvol_exponent(v: np.ndarray, bins: int = 10) -> float:
    """Slope of log sd(dV) on log mean(V) across level bins: 0 Heston-like, 1 lognormal, 2 the 3/2 model."""
    v = np.asarray(v, dtype=float)
    dv, lvl = np.diff(v), v[:-1]
    edges = np.quantile(lvl, np.linspace(0, 1, bins + 1))
    xs, ys = [], []
    for i in range(bins):
        m = (lvl >= edges[i]) & (lvl <= edges[i + 1] if i == bins - 1 else lvl < edges[i + 1])
        if m.sum() > 20:
            xs.append(math.log(float(lvl[m].mean())))
            ys.append(math.log(float(dv[m].std())))
    return float(np.polyfit(xs, ys, 1)[0])


def weekday_variance_ratio(dates: np.ndarray, s: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict[str, float]:
    """Variance of returns into a Saturday or Sunday over the variance of returns into a weekday, with a bootstrap CI.

    Needs a series with weekend observations (the Coinbase crypto series). A return is attributed to the day it lands on."""
    r = np.diff(np.log(np.asarray(s, dtype=float)))
    dow = (np.asarray(dates[1:]).astype('datetime64[D]').astype(int) + 3) % 7      # 0 = Monday; 1970-01-01 was a Thursday
    weekend, weekday = r[dow >= 5], r[dow < 5]
    if len(weekend) < 30 or len(weekday) < 30:
        return {"ratio": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_weekend": float(len(weekend))}
    rng = np.random.default_rng(seed)
    boots = [np.var(rng.choice(weekend, len(weekend))) / np.var(rng.choice(weekday, len(weekday))) for _ in range(n_boot)]
    return {"ratio": float(np.var(weekend) / np.var(weekday)), "lo": float(np.quantile(boots, 0.025)),
            "hi": float(np.quantile(boots, 0.975)), "n_weekend": float(len(weekend))}


def operational_year_frac(start: date, end: date, weekend_weight: float, days_per_year: float = 365.0) -> float:
    """Time from ``start`` to ``end`` in operational years: each calendar day counts 1 on a weekday and
    ``weekend_weight`` on a Saturday or Sunday, and a year is ``days_per_year`` days of that weight.

    ``year_frac`` counts calendar days equally, which overstates the variance accrued across a weekend by about
    ``1 / weekend_weight`` for crypto. ``days_per_year`` should be the weighted length of a year
    (:func:`operational_days_per_year`), so the clock still runs one unit per year."""
    n = (end - start).days
    total = 0.0
    d0 = start.toordinal()
    for k in range(n):
        total += weekend_weight if date.fromordinal(d0 + k).weekday() >= 5 else 1.0
    return total / days_per_year


def operational_days_per_year(weekend_weight: float) -> float:
    """Weighted days in a 365.25-day year: 5/7 weekdays at 1, 2/7 weekend days at ``weekend_weight``."""
    return 365.25 * (5.0 / 7.0 + 2.0 / 7.0 * weekend_weight)


def abs_acf(r: np.ndarray, lag: int) -> float:
    a = np.abs(np.asarray(r, dtype=float))
    a = a - a.mean()
    return float(np.dot(a[:-lag], a[lag:]) / np.dot(a, a))


def gjr_acf_band(r: np.ndarray, lag: int, n_sims: int = 100, seed: int = 0) -> dict[str, float]:
    """The |r| autocorrelation at ``lag`` that the fitted GJR model itself produces: median and 5-95% band over
    simulated series of the same length. A real value above the band is memory the model does not carry."""
    r = np.asarray(r, dtype=float)
    p, _, z = be.fit_gjr(r)
    rng = np.random.default_rng(seed)
    n = len(r)
    out = np.empty(n_sims)
    for i in range(n_sims):
        zz = z[rng.integers(0, len(z), n)]
        s2 = p.longrun
        sim = np.empty(n)
        for t in range(n):
            e = math.sqrt(s2) * zz[t]
            sim[t] = e
            s2 = p.omega + (p.alpha + p.gamma * (e < 0)) * e * e + p.beta * s2
        out[i] = abs_acf(sim, lag)
    return {"median": float(np.median(out)), "lo": float(np.quantile(out, 0.05)), "hi": float(np.quantile(out, 0.95))}


def hurst_variogram(x: np.ndarray, lags: Sequence[int] = tuple(range(1, 21))) -> float:
    """Hurst exponent from E|x(t+d) - x(t)|^2 ~ d^(2H) on the log level. 0.5 for Brownian motion, below that for
    reversion or roughness. Daily data cannot tell a rough path from quote noise (NEXT_SESSION.md 12.2)."""
    x = np.asarray(x, dtype=float)
    m = [float(np.mean((x[d:] - x[:-d]) ** 2)) for d in lags]
    return float(np.polyfit(np.log(lags), np.log(m), 1)[0] / 2.0)


# ---------------------------------------------------------------------------
# Forecasts of the vol index: h steps ahead, as quantiles of V[t + h]
# ---------------------------------------------------------------------------

def _emp_q(z: np.ndarray, levels: Sequence[float]) -> np.ndarray:
    return np.quantile(z, levels)


def _fit_ar1(x: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """(mean, phi, residual sd, standardised residuals) of an AR(1) on x, by least squares."""
    a, b = x[:-1], x[1:]
    phi = float(np.clip(np.cov(a, b, bias=True)[0, 1] / np.var(a), -0.9999, 0.9999))
    c = float(b.mean() - phi * a.mean())
    res = b - c - phi * a
    sd = float(res.std())
    return c / (1.0 - phi), phi, sd, res / sd


def forecast_arith(v: np.ndarray, h: int, ts: np.ndarray, levels: Sequence[float], block: int, min_train: int,
                   wf: object | None = None) -> np.ndarray:
    """Today's model: V + mu h + sqrt(horizon_variance) q(z), the vol index as a GJR arithmetic walk, floored."""
    dv = np.diff(v / 100.0)
    wf = wf or be.walk_forward_gjr(dv, block, min_train)
    out = np.empty((len(ts), len(levels)))
    for i, t in enumerate(ts):
        b = int(wf.block_of[t])                                     # type: ignore[attr-defined]
        p = wf.params[b]                                            # type: ignore[attr-defined]
        hv = be.horizon_variance(float(wf.sigma2[t]), p, h)         # type: ignore[attr-defined]
        q = _emp_q(wf.z_insample[b], levels)                        # type: ignore[attr-defined]
        out[i] = np.maximum(v[t] + 100.0 * (p.mu * h + math.sqrt(hv) * q), VOL_FLOOR)
    return out


def _blocks(ts: np.ndarray, block: int, min_train: int) -> list[tuple[int, np.ndarray]]:
    """Group window origins by the block whose expanding-window fit forecasts them. The fit uses data before the
    block's first origin, so no window's own outcome is in its parameters."""
    b = (ts - min_train) // block
    return [(int(min_train + k * block), np.where(b == k)[0]) for k in np.unique(b)]


def forecast_logou(v: np.ndarray, h: int, ts: np.ndarray, levels: Sequence[float], block: int,
                   min_train: int, *, reverting: bool = True) -> np.ndarray:
    """log V as an AR(1) (a log-OU on a daily grid): positive by construction, so there is no floor.
    ``reverting=False`` is the control, a driftless log random walk."""
    x = np.log(v)
    out = np.empty((len(ts), len(levels)))
    for start, idx in _blocks(ts, block, min_train):
        mu, phi, sd, z = _fit_ar1(x[:start])
        if not reverting:
            mu, phi = float(x[:start].mean()), 1.0 - 1e-9
            sd = float(np.diff(x[:start]).std())
            z = (np.diff(x[:start]) - np.diff(x[:start]).mean()) / sd
        hv = sd * sd * sum(phi ** (2 * k) for k in range(h))
        q = _emp_q(z, levels)
        for j in idx:
            m = mu + phi ** h * (x[ts[j]] - mu)
            out[j] = np.exp(m + math.sqrt(hv) * q)
    return out


def forecast_har(v: np.ndarray, h: int, ts: np.ndarray, levels: Sequence[float], block: int, min_train: int
                 ) -> np.ndarray:
    """Heterogeneous AR on log V: the next-h level on today's value, its 5-day mean and its 22-day mean. A
    multi-timescale stand-in for long memory, fitted directly at horizon h by least squares."""
    x = np.log(v)
    cs = np.cumsum(np.insert(x, 0, 0.0))

    def feats(t: int) -> list[float]:
        return [1.0, x[t], (cs[t + 1] - cs[t - 4]) / 5.0, (cs[t + 1] - cs[t - 21]) / 22.0]

    out = np.empty((len(ts), len(levels)))
    for start, idx in _blocks(ts, block, min_train):
        rows = np.arange(22, start - h)                             # targets known strictly before `start`
        if len(rows) < 100:
            out[idx] = np.nan
            continue
        X = np.array([feats(t) for t in rows])
        y = x[rows + h]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        q = _emp_q(res, levels)
        for j in idx:
            out[j] = np.exp(float(np.dot(feats(int(ts[j])), beta)) + q)
    return out


def forecast_three_half(v: np.ndarray, h: int, ts: np.ndarray, levels: Sequence[float], block: int,
                        min_train: int, n_paths: int = 2000, seed: int = 0) -> np.ndarray:
    """The 3/2 model: y = 1/V is a square-root process, so V keeps its level-dependent noise (vol-of-vol grows with
    V^2 here) and stays positive. Fitted by weighted least squares, y[t+1] = a + b y[t] + s sqrt(y[t]) e, then h steps
    are simulated with bootstrapped standardised residuals."""
    y = 1.0 / v
    out = np.empty((len(ts), len(levels)))
    for start, idx in _blocks(ts, block, min_train):
        yy, y1 = y[:start - 1], y[1:start]
        w = 1.0 / yy                                               # Var(y[t+1] | y[t]) is proportional to y[t]
        A = np.column_stack([np.ones_like(yy), yy])
        beta = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y1))
        res = (y1 - A @ beta) / np.sqrt(yy)
        s = float(res.std())
        z = res / s
        rng = np.random.default_rng([seed, start])
        for j in idx:
            path = np.full(n_paths, y[ts[j]])
            for _ in range(h):
                path = np.maximum(beta[0] + beta[1] * path + s * np.sqrt(path) * z[rng.integers(0, len(z), n_paths)],
                                  1e-4)
            out[j] = np.quantile(1.0 / path, levels)
    return out


def score(v: np.ndarray, h: int, ts: np.ndarray, forecasts: dict[str, np.ndarray], levels: Sequence[float]
          ) -> dict[str, dict[str, float]]:
    """Mean pinball loss over levels, per model, plus 5/95 coverage of the central band, on the windows' outcomes."""
    real = v[ts + h]
    out: dict[str, dict[str, float]] = {}
    for name, q in forecasts.items():
        ok = np.isfinite(q).all(axis=1)
        pb = np.mean([be.pinball(real[ok], q[ok, i], a).mean() for i, a in enumerate(levels)])
        out[name] = {"pinball": float(pb), "n": float(ok.sum()),
                     "below_5": float(np.mean(real[ok] < q[ok, 0])), "above_95": float(np.mean(real[ok] > q[ok, -1]))}
    return out


def compare(v: np.ndarray, h: int, *, block: int = 63, min_train: int = 504, levels: Sequence[float] = LEVELS,
            models: Sequence[str] = MODELS, wf: object | None = None) -> dict[str, object]:
    """Forecast V[t + h] with each model on non-overlapping windows and score them. ``diff`` is each model's
    per-window pinball minus 'arith', for a paired test (:func:`be.paired_power`)."""
    v = np.asarray(v, dtype=float)
    ts = np.arange(min_train, len(v) - h, h)
    f: dict[str, np.ndarray] = {}
    if "arith" in models:
        f["arith"] = forecast_arith(v, h, ts, levels, block, min_train, wf)
    if "logrw" in models:
        f["logrw"] = forecast_logou(v, h, ts, levels, block, min_train, reverting=False)
    if "logou" in models:
        f["logou"] = forecast_logou(v, h, ts, levels, block, min_train)
    if "three_half" in models:
        f["three_half"] = forecast_three_half(v, h, ts, levels, block, min_train)
    if "har" in models:
        f["har"] = forecast_har(v, h, ts, levels, block, min_train)
    real = v[ts + h]

    def per_window(q: np.ndarray) -> np.ndarray:
        return np.mean([be.pinball(real, q[:, i], a) for i, a in enumerate(levels)], axis=0)

    base = per_window(f["arith"]) if "arith" in f else None
    diff = {}
    if base is not None:
        for name, q in f.items():
            if name != "arith":
                diff[name] = per_window(q) - base
    return {"ts": ts, "scores": score(v, h, ts, f, levels), "diff": diff, "floor_binds":
            float(np.mean(f["arith"][:, 0] <= VOL_FLOOR + 1e-9)) if "arith" in f else float("nan")}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def measurements(data_dir: str) -> list[str]:
    lines = ["## Measured against the data", "",
             "| index | obs | half-life (days) | VR(21) of dV | vol-of-vol exponent | Hurst (log V) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, sid in VOL_INDICES.items():
        try:
            d, v = load(data_dir, sid)
        except OSError:
            lines.append(f"| {name} | missing | | | | |")
            continue
        mr = mean_reversion(np.log(v))
        lines.append(f"| {name} | {len(v)} | {mr['half_life']:.1f} | {variance_ratio(np.diff(v), 21):.2f} | "
                     f"{volvol_exponent(v):.2f} | {hurst_variogram(np.log(v)):.2f} |")
    lines += ["", "## The clock: weekend variance over weekday variance", "",
              "| coin | weekend days | ratio | 95% CI |", "|---|---:|---:|---|"]
    for name, sid in CRYPTO.items():
        try:
            d, s = load(data_dir, sid)
        except OSError:
            continue
        w = weekday_variance_ratio(d, s)
        lines.append(f"| {name} | {int(w['n_weekend'])} | {w['ratio']:.2f} | {w['lo']:.2f} to {w['hi']:.2f} |")
    lines += ["", "## Long memory: |r| autocorrelation at lag 126 against the fitted GJR's own band", "",
              "| underlying | obs | real | GJR median | GJR 5-95% band | outside |", "|---|---:|---:|---:|---|---|"]
    for name, sid in PRICES.items():
        try:
            _, px = load(data_dir, sid)
        except OSError:
            continue
        r = np.diff(np.log(px))
        real = abs_acf(r, 126)
        band = gjr_acf_band(r, 126, n_sims=60)
        out = "above" if real > band["hi"] else ("below" if real < band["lo"] else "no")
        lines.append(f"| {name} | {len(r)} | {real:.3f} | {band['median']:.3f} | {band['lo']:.3f} to {band['hi']:.3f} | {out} |")
    return lines


def comparison(data_dir: str, horizons: Sequence[int], block: int, min_train: int) -> list[str]:
    lines = ["## Forecast comparison: mean pinball loss on V[t+h], lower is better", "",
             "Expanding-window fits, refreshed every block; non-overlapping windows; each fit sees only data before "
             "its windows. `vs arith` is the mean paired difference with its power (negative = better than today).", ""]
    for name, sid in VOL_INDICES.items():
        try:
            _, v = load(data_dir, sid)
        except OSError:
            continue
        wf = be.walk_forward_gjr(np.diff(v / 100.0), block, min_train)
        lines += [f"### {name}", "", "| h | windows | " + " | ".join(MODELS) + " | floor binds |",
                  "|---:|---:|" + "---:|" * (len(MODELS) + 1)]
        notes = []
        for h in horizons:
            res = compare(v, h, block=block, min_train=min_train, wf=wf)
            sc = res["scores"]                                       # type: ignore[index]
            cells = " | ".join(f"{sc[m]['pinball']:.3f}" for m in MODELS)   # type: ignore[index]
            lines.append(f"| {h} | {int(sc['arith']['n'])} | {cells} | {res['floor_binds']:.1%} |")  # type: ignore[index]
            for m, dd in res["diff"].items():                       # type: ignore[attr-defined]
                pw = be.paired_power(dd, block=4)
                notes.append(f"h={h} {m}: {pw['mean']:+.3f} (power {pw['power']:.2f})")
        lines += ["", "vs arith: " + "; ".join(notes), ""]
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--refresh", action="store_true", help="fetch the FRED series first")
    ap.add_argument("--horizons", default="1,5,21")
    ap.add_argument("--block", type=int, default=63)
    ap.add_argument("--min-train", type=int, default=504)
    ap.add_argument("--out", default=None, help="also write the report here (markdown)")
    a = ap.parse_args(argv)
    if a.refresh:
        refresh([*VOL_INDICES.values(), *PRICES.values()], a.data)
    lines = ["# Post-GBM dynamics: measurements and walk-forward forecasts", "", *measurements(a.data), "",
             *comparison(a.data, [int(h) for h in a.horizons.split(",")], a.block, a.min_train)]
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
