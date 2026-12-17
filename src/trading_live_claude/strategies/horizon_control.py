"""Long-horizon derivatives control: do the slow and the fast derivative reads agree?

Research only: nothing on the order path imports this, and it never places or sizes an order. It reads
the cubic-OLS derivative features of ``strategies.examples.ols_cubic`` at several window lengths and
turns their agreement into one number per bar, ``risk_scale`` in [0, 1], that a strategy or a human may
read beside the Router's own gates. It cannot loosen one: every gate still applies to whatever it says.

Per horizon (window length ``w``), on log price, as of the bar and never later:
  * ``d1``, ``d2``, ``d3``: slope, curvature and jerk of the cubic fit at the bar;
  * projected slope ``d1 + d2 h + d3 h^2 / 2`` ``h = max(1, w // 10)`` bars on, the slope's own Taylor
    series, so a trend that is decaying shows before the slope itself changes sign.

The longest horizon is the control. The shorter ones can only restrain it.
  * gate: the longest horizon's projected slope is above 0, else ``risk_scale`` is 0.
  * x 0.5 for each of the other horizons whose projected slope is at or below 0 (the fast read disagrees).
  * x 0.5 when the longest horizon's curvature is negative (the slow trend is decelerating).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .examples.ols_cubic import rolling_cubic

DEFAULT_HORIZONS = (20, 60, 120)


def _projected(f: pd.DataFrame, bars: int) -> pd.Series:
    h = float(bars)
    return f["d1"] + f["d2"] * h + f["d3"] * h * h / 2.0


def horizon_control(close: pd.Series, horizons: tuple[int, ...] = DEFAULT_HORIZONS) -> pd.DataFrame:
    """Per-horizon derivatives, the gate and ``risk_scale``. Bars before the longest window are NaN."""
    if len(horizons) < 2 or list(horizons) != sorted(set(horizons)):
        raise ValueError("horizons must be two or more distinct window lengths, ascending")
    if (close <= 0).any():
        raise ValueError("close must be positive: the fit is on log price")
    logp = np.log(close.astype(float))
    out = pd.DataFrame(index=close.index)
    projected: dict[int, pd.Series] = {}
    curvature = None
    for w in horizons:
        f = rolling_cubic(logp, w)
        projected[w] = _projected(f, max(1, w // 10))
        for col in ("d1", "d2", "d3"):
            out[f"{col}_{w}"] = f[col]
        out[f"proj_{w}"] = projected[w]
        curvature = f["d2"]
    longest = horizons[-1]
    ready = projected[longest].notna()
    gate = (projected[longest] > 0) & ready
    scale = gate.astype(float)
    for w in horizons[:-1]:
        scale = scale * np.where(projected[w] <= 0, 0.5, 1.0)
    assert curvature is not None
    scale = scale * np.where(curvature < 0, 0.5, 1.0)
    out["gate"] = gate.astype(int)
    out["risk_scale"] = pd.Series(scale, index=close.index).where(ready)
    return out


def _synthetic(seed: int = 3) -> pd.Series:
    rng = np.random.default_rng(seed)
    path = np.concatenate([np.linspace(100, 160, 250), np.linspace(160, 140, 60), np.linspace(140, 175, 90),
                           np.linspace(175, 120, 200)])
    return pd.Series(path * np.exp(rng.normal(0, 0.004, len(path))))


def selftest() -> bool:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str) -> None:
        print(f'[{"ok" if ok else "FAIL"}] {name}: {detail}')
        if not ok:
            failures.append(name)

    close = _synthetic()
    full = horizon_control(close)
    worst = 0.0
    for cut in (200, 330, 450):
        part = horizon_control(close.iloc[:cut])
        both = part["risk_scale"].notna()
        worst = max(worst, float(np.max(np.abs(part["risk_scale"][both] - full["risk_scale"].iloc[:cut][both]))))
    check("a bar never sees later bars", worst == 0.0, f"truncated vs full risk_scale max difference {worst:.1e}")
    first = full["risk_scale"].dropna()
    check("scale stays in [0, 1]", bool(first.between(0, 1).all()), f"values {sorted(set(first.round(3)))}")
    up, down = full["risk_scale"].iloc[200], full["risk_scale"].iloc[-1]
    check("steady uptrend runs full, a long downtrend is gated off", up >= 0.5 and down == 0.0,
          f"bar 200 {up:.2f}, last bar {down:.2f}")
    print(f'\n{"All checks passed." if not failures else "FAILED: " + ", ".join(failures)}')
    return not failures


def demo() -> None:
    print("SYNTHETIC series: rise, pullback, rally, long decline; no market data")
    out = horizon_control(_synthetic())
    print("bar  gate  risk_scale  proj_20     proj_60     proj_120")
    for t in range(119, len(out), 30):
        r = out.iloc[t]
        print(f"{t:3d}  {int(r['gate']):4d}  {r['risk_scale']:10.2f}  {r['proj_20']:+.5f}  {r['proj_60']:+.5f}  {r['proj_120']:+.5f}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--demo", action="store_true", help="run on a synthetic series")
    args = ap.parse_args(argv)
    if args.selftest:
        return 0 if selftest() else 1
    if args.demo:
        demo()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
