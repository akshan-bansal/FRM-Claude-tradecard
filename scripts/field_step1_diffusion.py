"""Field models, Step 1: run the frozen graph-diffusion pre-registration ONCE on the crypto panel.

Research only. Nothing here places, sizes or gates an order. Reads the panel on disk, writes a markdown
report and the raw numbers to reports/field_models/step1_<date>/, never to state/, and refuses to write
over a report that already exists: the test bars are looked at once.

    python scripts/field_step1_diffusion.py

The values and definitions are frozen in docs/FIELD_STEP1_DIFFUSION_PREREG.md. Changing any constant
below is a new pre-registration on fresh data, not a re-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trading_live_claude.analysis.graph_diffusion import (
    DiffusionReport,
    EvalRow,
    evaluate_diffusion,
    fit_diffusion,
)

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "reports" / "rmt_lstm_crypto_2026-09-21" / "panel.parquet"
PREREG = ROOT / "docs" / "FIELD_STEP1_DIFFUSION_PREREG.md"
CODE = ROOT / "src" / "trading_live_claude" / "analysis" / "graph_diffusion.py"

# Frozen 2026-12-17 (docs/FIELD_STEP1_DIFFUSION_PREREG.md). Do not edit.
N_BARS, N_ASSETS = 720, 19
SPLIT_BAR = 432                      # test is bars 432..719
T_GRID = (1.0, 0.5, 2.0, 4.0)        # primary first
PRIMARY_T = 1.0
BLOCK, N_BOOT, SEED, FLOOR = 10, 2000, 0, 0.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = pd.read_parquet(PANEL)
    closes = panel["close"]
    if closes.shape != (N_BARS, N_ASSETS):
        raise SystemExit(f"panel is {closes.shape}, the frozen definition says {(N_BARS, N_ASSETS)}")
    if closes.isna().any().any() or (closes <= 0).any().any():
        raise SystemExit("panel has missing or non-positive closes; the frozen definition assumes none")
    returns = np.log(closes).diff().iloc[1:]
    return closes, returns


def verdict(rep: DiffusionReport) -> dict[str, object]:
    rows = {r.name: r for r in rep.rows}
    paired = {r.name: r for r in rep.paired}
    t = f"{PRIMARY_T:g}"
    checks = {
        "beats lag1_operator": paired[f"t={t} minus lag1_operator"],
        "beats own_lag (t=0)": paired[f"t={t} minus own_lag (t=0)"],
        "IC above zero": rows[f"diffusion t={t}"],
    }
    out = {name: {"mean": r.mean_ic, "lo": r.ic_lo, "hi": r.ic_hi, "pass": bool(r.ic_lo > 0)}
           for name, r in checks.items()}
    return {"checks": out, "pass": all(c["pass"] for c in out.values())}


def _row(r: EvalRow) -> str:
    above = "yes" if r.ic_lo > 0 else ("below" if r.ic_hi < 0 else "no")
    return f"| {r.name} | {r.mean_ic:+.4f} | [{r.ic_lo:+.4f}, {r.ic_hi:+.4f}] | {above} | {r.n_bars} |"


def _table(rows: tuple[EvalRow, ...]) -> list[str]:
    head = ["| Row | Mean IC | 95% interval | Whole interval above 0 | Bars |", "|---|---|---|---|---|"]
    return head + [_row(r) for r in rows]


def render(stamp: str, closes: pd.DataFrame, primary: DiffusionReport, secondary: DiffusionReport,
           v: dict[str, object], half_lives: dict[str, float | None], density: float,
           hashes: dict[str, str]) -> str:
    years = (closes.index[-1] - closes.index[0]).days / 365.25
    checks = v["checks"]
    assert isinstance(checks, dict)
    word = "PASS" if v["pass"] else "FAIL"
    lines = [
        f"# Field models, Step 1: graph diffusion. Result: **{word}**",
        "",
        f"Run {stamp}, once, under the pre-registration frozen 2026-12-17 "
        "(`docs/FIELD_STEP1_DIFFUSION_PREREG.md`). Research only: nothing here feeds a gate, a sizer or an "
        "order, whatever the result.",
        "",
        "## Verdict (primary: denoised graph, t = 1)",
        "",
        "| Check | Mean | 95% interval | Passes |",
        "|---|---|---|---|",
    ]
    for name, c in checks.items():
        lines.append(f"| {name} | {c['mean']:+.4f} | [{c['lo']:+.4f}, {c['hi']:+.4f}] | "
                     f"{'yes' if c['pass'] else 'no'} |")
    lines += [
        "",
        f"All three must pass. Result: **{word}**." + (
            "" if v["pass"] else " Recorded as a fail. The constants are not re-tuned on these bars; a "
            "secondary t or the raw graph doing better is a lead for a new pre-registration on fresh data, "
            "not a pass."),
        "",
        f"**Overfitting risk: the window is {years:.2f} years (< 2).** One split, 287 scored pairs; read the "
        "intervals with that in mind.",
        "",
        "## Data",
        "",
        f"- Panel: `{PANEL.relative_to(ROOT).as_posix()}`, {len(closes)} daily bars, "
        f"{closes.index[0]:%Y-%m-%d} to {closes.index[-1]:%Y-%m-%d}, {closes.shape[1]} assets.",
        f"- Training: bars 1..{SPLIT_BAR - 1} ({primary.n_train} returns). "
        f"Test: bars {SPLIT_BAR}..{len(closes) - 1} ({primary.n_test} returns, from "
        f"{closes.index[SPLIT_BAR]:%Y-%m-%d}).",
        f"- Graph (denoised, training only): {primary.check.components} connected component(s), "
        f"symmetric {primary.check.symmetric}, PSD {primary.check.psd}, spectrum "
        f"[{primary.check.min_eigenvalue:.3f}, {primary.check.max_eigenvalue:.3f}], "
        f"{density:.0%} of asset pairs linked.",
        "",
        "## Primary: denoised graph, every row",
        "",
        f"`n_trials = {primary.n_trials}`: four t were looked at; only t = 1 decides.",
        "",
        *_table(primary.rows),
        "",
        "Paired differences (diffusion minus baseline, per bar):",
        "",
        *_table(primary.paired),
        "",
        "## Secondary: raw correlation graph (context, decides nothing)",
        "",
        *_table(secondary.rows),
        "",
        *_table(secondary.paired),
        "",
        "## Spread half-life per asset (descriptive, training graph, no pass bar)",
        "",
        "Diffusion time at which a unit shock keeps half its size at its own node.",
        "",
        "| Asset | Half-life (t) |",
        "|---|---|",
        *[f"| {s} | {'none' if h is None else f'{h:.3f}'} |" for s, h in half_lives.items()],
        "",
        "## Provenance",
        "",
        "SHA-256 when the run started (the pre-registration could not be committed first: the repo was "
        "mid-merge):",
        "",
        *[f"- `{k}`: `{h}`" for k, h in hashes.items()],
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    args = ap.parse_args(argv)
    out = ROOT / "reports" / "field_models" / f"step1_{args.date}"
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists: the frozen test runs once")
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in (PREREG, CODE, Path(__file__).resolve())}
    closes, returns = load_returns()
    split = SPLIT_BAR - 1                                 # returns row of bar SPLIT_BAR
    kw = dict(t_grid=T_GRID, floor=FLOOR, block=BLOCK, n_boot=N_BOOT, seed=SEED)
    primary = evaluate_diffusion(returns, split, source="denoised", **kw)  # type: ignore[arg-type]
    secondary = evaluate_diffusion(returns, split, source="raw", **kw)     # type: ignore[arg-type]
    v = verdict(primary)
    fit = fit_diffusion(returns.iloc[:split], source="denoised", floor=FLOOR)
    n = len(fit.symbols)
    density = float((fit.weights > 0).sum()) / (n * (n - 1))
    half_lives = {s: fit.spread_half_life(s) for s in fit.symbols}
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.md").write_text(render(stamp, closes, primary, secondary, v, half_lives, density, hashes),
                                   encoding="utf-8")
    raw = {"verdict": v, "hashes": hashes, "primary": asdict(primary), "secondary": asdict(secondary),
           "half_lives": half_lives, "graph_density": density}
    (out / "results.json").write_text(json.dumps(raw, indent=2, default=float), encoding="utf-8")
    print(f"{'PASS' if v['pass'] else 'FAIL'}: report at {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
