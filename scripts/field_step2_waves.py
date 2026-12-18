"""Field models, Step 2: run the frozen Laplacian-waves pre-registration ONCE on the equities panel.

Research only. Nothing here places, sizes or gates an order. Reads the panel on disk, writes a markdown
report and the raw numbers to reports/field_models/step2_<date>/, never to state/, and refuses to write
over a report that already exists: the test bars are looked at once.

    python scripts/field_step2_waves.py

The values and definitions are frozen in docs/FIELD_STEP2_WAVES_PREREG.md. Changing any constant below
is a new pre-registration on fresh data, not a re-run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from trading_live_claude.analysis.graph_diffusion import EvalRow
from trading_live_claude.analysis.laplacian_waves import WaveReport, evaluate_waves, mode_energy

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "reports" / "rmt_lstm_equities_2026-09-21" / "panel.parquet"
PREREG = ROOT / "docs" / "FIELD_STEP2_WAVES_PREREG.md"
CODE = ROOT / "src" / "trading_live_claude" / "analysis" / "laplacian_waves.py"

# Frozen 2026-12-18 (docs/FIELD_STEP2_WAVES_PREREG.md). Do not edit.
N_BARS, N_ASSETS = 1460, 37
SPLIT = 875                          # training return rows 0..874, test 875..1458
PRIMARY, SECONDARY = "raw", "denoised"
REMOVE, FLOOR, BLOCK, N_BOOT, SEED = 1, 0.0, 10, 2000, 0
FREE_MARGIN = -0.01                  # wave minus free AR(2): lower end must sit above this


def sha256_lf(path: Path) -> str:
    """SHA-256 of the file with carriage returns stripped, so any checkout hashes the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r", b"")).hexdigest()


def load_returns() -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = pd.read_parquet(PANEL)["close"]
    if closes.shape != (N_BARS, N_ASSETS):
        raise SystemExit(f"panel is {closes.shape}, the frozen definition says {(N_BARS, N_ASSETS)}")
    if closes.isna().any().any() or (closes <= 0).any().any():
        raise SystemExit("panel has missing or non-positive closes; the frozen definition assumes none")
    return closes, np.log(closes).diff().iloc[1:]


def verdict(rep: WaveReport) -> dict[str, object]:
    rows = {r.name: r for r in rep.rows}
    paired = {r.name: r for r in rep.paired}
    checks = {
        "1 wave IC interval above zero": rows["wave"].ic_lo > 0,
        "2 wave minus own_lag interval above zero": paired["wave minus own_lag"].ic_lo > 0,
        "3 dispersion interval above zero": bool(rep.dispersion.lo > 0),
        "4 wave minus free_ar2 lower end above -0.01": paired["wave minus free_ar2"].ic_lo > FREE_MARGIN,
    }
    return {"pass": all(checks.values()), "checks": checks}


def _row(r: EvalRow) -> str:
    return f"| {r.name} | {r.mean_ic:+.4f} | [{r.ic_lo:+.4f}, {r.ic_hi:+.4f}] | {r.n_bars} |"


def _section(title: str, rep: WaveReport, returns: pd.DataFrame) -> list[str]:
    f = rep.fit
    cross = f"{f.crossover_lambda:.3f}" if f.crossover_lambda is not None else "none (no mode reverses)"
    e_tr = mode_energy(f, returns.iloc[:SPLIT])
    e_te = mode_energy(f, returns.iloc[SPLIT:])
    d = rep.dispersion
    out = [
        f"## {title}", "",
        f"Graph: `{f.source}`, {f.removed} mode removed, floor {f.floor}. Laplacian symmetric {f.check.symmetric}, "
        f"PSD {f.check.psd}, {f.check.components} connected component(s), eigenvalues "
        f"{f.check.min_eigenvalue:.3f} to {f.check.max_eigenvalue:.3f}; "
        f"{int((f.weights > 0).sum() // 2)} of {len(f.symbols) * (len(f.symbols) - 1) // 2} pairs linked.", "",
        f"Fit: c = {f.c:.4f} (cap {'reached' if f.at_cap else 'not reached'}), r = {f.r:.4f}, crossover "
        f"eigenvalue {cross}. Noise modes: {rep.noise_modes} of {len(f.symbols)}. Coupling ||J||_2 = "
        f"{rep.coupling_norm:.3f} ({'contractive' if rep.coupling_contractive else 'NOT contractive, refused'}).", "",
        "| Forecast | Mean IC | 95% interval | Bars |", "|---|---|---|---|",
        *[_row(r) for r in rep.rows], "",
        "| Paired difference | Mean | 95% interval | Bars |", "|---|---|---|---|",
        *[_row(r) for r in rep.paired], "",
        f"Dispersion Spearman: {d.value:+.4f} [{d.lo:+.4f}, {d.hi:+.4f}] over {d.n} test pairs.", "",
        f"Mode energy, mean share: low band train {e_tr['low_share'].mean():.3f}, test "
        f"{e_te['low_share'].mean():.3f}; high band train {e_tr['high_share'].mean():.3f}, test "
        f"{e_te['high_share'].mean():.3f}.", "",
        "Interference (product coefficient, descriptive): " + ("; ".join(
            f"{e.name} {e.value:+.4f} [{e.lo:+.4f}, {e.hi:+.4f}]" for e in rep.interference) or "graph not split"), "",
        "| Mode | Eigenvalue | Wave freq | Free freq | Noise | Wave lag-1 pred | Test lag-1 |", "|---|---|---|---|---|---|---|",
    ]
    p1, p2 = f.wave_phi()
    pred = p1 / (1.0 - p2)
    for k, (lam, w, ff, nz) in enumerate(zip(f.eigenvalues, f.omega, f.free_frequencies(), f.noise, strict=True)):
        free = "—" if nz else f"{ff:.3f}"
        out.append(f"| {k} | {lam:.3f} | {w:.3f} | {free} | {'yes' if nz else 'no'} | {pred[k]:+.3f} | "
                   f"{rep.realised_lag1[k]:+.3f} |")
    return [*out, ""]


def _json(rep: WaveReport) -> dict[str, object]:
    f = rep.fit
    return {
        "c": f.c, "r": f.r, "at_cap": f.at_cap, "crossover_lambda": f.crossover_lambda,
        "eigenvalues": f.eigenvalues.tolist(), "free_frequencies": f.free_frequencies(),
        "noise": f.noise.tolist(), "realised_lag1": rep.realised_lag1.tolist(),
        "rows": [r.__dict__ for r in rep.rows], "paired": [r.__dict__ for r in rep.paired],
        "dispersion": rep.dispersion.__dict__, "interference": [e.__dict__ for e in rep.interference],
        "coupling_norm": rep.coupling_norm, "noise_modes": rep.noise_modes,
        "components": f.check.components, "n_train": rep.n_train, "n_test": rep.n_test,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    args = ap.parse_args(argv)
    if "(FROZEN" not in PREREG.read_text(encoding="utf-8").splitlines()[0]:
        raise SystemExit(f"{PREREG.name} is not marked FROZEN: freeze it before the look")
    out = ROOT / "reports" / "field_models" / f"step2_{args.date}"
    if (out / "report.md").exists():
        raise SystemExit(f"{out / 'report.md'} exists: the frozen test runs once")
    hashes = {p.relative_to(ROOT).as_posix(): sha256_lf(p) for p in (PREREG, CODE, Path(__file__).resolve())}
    closes, returns = load_returns()
    zeros = int((returns == 0).sum().sum())
    primary = evaluate_waves(returns, SPLIT, source=PRIMARY, remove=REMOVE, floor=FLOOR, block=BLOCK,
                             n_boot=N_BOOT, seed=SEED)
    secondary = evaluate_waves(returns, SPLIT, source=SECONDARY, remove=REMOVE, floor=FLOOR, block=BLOCK,
                               n_boot=N_BOOT, seed=SEED)
    v = verdict(primary)
    idx = returns.index
    lines = [
        f"# Field models, Step 2: Laplacian waves, run {args.date}", "",
        "Frozen in `docs/FIELD_STEP2_WAVES_PREREG.md` and run once. Research only: nothing here feeds a gate, "
        "a sizer or an order.", "",
        f"**Verdict: {'PASS' if v['pass'] else 'FAIL'}** (primary graph only).", "",
        *[f"- {'met' if ok else 'not met'}: {name}" for name, ok in v["checks"].items()],  # type: ignore[attr-defined]
        "",
        f"Data: {closes.shape[1]} assets, {len(closes)} closes {closes.index[0].date()} to {closes.index[-1].date()}; "
        f"train returns {idx[0].date()} to {idx[SPLIT - 1].date()} ({SPLIT}), test {idx[SPLIT].date()} to "
        f"{idx[-1].date()} ({len(idx) - SPLIT}). Zero-return cells (repeated closes): {zeros}.", "",
        *_section("Primary: raw graph, market mode removed", primary, returns),
        *_section("Secondary (context, no pass bar): denoised graph, market mode removed", secondary, returns),
        "## Hashes at run start (SHA-256, carriage returns stripped)", "",
        *[f"- `{k}`: `{h}`" for k, h in hashes.items()], "",
    ]
    out.mkdir(parents=True, exist_ok=False)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(
        {"verdict": v, "hashes": hashes, "zero_returns": zeros, "primary": _json(primary),
         "secondary": _json(secondary)}, indent=2, default=float), encoding="utf-8")
    print(f"{'PASS' if v['pass'] else 'FAIL'}: wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
