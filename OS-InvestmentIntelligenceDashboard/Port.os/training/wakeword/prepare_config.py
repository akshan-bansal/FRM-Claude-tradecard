"""Resolve hey_gen.yml for an actual training run: absolute paths, and only the noise that exists.

  python prepare_config.py --root /content/oww          # writes <root>/hey_gen.resolved.yml

openWakeWord's trainer fails on a background folder that is missing or empty. The sector folders
(noise/<sector>/, from noise_plan.py) fill up as recordings are made, so this keeps the ones that hold
WAV files, drops the rest with their duplication rates, and reports how much noise each sector has.
With no sector noise at all the model still trains, on the generic background audio only.
Needs PyYAML (preinstalled on Colab).
"""
from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
PATH_KEYS = ("piper_sample_generator_path", "output_dir", "false_positive_validation_data_path")


def wav_minutes(folder: Path) -> float:
    total = 0.0
    for path in folder.rglob("*.wav"):
        try:
            with wave.open(str(path)) as w:
                total += w.getnframes() / w.getframerate()
        except (wave.Error, EOFError, OSError):
            print(f"  skipping unreadable {path}", file=sys.stderr)
    return total / 60


def resolve(cfg: dict, root: Path, noise_root: Path) -> tuple[dict, dict]:
    out = dict(cfg)
    for key in PATH_KEYS:
        if key in out:
            out[key] = str((root / out[key]).resolve())
    out["rir_paths"] = [str((root / p).resolve()) for p in cfg.get("rir_paths", [])]
    out["feature_data_files"] = {k: str((root / v).resolve()) for k, v in cfg.get("feature_data_files", {}).items()}

    paths, rates, report = [], [], {"sector": {}, "generic": {}}
    for rel, rate in zip(cfg["background_paths"], cfg["background_paths_duplication_rate"]):
        is_sector = Path(rel).parent.name == "noise"
        folder = (noise_root / Path(rel).name) if is_sector else (root / rel)
        minutes = wav_minutes(folder) if folder.is_dir() else 0.0
        report["sector" if is_sector else "generic"][Path(rel).name] = round(minutes, 1)
        if minutes > 0:
            paths.append(str(folder.resolve()))
            rates.append(rate)
    out["background_paths"], out["background_paths_duplication_rate"] = paths, rates
    return out, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="working folder of the training run")
    ap.add_argument("--noise", type=Path, default=HERE / "noise", help="folder with one subfolder per sector")
    ap.add_argument("--config", type=Path, default=HERE / "hey_gen.yml")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    resolved, report = resolve(cfg, args.root, args.noise)
    for kind in ("generic", "sector"):
        for name, minutes in report[kind].items():
            print(f"  {kind:7s} {name:20s} {minutes:7.1f} min{'' if minutes else '   (missing: skipped)'}")
    if not resolved["background_paths"]:
        sys.exit("No background audio found at all: download the generic set first (see the notebook).")
    sector = sum(report["sector"].values())
    target = args.root / "hey_gen.resolved.yml"
    target.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    print(f"Wrote {target}: {len(resolved['background_paths'])} background folders, {sector:.0f} min of sector noise "
          f"(the plan asks for {40 * 30} min).")


if __name__ == "__main__":
    main()
