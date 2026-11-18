"""Zip what one GPU runbook needs, to upload to Colab or Kaggle. Nothing here leaves the PC by itself.

  python colab/pack.py llm          # -> colab/out/portos-llm.zip
  python colab/pack.py wakeword     # -> colab/out/portos-wakeword.zip (includes any noise/ recordings)
  python colab/pack.py detector     # -> colab/out/portos-detector.zip (code only)
  python colab/pack.py detector --with-dataset   # also detector/dataset/ (the labeled photos)

Paths inside the zip mirror the repository from training/ down, so the notebooks run the same commands.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1]
OUT = TRAINING / "colab" / "out"

KITS = {
    "llm": ["sectors.py", "classifiers/data.py", "classifiers/data/claude/alerts-*.jsonl", "llm/build_dataset.py",
            "llm/train_lora.py", "llm/requirements.txt", "llm/Modelfile"],
    "wakeword": ["sectors.py", "wakeword/hey_gen.yml", "wakeword/prepare_config.py", "wakeword/wake_cli.py",
                 "wakeword/noise_plan.py", "wakeword/noise_plan.csv", "wakeword/noise/**/*.wav"],
    "detector": ["sectors.py", "detector/make_dataset.py", "detector/check_dataset.py", "detector/train.py",
                 "detector/detect_cli.py", "detector/capture_plan.csv"],
}
DATASET = ["detector/dataset/images/**/*", "detector/dataset/labels/**/*"]


def files_for(kit: str, with_dataset: bool = False) -> list[Path]:
    patterns = KITS[kit] + (DATASET if with_dataset and kit == "detector" else [])
    found = sorted({p for pat in patterns for p in TRAINING.glob(pat) if p.is_file()})
    missing = [pat for pat in KITS[kit] if "*" not in pat and not (TRAINING / pat).exists()]
    if missing:
        raise SystemExit(f"missing from the repository: {missing}")
    return found


def pack(kit: str, with_dataset: bool = False, out_dir: Path = OUT) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"portos-{kit}.zip"
    files = files_for(kit, with_dataset)
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, "training/" + path.relative_to(TRAINING).as_posix())
    size = target.stat().st_size
    print(f"{target}: {len(files)} files, " + (f"{size / 1e6:.1f} MB" if size >= 1e6 else f"{size / 1e3:.0f} KB"))
    return target


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kit", choices=sorted(KITS))
    ap.add_argument("--with-dataset", action="store_true")
    a = ap.parse_args()
    pack(a.kit, a.with_dataset)
