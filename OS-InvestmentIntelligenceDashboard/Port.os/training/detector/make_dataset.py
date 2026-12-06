"""Set up the multi-sector detection dataset: class list, YOLO data.yaml, folders and a capture plan.

  python make_dataset.py

Labels go in YOLO format (one .txt per image: `class x_center y_center width height`, normalized),
for example from CVAT or Label Studio exports. Capture conditions mirror the test suite's
realm-2 grid (lighting x distance) so the trained model is judged on what it was built for.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sectors import SECTORS, detector_classes  # noqa: E402

LIGHTING = ["bright", "normal", "dim"]
DISTANCES_M = [1, 3, 6, 10]
IMAGES_PER_CELL = 8          # per sector x class x lighting x distance


def main() -> None:
    classes = detector_classes()
    root = HERE / "dataset"
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    (HERE / "data.yaml").write_text(f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n",
                                    encoding="utf-8")
    rows = [(key, cls, light, dist, IMAGES_PER_CELL)
            for key, sector in SECTORS.items() for cls in sector["objects"]
            for light in LIGHTING for dist in DISTANCES_M]
    with (HERE / "capture_plan.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sector", "class", "lighting", "distance_m", "images"])
        writer.writerows(rows)
    print(f"{len(classes)} classes across {len(SECTORS)} sectors. Wrote data.yaml, dataset/ folders and "
          f"capture_plan.csv ({sum(r[-1] for r in rows):,} images to capture and label).")


if __name__ == "__main__":
    main()
