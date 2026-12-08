"""Check the labeled detection dataset before spending GPU time on it.

  python check_dataset.py [--data data.yaml] [--plan capture_plan.csv]

Checks every image in images/{train,val} has a YOLO label file, every label line is
`class x_center y_center width height` with a known class id and normalized coordinates, and counts
boxes per class. Images named the way capture.py names them (<sector>-<class>-<lighting>-<distance>m-<n>.jpg)
are also counted against capture_plan.csv, so missing cells show up before training.
Exit 1 if anything is wrong. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAPTURE_NAME = re.compile(r"^(?P<sector>[a-z_]+)-(?P<cls>[a-z_]+)-(?P<light>bright|normal|dim)-(?P<dist>\d+)m-\d+$")


def read_data_yaml(path: Path) -> tuple[Path, dict[int, str]]:
    """The small subset of YAML that make_dataset.py writes: path, train, val, names."""
    root, names, in_names = None, {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("path:"):
            root = Path(line.split(":", 1)[1].strip())
        elif line.startswith("names:"):
            in_names = True
        elif in_names and re.match(r"^\s+\d+:", line):
            k, v = line.strip().split(":", 1)
            names[int(k)] = v.strip()
        elif line and not line.startswith(" "):
            in_names = False
    if root is None or not root.is_absolute():
        root = path.parent / (root or ".")
    return root, names


def check(data: Path, plan: Path | None) -> dict:
    root, names = read_data_yaml(data)
    problems, boxes, images, cells = [], Counter(), Counter(), Counter()
    for split in ("train", "val"):
        for img in sorted((root / "images" / split).glob("*")):
            if img.suffix.lower() not in IMAGE_EXT:
                continue
            images[split] += 1
            m = CAPTURE_NAME.match(img.stem)
            if m:
                cells[(m["sector"], m["cls"], m["light"], int(m["dist"]))] += 1
            label = root / "labels" / split / (img.stem + ".txt")
            if not label.exists():
                problems.append(f"{split}/{img.name}: no label file (an empty file marks a background image)")
                continue
            for n, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                try:
                    cls, *xywh = int(parts[0]), *map(float, parts[1:])
                except ValueError:
                    problems.append(f"{label.name}:{n}: not numbers")
                    continue
                if cls not in names:
                    problems.append(f"{label.name}:{n}: class id {cls} is not in data.yaml")
                elif len(xywh) != 4 or not all(0 <= v <= 1 for v in xywh) or xywh[2] <= 0 or xywh[3] <= 0:
                    problems.append(f"{label.name}:{n}: expected 4 normalized values with positive size")
                else:
                    boxes[names[cls]] += 1
    missing_cells = []
    if plan and plan.exists():
        for row in csv.DictReader(plan.open(encoding="utf-8")):
            key = (row["sector"], row["class"], row["lighting"], int(row["distance_m"]))
            if cells[key] < int(row["images"]):
                missing_cells.append((*key, cells[key], int(row["images"])))
    return {"images": dict(images), "boxes": dict(boxes), "classes_without_boxes": sorted(set(names.values()) - set(boxes)),
            "problems": problems, "plan_cells_short": missing_cells}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data.yaml")
    ap.add_argument("--plan", type=Path, default=HERE / "capture_plan.csv")
    args = ap.parse_args()
    r = check(args.data, args.plan)
    print(f"images: {r['images']}  boxes: {sum(r['boxes'].values())} across {len(r['boxes'])} classes")
    if r["classes_without_boxes"]:
        print(f"classes with no boxes yet ({len(r['classes_without_boxes'])}): {', '.join(r['classes_without_boxes'])}")
    if r["plan_cells_short"]:
        print(f"capture plan cells still short: {len(r['plan_cells_short'])}, e.g. {r['plan_cells_short'][:3]}")
    for p in r["problems"][:50]:
        print("  problem:", p)
    if r["problems"]:
        sys.exit(f"{len(r['problems'])} problems")
    if not sum(r["images"].values()):
        sys.exit("no images yet")


if __name__ == "__main__":
    main()
