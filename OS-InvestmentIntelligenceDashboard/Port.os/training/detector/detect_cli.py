"""Run the trained detector on one image and print what the test suite's device mode expects.

  python detect_cli.py IMAGE [--model runs/portos/weights/best_openvino_model]

Output: [{"class": ..., "confidence": ..., "bbox": [x, y, w, h]}] in pixels, top-left origin.
Point the suite at it with:  GENM_DETECT_CMD="python <path>/detect_cli.py {img}"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(HERE / "runs" / "portos" / "weights" / "best_openvino_model"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    result = YOLO(args.model, task="detect")(args.image, conf=args.conf, verbose=False)[0]
    out = []
    for (x1, y1, x2, y2), cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                           result.boxes.conf.tolist()):
        out.append({"class": result.names[int(cls)], "confidence": round(conf, 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]})
    print(json.dumps(out))
