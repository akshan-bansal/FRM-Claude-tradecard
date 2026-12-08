"""Fine-tune YOLO11n on the multi-sector dataset, then export an int8 OpenVINO model for the i3-4020Y.

  pip install ultralytics openvino
  python make_dataset.py        # once, then capture and label the images in capture_plan.csv
  python check_dataset.py       # labels match the 38 classes, every image has a label file
  python train.py               # GPU strongly recommended; CPU works but takes many hours
  python train.py --model yolo11n.yaml --epochs 1 --imgsz 64 --device cpu --no-export --data <tiny data.yaml>
                                # smoke run: no weight download, proves the training call works

Colab runbook: ../colab/portos_detector.ipynb. Not trained yet: there are no labeled photos.
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(args) -> dict:
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=str(args.project), name=args.name, patience=args.patience, plots=args.plots,
                exist_ok=True, workers=args.workers)
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, device=args.device, plots=args.plots)
    result = {"map50_95": round(float(metrics.box.map), 4), "map50": round(float(metrics.box.map50), 4),
              "weights": str(Path(model.trainer.best))}
    print(f"mAP50-95 {result['map50_95']:.3f}  mAP50 {result['map50']:.3f}  best weights {result['weights']}")
    if not args.no_export:
        path = model.export(format="openvino", int8=True, data=str(args.data), imgsz=args.imgsz)
        result["openvino"] = str(path)
        print(f"OpenVINO int8 model for the GenMachine: {path}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data.yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained weights, or a .yaml to start from scratch")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="0 for the first GPU, cpu, or leave unset to pick")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--project", type=Path, default=HERE / "runs")
    ap.add_argument("--name", default="portos")
    ap.add_argument("--plots", action="store_true", help="write training plots (needs a font download)")
    ap.add_argument("--no-export", action="store_true", help="skip the OpenVINO int8 export")
    run(ap.parse_args())
