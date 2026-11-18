"""Fine-tune YOLO11n on the multi-sector dataset, then export an int8 OpenVINO model for the i3-4020Y.

  pip install ultralytics openvino
  python make_dataset.py        # once, then capture and label the images in capture_plan.csv
  python train.py               # GPU strongly recommended; CPU works but takes many hours

Not run on the development PC: there are no labeled images yet.
"""
from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")
    model.train(data=str(HERE / "data.yaml"), epochs=100, imgsz=640, batch=16, project=str(HERE / "runs"),
                name="portos", patience=20)
    metrics = model.val()
    print(f"mAP50-95 {metrics.box.map:.3f}  mAP50 {metrics.box.map50:.3f}")
    path = model.export(format="openvino", int8=True, data=str(HERE / "data.yaml"), imgsz=640)
    print(f"OpenVINO int8 model for the GenMachine: {path}")
