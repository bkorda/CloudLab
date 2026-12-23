"""Export YOLOv8n weights to ONNX format for CPU inference.

Run separately (outside the slim runtime container) when regenerating the model:
    pip install ultralytics onnx
    python backend/scripts/export_model.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "models" / "yolov8n.onnx"


def main() -> None:
    from ultralytics import YOLO

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.pt")
    exported = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=False))
    if exported.resolve() != OUTPUT_PATH.resolve():
        shutil.move(str(exported), str(OUTPUT_PATH))
    print(f"Saved ONNX model to {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
