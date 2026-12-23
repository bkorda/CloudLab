from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    model_path: Path = Path(
        os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "yolov8n.onnx"))
    )
    model_version: str = os.getenv("MODEL_VERSION", "yolov8n-onnx-v1")
    max_file_size_bytes: int = int(os.getenv("MAX_FILE_SIZE_MB", "10")) * 1024 * 1024
    max_image_pixels: int = int(os.getenv("MAX_IMAGE_PIXELS", "40000000"))
    input_size: int = int(os.getenv("MODEL_INPUT_SIZE", "640"))
    conf_threshold: float = float(os.getenv("CONF_THRESHOLD", "0.25"))
    iou_threshold: float = float(os.getenv("IOU_THRESHOLD", "0.45"))
    max_detections: int = int(os.getenv("MAX_DETECTIONS", "100"))
    max_workers: int = int(
        os.getenv("MAX_WORKERS", str(max(1, min(4, os.cpu_count() or 2))))
    )
    allowed_content_types: tuple[str, ...] = (
        "image/jpeg",
        "image/jpg",
        "image/png",
    )
    allowed_pil_formats: tuple[str, ...] = ("JPEG", "PNG")
    # Limit intra-op threads per ONNX session when running multiple workers
    onnx_intra_threads: int = int(os.getenv("ONNX_INTRA_THREADS", "0"))


settings = Settings()
