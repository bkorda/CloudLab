from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


def _letterbox(
    image: Image.Image, target_size: int
) -> tuple[np.ndarray, float, float, float]:
    """Resize RGB PIL image with aspect ratio preserved and gray padding."""
    orig_w, orig_h = image.size
    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (114, 114, 114))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
    return np.ascontiguousarray(tensor), scale, float(pad_x), float(pad_y)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Pure NumPy non-maximum suppression returning kept indices."""
    if len(boxes) == 0:
        return []

    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        if rest.size == 0:
            break

        inter_w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]))
        inter_h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]))
        inter = inter_w * inter_h
        denom = areas[i] + areas[rest] - inter
        iou = np.where(denom > 0.0, inter / denom, 0.0)
        order = rest[iou <= iou_threshold]

    return keep


class Yolov8OnnxDetector:
    """Thread-safe CPU object detector backed by ONNX Runtime."""

    def __init__(
        self,
        model_path: Path,
        input_size: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        intra_threads: int = 0,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_threads > 0:
            sess_opts.intra_op_num_threads = intra_threads

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections

    def predict(self, image: Image.Image) -> list[dict]:
        orig_w, orig_h = image.size
        tensor, scale, pad_x, pad_y = _letterbox(image, self.input_size)
        raw = self.session.run(None, {self.input_name: tensor})[0]
        return self._postprocess(raw, orig_w, orig_h, scale, pad_x, pad_y)

    def _postprocess(
        self,
        raw: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_x: float,
        pad_y: float,
    ) -> list[dict]:
        preds = raw[0] if raw.ndim == 3 else raw
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # (84, 8400) -> (8400, 84)
        if preds.shape[1] < 5:
            return []

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return []

        cx, cy, w, h = preds[mask, :4].T
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        boxes = np.stack(
            [
                np.clip((cx - w / 2.0 - pad_x) / scale, 0.0, float(orig_w)),
                np.clip((cy - h / 2.0 - pad_y) / scale, 0.0, float(orig_h)),
                np.clip((cx + w / 2.0 - pad_x) / scale, 0.0, float(orig_w)),
                np.clip((cy + h / 2.0 - pad_y) / scale, 0.0, float(orig_h)),
            ],
            axis=1,
        )

        # Class-aware NMS via coordinate offset trick
        offsets = (class_ids.astype(np.float32) * max(orig_w, orig_h, 1) * 2.0)[:, None]
        kept = _nms(boxes + offsets, confidences, self.iou_threshold)[: self.max_detections]

        detections: list[dict] = []
        for idx in kept:
            bx1, by1, bx2, by2 = boxes[idx]
            if bx2 <= bx1 or by2 <= by1:
                continue
            cid = int(class_ids[idx])
            detections.append(
                {
                    "label": COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else f"class_{cid}",
                    "confidence": round(float(confidences[idx]), 4),
                    "bbox": [int(round(bx1)), int(round(by1)), int(round(bx2)), int(round(by2))],
                }
            )
        return detections
