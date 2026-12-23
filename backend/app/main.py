from __future__ import annotations

import asyncio
import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings
from app.inference import Yolov8OnnxDetector
from app.schemas import HealthResponse, ImageMeta, InferenceResponse, TimingsMs

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cloud-inference")

Image.MAX_IMAGE_PIXELS = settings.max_image_pixels
_UPLOAD_CHUNK_BYTES = 256 * 1024

detector: Optional[Yolov8OnnxDetector] = None
executor: Optional[ThreadPoolExecutor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector, executor
    executor = ThreadPoolExecutor(
        max_workers=settings.max_workers,
        thread_name_prefix="infer",
    )
    try:
        logger.info("Loading ONNX model from %s", settings.model_path)
        detector = Yolov8OnnxDetector(
            model_path=settings.model_path,
            input_size=settings.input_size,
            conf_threshold=settings.conf_threshold,
            iou_threshold=settings.iou_threshold,
            max_detections=settings.max_detections,
            intra_threads=settings.onnx_intra_threads,
        )
        logger.info("Model %s loaded (workers=%d)", settings.model_version, settings.max_workers)
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        detector = None
    yield
    executor.shutdown(wait=True)
    executor = None
    detector = None


app = FastAPI(title="Cloud Inference Lab API", version="1.0.0", lifespan=lifespan)


def _require_detector() -> Yolov8OnnxDetector:
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model is not loaded",
        )
    return detector


async def _read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(_UPLOAD_CHUNK_BYTES):
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _decode_image(payload: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as img:
            if img.format not in settings.allowed_pil_formats:
                raise ValueError(f"Unsupported image format: {img.format}")
            rgb_image = ImageOps.exif_transpose(img).convert("RGB")
            rgb_image.load()
            return rgb_image
    except Image.DecompressionBombError as exc:
        raise ValueError("Image dimensions exceed safe limits") from exc
    except UnidentifiedImageError as exc:
        raise ValueError("Uploaded file is not a valid JPEG or PNG image") from exc


def _decode_and_infer(
    payload: bytes, model: Yolov8OnnxDetector
) -> tuple[int, int, list[dict], float, float]:
    t0 = time.perf_counter()
    rgb_image = _decode_image(payload)
    t1 = time.perf_counter()
    detections = model.predict(rgb_image)
    t2 = time.perf_counter()
    return rgb_image.width, rgb_image.height, detections, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


@app.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse:
    _require_detector()
    return HealthResponse(status="ok", model_version=settings.model_version)


@app.post("/v1/infer/sync", response_model=InferenceResponse)
async def infer_sync(file: UploadFile = File(...)) -> InferenceResponse:
    t_start = time.perf_counter()
    model = _require_detector()

    content_type = (file.content_type or "").lower().split(";")[0].strip()
    if content_type not in settings.allowed_content_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{content_type}'. Allowed: JPEG, PNG",
        )

    payload = await _read_upload_limited(file, settings.max_file_size_bytes)
    if not payload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    loop = asyncio.get_running_loop()
    try:
        width, height, detections, decode_ms, infer_ms = await loop.run_in_executor(
            executor, _decode_and_infer, payload, model
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return InferenceResponse(
        model_version=settings.model_version,
        image=ImageMeta(width=width, height=height),
        timings_ms=TimingsMs(
            decode=int(round(decode_ms)),
            inference=int(round(infer_ms)),
            total=int(round(total_ms)),
        ),
        detections=detections,
    )
