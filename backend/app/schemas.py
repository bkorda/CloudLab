from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_version: str


class ImageMeta(BaseModel):
    width: int
    height: int


class TimingsMs(BaseModel):
    decode: int
    inference: int
    total: int


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[int] = Field(min_length=4, max_length=4)


class InferenceResponse(BaseModel):
    model_version: str
    image: ImageMeta
    timings_ms: TimingsMs
    detections: list[Detection]
