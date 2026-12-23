#!/usr/bin/env python3
"""Benchmark script for Cloud Inference Lab (/v1/infer/sync).

Measures sequential latency for 3 image sizes (512px, 1024px, original)
and a concurrent burst of parallel requests using binary multipart/form-data.

Usage:
    python docs/benchmark.py --url http://127.0.0.1:8000 --image backend/test.jpg
    python docs/benchmark.py --url https://<your-cloud-domain> --runs 5 --burst 10
"""
from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image, ImageOps


def build_multipart(filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = f"----CloudLabBoundary{uuid.uuid4().hex}"
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode("utf-8")
    footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return header + data + footer, f"multipart/form-data; boundary={boundary}"


def prepare_variant(image_path: Path, size_label: str, jpeg_quality: int) -> tuple[bytes, str, int, int]:
    raw = image_path.read_bytes()
    with Image.open(io.BytesIO(raw)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        orig_w, orig_h = img.size
        if size_label == "original":
            return raw, f"original_{image_path.name}", orig_w, orig_h

        max_side = int(size_label)
        if max(orig_w, orig_h) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        return buf.getvalue(), f"resized_{max_side}.jpg", img.size[0], img.size[1]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


def send_infer(base_url: str, filename: str, image_bytes: bytes, timeout: float = 60.0) -> dict:
    body, content_type = build_multipart(filename, "image/jpeg", image_bytes)
    url = base_url.rstrip("/") + "/v1/infer/sync"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
        },
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        status = resp.status
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    payload = json.loads(raw.decode("utf-8"))
    return {
        "status": status,
        "payload_bytes": len(body),
        "rtt_ms": rtt_ms,
        "decode_ms": float(payload["timings_ms"]["decode"]),
        "inference_ms": float(payload["timings_ms"]["inference"]),
        "total_ms": float(payload["timings_ms"]["total"]),
        "width": payload["image"]["width"],
        "height": payload["image"]["height"],
        "detections": len(payload["detections"]),
    }


def summarize(size_label: str, dims: str, results: list[dict], errors: int = 0) -> dict:
    rtts = [r["rtt_ms"] for r in results]
    infers = [r["inference_ms"] for r in results]
    totals = [r["total_ms"] for r in results]
    payload_bytes = results[0]["payload_bytes"] if results else 0
    return {
        "size": f"{size_label} ({dims})",
        "payload_bytes": payload_bytes,
        "upload_rtt_ms": round(statistics.mean(rtts), 1) if rtts else 0.0,
        "inference_ms": round(statistics.mean(infers), 1) if infers else 0.0,
        "total_ms": round(statistics.mean(totals), 1) if totals else 0.0,
        "p95_ms": round(percentile(rtts, 95), 1) if rtts else 0.0,
        "runs": len(results),
        "errors": errors,
    }


def print_markdown_table(rows: list[dict]) -> None:
    print("| size | payload_bytes | upload+rtt (ms) | inference_ms | total_ms | p95 (ms) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['size']} | {row['payload_bytes']} | {row['upload_rtt_ms']:.1f} "
            f"| {row['inference_ms']:.1f} | {row['total_ms']:.1f} | {row['p95_ms']:.1f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark /v1/infer/sync")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Backend base URL")
    parser.add_argument("--image", default="backend/test.jpg", help="Source image path")
    parser.add_argument("--runs", type=int, default=5, help="Sequential runs per size")
    parser.add_argument("--burst", type=int, default=10, help="Concurrent burst request count")
    parser.add_argument("--burst-size", default="1024", choices=["512", "1024", "original"])
    parser.add_argument("--quality", type=int, default=82, help="JPEG quality for resized variants")
    parser.add_argument("--json-out", default="", help="Optional path to save raw JSON results")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise SystemExit(f"Image not found: {image_path}")

    # Check healthz first
    health_url = args.url.rstrip("/") + "/healthz"
    with urllib.request.urlopen(health_url, timeout=30) as resp:
        health = json.loads(resp.read().decode("utf-8"))
    print(f"Target: {args.url} | healthz={health}")

    # Warm-up request (excluded from table)
    warm_bytes, warm_name, _, _ = prepare_variant(image_path, "512", args.quality)
    warm_res = send_infer(args.url, warm_name, warm_bytes)
    print(f"Warm-up: rtt={warm_res['rtt_ms']:.1f} ms, total={warm_res['total_ms']:.1f} ms")

    variants: dict[str, tuple[bytes, str, int, int]] = {}
    summary_rows: list[dict] = []
    raw_results: dict[str, list[dict]] = {}

    for label in ("512", "1024", "original"):
        data, fname, w, h = prepare_variant(image_path, label, args.quality)
        variants[label] = (data, fname, w, h)
        results: list[dict] = []
        errors = 0
        for _ in range(args.runs):
            try:
                results.append(send_infer(args.url, fname, data))
            except (urllib.error.URLError, TimeoutError) as exc:
                errors += 1
                print(f"  [{label}] error: {exc}")
        display_label = f"{label}px" if label != "original" else "original"
        row = summarize(display_label, f"{w}x{h}", results, errors)
        summary_rows.append(row)
        raw_results[display_label] = results

    # Concurrent burst test
    b_data, b_fname, b_w, b_h = variants[args.burst_size]
    burst_results: list[dict] = []
    burst_errors = 0
    burst_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.burst) as pool:
        futures = [pool.submit(send_infer, args.url, b_fname, b_data) for _ in range(args.burst)]
        for fut in as_completed(futures):
            try:
                burst_results.append(fut.result())
            except (urllib.error.URLError, TimeoutError) as exc:
                burst_errors += 1
                print(f"  [burst] error: {exc}")
    burst_wall_s = time.perf_counter() - burst_start
    burst_label = f"burst×{args.burst} @ {args.burst_size}"
    burst_row = summarize(burst_label, f"{b_w}x{b_h}", burst_results, burst_errors)
    summary_rows.append(burst_row)
    raw_results["burst"] = burst_results

    print("\n### Benchmark Results\n")
    print_markdown_table(summary_rows)
    if burst_wall_s > 0:
        print(
            f"\nBurst wall time: {burst_wall_s * 1000:.1f} ms | "
            f"Throughput: {len(burst_results) / burst_wall_s:.2f} req/s | "
            f"Errors: {burst_errors}"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "url": args.url,
                    "image": str(image_path),
                    "runs": args.runs,
                    "burst": args.burst,
                    "burst_wall_ms": round(burst_wall_s * 1000.0, 1),
                    "summary": summary_rows,
                    "raw": raw_results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved raw results to {out_path}")


if __name__ == "__main__":
    main()
