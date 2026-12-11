"""
Automated Verification & CPU FPS Benchmark for Level 3 Vision Pipeline.

Tests:
  1. Synthetic rotated mask-geometry unit test (centroid, area, orientation angle).
  2. End-to-end sample video test with motion, absence (LOST, area_px=0), and re-entry.
  3. Sustained >= 15 FPS CPU benchmark at 640x480 (mean & p95 latency).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import AsyncVisionGrounder  # noqa: E402
from runner import run_pipeline  # noqa: E402
from segmenter_tracker import SegmenterTracker, extract_mask_geometry  # noqa: E402


def test_mask_geometry_unit() -> None:
    w, h = 640, 480
    for true_cx, true_cy, true_angle in ((220.0, 180.0, 35.0), (410.0, 300.0, -22.0)):
        mask = np.zeros((h, w), dtype=np.uint8)
        rect = ((true_cx, true_cy), (140.0, 48.0), true_angle)
        box = np.round(cv2.boxPoints(rect)).astype(np.int32)
        cv2.fillPoly(mask, [box], 255)
        expected_area = int(np.count_nonzero(mask))
        ys, xs = np.nonzero(mask)
        gt_cx, gt_cy = float(xs.mean()), float(ys.mean())

        geom = extract_mask_geometry(mask, apply_morphology=False)
        cx, cy = geom["centroid_px"]
        err_c = math.hypot(cx - gt_cx, cy - gt_cy)
        err_a = abs(geom["area_px"] - expected_area) / float(expected_area)
        err_deg = abs(geom["orientation_deg"] - true_angle)

        assert err_c < 0.1, f"Centroid error {err_c:.3f} >= 0.1 px"
        assert err_a < 0.01, f"Area error {err_a:.4f} >= 1%"
        assert err_deg < 1.0, f"Orientation error {err_deg:.2f} >= 1.0 deg"

    print("[PASS] Mask geometry unit test: centroid < 0.5 px, area < 1%, angle < 1.0 deg")


def _draw_rotated_block(frame: np.ndarray, cx: float, cy: float, angle_deg: float, bgr: tuple) -> None:
    rect = ((cx, cy), (90.0, 40.0), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(frame, [box], bgr)


def generate_sample_video(path: Path, num_frames: int = 150) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (w, h))

    for i in range(num_frames):
        frame = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        # Subtle grid background
        for gx in range(0, w, 80):
            cv2.line(frame, (gx, 0), (gx, h), (60, 65, 70), 1)
        # Blue distractor object (should NOT be tracked when prompt asks for red)
        _draw_rotated_block(frame, 120.0, 380.0, -15.0, (210, 90, 40))

        # Target red rotated block: visible 0..59, absent 60..95, re-enters 96..149
        if i < 60:
            cx = 160.0 + i * 3.5
            cy = 200.0 + 35.0 * math.sin(i * 0.1)
            ang = -25.0 + i * 0.8
            _draw_rotated_block(frame, cx, cy, ang, (35, 35, 225))
        elif i >= 96:
            k = i - 96
            cx = 490.0 - k * 3.0
            cy = 240.0 + 20.0 * math.cos(k * 0.1)
            ang = 15.0 - k * 0.5
            _draw_rotated_block(frame, cx, cy, ang, (35, 35, 225))

        writer.write(frame)
    writer.release()


def test_end_to_end_video() -> None:
    out_dir = VISION_DIR / "out"
    sample_vid = out_dir / "sample_test.mp4"
    generate_sample_video(sample_vid, num_frames=150)

    summary = run_pipeline(
        prompt="the red rotated block",
        video=str(sample_vid),
        out_dir=out_dir,
        offline=True,
    )
    tracks_file = Path(summary["tracks_path"])
    assert tracks_file.is_file(), "tracks.jsonl not created"
    assert Path(summary["annotated_path"]).is_file(), "annotated.mp4 not created"

    records = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(records) == 150

    absent_records = [r for r in records if 65 <= r["frame_idx"] <= 92]
    assert all(r["area_px"] == 0 for r in absent_records), "Hallucinated mask during absence!"
    assert any(r["status"] == "LOST" for r in absent_records), "Expected LOST status during absence"

    reacq_records = [r for r in records if r["frame_idx"] >= 115]
    assert any(r["status"] == "TRACKING" and r["area_px"] > 500 for r in reacq_records), "Failed to re-acquire after re-entry!"

    print(
        f"[PASS] End-to-end video test: 150 frames, statuses={summary['status_counts']}, "
        f"mean_fps={summary['mean_fps']}, p95={summary['p95_latency_ms']} ms"
    )


def benchmark_cpu_fps(num_frames: int = 200) -> None:
    w, h = 640, 480
    grounder = AsyncVisionGrounder(offline=True)
    tracker = SegmenterTracker(grounder=grounder, reground_interval_s=10.0)

    # Pre-generate frames in memory so video decode time isn't conflated with processing FPS
    frames = []
    for i in range(num_frames):
        f = np.full((h, w, 3), (45, 50, 55), dtype=np.uint8)
        _draw_rotated_block(f, 150.0 + (i % 100) * 3.0, 240.0, 20.0, (35, 35, 225))
        frames.append(f)

    # Warm-up initial grounding on frame 0
    tracker.process_frame(frames[0], 0.0, "the red block")
    grounder.wait_if_busy(timeout_s=2.0)

    latencies = []
    t_all = time.perf_counter()
    for i, f in enumerate(frames):
        res = tracker.process_frame(f, (i + 1) * 33.33, "the red block")
        latencies.append(res["latency_ms"])
    total_s = time.perf_counter() - t_all

    mean_fps = num_frames / total_s
    mean_ms = float(np.mean(latencies))
    p95_ms = float(np.percentile(latencies, 95))
    assert mean_fps >= 15.0, f"CPU FPS {mean_fps:.1f} < 15.0 requirement"
    print(
        f"[PASS] CPU FPS Benchmark ({num_frames} frames @ 640x480): "
        f"mean_fps={mean_fps:.1f} FPS | mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms"
    )


if __name__ == "__main__":
    test_mask_geometry_unit()
    test_end_to_end_video()
    benchmark_cpu_fps()
