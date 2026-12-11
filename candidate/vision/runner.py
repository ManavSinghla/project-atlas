"""
Dual-Mode CLI & API Runner for Level 3 Prompt-Driven Segmentation & Localization.

Usage:
  py -3.14 candidate/vision/runner.py --video path.mp4 --prompt "the red coffee mug"
  py -3.14 candidate/vision/runner.py --live 0 --prompt "the blue bottle"
  py -3.14 candidate/vision/runner.py --live ./frames_dir --prompt "the silver wrench"
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

from grounder import AsyncVisionGrounder  # noqa: E402
from segmenter_tracker import SegmenterTracker  # noqa: E402


def render_overlay(frame_bgr: np.ndarray, res: Dict[str, Any]) -> np.ndarray:
    """Draw binary mask tint, cleaned contour, OBB, centroid, orientation arrow, and HUD."""
    vis = frame_bgr.copy()
    mask = res["mask"]
    status = res["status"]

    color_map = {
        "TRACKING": (0, 220, 120),
        "REACQUIRING": (0, 190, 255),
        "LOST": (60, 60, 240),
    }
    badge_color = color_map.get(status, (200, 200, 200))

    if mask is not None and res["area_px"] > 0:
        tint = np.zeros_like(vis)
        tint[mask > 0] = (40, 220, 120)
        vis = cv2.addWeighted(vis, 1.0, tint, 0.35, 0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 140), 2)

        if res["obb_pts"] is not None:
            pts = np.array(res["obb_pts"], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (255, 220, 0), 2)

        if res["centroid_px"] is not None:
            cx, cy = int(round(res["centroid_px"][0])), int(round(res["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
            if res["orientation_deg"] is not None:
                rad = math.radians(res["orientation_deg"])
                ex = int(round(cx + 42 * math.cos(rad)))
                ey = int(round(cy + 42 * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 230, 255), 2, tipLength=0.25)

    # HUD bar
    cv2.rectangle(vis, (8, 8), (470, 62), (20, 20, 20), -1)
    cv2.putText(
        vis,
        f"STATUS: {status} | FPS: {res['fps_instant']:.1f} | AREA: {res['area_px']}px",
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        badge_color,
        2,
    )
    angle_str = f"{res['orientation_deg']:.1f}deg" if res["orientation_deg"] is not None else "n/a"
    cv2.putText(
        vis,
        f"ANGLE: {angle_str} | VLM_AGE: {res['vlm_sync_age_ms']:.0f}ms",
        (16, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
    )
    return vis


def _iter_video_frames(video_path: Path) -> Tuple[Iterator[Tuple[int, float, np.ndarray]], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _gen() -> Iterator[Tuple[int, float, np.ndarray]]:
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = idx * (1000.0 / fps)
                yield idx, ts_ms, frame
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def _iter_live_frames(source: str, max_frames: Optional[int] = None) -> Tuple[Iterator[Tuple[int, float, np.ndarray]], float]:
    p = Path(source)
    if p.is_dir():
        files = sorted(
            f for f in p.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
        )
        if not files:
            raise RuntimeError(f"No image frames found in directory: {p}")

        def _dir_gen() -> Iterator[Tuple[int, float, np.ndarray]]:
            t0 = time.perf_counter()
            for idx, f in enumerate(files):
                if max_frames is not None and idx >= max_frames:
                    break
                img = cv2.imread(str(f))
                if img is None:
                    continue
                yield idx, (time.perf_counter() - t0) * 1000.0, img

        return _dir_gen(), 30.0

    cap_src: Any = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _cam_gen() -> Iterator[Tuple[int, float, np.ndarray]]:
        idx = 0
        t0 = time.perf_counter()
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield idx, (time.perf_counter() - t0) * 1000.0, frame
                idx += 1
        finally:
            cap.release()

    return _cam_gen(), fps


def run_pipeline(
    prompt: str,
    video: Optional[str] = None,
    live: Optional[str] = None,
    out_dir: Path = VISION_DIR / "out",
    offline: bool = False,
    preview: bool = False,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    video_out_path = out_dir / "annotated.mp4"

    if video:
        frame_iter, fps = _iter_video_frames(Path(video))
    elif live is not None:
        frame_iter, fps = _iter_live_frames(live, max_frames=max_frames)
    else:
        raise ValueError("Provide either --video or --live")

    grounder = AsyncVisionGrounder(offline=offline)
    tracker = SegmenterTracker(grounder=grounder)

    writer: Optional[cv2.VideoWriter] = None
    latencies = []
    frame_count = 0
    status_counts = {"TRACKING": 0, "REACQUIRING": 0, "LOST": 0}

    with tracks_path.open("w", encoding="utf-8") as f_out:
        for frame_idx, ts_ms, frame in frame_iter:
            res = tracker.process_frame(frame, ts_ms, prompt)
            latencies.append(res["latency_ms"])
            status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1
            frame_count += 1

            record = {
                "frame_idx": frame_idx,
                "timestamp_ms": res["timestamp_ms"],
                "status": res["status"],
                "centroid_px": res["centroid_px"],
                "centroid_norm": res["centroid_norm"],
                "bbox": res["bbox"],
                "orientation_deg": res["orientation_deg"],
                "area_px": res["area_px"],
                "area_pct": res["area_pct"],
                "fps_instant": res["fps_instant"],
                "vlm_sync_age_ms": res["vlm_sync_age_ms"],
            }
            f_out.write(json.dumps(record) + "\n")

            annotated = render_overlay(frame, res)
            if writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (w, h))
            writer.write(annotated)

            if preview:
                cv2.imshow("ATLAS Level 3 Vision", annotated)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

    if writer is not None:
        writer.release()
    if preview:
        cv2.destroyAllWindows()

    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    p95_ms = float(np.percentile(latencies, 95)) if latencies else 0.0
    mean_fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0

    return {
        "frames": frame_count,
        "mean_latency_ms": round(mean_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "mean_fps": round(mean_fps, 1),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_path": str(video_out_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ATLAS Level 3 Prompt-Driven Object Segmentation")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Path to input video file")
    src.add_argument("--live", help="Camera index (e.g. 0), frame directory, or stream URL")
    parser.add_argument("--out-dir", default=str(VISION_DIR / "out"), help="Output directory")
    parser.add_argument("--offline", action="store_true", help="Force offline/mock grounding mode")
    parser.add_argument("--preview", action="store_true", help="Show live OpenCV preview window")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames for live mode")
    args = parser.parse_args()

    summary = run_pipeline(
        prompt=args.prompt,
        video=args.video,
        live=args.live,
        out_dir=Path(args.out_dir),
        offline=args.offline,
        preview=args.preview,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
