"""
High-FPS Local Segmentation, Morphological Mask Cleaning & Geometry Extractor.

Core API:
  SegmenterTracker.process_frame(frame, timestamp_ms, description) -> dict
  extract_mask_geometry(binary_mask, prev_centroid=None, dt_s=0.0) -> dict
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncVisionGrounder


def extract_mask_geometry(
    binary_mask: np.ndarray,
    prev_centroid: Optional[Tuple[float, float]] = None,
    dt_s: float = 0.0,
    min_component_area: int = 35,
    apply_morphology: bool = True,
) -> Dict[str, Any]:
    """
    Clean a binary mask (morphological open/close + best connected component)
    and compute exact spatial geometry directly from the cleaned mask.
    """
    h, w = binary_mask.shape[:2]
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255

    if apply_morphology:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8)
    best_idx = -1
    best_score = -1.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_component_area:
            continue
        if prev_centroid is not None:
            dist = math.hypot(centroids[idx][0] - prev_centroid[0], centroids[idx][1] - prev_centroid[1])
            score = float(area) / (1.0 + 0.02 * dist)
        else:
            score = float(area)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        empty = np.zeros((h, w), dtype=np.uint8)
        return {
            "clean_mask": empty,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "obb_pts": None,
            "displacement_px": [0.0, 0.0],
            "velocity_px_s": [0.0, 0.0],
        }

    clean_mask = np.where(labels == best_idx, np.uint8(255), np.uint8(0))
    m = cv2.moments(clean_mask, binaryImage=True)
    m00 = float(m["m00"])
    if m00 <= 0.0:
        empty = np.zeros((h, w), dtype=np.uint8)
        return {
            "clean_mask": empty,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "obb_pts": None,
            "displacement_px": [0.0, 0.0],
            "velocity_px_s": [0.0, 0.0],
        }

    cx = float(m["m10"] / m00)
    cy = float(m["m01"] / m00)
    bx, by, bw, bh = [int(v) for v in cv2.boundingRect(clean_mask)]

    # Principal-axis orientation angle from central second-order moments
    denom = float(m["mu20"] - m["mu02"])
    numer = 2.0 * float(m["mu11"])
    if abs(denom) < 1e-9 and abs(numer) < 1e-9:
        angle_deg = 0.0
    else:
        angle_deg = math.degrees(0.5 * math.atan2(numer, denom))

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obb_pts = None
    if contours:
        largest_cnt = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(largest_cnt)
        obb_pts = cv2.boxPoints(rect).astype(np.int32).tolist()

    disp = [0.0, 0.0]
    vel = [0.0, 0.0]
    if prev_centroid is not None:
        dx = cx - prev_centroid[0]
        dy = cy - prev_centroid[1]
        disp = [round(dx, 2), round(dy, 2)]
        if dt_s > 1e-4:
            vel = [round(dx / dt_s, 2), round(dy / dt_s, 2)]

    area_px = int(m00)
    return {
        "clean_mask": clean_mask,
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(w * h), 3),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / float(w), 5), round(cy / float(h), 5)],
        "bbox": [bx, by, bw, bh],
        "orientation_deg": round(angle_deg, 2),
        "obb_pts": obb_pts,
        "displacement_px": disp,
        "velocity_px_s": vel,
    }


class SegmenterTracker:
    """
    Combines async plain-English VLM grounding with high-FPS local
    color-likelihood segmentation, morphological cleaning, and moment geometry.
    """

    def __init__(
        self,
        grounder: Optional[AsyncVisionGrounder] = None,
        reground_interval_s: float = 2.0,
        max_jump_px: float = 110.0,
    ) -> None:
        self.grounder = grounder or AsyncVisionGrounder()
        self.reground_interval_s = reground_interval_s
        self.max_jump_px = max_jump_px

        self._initialized = False
        self._status = "REACQUIRING"
        self._fg_lab_mean: Optional[np.ndarray] = None
        self._bg_lab_mean: Optional[np.ndarray] = None
        self._fg_hsv_hist: Optional[np.ndarray] = None
        self._roi_bbox: Optional[Tuple[int, int, int, int]] = None  # x, y, w, h
        self._expected_area: float = 0.0
        self._prev_centroid: Optional[Tuple[float, float]] = None
        self._velocity: Tuple[float, float] = (0.0, 0.0)
        self._prev_ts_ms: Optional[float] = None
        self._last_ground_wall: float = 0.0
        self._miss_streak: int = 0

    def _fit_appearance_from_bbox(
        self,
        frame_bgr: np.ndarray,
        bbox_norm: Tuple[float, float, float, float],
    ) -> None:
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 2, int(bbox_norm[0] * w)))
        y1 = max(0, min(h - 2, int(bbox_norm[1] * h)))
        x2 = max(x1 + 2, min(w, int(bbox_norm[2] * w)))
        y2 = max(y1 + 2, min(h, int(bbox_norm[3] * h)))
        bw, bh = x2 - x1, y2 - y1

        # Inner 60% of grounded box = foreground seed; outer border ring = background seed
        ix1 = x1 + int(0.20 * bw)
        iy1 = y1 + int(0.20 * bh)
        ix2 = max(ix1 + 1, x2 - int(0.20 * bw))
        iy2 = max(iy1 + 1, y2 - int(0.20 * bh))

        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        fg_patch_lab = lab[iy1:iy2, ix1:ix2]
        self._fg_lab_mean = fg_patch_lab.reshape(-1, 3).mean(axis=0)

        # Sample background ring around bbox
        ox1 = max(0, x1 - max(12, bw // 3))
        oy1 = max(0, y1 - max(12, bh // 3))
        ox2 = min(w, x2 + max(12, bw // 3))
        oy2 = min(h, y2 + max(12, bh // 3))
        ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        ring_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
        ring_pixels = lab[oy1:oy2, ox1:ox2][ring_mask]
        if len(ring_pixels) > 20:
            self._bg_lab_mean = ring_pixels.mean(axis=0)
        else:
            self._bg_lab_mean = np.array([128.0, 128.0, 128.0], dtype=np.float32)

        fg_hsv = hsv[iy1:iy2, ix1:ix2]
        hist = cv2.calcHist([fg_hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        self._fg_hsv_hist = hist

        self._roi_bbox = (x1, y1, bw, bh)
        self._expected_area = max(40.0, 0.35 * bw * bh)
        self._prev_centroid = (0.5 * (x1 + x2), 0.5 * (y1 + y2))
        self._miss_streak = 0
        self._initialized = True

    def _segment_roi(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if self._fg_lab_mean is None or self._roi_bbox is None:
            return np.zeros((h, w), dtype=np.uint8)

        _, _, bw, bh = self._roi_bbox
        cx, cy = self._prev_centroid if self._prev_centroid is not None else (w * 0.5, h * 0.5)
        pad_x = max(55, int(0.95 * bw))
        pad_y = max(55, int(0.95 * bh))
        rx1 = max(0, int(cx - pad_x))
        ry1 = max(0, int(cy - pad_y))
        rx2 = min(w, int(cx + pad_x))
        ry2 = min(h, int(cy + pad_y))

        roi_bgr = frame_bgr[ry1:ry2, rx1:rx2]
        if roi_bgr.size == 0:
            return np.zeros((h, w), dtype=np.uint8)

        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
        d_fg = np.linalg.norm(roi_lab - self._fg_lab_mean, axis=2)
        d_bg = np.linalg.norm(roi_lab - self._bg_lab_mean, axis=2)

        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        backproj = cv2.calcBackProject([roi_hsv], [0, 1], self._fg_hsv_hist, [0, 180, 0, 256], 1)

        fg_mask_roi = ((d_fg < 42.0) & (d_fg < d_bg * 0.90)) | ((backproj > 35) & (d_fg < 58.0))

        full_mask = np.zeros((h, w), dtype=np.uint8)
        full_mask[ry1:ry2, rx1:rx2] = np.where(fg_mask_roi, np.uint8(255), np.uint8(0))
        return full_mask

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: float,
        description: str,
    ) -> Dict[str, Any]:
        """Process a single BGR frame and return mask + spatial geometry + tracking status."""
        t_start = time.perf_counter()
        dt_s = 0.0 if self._prev_ts_ms is None else max(0.0, (timestamp_ms - self._prev_ts_ms) / 1000.0)
        self._prev_ts_ms = timestamp_ms

        # Trigger async grounding on startup, periodic keyframes, or LOST/REACQUIRING
        now_wall = time.perf_counter()
        need_reground = (
            not self._initialized
            or self._status in ("LOST", "REACQUIRING")
            or (now_wall - self._last_ground_wall) >= self.reground_interval_s
        )
        if need_reground:
            force_req = (not self._initialized) or (
                self.grounder.offline and self._status in ("LOST", "REACQUIRING")
            )
            if self.grounder.request_grounding(frame, description, timestamp_ms, force=force_req):
                self._last_ground_wall = now_wall

        # Poll non-blocking VLM result
        fresh_grounding = False
        g_res = self.grounder.poll_latest()
        if g_res is not None:
            if g_res.found and g_res.bbox_norm is not None:
                self._fit_appearance_from_bbox(frame, g_res.bbox_norm)
                fresh_grounding = True
            else:
                self._status = "LOST"
                self._prev_centroid = None
                self._velocity = (0.0, 0.0)
                self._miss_streak += 1

        # Predict centroid motion if tracking
        if self._prev_centroid is not None and dt_s > 0.0 and not fresh_grounding:
            self._prev_centroid = (
                self._prev_centroid[0] + self._velocity[0] * dt_s * 0.5,
                self._prev_centroid[1] + self._velocity[1] * dt_s * 0.5,
            )

        raw_mask = self._segment_roi(frame) if self._initialized and self._status != "LOST" else np.zeros(frame.shape[:2], dtype=np.uint8)
        geom = extract_mask_geometry(
            raw_mask,
            prev_centroid=self._prev_centroid,
            dt_s=dt_s,
            min_component_area=35,
            apply_morphology=True,
        )

        # Absence, low-support, and teleport rejection
        min_support = max(35.0, 0.15 * self._expected_area) if self._expected_area > 0 else 35.0
        jump_dist = math.hypot(geom["displacement_px"][0], geom["displacement_px"][1])
        teleport = (
            not fresh_grounding
            and self._prev_centroid is not None
            and geom["area_px"] > 0
            and jump_dist > self.max_jump_px
        )

        if geom["area_px"] < min_support or teleport:
            self._miss_streak += 1
            geom["clean_mask"] = np.zeros(frame.shape[:2], dtype=np.uint8)
            geom["area_px"] = 0
            geom["area_pct"] = 0.0
            geom["centroid_px"] = None
            geom["centroid_norm"] = None
            geom["bbox"] = None
            geom["orientation_deg"] = None
            geom["obb_pts"] = None
            geom["displacement_px"] = [0.0, 0.0]
            geom["velocity_px_s"] = [0.0, 0.0]
            self._velocity = (0.0, 0.0)
            self._status = "REACQUIRING" if self._miss_streak <= 2 else "LOST"
            if self._status == "LOST":
                self._prev_centroid = None
                self.grounder.request_grounding(frame, description, timestamp_ms)
        else:
            self._miss_streak = 0
            self._status = "TRACKING"
            cx, cy = geom["centroid_px"]
            self._prev_centroid = (cx, cy)
            self._velocity = (geom["velocity_px_s"][0], geom["velocity_px_s"][1])
            bx, by, bw, bh = geom["bbox"]
            self._roi_bbox = (bx, by, max(20, bw), max(20, bh))

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        fps_instant = round(1000.0 / max(0.05, elapsed_ms), 1)
        sync_age_ms = round(self.grounder.last_sync_age_ms(timestamp_ms), 2)

        return {
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self._status,
            "centroid_px": geom["centroid_px"],
            "centroid_norm": geom["centroid_norm"],
            "bbox": geom["bbox"],
            "orientation_deg": geom["orientation_deg"],
            "obb_pts": geom["obb_pts"],
            "area_px": geom["area_px"],
            "area_pct": geom["area_pct"],
            "displacement_px": geom["displacement_px"],
            "velocity_px_s": geom["velocity_px_s"],
            "fps_instant": fps_instant,
            "latency_ms": round(elapsed_ms, 3),
            "vlm_sync_age_ms": sync_age_ms,
            "mask": geom["clean_mask"],
        }
