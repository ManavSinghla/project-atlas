"""
Asynchronous Plain-English Vision Grounding Adapter.

Supports:
  - OpenAI-compatible Vision Chat Completions APIs
  - Google Gemini REST generateContent APIs
  - Offline / local heuristic + mock-JSON mode (for zero-key development & FPS testing)

Reads credentials strictly from environment variables / `.env`:
  VISION_API_URL, VISION_API_KEY, VISION_MODEL, VISION_API_FORMAT (auto|openai|gemini)
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def load_dotenv_files(search_dirs: Optional[List[Path]] = None) -> None:
    """Minimal stdlib .env loader (does not overwrite existing os.environ keys)."""
    dirs = search_dirs or [Path(__file__).resolve().parent, Path(__file__).resolve().parents[2]]
    for d in dirs:
        env_path = d / ".env"
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[Tuple[float, float, float, float]]  # (x1, y1, x2, y2) in [0, 1]
    confidence: float
    color_hint: str
    timestamp_ms: float
    latency_ms: float
    source: str  # "openai" | "gemini" | "offline"
    error: Optional[str] = None


_SYSTEM_PROMPT = (
    "You locate a single target object in an image from a plain-English description. "
    "Respond ONLY with valid JSON: "
    '{"found": true/false, "bbox_norm": [x1, y1, x2, y2], "color_hint": "<dominant color>", "confidence": 0.0-1.0}. '
    "bbox_norm coordinates must be normalized in [0, 1] with x1 < x2 and y1 < y2. "
    'If the object is absent or not clearly visible, return {"found": false, "bbox_norm": null, "color_hint": "", "confidence": 0.0}.'
)


def _extract_json_obj(text: str) -> Dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    return json.loads(cleaned)


def _clamp_bbox(b: Any) -> Optional[Tuple[float, float, float, float]]:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in b]
    if x2 <= x1 + 0.01 or y2 <= y1 + 0.01:
        return None
    return (x1, y1, x2, y2)


def _offline_color_grounding(
    frame_bgr: np.ndarray,
    prompt: str,
    timestamp_ms: float,
    mock_override: Optional[Dict[str, Any]] = None,
) -> GroundingResult:
    """
    Fast local grounding for offline/mock testing without an API key.
    Uses explicit mock_override if provided, otherwise HSV color-keyword + spatial cue matching.
    """
    t0 = time.perf_counter()
    if mock_override is not None:
        found = bool(mock_override.get("found", False))
        bbox = _clamp_bbox(mock_override.get("bbox_norm")) if found else None
        return GroundingResult(
            found=found and bbox is not None,
            bbox_norm=bbox,
            confidence=float(mock_override.get("confidence", 0.9 if found else 0.0)),
            color_hint=str(mock_override.get("color_hint", "")),
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source="offline",
        )

    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_prompt = prompt.lower()

    mask = np.zeros((h, w), dtype=np.uint8)
    color_hint = "salient"
    if "red" in lower_prompt:
        m1 = cv2.inRange(hsv, np.array([0, 90, 60]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 90, 60]), np.array([180, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        color_hint = "red"
    elif "blue" in lower_prompt:
        mask = cv2.inRange(hsv, np.array([95, 80, 60]), np.array([135, 255, 255]))
        color_hint = "blue"
    elif "green" in lower_prompt:
        mask = cv2.inRange(hsv, np.array([38, 70, 50]), np.array([85, 255, 255]))
        color_hint = "green"
    elif "yellow" in lower_prompt or "orange" in lower_prompt:
        mask = cv2.inRange(hsv, np.array([12, 90, 70]), np.array([36, 255, 255]))
        color_hint = "yellow"
    else:
        # Fallback: high-saturation foreground region
        mask = cv2.inRange(hsv, np.array([0, 75, 65]), np.array([180, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    min_area = max(60, int(0.0005 * w * h))
    best_idx = -1
    best_score = -1.0

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        cx = float(centroids[idx][0]) / w
        score = float(area)
        if "left" in lower_prompt:
            score *= max(0.1, 1.5 - cx)
        elif "right" in lower_prompt:
            score *= max(0.1, 0.5 + cx)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return GroundingResult(
            found=False,
            bbox_norm=None,
            confidence=0.0,
            color_hint=color_hint,
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source="offline",
        )

    x, y, bw, bh = [int(stats[best_idx, k]) for k in (
        cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
    )]
    pad_x = max(4, int(0.08 * bw))
    pad_y = max(4, int(0.08 * bh))
    x1 = max(0, x - pad_x) / float(w)
    y1 = max(0, y - pad_y) / float(h)
    x2 = min(w, x + bw + pad_x) / float(w)
    y2 = min(h, y + bh + pad_y) / float(h)

    return GroundingResult(
        found=True,
        bbox_norm=(x1, y1, x2, y2),
        confidence=0.92,
        color_hint=color_hint,
        timestamp_ms=timestamp_ms,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        source="offline",
    )


class AsyncVisionGrounder:
    """Non-blocking background VLM/LLM grounding worker."""

    def __init__(
        self,
        offline: bool = False,
        min_interval_s: float = 1.5,
        timeout_s: float = 12.0,
        mock_override: Optional[Dict[str, Any]] = None,
    ) -> None:
        load_dotenv_files()
        self.api_url = os.environ.get("VISION_API_URL", "").strip()
        self.api_key = os.environ.get("VISION_API_KEY", "").strip()
        self.model = os.environ.get("VISION_MODEL", "gpt-4o-mini").strip()
        self.api_format = os.environ.get("VISION_API_FORMAT", "auto").strip().lower()
        self.offline = offline or not (self.api_url and self.api_key)
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.mock_override = mock_override

        self._lock = threading.Lock()
        self._in_flight = False
        self._last_request_wall = 0.0
        self._last_completed_ts_ms: Optional[float] = None
        self._latest_result: Optional[GroundingResult] = None
        self._pending_unread = False
        self._worker: Optional[threading.Thread] = None

    def _detect_format(self) -> str:
        if self.api_format in ("openai", "gemini"):
            return self.api_format
        if "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url:
            return "gemini"
        return "openai"

    def _call_remote_vlm(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        t0 = time.perf_counter()
        # Downscale large frames for fast VLM upload while preserving aspect ratio
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / max(w, h))
        send_img = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        ok, buf = cv2.imencode(".jpg", send_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        fmt = self._detect_format()
        user_text = f"Target object description: {prompt}"

        if fmt == "gemini":
            url = self.api_url
            if ":generateContent" not in url:
                url = f"{url.rstrip('/')}/models/{self.model}:generateContent"
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{_SYSTEM_PROMPT}\n\n{user_text}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0.0},
            }
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            }
        else:
            url = self.api_url.rstrip("/")
            if not url.endswith("/chat/completions"):
                url = f"{url}/chat/completions"
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        if fmt == "gemini":
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw["choices"][0]["message"]["content"]

        parsed = _extract_json_obj(text)
        found = bool(parsed.get("found", False))
        bbox = _clamp_bbox(parsed.get("bbox_norm")) if found else None
        return GroundingResult(
            found=found and bbox is not None,
            bbox_norm=bbox,
            confidence=float(parsed.get("confidence", 0.9 if found else 0.0)),
            color_hint=str(parsed.get("color_hint", "")),
            timestamp_ms=timestamp_ms,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            source=fmt,
        )

    def _worker_fn(self, frame_copy: np.ndarray, prompt: str, timestamp_ms: float) -> None:
        try:
            if self.offline:
                res = _offline_color_grounding(frame_copy, prompt, timestamp_ms, self.mock_override)
            else:
                res = self._call_remote_vlm(frame_copy, prompt, timestamp_ms)
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError, Exception) as exc:
            res = GroundingResult(
                found=False,
                bbox_norm=None,
                confidence=0.0,
                color_hint="",
                timestamp_ms=timestamp_ms,
                latency_ms=0.0,
                source="offline" if self.offline else self._detect_format(),
                error=str(exc),
            )
        with self._lock:
            self._latest_result = res
            self._pending_unread = True
            self._last_completed_ts_ms = timestamp_ms
            self._in_flight = False

    def request_grounding(
        self,
        frame_bgr: np.ndarray,
        prompt: str,
        timestamp_ms: float,
        force: bool = False,
    ) -> bool:
        """Schedule async grounding in a background thread if idle & cooldown elapsed."""
        now_wall = time.perf_counter()
        with self._lock:
            if self._in_flight:
                return False
            if not force and (now_wall - self._last_request_wall) < self.min_interval_s:
                return False
            self._in_flight = True
            self._last_request_wall = now_wall

        frame_copy = frame_bgr.copy()
        self._worker = threading.Thread(
            target=self._worker_fn,
            args=(frame_copy, prompt, timestamp_ms),
            daemon=True,
        )
        self._worker.start()
        return True

    def is_busy(self) -> bool:
        with self._lock:
            return self._in_flight

    def poll_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            if not self._pending_unread:
                return None
            self._pending_unread = False
            return self._latest_result

    def last_sync_age_ms(self, current_timestamp_ms: float) -> float:
        with self._lock:
            if self._last_completed_ts_ms is None:
                return -1.0
            return max(0.0, current_timestamp_ms - self._last_completed_ts_ms)

    def wait_if_busy(self, timeout_s: float = 2.0) -> None:
        w = self._worker
        if w is not None and w.is_alive():
            w.join(timeout=timeout_s)
