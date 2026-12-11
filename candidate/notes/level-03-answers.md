# Level 3 Engineering Answers

1. **Hybrid Architecture & Sampling Rate**:
   `AsyncVisionGrounder` (`candidate/vision/grounder.py`) runs slow plain-English VLM/LLM API calls in a non-blocking background `threading.Thread`, while `SegmenterTracker.process_frame()` (`candidate/vision/segmenter_tracker.py`) propagates a local HSV/Lab foreground-vs-background appearance model inside a predicted search ROI on every frame. Measured on CPU at `640×480` via `candidate/vision/test_and_benchmark.py` (200 frames), the pipeline sustained **`370.3 FPS`** (`mean = 2.69 ms`, **`p95 = 3.00 ms`**), well above the `15 FPS` requirement.

2. **Mask Image Processing**:
   Each per-frame binary mask is cleaned with `cv2.morphologyEx` (`MORPH_OPEN` 3×3 ellipse to remove speckles, `MORPH_CLOSE` 5×5 ellipse to fill holes) followed by `cv2.connectedComponentsWithStats` to isolate the primary component. Centroid (`m10/m00`, `m01/m00`), area, tight `cv2.boundingRect`, and principal-axis orientation angle (`0.5 * atan2(2 * mu11, mu20 - mu02)`) are computed directly from the cleaned binary mask via `cv2.moments` and verified against synthetic rotated shapes (`centroid < 0.1 px`, `area < 1%`, `angle < 1.0 deg`).

3. **Failure & Re-Acquisition Handling**:
   If cleaned foreground area falls below `max(35 px, 0.15 * expected_area)` or a frame-to-frame centroid jump exceeds `max_jump_px` (`110 px`) without a fresh grounding, the mask is immediately zeroed (`area_px = 0`) and status transitions through `REACQUIRING` to `LOST` (no mask hallucination). While `LOST` or `REACQUIRING`, the tracker triggers non-blocking re-grounding and re-initializes its local appearance model as soon as the object re-enters, verified end-to-end across 150 frames (`TRACKING: 111`, `REACQUIRING: 4`, `LOST: 35`).

4. **Live API Readiness**:
   The evaluator can drop `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and optional `VISION_API_FORMAT` (`auto` | `openai` | `gemini`) into `candidate/vision/.env` (from `.env.example`) and run `py -3.14 candidate/vision/runner.py --video <file> --prompt "<description>"` or `--live <camera|dir|url>` with zero code edits. An edge case that could still challenge the local tracker between VLM keyframes is an object whose color closely matches a cluttered background or undergoes rapid severe illumination changes.
