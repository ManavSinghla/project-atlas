# Level 3 — Live Prompt-Driven Object Segmentation & Localization

High-FPS CPU computer vision pipeline combining **asynchronous plain-English VLM/LLM grounding** with **fast local HSV/Lab segmentation, morphological mask cleaning, and moment-based spatial geometry extraction**.

## Quick Setup (< 2 Minutes)
1. **Python environment** (requires `opencv-python` and `numpy`; on this machine `py -3.14` already has `cv2 5.0.0` and `numpy 2.5.4` installed):
   ```bash
   pip install -r candidate/vision/requirements.txt
   ```
2. **Configure live VLM/LLM credentials** (for evaluator demo; never commit `.env`):
   ```bash
   copy candidate\vision\.env.example candidate\vision\.env
   ```
   Set `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`, and optional `VISION_API_FORMAT` (`auto` | `openai` | `gemini`).

## Run Commands
- **Video file (live VLM via `.env`, or add `--offline` for local test mode):**
  ```bash
  py -3.14 candidate/vision/runner.py --video path/to/video.mp4 --prompt "the red coffee mug"
  ```
- **Live stream (webcam index `0`, RTSP/HTTP URL, or image frame directory):**
  ```bash
  py -3.14 candidate/vision/runner.py --live 0 --prompt "the silver wrench" --preview
  ```
- **Outputs:** Written to `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.

## Automated Verification & CPU FPS Benchmark
```bash
py -3.14 candidate/vision/test_and_benchmark.py
```
Verified on `py -3.14` (CPU-only, `640×480`):
- **Mask geometry unit test:** PASS (centroid `< 0.1 px`, area `< 1%`, angle `< 1.0 deg`)
- **End-to-end absence & re-entry video test (150 frames):** PASS (`TRACKING: 111`, `REACQUIRING: 4`, `LOST: 35`, `329.5 FPS`, `p95 = 3.059 ms`)
- **Sustained CPU benchmark (200 frames):** PASS (**`370.3 FPS`**, `mean = 2.69 ms`, **`p95 = 3.00 ms`**)
