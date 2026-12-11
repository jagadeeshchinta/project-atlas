# Level 3 — Live Prompt-Driven Object Segmentation & Localization

High-FPS computer vision pipeline under `candidate/vision/` that locates and segments an object from a plain-English description across both video files (`--video`) and live streams (`--live`).

## 1. Setup

Requires **Python 3.10+** (verified on Python 3.10.11).

```bash
pip install -r candidate/vision/requirements.txt
```

Pinned dependencies in `candidate/vision/requirements.txt`:
- `opencv-python==5.1.0.95`
- `numpy==2.2.6`
- `requests==2.34.2`
- `python-dotenv==1.2.4`

---

## 2. Live API Configuration (Evaluator Drop-In)

With **zero code edits**, the evaluator supplies three environment variables either by exporting them in the shell or creating `candidate/vision/.env` from `.env.example` (never commit `.env` or real keys):

- `VISION_API_URL` — OpenAI-compatible `chat/completions` URL **or** Gemini REST `:generateContent` URL (auto-detected from URL)
- `VISION_API_KEY` — API key (leave empty to run offline mock/color-keyword mode)
- `VISION_MODEL` — Model name (e.g., `gpt-4o-mini` or `gemini-2.5-flash`)

### Windows PowerShell Example (OpenAI-compatible)
```powershell
$env:VISION_API_URL="https://api.openai.com/v1/chat/completions"
$env:VISION_API_KEY="<your-api-key>"
$env:VISION_MODEL="gpt-4o-mini"
```

### Linux / macOS Bash Example (Gemini REST)
```bash
export VISION_API_URL="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
export VISION_API_KEY="<your-api-key>"
export VISION_MODEL="gemini-2.5-flash"
```

*(If `VISION_API_KEY` is unset/empty, `VisionGrounder` automatically enters offline mock mode using `VISION_MOCK_JSON` if set, or the color-keyword HSV heuristic.)*

---

## 3. Running the Pipeline

Both `--video` and `--live` route every frame through the same `process_frame(frame, timestamp, description) -> result` API in `runner.py`.

### Video File Mode (`--video`)
```bash
python candidate/vision/runner.py --prompt "the moving red module" --video candidate/vision/out/sample_input.mp4 --no-display
```

### Live Stream Modes (`--live`)
- **Webcam (camera index `0`):**
  ```bash
  python candidate/vision/runner.py --prompt "the red coffee mug" --live 0
  ```
- **Sequential frame directory:**
  ```bash
  python candidate/vision/runner.py --prompt "the blue wrench" --live path/to/frames_dir --no-display --save-video
  ```
- **Network stream (RTSP / HTTP):**
  ```bash
  python candidate/vision/runner.py --prompt "the green container" --live rtsp://127.0.0.1:8554/stream
  ```

### Outputs (`candidate/vision/out/`)
- `candidate/vision/out/tracks.jsonl` — One JSON line per frame: `frame_idx`, `timestamp_ms`, `status`, `centroid_px`, `centroid_norm`, `bbox`, `orientation_deg`, `area_px`, `area_pct`, `fps_instant`, `vlm_sync_age_ms`.
- `candidate/vision/out/annotated.mp4` — Visual overlay showing translucent mask, cleaned contour, oriented bounding box, centroid crosshair, principal-axis orientation arrow, status badge (`TRACKING` / `REACQUIRING` / `LOST`), and live FPS counter (written by default in `--video` mode or with `--save-video`).

---

## 4. Architecture & the `found=false` Rule

- **Fast Local Segmentation Loop (`segmenter_tracker.py` + `geometry.py`):** Downscales each frame to `~320x240`, builds a 2D Hue-Saturation histogram (`S >= 40`, `V in [40, 250]`), runs back-projection inside a padded local search window while `TRACKING` (or whole frame while `REACQUIRING`/`LOST`), applies morphological open/close and connected-component selection, and computes centroid, tight bbox, oriented box, area, and principal-axis angle directly from the binary mask. Rejects speed-based teleports and area spikes without hallucinating masks (`area_px = 0` when absent).
- **Non-Blocking Async Grounder (`grounder.py` + `runner.py`):** `VisionGrounder` downscales frames to `<= 512 px` and executes OpenAI/Gemini HTTP calls (with `429/5xx` retry backoff) on a background worker thread. `runner.py` triggers grounding on startup, every `KEYFRAME_GROUND_INTERVAL_S = 2.0 s`, and when `needs_grounding=True` (`REACQUIRE_GROUND_COOLDOWN_S = 0.25 s`), delivering boxes via thread-safe `tracker.on_grounding()`.
- **`found=false` Rule:** When the VLM reports `found=false` (`bbox=None`), if the tracker is `REACQUIRING` or low-confidence (`< 0.55`), it forces `LOST` immediately (`area_px = 0`) and blocks local HSV-only re-acquisition so similar-colored background distractors cannot hijack the tracker. If the tracker is `TRACKING` with high confidence (`>= 0.55`), it requires `VLM_ABSENT_CONFIRM_COUNT = 2` consecutive `found=false` responses before overriding local tracking.

---

## 5. Tests & CPU FPS Benchmark

Run all suites + lifecycle proof + 640x480 CPU benchmarks together:
```bash
python candidate/vision/run_all_tests.py
```

Or run individual test modules:
- `python candidate/vision/test_geometry.py` — Synthetic rotated ellipse/rectangle ground-truth geometry + empty-mask test
- `python candidate/vision/test_tracker.py` — Exit/re-entry lifecycle, brief occlusion, teleport/area-spike rejection, tracker CPU FPS benchmark
- `python candidate/vision/test_grounder.py` — Defensive JSON parsing, mock JSON/color modes, OpenAI/Gemini payload & 429 retry, 350 ms slow-API non-blocking test, distractor `found=false` & hysteresis tests
- `python candidate/vision/test_runner.py` — End-to-end CLI `--video` + `--live` frame directory + clean error exits + full-runner 640x480 benchmark

---

## 6. Known Limitations

1. **Same-color backgrounds:** HSV histogram back-projection cannot reliably separate an object whose hue and saturation match the surrounding background.
2. **Multiple similar-colored objects:** If multiple identically colored objects sit inside the local search window (or appear together after re-entry), local histogram matching depends on periodic VLM re-grounding to disambiguate the target specified by the prompt.
3. **Near-square or circular objects:** Second-order central image moments give an unstable principal-axis `orientation_deg` when major and minor axes are nearly equal ($\mu_{20} \approx \mu_{02}$ and $\mu_{11} \approx 0$).
4. **Live VLM path verification:** Without a live API key in this offline development environment, the OpenAI/Gemini HTTP adapters were verified with fake transports and offline mocks; live model latency and prompt adherence should be verified by the evaluator (or user) with a real `VISION_API_KEY`.
