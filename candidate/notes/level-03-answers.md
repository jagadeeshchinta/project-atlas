# Level 3 Engineering Questionnaire Answers

1. **Hybrid Architecture & Sampling Rate**:
I decoupled slow plain-English grounding from per-frame segmentation by running `VisionGrounder` on an asynchronous background worker thread so the fast `SegmenterTracker` loop never blocks or waits on API calls. `runner.py` requests grounding on startup, periodically every `2.0 s`, and whenever the tracker sets `needs_grounding`. On `640x480` synthetic frames, the tracker-only benchmark ran at `300+` FPS, and the full synthetic-video pipeline ran at `~218` FPS with `3.3 ms` average and `4.5 ms` p95 per-frame latency. My real phone clip: `<FILL IN real FPS and p95>`.

2. **Mask Image Processing**:
I clean each frame's back-projection mask using elliptical-kernel morphological open and close, select the largest 8-connected component, and compute centroid, area, tight bounding box, oriented bounding box, and orientation angle `0.5 * atan2(2 * mu11, mu20 - mu02)` directly from the binary mask. To suppress jitter, the tracker rejects speed-based centroid teleports and sudden area spikes against the last good state. Synthetic ground-truth tests verified `35.04°` vs `35.0°` on a rotated ellipse (`~0.03 px` centroid error), `-27.89°` vs `-28.0°` on a noisy rotated rectangle, and `area_px = 0` on an empty mask.

3. **Failure & Re-Acquisition Handling**:
I use a `TRACKING / REACQUIRING / LOST` state machine where `LOST` reports `area_px = 0` with an empty mask so no mask is ever hallucinated when the target is absent. When the VLM returns `found=false`, a `REACQUIRING` or low-confidence (`< 0.55`) tracker goes to `LOST` immediately and blocks local HSV re-acquisition, while a high-confidence tracker (`>= 0.55`) requires `2` consecutive `found=false` replies before switching to `LOST`. I verified this behavior with exit/re-entry, brief occlusion, and a similar-colored background distractor test.

4. **Live API Readiness**:
At demo time, the evaluator sets `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` (via environment variables or `candidate/vision/.env`) and runs `candidate/vision/runner.py` with `--prompt` and either `--video` or `--live` without editing code. Known edge cases that can still challenge the pipeline are backgrounds matching the target's color, multiple similar-colored objects in view, and near-square objects whose principal orientation angle is unstable. The real VLM path was tested `<FILL IN: only with mocks / with one real call>`.
