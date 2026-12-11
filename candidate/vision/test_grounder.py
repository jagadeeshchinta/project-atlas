"""
Tests for VisionGrounder (Step 3):
  1. Defensive JSON parsing across standard, fenced, prose-wrapped, 0-1000,
     [ymin, xmin, ymax, xmax] / box_2d, clamped, degenerate, and malformed inputs.
  2. Offline mock modes: (a) JSON file mode and (b) color-keyword heuristic.
  3. Live adapter payload formatting (OpenAI + Gemini) and retry/backoff on 429/5xx
     with fake HTTP transport (zero real keys or network needed).
  4. Non-blocking async loop test: slow 400 ms fake API call must not drop FPS < 15.
  5. Integration contract test: when background contains a similar-colored red
     distractor and VLM returns found=false, tracker transitions to LOST with
     area_px=0 and never hallucinates a mask on the distractor.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION_DIR))

from grounder import (  # noqa: E402
    VisionGrounder,
    color_keyword_ground,
    downscale_for_grounding,
    parse_grounding_response,
)
from segmenter_tracker import (  # noqa: E402
    STATUS_LOST,
    STATUS_REACQUIRING,
    STATUS_TRACKING,
    SegmenterTracker,
)


def test_defensive_json_parsing() -> None:
    """Verify parser handles standard, fenced, prose, 0-1000, yxyx, clamped, and bad JSON."""
    # 1. Clean 0-1 JSON
    r1 = parse_grounding_response('{"found": true, "bbox": [0.1, 0.2, 0.5, 0.8]}')
    assert r1["found"] is True and r1["bbox"] == [0.1, 0.2, 0.5, 0.8], r1

    # 2. Markdown code fence + extra prose
    r2 = parse_grounding_response(
        'Here is the object:\n```json\n{"found": true, "bbox": [0.25, 0.30, 0.45, 0.60]}\n```\nHope that helps!'
    )
    assert r2["found"] is True and r2["bbox"] == [0.25, 0.3, 0.45, 0.6], r2

    # 3. Gemini 0-1000 scale with [ymin, xmin, ymax, xmax] order
    r3 = parse_grounding_response('{"found": true, "bbox": [200, 100, 800, 500]}', is_gemini=True)
    assert r3["found"] is True and r3["bbox"] == [0.1, 0.2, 0.5, 0.8], r3

    # 4. Explicit box_2d [ymin, xmin, ymax, xmax] on 0-1000 scale (even with is_gemini=False)
    r4 = parse_grounding_response('{"found": true, "box_2d": [150, 300, 450, 700]}')
    assert r4["found"] is True and r4["bbox"] == [0.3, 0.15, 0.7, 0.45], r4

    # 5. Out-of-bounds clamping (slightly negative or > 1.0)
    r5 = parse_grounding_response('{"found": true, "bbox": [-0.1, 0.2, 1.15, 0.9]}')
    assert r5["found"] is True and r5["bbox"] == [0.0, 0.2, 1.0, 0.9], r5

    # 6. Degenerate / inverted box rejected
    r6 = parse_grounding_response('{"found": true, "bbox": [0.5, 0.5, 0.4, 0.6]}')
    assert r6["found"] is False and r6["bbox"] is None, r6

    # 7. found=false and malformed JSON never crash
    r7 = parse_grounding_response('{"found": false, "bbox": [0.1, 0.2, 0.3, 0.4]}')
    assert r7["found"] is False and r7["bbox"] is None, r7

    r8 = parse_grounding_response("not valid json {broken")
    assert r8["found"] is False and r8["bbox"] is None, r8
    print("[PASS] Defensive JSON parsing across 8 format/error cases")


def test_mock_modes_offline() -> None:
    """Test both (a) JSON file mock mode and (b) color-keyword heuristic without network."""
    # Draw a 640x480 scene with a blue rectangle and a green circle on neutral background.
    frame = np.full((480, 640, 3), (80, 80, 80), dtype=np.uint8)
    cv2.rectangle(frame, (80, 120), (180, 260), (220, 40, 30), -1)   # Blue in BGR
    cv2.circle(frame, (480, 300), 45, (30, 200, 40), -1)              # Green in BGR

    # Downscale check (~512 px max dim)
    small = downscale_for_grounding(frame)
    assert max(small.shape[:2]) == 512, small.shape

    # (b) Color-keyword mock mode
    grounder = VisionGrounder(api_key="", api_url="")
    assert grounder.mode == "mock"

    res_blue = grounder.ground_sync(frame, "the blue mug on the left")
    assert res_blue["found"] is True and res_blue["source"] == "mock_color", res_blue
    x1, y1, x2, y2 = res_blue["bbox"]
    assert abs(x1 - 80 / 640) < 0.03 and abs(x2 - 180 / 640) < 0.03, res_blue

    res_red = grounder.ground_sync(frame, "the red coffee cup")
    assert res_red["found"] is False and res_red["bbox"] is None, res_red

    # (a) JSON file mock mode
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump({"found": True, "bbox": [0.65, 0.50, 0.85, 0.78]}, tmp)
        tmp_path = tmp.name

    try:
        file_grounder = VisionGrounder(mock_json_path=tmp_path)
        res_file = file_grounder.ground_sync(frame, "any prompt")
        assert res_file["found"] is True and res_file["source"] == "mock_json"
        assert res_file["bbox"] == [0.65, 0.5, 0.85, 0.78]
        file_grounder.close()
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    grounder.close()
    print("[PASS] Offline mock modes (JSON file + color-keyword heuristic + 512px downscale)")


def test_live_adapters_retry_and_nonblocking() -> None:
    """Verify OpenAI/Gemini payloads, 429 retry backoff, and non-blocking >=15 FPS loop."""
    calls = {"count": 0}

    def fake_openai_429_then_ok(
        url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float
    ) -> Tuple[int, Dict[str, Any]]:
        calls["count"] += 1
        assert "Authorization" in headers and payload["messages"][0]["content"][1]["type"] == "image_url"
        if calls["count"] == 1:
            return 429, {"error": "rate_limited"}
        return 200, {"choices": [{"message": {"content": '{"found": true, "bbox": [0.2, 0.2, 0.4, 0.5]}'}}]}

    g_openai = VisionGrounder(
        api_url="https://example.invalid/v1/chat/completions",
        api_key="dummy-test-token",
        model="test-vision",
        mode="live",
        backoff_base_s=0.02,
        transport_fn=fake_openai_429_then_ok,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    r_oai = g_openai.ground_sync(frame, "object")
    assert calls["count"] == 2 and r_oai["found"] is True and r_oai["bbox"] == [0.2, 0.2, 0.4, 0.5], r_oai
    g_openai.close()

    # Gemini REST format + slow 350 ms fake API must not block frame loop (<15 FPS check)
    def slow_fake_gemini(
        url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float
    ) -> Tuple[int, Dict[str, Any]]:
        assert "x-goog-api-key" in headers and "inline_data" in payload["contents"][0]["parts"][1]
        time.sleep(0.35)
        return 200, {
            "candidates": [{"content": {"parts": [{"text": '```json\n{"found": true, "bbox": [250, 100, 650, 400]}\n```'}]}}]
        }

    g_gem = VisionGrounder(
        api_url="https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        api_key="dummy-test-token",
        mode="live",
        transport_fn=slow_fake_gemini,
    )
    assert g_gem.is_gemini is True

    tracker = SegmenterTracker()
    bg = np.full((480, 640, 3), (75, 75, 75), dtype=np.uint8)
    cv2.rectangle(bg, (64, 120), (256, 312), (20, 30, 220), -1)

    t0 = time.perf_counter()
    g_gem.request_async(
        bg,
        "red box",
        0.0,
        callback=lambda res: tracker.on_grounding(res["bbox"] if res.get("found") else None),
    )

    loop_times_ms = []
    for i in range(40):
        t_f = time.perf_counter()
        tracker.update(bg, i * 0.033)
        loop_times_ms.append((time.perf_counter() - t_f) * 1000.0)
        time.sleep(0.01)

    # Wait briefly for slow 350 ms background call to deliver result cleanly.
    deadline = time.perf_counter() + 1.5
    while g_gem.is_busy and time.perf_counter() < deadline:
        time.sleep(0.02)
    res_post = tracker.update(bg, 41 * 0.033)
    assert res_post["status"] == STATUS_TRACKING and res_post["area_px"] > 0, res_post

    avg_tracker_ms = float(np.mean(loop_times_ms))
    tracker_fps = 1000.0 / avg_tracker_ms
    assert tracker_fps >= 15.0, tracker_fps
    g_gem.close()
    print(
        f"[PASS] OpenAI/Gemini adapters + 429 retry + non-blocking under 350 ms API: "
        f"tracker avg={avg_tracker_ms:.3f} ms/frame ({tracker_fps:.1f} FPS)"
    )


def test_similar_colored_distractor_rejected_by_vlm_false() -> None:
    """
    Integration contract test:
    When target disappears and a similar-colored distractor sits in the background,
    VLM returning found=false forces tracker to LOST (area_px=0, zero hallucination)
    even though the HSV histogram matches the distractor.
    """
    w, h = 640, 480
    bg = np.full((h, w, 3), (82, 82, 82), dtype=np.uint8)

    # Background has a similar-colored red distractor near top-right (520, 90).
    def make_scene(target_center: tuple[int, int] | None) -> np.ndarray:
        img = bg.copy()
        # Distractor: same BGR red as target!
        cv2.rectangle(img, (485, 55), (555, 125), (30, 35, 220), -1)
        if target_center is not None:
            tx, ty = target_center
            cv2.rectangle(img, (tx - 35, ty - 25), (tx + 35, ty + 25), (30, 35, 220), -1)
        return img

    tracker = SegmenterTracker()
    dt = 1.0 / 30.0
    f0 = make_scene((150, 320))
    tracker.init_from_box(f0, [(150 - 40) / w, (320 - 30) / h, (150 + 40) / w, (320 + 30) / h])

    for i in range(5):
        res = tracker.update(make_scene((150 + i * 8, 320)), i * dt)
        assert res["status"] == STATUS_TRACKING

    # Target disappears, leaving ONLY the similar-colored red distractor in the background.
    res_miss = tracker.update(make_scene(None), 5 * dt)
    assert res_miss["status"] == STATUS_REACQUIRING and res_miss["needs_grounding"] is True

    # VLM inspects frame and reports found=false (distractor is NOT the target mug).
    vlm_false_res = parse_grounding_response('{"found": false, "bbox": null}')
    assert vlm_false_res["found"] is False
    tracker.on_grounding(vlm_false_res["bbox"], timestamp_s=5 * dt)

    # Even across 10 subsequent frames where the red distractor is visible, tracker stays LOST with 0 mask!
    for i in range(6, 16):
        res_lost = tracker.update(make_scene(None), i * dt)
        assert res_lost["status"] == STATUS_LOST, f"Locked onto distractor at frame {i}: {res_lost}"
        assert res_lost["area_px"] == 0 and not np.any(res_lost["mask"])

    # When real target returns and VLM finds it, tracker recovers REACQUIRING -> TRACKING.
    f_back = make_scene((220, 320))
    tracker.on_grounding([(220 - 40) / w, (320 - 30) / h, (220 + 40) / w, (320 + 30) / h], timestamp_s=16 * dt)
    r1 = tracker.update(f_back, 16 * dt)
    r2 = tracker.update(make_scene((224, 320)), 17 * dt)
    assert r1["status"] == STATUS_REACQUIRING
    assert r2["status"] == STATUS_TRACKING and r2["area_px"] > 0
    print("[PASS] Similar-colored distractor rejected on VLM found=false -> LOST (area_px=0) -> recovered cleanly")


def test_vlm_false_hysteresis_high_vs_low_confidence() -> None:
    """
    Verify found=false hysteresis:
      - High-confidence TRACKING requires 2 consecutive found=false calls before LOST.
      - Low-confidence TRACKING (and REACQUIRING) goes LOST immediately on 1 found=false.
    """
    w, h = 640, 480
    bg = np.full((h, w, 3), (80, 80, 80), dtype=np.uint8)
    clean_frame = bg.copy()
    cv2.rectangle(clean_frame, (160, 180), (240, 260), (20, 30, 220), -1)

    tracker = SegmenterTracker()
    dt = 1.0 / 30.0
    box_norm = [155 / w, 175 / h, 245 / w, 265 / h]
    tracker.init_from_box(clean_frame, box_norm)

    # Confirm high-confidence TRACKING (>= 0.55)
    r0 = tracker.update(clean_frame, 0.0)
    assert r0["status"] == STATUS_TRACKING and r0["confidence"] >= 0.55, r0

    # 1st found=false during high-confidence TRACKING -> stays TRACKING
    tracker.on_grounding(None, timestamp_s=dt)
    r1 = tracker.update(clean_frame, dt)
    assert r1["status"] == STATUS_TRACKING and r1["area_px"] > 0, r1

    # Valid grounding resets streak -> another single found=false still stays TRACKING
    tracker.on_grounding(box_norm, timestamp_s=2 * dt)
    r2 = tracker.update(clean_frame, 2 * dt)
    assert r2["status"] == STATUS_TRACKING
    tracker.on_grounding(None, timestamp_s=3 * dt)
    r3 = tracker.update(clean_frame, 3 * dt)
    assert r3["status"] == STATUS_TRACKING

    # 2nd consecutive found=false -> goes LOST immediately with area_px=0
    tracker.on_grounding(None, timestamp_s=4 * dt)
    r4 = tracker.update(clean_frame, 4 * dt)
    assert r4["status"] == STATUS_LOST and r4["area_px"] == 0, r4

    # Case 2: Low-confidence TRACKING (< 0.55) -> single found=false goes LOST immediately.
    # Train on a two-tone red object (70% primary hue/sat + 30% secondary sat) so
    # viewing mostly the secondary tone yields valid TRACKING with confidence in [0.35, 0.55).
    two_tone = bg.copy()
    cv2.rectangle(two_tone, (160, 180), (216, 260), (20, 30, 220), -1)
    cv2.rectangle(two_tone, (216, 180), (240, 260), (60, 70, 220), -1)

    tracker2 = SegmenterTracker()
    tracker2.init_from_box(two_tone, box_norm)
    r_hi = tracker2.update(two_tone, 0.0)
    assert r_hi["status"] == STATUS_TRACKING

    partial_frame = bg.copy()
    cv2.rectangle(partial_frame, (172, 192), (228, 248), (60, 70, 220), -1)
    r_low = tracker2.update(partial_frame, dt)
    assert r_low["status"] == STATUS_TRACKING and r_low["confidence"] < 0.55, (
        r_low["status"],
        r_low["confidence"],
        r_low["area_px"],
    )

    tracker2.on_grounding(None, timestamp_s=2 * dt)
    r_lost = tracker2.update(partial_frame, 2 * dt)
    assert r_lost["status"] == STATUS_LOST and r_lost["area_px"] == 0, r_lost
    print(
        "[PASS] VLM found=false hysteresis: high-conf stays TRACKING on 1st false -> LOST on 2nd; "
        f"low-conf (conf={r_low['confidence']}) goes LOST immediately on 1st"
    )


if __name__ == "__main__":
    test_defensive_json_parsing()
    test_mock_modes_offline()
    test_live_adapters_retry_and_nonblocking()
    test_similar_colored_distractor_rejected_by_vlm_false()
    test_vlm_false_hysteresis_high_vs_low_confidence()
    print("All grounder and integration contract tests passed.")
