"""
Synthetic video tests and CPU FPS benchmark for SegmenterTracker.

Covers:
  1. Moving colored object on a noisy, textured 640x480 background that leaves
     the frame (TRACKING -> REACQUIRING -> LOST with area_px=0) and returns
     (LOST -> REACQUIRING -> TRACKING).
  2. Brief occlusion (TRACKING -> REACQUIRING -> TRACKING without dropping to LOST).
  3. Teleport and area-spike rejection (distractor ignored, last good state preserved).
  4. Thread-safe async on_grounding() callback handling.
  5. Sustained CPU FPS benchmark at 640x480 printing average and p95 latency (>= 15 FPS).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION_DIR))

from segmenter_tracker import (  # noqa: E402
    STATUS_LOST,
    STATUS_REACQUIRING,
    STATUS_TRACKING,
    SegmenterTracker,
)


def _make_textured_background(w: int, h: int, seed: int = 7) -> np.ndarray:
    """Create a static low-saturation textured background (carpet/table grain)."""
    rng = np.random.default_rng(seed)
    base = np.full((h, w, 3), (85, 82, 78), dtype=np.int16)
    noise = rng.integers(-22, 23, size=(h, w, 3), dtype=np.int16)
    bg = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Add diagonal grid lines and low-saturation texture blocks.
    for x in range(0, w, 40):
        cv2.line(bg, (x, 0), (x, h), (65, 65, 65), 1)
    for y in range(0, h, 40):
        cv2.line(bg, (0, y), (w, y), (105, 102, 98), 1)
    return bg


def _render_frame(
    bg: np.ndarray,
    obj_center: Optional[Tuple[int, int]],
    angle_deg: float = 25.0,
    size: Tuple[int, int] = (72, 34),
    distractor_center: Optional[Tuple[int, int]] = None,
    distractor_size: Tuple[int, int] = (72, 34),
    occluder_rect: Optional[Tuple[int, int, int, int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Render a 640x480 frame with optional moving red object, distractor, and occluder."""
    frame = bg.copy()
    if obj_center is not None:
        box = cv2.boxPoints((obj_center, size, angle_deg))
        cv2.fillPoly(frame, [np.int32(np.round(box))], (30, 35, 220))  # Saturated red in BGR
    if distractor_center is not None:
        box_d = cv2.boxPoints((distractor_center, distractor_size, -15.0))
        cv2.fillPoly(frame, [np.int32(np.round(box_d))], (30, 35, 220))
    if occluder_rect is not None:
        ox1, oy1, ox2, oy2 = occluder_rect
        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (55, 55, 55), -1)
    if rng is not None:
        jitter = rng.integers(-6, 7, size=frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
    return frame


def test_exit_and_reentry_lifecycle() -> None:
    """Verify TRACKING -> REACQUIRING -> LOST (area_px=0) -> REACQUIRING -> TRACKING."""
    w, h = 640, 480
    bg = _make_textured_background(w, h)
    rng = np.random.default_rng(42)

    tracker = SegmenterTracker()
    dt = 1.0 / 30.0
    statuses = []
    areas = []

    # Initial frame + stub normalized bbox around (120, 220) with box size 72x34.
    f0 = _render_frame(bg, (120, 220), angle_deg=20.0, rng=rng)
    stub_box = [(120 - 44) / w, (220 - 28) / h, (120 + 44) / w, (220 + 28) / h]
    tracker.init_from_box(f0, stub_box)

    # Phase 1: visible & moving (frames 0..14) -> TRACKING
    for i in range(15):
        cx = 120 + i * 10
        cy = 220 + int(15 * np.sin(i * 0.25))
        frame = _render_frame(bg, (cx, cy), angle_deg=20.0 + i, rng=rng)
        res = tracker.update(frame, i * dt)
        statuses.append(res["status"])
        areas.append(res["area_px"])
        assert res["status"] == STATUS_TRACKING, f"Frame {i}: {res}"
        assert res["area_px"] > 0 and res["centroid_px"] is not None

    # Phase 2: object leaves frame completely (frames 15..24) -> REACQUIRING then LOST with area_px=0
    saw_reacquire_out = False
    saw_lost = False
    for i in range(15, 25):
        frame = _render_frame(bg, None, rng=rng)
        res = tracker.update(frame, i * dt)
        statuses.append(res["status"])
        areas.append(res["area_px"])
        assert res["area_px"] == 0, f"Hallucinated mask at frame {i}: area={res['area_px']}"
        assert not np.any(res["mask"]), f"Non-zero mask while absent at frame {i}"
        assert res["needs_grounding"] is True
        if res["status"] == STATUS_REACQUIRING:
            saw_reacquire_out = True
        if res["status"] == STATUS_LOST:
            saw_lost = True
    assert saw_reacquire_out and saw_lost, statuses

    # Phase 3: object returns on opposite side (frames 25..34) -> REACQUIRING then TRACKING
    reentry_statuses = []
    for i in range(25, 35):
        cx = 460 - (i - 25) * 6
        cy = 150 + (i - 25) * 3
        frame = _render_frame(bg, (cx, cy), angle_deg=-15.0, rng=rng)
        res = tracker.update(frame, i * dt)
        reentry_statuses.append(res["status"])
        statuses.append(res["status"])

    assert reentry_statuses[0] == STATUS_REACQUIRING, reentry_statuses
    assert STATUS_TRACKING in reentry_statuses[1:], reentry_statuses
    assert reentry_statuses[-1] == STATUS_TRACKING, reentry_statuses
    print(
        "[PASS] Lifecycle (exit & re-entry): "
        f"phase1={statuses[0]}, exit={statuses[15]}->{statuses[24]} (area_px=0), "
        f"reentry={reentry_statuses[0]}->{reentry_statuses[-1]}"
    )


def test_brief_occlusion_and_spike_rejection() -> None:
    """Verify brief occlusion (TRACKING -> REACQUIRING -> TRACKING) and teleport/spike rejection."""
    w, h = 640, 480
    bg = _make_textured_background(w, h, seed=11)
    rng = np.random.default_rng(99)
    tracker = SegmenterTracker()
    dt = 1.0 / 30.0

    f0 = _render_frame(bg, (200, 240), angle_deg=10.0, rng=rng)
    tracker.init_from_box(f0, [(200 - 44) / w, (240 - 28) / h, (200 + 44) / w, (240 + 28) / h])

    # Track cleanly for 5 frames.
    for i in range(5):
        res = tracker.update(_render_frame(bg, (200 + i * 6, 240), rng=rng), i * dt)
        assert res["status"] == STATUS_TRACKING

    # Brief 3-frame occlusion (< LOST_AFTER_MISSES=5): should enter REACQUIRING, never LOST.
    occ_statuses = []
    for i in range(5, 8):
        cx = 200 + i * 6
        frame = _render_frame(bg, (cx, 240), occluder_rect=(190, 180, 290, 300), rng=rng)
        res = tracker.update(frame, i * dt)
        occ_statuses.append(res["status"])
        assert res["area_px"] == 0
    assert all(s == STATUS_REACQUIRING for s in occ_statuses), occ_statuses

    # Object re-emerges past occluder -> back to TRACKING cleanly.
    res_rec = tracker.update(_render_frame(bg, (254, 240), rng=rng), 8 * dt)
    assert res_rec["status"] == STATUS_TRACKING and res_rec["area_px"] > 0

    # Teleport + area-spike rejection test:
    res_before = tracker.update(_render_frame(bg, (260, 240), rng=rng), 9 * dt)
    assert res_before["status"] == STATUS_TRACKING

    # 1) Sudden teleport jump > speed-based limit (110 px in 1/30 s) -> rejected without hallucinating.
    teleport_frame = _render_frame(bg, None, distractor_center=(370, 240), rng=rng)
    res_teleport = tracker.update(teleport_frame, 10 * dt)
    assert res_teleport["status"] == STATUS_REACQUIRING and res_teleport["area_px"] == 0, res_teleport

    # Restore tracking cleanly at last real location (proving last good state was kept).
    res_after_tp = tracker.update(_render_frame(bg, (264, 240), rng=rng), 11 * dt)
    assert res_after_tp["status"] == STATUS_TRACKING and res_after_tp["area_px"] > 0

    # 2) Huge area spike inside local search window (220x140 vs 72x34) -> rejected.
    spike_frame = _render_frame(
        bg, None, distractor_center=(265, 240), distractor_size=(220, 140), rng=rng
    )
    res_spike = tracker.update(spike_frame, 12 * dt)
    assert res_spike["status"] == STATUS_REACQUIRING and res_spike["area_px"] == 0, res_spike

    # Recover via async on_grounding(None) (safe no-crash while absent) then valid on_grounding(bbox).
    tracker.on_grounding(None, timestamp_s=12 * dt)
    res_none = tracker.update(_render_frame(bg, None, rng=rng), 13 * dt)
    assert res_none["area_px"] == 0 and res_none["needs_grounding"] is True

    tracker.on_grounding([(260 - 44) / w, (240 - 28) / h, (260 + 44) / w, (240 + 28) / h], timestamp_s=14 * dt)
    res_g1 = tracker.update(_render_frame(bg, (262, 240), rng=rng), 14 * dt)
    res_g2 = tracker.update(_render_frame(bg, (264, 240), rng=rng), 15 * dt)
    assert res_g1["status"] == STATUS_REACQUIRING
    assert res_g2["status"] == STATUS_TRACKING and res_g2["area_px"] > 0
    print(
        "[PASS] Brief occlusion + teleport/area-spike rejection + async on_grounding: "
        f"occlusion={occ_statuses}->{res_rec['status']}, "
        f"teleport={res_teleport['status']}, spike={res_spike['status']}"
    )


def benchmark_fps(num_frames: int = 180) -> None:
    """Measure average and p95 per-frame tracker latency and FPS on 640x480 CPU input."""
    w, h = 640, 480
    bg = _make_textured_background(w, h, seed=5)
    # Smooth ping-pong trajectory (no wrap-around teleport across frame boundaries).
    frames = []
    for i in range(num_frames):
        phase = (i * 5) % 800
        cx = 120 + (phase if phase <= 400 else 800 - phase)
        cy = 240 + int(80 * np.sin(i * 0.08))
        frames.append(_render_frame(bg, (cx, cy), angle_deg=i * 2.0))

    tracker = SegmenterTracker()
    tracker.init_from_box(frames[0], [(120 - 44) / w, (240 - 28) / h, (120 + 44) / w, (240 + 28) / h])

    latencies_ms = []
    dt = 1.0 / 30.0
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        res = tracker.update(frame, i * dt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        assert res["status"] == STATUS_TRACKING

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    print(
        f"[BENCHMARK] 640x480 CPU ({num_frames} frames): "
        f"avg={avg_ms:.3f} ms/frame | p95={p95_ms:.3f} ms/frame | FPS={fps:.1f}"
    )
    assert fps >= 15.0, f"FPS too low: {fps:.1f}"


if __name__ == "__main__":
    test_exit_and_reentry_lifecycle()
    test_brief_occlusion_and_spike_rejection()
    benchmark_fps()
    print("All tracker tests and FPS benchmark passed.")
