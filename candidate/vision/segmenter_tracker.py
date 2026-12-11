"""
Fast local HSV back-projection segmenter and tracker for Level 3 CV.

Runs at a compact working resolution (~320x240) so CPU throughput stays well
above 15 FPS, while never blocking on slow VLM grounding calls. Exposes a
thread-safe on_grounding() hook for asynchronous re-grounding updates.
"""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from geometry import clean_binary_mask, extract_mask_geometry

# ---------------------------------------------------------------------------
# Tunable Threshold Constants (working resolution ~320x240)
# ---------------------------------------------------------------------------
WORK_MAX_WIDTH = 320
WORK_MAX_HEIGHT = 240

# 2D Hue-Saturation histogram bins and foreground S/V gates (ignore gray/dark noise).
HIST_H_BINS = 30
HIST_S_BINS = 32
HSV_MIN_SATURATION = 40
HSV_MIN_VALUE = 40
HSV_MAX_VALUE = 250

# Back-projection probability threshold (0..255) and morphological cleaning.
BACKPROJ_THRESHOLD = 45
MORPH_KERNEL_SIZE = 5
MIN_MASK_AREA_PX = 36

# Local search window padding around the last tracked box while TRACKING.
SEARCH_WINDOW_PAD_FACTOR = 1.6
MIN_SEARCH_RADIUS_PX = 40

# Temporal validation limits: reject low confidence, teleports, and sudden area spikes.
MIN_CONFIDENCE = 0.35
BASE_MAX_JUMP_PX = 28.0
MAX_SPEED_PX_PER_SEC = 450.0
MAX_AREA_GROWTH_RATIO = 2.6
MIN_AREA_SHRINK_RATIO = 0.28

# State machine hysteresis counts.
LOST_AFTER_MISSES = 5
REACQUIRE_CONFIRM_FRAMES = 2
VLM_ABSENT_CONFIRM_COUNT = 2
HIGH_CONFIDENCE_THRESHOLD = 0.55

# Tracking states.
STATUS_TRACKING = "TRACKING"
STATUS_REACQUIRING = "REACQUIRING"
STATUS_LOST = "LOST"


class SegmenterTracker:
    """Fast HSV histogram back-projection segmenter with state machine and thread-safe grounding."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hist: Optional[np.ndarray] = None
        self._status: str = STATUS_LOST
        self._miss_count: int = 0
        self._was_lost: bool = False
        self._reacquire_streak: int = 0
        self._needs_grounding: bool = True
        # When VLM explicitly reports found=false, block local HSV-only re-acquisition
        # until VLM provides a new bounding box (prevents locking onto distractors).
        self._vlm_absent_confirmed: bool = False
        self._vlm_false_streak: int = 0
        self._last_confidence: float = 0.0

        # Reference geometry stored in working-resolution coordinates.
        self._last_centroid_work: Optional[Tuple[float, float]] = None
        self._last_bbox_work: Optional[Tuple[int, int, int, int]] = None
        self._ref_area_work: Optional[float] = None

        # Previous input-resolution centroid and timestamp for velocity estimation.
        self._prev_centroid_px: Optional[Tuple[float, float]] = None
        self._prev_t: Optional[float] = None

        # Pending asynchronous grounding update from background worker thread.
        self._has_pending_grounding: bool = False
        self._pending_bbox_norm: Optional[List[float]] = None
        self._last_grounding_ts: Optional[float] = None

    @staticmethod
    def _resize_to_work(frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Resize input BGR frame uniformly to fit within WORK_MAX_WIDTH x WORK_MAX_HEIGHT."""
        h, w = frame.shape[:2]
        scale = min(1.0, WORK_MAX_WIDTH / float(w), WORK_MAX_HEIGHT / float(h))
        if scale < 1.0:
            work_w = max(1, int(round(w * scale)))
            work_h = max(1, int(round(h * scale)))
            work = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)
            return work, scale
        return frame, 1.0

    @staticmethod
    def _build_hs_histogram(hsv_roi: np.ndarray) -> np.ndarray:
        """Build a normalized 2D H-S histogram while masking out low-S / low-V pixels."""
        sv_mask = cv2.inRange(
            hsv_roi,
            np.array([0, HSV_MIN_SATURATION, HSV_MIN_VALUE], dtype=np.uint8),
            np.array([180, 255, HSV_MAX_VALUE], dtype=np.uint8),
        )
        # Fallback to unmasked center crop if target has almost no saturated pixels.
        if int(np.count_nonzero(sv_mask)) < 12:
            sv_mask = None
        hist = cv2.calcHist(
            [hsv_roi],
            [0, 1],
            sv_mask,
            [HIST_H_BINS, HIST_S_BINS],
            [0, 180, 0, 256],
        )
        cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
        return hist

    @staticmethod
    def _norm_box_to_work_rect(
        bbox_norm: List[float],
        work_w: int,
        work_h: int,
    ) -> Tuple[int, int, int, int]:
        """Convert normalized [x1, y1, x2, y2] box into clamped integer working pixels."""
        x1 = max(0, min(work_w - 2, int(round(float(bbox_norm[0]) * work_w))))
        y1 = max(0, min(work_h - 2, int(round(float(bbox_norm[1]) * work_h))))
        x2 = max(x1 + 2, min(work_w, int(round(float(bbox_norm[2]) * work_w))))
        y2 = max(y1 + 2, min(work_h, int(round(float(bbox_norm[3]) * work_h))))
        return x1, y1, x2, y2

    def _init_from_box_locked(
        self,
        frame: np.ndarray,
        bbox_norm: List[float],
        timestamp_s: Optional[float] = None,
        mark_reacquiring: bool = False,
    ) -> None:
        """Build object HSV model and initial mask geometry from a grounding box."""
        work, scale = self._resize_to_work(frame)
        work_h, work_w = work.shape[:2]
        x1, y1, x2, y2 = self._norm_box_to_work_rect(bbox_norm, work_w, work_h)

        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        hsv_roi = hsv[y1:y2, x1:x2]
        self._hist = self._build_hs_histogram(hsv_roi)

        # Segment inside the grounding box to get an accurate initial mask area & centroid.
        work_mask, confidence = self._segment_roi(
            hsv, x1, y1, x2, y2, search_center=((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        )
        geom = extract_mask_geometry(work_mask)

        if geom["area_px"] >= MIN_MASK_AREA_PX and geom["centroid_px"] is not None:
            cx, cy = geom["centroid_px"]
            bx, by, bw, bh = geom["bbox"]
            self._last_centroid_work = (cx, cy)
            self._last_bbox_work = (bx, by, bw, bh)
            self._ref_area_work = float(geom["area_px"])
            orig_h, orig_w = frame.shape[:2]
            inv_scale = 1.0 / scale
            self._prev_centroid_px = (
                min(float(orig_w), cx * inv_scale),
                min(float(orig_h), cy * inv_scale),
            )
        else:
            # Fall back to box geometry until update() confirms a clean mask.
            self._last_centroid_work = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
            self._last_bbox_work = (x1, y1, x2 - x1, y2 - y1)
            self._ref_area_work = float(max(MIN_MASK_AREA_PX, (x2 - x1) * (y2 - y1) * 0.6))
            self._prev_centroid_px = None

        self._miss_count = 0
        self._needs_grounding = False
        self._vlm_absent_confirmed = False
        self._vlm_false_streak = 0
        self._last_confidence = confidence
        if mark_reacquiring or confidence < MIN_CONFIDENCE:
            self._status = STATUS_REACQUIRING
            self._was_lost = True
            self._reacquire_streak = 0
        else:
            self._status = STATUS_TRACKING
            self._was_lost = False
            self._reacquire_streak = 0

        if timestamp_s is not None:
            self._prev_t = timestamp_s

    def init_from_box(self, frame: np.ndarray, bbox_norm: List[float]) -> None:
        """Synchronously initialize the tracker from an initial normalized [x1, y1, x2, y2] box."""
        with self._lock:
            self._init_from_box_locked(frame, bbox_norm, timestamp_s=None, mark_reacquiring=False)

    def on_grounding(self, bbox_norm: Optional[List[float]], timestamp_s: Optional[float] = None) -> None:
        """
        Thread-safe callback invoked by the async grounder worker when a box arrives.

        Stores the latest grounding result without blocking; update() consumes it
        on the main loop thread. Passing None indicates the object was not found.
        """
        with self._lock:
            self._pending_bbox_norm = list(bbox_norm) if bbox_norm is not None else None
            self._has_pending_grounding = True
            self._last_grounding_ts = timestamp_s

    def _segment_roi(
        self,
        hsv: np.ndarray,
        rx1: int,
        ry1: int,
        rx2: int,
        ry2: int,
        search_center: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Run histogram back-projection + S/V gating + morphological cleaning inside an ROI."""
        work_h, work_w = hsv.shape[:2]
        roi_hsv = hsv[ry1:ry2, rx1:rx2]
        if roi_hsv.size == 0 or self._hist is None:
            return np.zeros((work_h, work_w), dtype=np.uint8), 0.0

        backproj = cv2.calcBackProject([roi_hsv], [0, 1], self._hist, [0, 180, 0, 256], scale=1)

        # Zero out low-saturation/low-value pixels so background grays/shadows do not fire.
        sv_valid = (
            (roi_hsv[:, :, 1] >= HSV_MIN_SATURATION)
            & (roi_hsv[:, :, 2] >= HSV_MIN_VALUE)
            & (roi_hsv[:, :, 2] <= HSV_MAX_VALUE)
        )
        backproj[~sv_valid] = 0

        raw_roi = ((backproj >= BACKPROJ_THRESHOLD).astype(np.uint8)) * 255
        local_center = (
            (search_center[0] - rx1, search_center[1] - ry1)
            if search_center is not None
            else None
        )
        cleaned_roi = clean_binary_mask(
            raw_roi,
            kernel_size=MORPH_KERNEL_SIZE,
            min_area_px=MIN_MASK_AREA_PX,
            search_center=local_center,
        )

        fg = cleaned_roi > 0
        fg_count = int(np.count_nonzero(fg))
        if fg_count < MIN_MASK_AREA_PX:
            return np.zeros((work_h, work_w), dtype=np.uint8), 0.0

        mean_prob = float(np.mean(backproj[fg])) / 255.0
        if self._ref_area_work and self._ref_area_work > 0:
            area_sim = min(fg_count, self._ref_area_work) / max(fg_count, self._ref_area_work)
        else:
            area_sim = 1.0
        confidence = round(0.7 * mean_prob + 0.3 * area_sim, 3)

        work_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        work_mask[ry1:ry2, rx1:rx2] = cleaned_roi
        return work_mask, confidence

    def _compute_search_window(self, work_w: int, work_h: int) -> Tuple[int, int, int, int]:
        """Compute local search window when TRACKING, or full frame when REACQUIRING/LOST."""
        if self._status != STATUS_TRACKING or self._last_bbox_work is None or self._last_centroid_work is None:
            return 0, 0, work_w, work_h

        _, _, bw, bh = self._last_bbox_work
        cx, cy = self._last_centroid_work
        half_w = max(MIN_SEARCH_RADIUS_PX, int(round(0.5 * bw * SEARCH_WINDOW_PAD_FACTOR)))
        half_h = max(MIN_SEARCH_RADIUS_PX, int(round(0.5 * bh * SEARCH_WINDOW_PAD_FACTOR)))
        rx1 = max(0, int(math.floor(cx - half_w)))
        ry1 = max(0, int(math.floor(cy - half_h)))
        rx2 = min(work_w, int(math.ceil(cx + half_w)))
        ry2 = min(work_h, int(math.ceil(cy + half_h)))
        return rx1, ry1, rx2, ry2

    def _empty_result(
        self,
        orig_h: int,
        orig_w: int,
        confidence: float = 0.0,
    ) -> Dict[str, Any]:
        """Build a zero-hallucination result dictionary when object is absent/rejected."""
        return {
            "status": self._status,
            "needs_grounding": self._needs_grounding,
            "confidence": confidence,
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "oriented_box": None,
            "orientation_deg": None,
            "velocity_px_s": [0.0, 0.0],
            "mask": np.zeros((orig_h, orig_w), dtype=np.uint8),
        }

    def update(self, frame: np.ndarray, t: float) -> Dict[str, Any]:
        """
        Process one BGR frame at timestamp t (seconds) and return mask + spatial telemetry.

        Never blocks on or invokes the grounder directly; exposes `needs_grounding`
        so the runner can trigger background re-grounding asynchronously.
        """
        orig_h, orig_w = frame.shape[:2]

        with self._lock:
            dt = max(1e-4, float(t) - self._prev_t) if self._prev_t is not None else 0.033
            self._prev_t = float(t)

            # Consume any pending async grounding box safely.
            if self._has_pending_grounding:
                pending_box = self._pending_bbox_norm
                self._has_pending_grounding = False
                self._pending_bbox_norm = None
                if pending_box is None:
                    self._vlm_false_streak += 1
                    high_conf_tracking = (
                        self._status == STATUS_TRACKING
                        and self._last_confidence >= HIGH_CONFIDENCE_THRESHOLD
                    )
                    # While high-confidence TRACKING, require VLM_ABSENT_CONFIRM_COUNT consecutive
                    # found=false results before overriding tracking; otherwise apply immediately.
                    if not high_conf_tracking or self._vlm_false_streak >= VLM_ABSENT_CONFIRM_COUNT:
                        self._status = STATUS_LOST
                        self._was_lost = True
                        self._miss_count = LOST_AFTER_MISSES
                        self._reacquire_streak = 0
                        self._prev_centroid_px = None
                        self._last_confidence = 0.0
                        self._vlm_absent_confirmed = True
                        self._needs_grounding = True
                        return self._empty_result(orig_h, orig_w, confidence=0.0)
                else:
                    self._vlm_false_streak = 0
                    self._vlm_absent_confirmed = False
                    if self._hist is None:
                        self._init_from_box_locked(
                            frame, pending_box, timestamp_s=t, mark_reacquiring=False
                        )
                    elif self._status != STATUS_TRACKING:
                        # Re-anchor search and re-init histogram on recovery from REACQUIRING/LOST.
                        self._init_from_box_locked(
                            frame, pending_box, timestamp_s=t, mark_reacquiring=True
                        )

            # If VLM confirmed object is absent, stay LOST with zero mask until VLM finds it again.
            if self._vlm_absent_confirmed:
                self._status = STATUS_LOST
                self._needs_grounding = True
                return self._empty_result(orig_h, orig_w, confidence=0.0)

            if self._hist is None:
                self._status = STATUS_LOST
                self._needs_grounding = True
                return self._empty_result(orig_h, orig_w, confidence=0.0)

            work, scale = self._resize_to_work(frame)
            work_h, work_w = work.shape[:2]
            hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

            rx1, ry1, rx2, ry2 = self._compute_search_window(work_w, work_h)
            search_center = (
                self._last_centroid_work if self._status == STATUS_TRACKING else None
            )
            work_mask, confidence = self._segment_roi(
                hsv, rx1, ry1, rx2, ry2, search_center=search_center
            )
            geom = extract_mask_geometry(work_mask)

            # Validate candidate mask against minimum area, confidence, teleport, and area spike.
            valid = geom["area_px"] >= MIN_MASK_AREA_PX and confidence >= MIN_CONFIDENCE
            if valid and self._status == STATUS_TRACKING and self._last_centroid_work is not None:
                cx_w, cy_w = geom["centroid_px"]
                jump_dist = math.hypot(
                    cx_w - self._last_centroid_work[0],
                    cy_w - self._last_centroid_work[1],
                )
                max_jump = BASE_MAX_JUMP_PX + MAX_SPEED_PX_PER_SEC * dt
                if jump_dist > max_jump:
                    valid = False

                if valid and self._ref_area_work and self._ref_area_work > 0:
                    area_ratio = float(geom["area_px"]) / self._ref_area_work
                    if area_ratio > MAX_AREA_GROWTH_RATIO or area_ratio < MIN_AREA_SHRINK_RATIO:
                        valid = False
            elif valid and self._ref_area_work and self._ref_area_work > 0:
                # While REACQUIRING/LOST across the whole frame, reject huge background spikes.
                area_ratio = float(geom["area_px"]) / self._ref_area_work
                if area_ratio > MAX_AREA_GROWTH_RATIO * 1.4 or area_ratio < MIN_AREA_SHRINK_RATIO * 0.7:
                    valid = False

            if not valid:
                # Reject bad mask and keep last good centroid/bbox/area intact.
                self._miss_count += 1
                self._reacquire_streak = 0
                self._prev_centroid_px = None
                self._last_confidence = 0.0
                self._needs_grounding = True
                if self._miss_count >= LOST_AFTER_MISSES:
                    self._status = STATUS_LOST
                    self._was_lost = True
                else:
                    self._status = STATUS_REACQUIRING
                return self._empty_result(orig_h, orig_w, confidence=0.0)

            # Valid detection: advance state machine cleanly.
            self._miss_count = 0
            if self._status == STATUS_LOST:
                self._was_lost = True
                self._reacquire_streak = 1
                self._status = STATUS_REACQUIRING
                self._needs_grounding = False
            elif self._status == STATUS_REACQUIRING:
                if not self._was_lost:
                    self._status = STATUS_TRACKING
                    self._reacquire_streak = 0
                    self._needs_grounding = False
                else:
                    self._reacquire_streak += 1
                    if self._reacquire_streak >= REACQUIRE_CONFIRM_FRAMES:
                        self._status = STATUS_TRACKING
                        self._was_lost = False
                        self._reacquire_streak = 0
                        self._needs_grounding = False
                    else:
                        self._needs_grounding = False
            else:
                self._needs_grounding = False

            # Update reference state in working resolution.
            self._last_confidence = confidence
            cx_w, cy_w = geom["centroid_px"]
            bx_w, by_w, bw_w, bh_w = geom["bbox"]
            self._last_centroid_work = (cx_w, cy_w)
            self._last_bbox_work = (bx_w, by_w, bw_w, bh_w)
            if self._status == STATUS_TRACKING:
                if self._ref_area_work is None:
                    self._ref_area_work = float(geom["area_px"])
                else:
                    self._ref_area_work = 0.85 * self._ref_area_work + 0.15 * float(geom["area_px"])

            # Scale spatial measurements back to input frame dimensions.
            inv_scale = 1.0 / scale
            cx_orig = round(min(float(orig_w), cx_w * inv_scale), 2)
            cy_orig = round(min(float(orig_h), cy_w * inv_scale), 2)
            centroid_px = [cx_orig, cy_orig]
            centroid_norm = [round(cx_orig / orig_w, 5), round(cy_orig / orig_h, 5)]

            bx_o = max(0, int(round(bx_w * inv_scale)))
            by_o = max(0, int(round(by_w * inv_scale)))
            bw_o = min(orig_w - bx_o, max(1, int(round(bw_w * inv_scale))))
            bh_o = min(orig_h - by_o, max(1, int(round(bh_w * inv_scale))))
            bbox_orig = [bx_o, by_o, bw_o, bh_o]

            oriented_orig = [
                [round(p[0] * inv_scale, 2), round(p[1] * inv_scale, 2)]
                for p in geom["oriented_box"]
            ]
            area_px_orig = int(round(geom["area_px"] * (inv_scale * inv_scale)))

            if self._prev_centroid_px is not None:
                vx = round((cx_orig - self._prev_centroid_px[0]) / dt, 2)
                vy = round((cy_orig - self._prev_centroid_px[1]) / dt, 2)
            else:
                vx, vy = 0.0, 0.0
            self._prev_centroid_px = (cx_orig, cy_orig)

            if scale < 1.0:
                full_mask = cv2.resize(work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            else:
                full_mask = work_mask

            return {
                "status": self._status,
                "needs_grounding": self._needs_grounding,
                "confidence": confidence,
                "area_px": area_px_orig,
                "area_pct": geom["area_pct"],
                "centroid_px": centroid_px,
                "centroid_norm": centroid_norm,
                "bbox": bbox_orig,
                "oriented_box": oriented_orig,
                "orientation_deg": geom["orientation_deg"],
                "velocity_px_s": [vx, vy],
                "mask": full_mask,
            }
