"""
PROJECT ATLAS Level 3 — Unified Live & Video Object Segmentation Runner.

Supports both:
  --video <file>
  --live <camera_index | frame_directory | stream_url>
routing every frame through process_frame(frame, timestamp, description).

Outputs:
  candidate/vision/out/tracks.jsonl
  candidate/vision/out/annotated.mp4 (video mode or --save-video)
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION_DIR))

from grounder import VisionGrounder  # noqa: E402
from segmenter_tracker import (  # noqa: E402
    STATUS_LOST,
    STATUS_REACQUIRING,
    STATUS_TRACKING,
    SegmenterTracker,
)

# Grounding cadence constants (seconds in input timestamp domain).
KEYFRAME_GROUND_INTERVAL_S = 2.0
REACQUIRE_GROUND_COOLDOWN_S = 0.25
DEFAULT_FPS = 30.0
DEFAULT_OUT_DIR = VISION_DIR / "out"

STATUS_COLORS = {
    STATUS_TRACKING: (40, 200, 60),     # Green
    STATUS_REACQUIRING: (0, 175, 255),  # Amber
    STATUS_LOST: (40, 40, 225),         # Red
}


class AsyncVideoWriter:
    """Writes annotated frames to MP4 on a background thread so encoding does not stall the loop."""

    def __init__(self, out_path: Path, fps: float, frame_size: Tuple[int, int]) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(str(out_path), fourcc, max(1.0, fps), frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=128)
        self._thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self._thread.start()

    def write(self, frame: np.ndarray) -> None:
        self._queue.put(frame)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            self._writer.write(item)

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=10.0)
        self._writer.release()


class VisionPipeline:
    """Coordinates async VLM grounding with fast per-frame local tracking."""

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        tracker: Optional[SegmenterTracker] = None,
    ) -> None:
        self.grounder = grounder or VisionGrounder()
        self.tracker = tracker or SegmenterTracker()
        self._startup_requested = False
        self._last_ground_req_t: Optional[float] = None

    def _on_grounder_result(self, g_res: Dict[str, Any]) -> None:
        bbox = g_res.get("bbox") if g_res.get("found") else None
        self.tracker.on_grounding(bbox, timestamp_s=g_res.get("timestamp_s"))

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        description: str,
    ) -> Dict[str, Any]:
        """
        Process one BGR frame at timestamp (seconds) for plain-English description.

        Triggers asynchronous grounding on startup, periodically every
        KEYFRAME_GROUND_INTERVAL_S, and on REACQUIRING/LOST (throttled by
        REACQUIRE_GROUND_COOLDOWN_S) without ever blocking the frame loop.
        """
        if not self._startup_requested:
            self._startup_requested = True
            self._last_ground_req_t = timestamp
            self.grounder.request_async(
                frame, description, timestamp, callback=self._on_grounder_result
            )

        result = self.tracker.update(frame, timestamp)

        if not self.grounder.is_busy:
            elapsed_since_req = (
                timestamp - self._last_ground_req_t
                if self._last_ground_req_t is not None
                else KEYFRAME_GROUND_INTERVAL_S
            )
            should_reacquire = (
                result["needs_grounding"] and elapsed_since_req >= REACQUIRE_GROUND_COOLDOWN_S
            )
            should_keyframe = elapsed_since_req >= KEYFRAME_GROUND_INTERVAL_S
            if should_reacquire or should_keyframe:
                self._last_ground_req_t = timestamp
                self.grounder.request_async(
                    frame, description, timestamp, callback=self._on_grounder_result
                )

        sync_age = self.grounder.get_sync_age_ms()
        result["vlm_sync_age_ms"] = sync_age if sync_age >= 0 else None
        return result

    def close(self) -> None:
        self.grounder.close()


_DEFAULT_PIPELINE_LOCK = threading.Lock()
_DEFAULT_PIPELINE: Optional[VisionPipeline] = None


def process_frame(frame: np.ndarray, timestamp: float, description: str) -> Dict[str, Any]:
    """Module-level core API: process_frame(frame, timestamp, description) -> result."""
    global _DEFAULT_PIPELINE
    with _DEFAULT_PIPELINE_LOCK:
        if _DEFAULT_PIPELINE is None:
            _DEFAULT_PIPELINE = VisionPipeline()
        pipeline = _DEFAULT_PIPELINE
    return pipeline.process_frame(frame, timestamp, description)


def reset_default_pipeline() -> None:
    """Close and reset the module-level default pipeline instance."""
    global _DEFAULT_PIPELINE
    with _DEFAULT_PIPELINE_LOCK:
        if _DEFAULT_PIPELINE is not None:
            _DEFAULT_PIPELINE.close()
            _DEFAULT_PIPELINE = None


def draw_overlay(frame: np.ndarray, result: Dict[str, Any], fps_instant: float) -> np.ndarray:
    """Render translucent mask, cleaned contour, centroid crosshair, orientation arrow, badge, and FPS."""
    vis = frame.copy()
    status = result["status"]
    color = STATUS_COLORS.get(status, (200, 200, 200))

    mask = result.get("mask")
    bbox = result.get("bbox")
    if result["area_px"] > 0 and mask is not None and bbox is not None:
        bx, by, bw, bh = bbox
        h, w = vis.shape[:2]
        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(w, bx + bw)
        y2 = min(h, by + bh)

        # Blend translucent mask only inside bbox ROI for minimal CPU overhead.
        if x2 > x1 and y2 > y1:
            roi_vis = vis[y1:y2, x1:x2]
            roi_mask = mask[y1:y2, x1:x2] > 0
            if np.any(roi_mask):
                tint = np.array([40, 210, 60], dtype=np.float32)
                roi_vis[roi_mask] = np.clip(
                    0.58 * roi_vis[roi_mask].astype(np.float32) + 0.42 * tint,
                    0,
                    255,
                ).astype(np.uint8)

            contours, _ = cv2.findContours(
                (mask[y1:y2, x1:x2] > 0).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if contours:
                shifted = [c + np.array([[[x1, y1]]]) for c in contours]
                cv2.drawContours(vis, shifted, -1, (40, 255, 80), 2)

        if result.get("oriented_box"):
            pts = np.int32(np.round(result["oriented_box"]))
            cv2.polylines(vis, [pts], True, (255, 220, 0), 1)

        if result.get("centroid_px") is not None:
            cx, cy = int(round(result["centroid_px"][0])), int(round(result["centroid_px"][1]))
            cv2.drawMarker(vis, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

            if result.get("orientation_deg") is not None:
                rad = math.radians(float(result["orientation_deg"]))
                arrow_len = max(24, int(round(0.45 * max(bw, bh))))
                ex = int(round(cx + arrow_len * math.cos(rad)))
                ey = int(round(cy + arrow_len * math.sin(rad)))
                cv2.arrowedLine(vis, (cx, cy), (ex, ey), (0, 220, 255), 2, tipLength=0.25)

    # Top-left status badge and FPS counter.
    cv2.rectangle(vis, (10, 10), (310, 66), (20, 20, 20), -1)
    cv2.rectangle(vis, (10, 10), (310, 66), color, 2)
    cv2.putText(
        vis,
        f"{status} | FPS: {fps_instant:5.1f}",
        (18, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"area: {result['area_px']} px ({result['area_pct']:.2f}%)",
        (18, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    return vis


def _iter_frame_directory(dir_path: Path, fps: float = DEFAULT_FPS) -> Iterator[Tuple[int, float, np.ndarray]]:
    """Stream sorted image files from a directory sequentially."""
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    files = sorted(p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not files:
        raise RuntimeError(f"No image frames found in directory: {dir_path}")
    for idx, img_path in enumerate(files):
        frame = cv2.imread(str(img_path))
        if frame is not None:
            yield idx, idx / fps, frame


def _iter_video_capture(
    source: Any, is_live_camera_or_stream: bool
) -> Tuple[cv2.VideoCapture, float, Iterator[Tuple[int, float, np.ndarray]]]:
    """Open cv2.VideoCapture for video file, camera index, or stream URL."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video/stream source: {source!r}")

    reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = reported_fps if 1.0 <= reported_fps <= 120.0 else DEFAULT_FPS

    def _gen() -> Iterator[Tuple[int, float, np.ndarray]]:
        idx = 0
        t_start = time.perf_counter()
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts = (time.perf_counter() - t_start) if is_live_camera_or_stream else (idx / fps)
            yield idx, ts, frame
            idx += 1

    return cap, fps, _gen()


def _format_track_record(
    frame_idx: int,
    timestamp_s: float,
    result: Dict[str, Any],
    fps_instant: float,
) -> Dict[str, Any]:
    """Serialize required per-frame spatial fields for out/tracks.jsonl."""
    return {
        "frame_idx": frame_idx,
        "timestamp_ms": round(timestamp_s * 1000.0, 2),
        "status": result["status"],
        "centroid_px": result["centroid_px"],
        "centroid_norm": result["centroid_norm"],
        "bbox": result["bbox"],
        "orientation_deg": result["orientation_deg"],
        "area_px": result["area_px"],
        "area_pct": result["area_pct"],
        "fps_instant": round(fps_instant, 2),
        "vlm_sync_age_ms": result["vlm_sync_age_ms"],
    }


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    no_display: bool = False,
    save_video: Optional[bool] = None,
    mock_json_path: Optional[str] = None,
    max_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute the full tracking/segmentation pipeline on video or live input."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "tracks.jsonl"
    annotated_path = out_dir / "annotated.mp4"

    is_live = live_source is not None
    write_mp4 = (not is_live) if save_video is None else save_video

    cap: Optional[cv2.VideoCapture] = None
    writer: Optional[AsyncVideoWriter] = None
    tracks_file = None
    grounder = VisionGrounder(mock_json_path=mock_json_path)
    pipeline = VisionPipeline(grounder=grounder)

    status_counts = {STATUS_TRACKING: 0, STATUS_REACQUIRING: 0, STATUS_LOST: 0}
    latencies_ms: List[float] = []
    frame_count = 0
    wall_start = time.perf_counter()

    try:
        if video_path is not None:
            vpath = Path(video_path)
            if not vpath.is_file():
                raise FileNotFoundError(f"Video file not found: {vpath}")
            cap, stream_fps, frame_iter = _iter_video_capture(str(vpath), is_live_camera_or_stream=False)
        elif live_source is not None:
            src_path = Path(live_source)
            if src_path.is_dir():
                stream_fps = DEFAULT_FPS
                frame_iter = _iter_frame_directory(src_path, fps=stream_fps)
            else:
                src: Any = int(live_source) if live_source.isdigit() else live_source
                cap, stream_fps, frame_iter = _iter_video_capture(src, is_live_camera_or_stream=True)
        else:
            raise ValueError("Provide either --video or --live.")

        tracks_file = tracks_path.open("w", encoding="utf-8")

        for frame_idx, ts, frame in frame_iter:
            if max_frames is not None and frame_idx >= max_frames:
                break

            t0 = time.perf_counter()
            result = pipeline.process_frame(frame, ts, prompt)
            proc_s = max(1e-6, time.perf_counter() - t0)
            fps_instant = 1.0 / proc_s

            annotated = draw_overlay(frame, result, fps_instant)

            if write_mp4:
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = AsyncVideoWriter(annotated_path, stream_fps, (w, h))
                writer.write(annotated)

            rec = _format_track_record(frame_idx, ts, result, fps_instant)
            tracks_file.write(json.dumps(rec) + "\n")

            if is_live and not no_display:
                cv2.imshow("ATLAS Level 3 Vision", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break

            frame_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(frame_ms)
            status_counts[result["status"]] = status_counts.get(result["status"], 0) + 1
            frame_count += 1

    except KeyboardInterrupt:
        print("\n[runner] Interrupted by user (Ctrl+C); shutting down cleanly.")
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.close()
        if tracks_file is not None:
            tracks_file.flush()
            tracks_file.close()
        pipeline.close()
        if is_live and not no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    total_wall_s = max(1e-6, time.perf_counter() - wall_start)
    avg_loop_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_loop_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    end_to_end_fps = frame_count / total_wall_s if frame_count > 0 else 0.0

    summary = {
        "frames": frame_count,
        "total_wall_s": round(total_wall_s, 4),
        "end_to_end_fps": round(end_to_end_fps, 2),
        "avg_frame_ms": round(avg_loop_ms, 3),
        "p95_frame_ms": round(p95_loop_ms, 3),
        "status_counts": status_counts,
        "tracks_jsonl": str(tracks_path),
        "annotated_mp4": str(annotated_path) if write_mp4 and frame_count > 0 else None,
        "grounder_mode": grounder.mode,
    }
    print(
        f"[SUMMARY] mode={grounder.mode} | frames={frame_count} | "
        f"end_to_end_FPS={end_to_end_fps:.1f} | avg={avg_loop_ms:.3f}ms | p95={p95_loop_ms:.3f}ms | "
        f"status={status_counts}"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PROJECT ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization"
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help='Plain-English target description (e.g. "the red coffee mug")',
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", help="Path to input video file (.mp4, .avi, etc.)")
    src_group.add_argument(
        "--live",
        help="Live input: camera index (e.g. 0), frame directory path, or stream URL",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory (default: out/)")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV preview window in --live mode")
    parser.add_argument("--save-video", action="store_true", help="Force saving out/annotated.mp4 in --live mode")
    parser.add_argument("--no-video", action="store_true", help="Skip writing out/annotated.mp4")
    parser.add_argument("--mock-json", default=None, help="Optional mock grounding JSON file")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    save_video: Optional[bool] = None
    if args.no_video:
        save_video = False
    elif args.save_video:
        save_video = True

    try:
        summary = run_pipeline(
            prompt=args.prompt,
            video_path=args.video,
            live_source=args.live,
            out_dir=Path(args.out_dir),
            no_display=args.no_display,
            save_video=save_video,
            mock_json_path=args.mock_json,
            max_frames=args.max_frames,
        )
        return 0 if summary["frames"] > 0 else 1
    except Exception as exc:
        print(f"[runner] Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
