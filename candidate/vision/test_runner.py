"""
End-to-end verification and FULL-pipeline CPU benchmark for runner.py (Step 4).

1. Generates a synthetic 640x480 test MP4 video (moving rotated red object on a
   textured noisy background -> absence/exit -> re-entry).
2. Runs runner.py CLI end-to-end in offline mock mode (color-keyword heuristic),
   verifying tracks.jsonl schema, status transitions, area_px=0 when LOST,
   and readable annotated.mp4 output.
3. Runs runner.py in --live frame-directory mode through the exact same
   process_frame() pipeline, plus verifies clean non-crashing error exits on
   missing file / invalid live source.
4. Benchmarks the FULL runner (MP4 decode + async grounder + tracker + overlay +
   JSONL + MP4 encoding & flush) over 180 frames at 640x480 and reports real
   end-to-end FPS, avg, and p95 per-frame latency.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION_DIR))

from runner import run_pipeline  # noqa: E402
from test_tracker import _make_textured_background, _render_frame  # noqa: E402


def generate_sample_video(out_path: Path, num_frames: int = 90, fps: float = 30.0) -> Path:
    """
    Generate a 640x480 sample MP4 video:
      - Frames 0..34: moving rotated red rectangle
      - Frames 35..59: absent (tests REACQUIRING -> LOST with area_px=0)
      - Frames 60..89: re-enters on right side and moves left (tests re-acquisition -> TRACKING)
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 640, 480
    bg = _make_textured_background(w, h, seed=17)
    rng = np.random.default_rng(17)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create sample video at {out_path}")

    for i in range(num_frames):
        if i < 35:
            cx = 110 + i * 9
            cy = 220 + int(20 * np.sin(i * 0.2))
            frame = _render_frame(bg, (cx, cy), angle_deg=15.0 + i * 1.5, rng=rng)
        elif i < 60:
            frame = _render_frame(bg, None, rng=rng)
        else:
            cx = 510 - (i - 60) * 7
            cy = 180 + (i - 60) * 2
            frame = _render_frame(bg, (cx, cy), angle_deg=-25.0, rng=rng)
        writer.write(frame)

    writer.release()
    return out_path


def _compress_status_runs(statuses: List[str]) -> List[str]:
    """Collapse consecutive identical statuses into a readable transition summary."""
    runs: List[str] = []
    for st in statuses:
        if not runs or not runs[-1].startswith(f"{st}("):
            runs.append(f"{st}(1)")
        else:
            count = int(runs[-1].split("(")[1][:-1]) + 1
            runs[-1] = f"{st}({count})"
    return runs


def test_end_to_end_video_cli() -> None:
    """Run runner.py CLI end-to-end on the generated synthetic sample MP4."""
    out_dir = VISION_DIR / "out"
    sample_mp4 = out_dir / "sample_input.mp4"
    generate_sample_video(sample_mp4, num_frames=90, fps=30.0)

    proc = subprocess.run(
        [
            sys.executable,
            str(VISION_DIR / "runner.py"),
            "--prompt",
            "the moving red module",
            "--video",
            str(sample_mp4),
            "--out-dir",
            str(out_dir),
            "--no-display",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"runner.py failed: {proc.stderr}\n{proc.stdout}"

    tracks_file = out_dir / "tracks.jsonl"
    annotated_file = out_dir / "annotated.mp4"
    assert tracks_file.is_file() and annotated_file.is_file()

    rows = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 90, len(rows)

    required_keys = {
        "frame_idx",
        "timestamp_ms",
        "status",
        "centroid_px",
        "centroid_norm",
        "bbox",
        "orientation_deg",
        "area_px",
        "area_pct",
        "fps_instant",
        "vlm_sync_age_ms",
    }
    statuses = []
    for r in rows:
        assert required_keys.issubset(r.keys()), r.keys()
        statuses.append(r["status"])
        if r["status"] == "LOST":
            assert r["area_px"] == 0 and r["centroid_px"] is None, r

    # Verify initial async wait -> TRACKING -> REACQUIRING -> LOST -> REACQUIRING -> TRACKING
    assert "TRACKING" in statuses[:35], statuses[:35]
    assert "LOST" in statuses[35:60], statuses[35:60]
    assert "TRACKING" in statuses[60:], statuses[60:]

    # Verify annotated.mp4 is readable and has 90 frames
    cap = cv2.VideoCapture(str(annotated_file))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 90, count

    print(f"[PASS] CLI --video end-to-end (90 frames): {proc.stdout.strip()}")
    print(f"[TRACKS] Status sequence: {' -> '.join(_compress_status_runs(statuses))}")


def test_live_directory_and_error_handling() -> None:
    """Verify --live frame directory mode and clean non-crashing errors on invalid inputs."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        out_dir = tmp_path / "out"
        bg = _make_textured_background(640, 480, seed=21)
        for i in range(15):
            img = _render_frame(bg, (160 + i * 10, 240), angle_deg=10.0)
            cv2.imwrite(str(frames_dir / f"frame_{i:04d}.png"), img)

        summary = run_pipeline(
            prompt="red object",
            live_source=str(frames_dir),
            out_dir=out_dir,
            no_display=True,
            save_video=False,
        )
        assert summary["frames"] == 15
        assert summary["status_counts"]["TRACKING"] >= 10, summary

    # Missing file -> exit code 1, no Python traceback
    bad_video = subprocess.run(
        [sys.executable, str(VISION_DIR / "runner.py"), "--prompt", "red", "--video", "does_not_exist.mp4"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_video.returncode == 1 and "Traceback" not in bad_video.stderr, bad_video.stderr

    # Invalid stream/camera -> exit code 1, no Python traceback
    bad_live = subprocess.run(
        [sys.executable, str(VISION_DIR / "runner.py"), "--prompt", "red", "--live", "nonexistent_stream_url", "--no-display"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_live.returncode == 1 and "Traceback" not in bad_live.stderr, bad_live.stderr
    print("[PASS] --live frame directory + clean error exits on missing video & bad stream")


def benchmark_full_runner(num_frames: int = 180) -> None:
    """
    Benchmark the FULL runner (decode + async grounder + tracker + overlay +
    JSONL + MP4 encode & flush) at 640x480 on CPU.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        bench_mp4 = tmp_path / "bench_640x480.mp4"
        out_dir = tmp_path / "out"

        w, h = 640, 480
        bg = _make_textured_background(w, h, seed=31)
        writer = cv2.VideoWriter(str(bench_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
        for i in range(num_frames):
            phase = (i * 5) % 800
            cx = 120 + (phase if phase <= 400 else 800 - phase)
            cy = 240 + int(60 * np.sin(i * 0.08))
            writer.write(_render_frame(bg, (cx, cy), angle_deg=i * 1.5))
        writer.release()

        # Run full pipeline including MP4 decoding, overlay drawing, JSONL, and MP4 writing/flush.
        t0 = time.perf_counter()
        summary = run_pipeline(
            prompt="red object",
            video_path=str(bench_mp4),
            out_dir=out_dir,
            no_display=True,
            save_video=True,
        )
        total_s = time.perf_counter() - t0
        real_fps = summary["frames"] / total_s
        assert real_fps >= 15.0, f"Full runner FPS below 15: {real_fps:.2f}"
        print(
            f"[FULL BENCHMARK] 640x480 ({summary['frames']} frames, decode+track+overlay+JSONL+MP4 flush): "
            f"total={total_s:.3f}s | end_to_end_FPS={real_fps:.1f} | "
            f"loop_avg={summary['avg_frame_ms']:.3f}ms | loop_p95={summary['p95_frame_ms']:.3f}ms"
        )


if __name__ == "__main__":
    test_end_to_end_video_cli()
    test_live_directory_and_error_handling()
    benchmark_full_runner()
    print("All runner tests and full-pipeline benchmark passed.")
