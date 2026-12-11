"""
Asynchronous Plain-English VLM/LLM Vision Grounder for Level 3 CV.

Supports:
  - Live OpenAI-compatible chat/completions (base64 data URL image input)
  - Live Gemini REST generateContent (detected automatically from VISION_API_URL)
  - Offline mock mode (JSON file or HSV color-keyword heuristic) when no API key is set

Runs live API calls on a single background worker thread so the main video
tracking loop never blocks or drops below real-time frame rates.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from dotenv import load_dotenv

MAX_GROUNDING_DIM = 512
JPEG_QUALITY = 85
DEFAULT_TIMEOUT_S = 12.0
MAX_HTTP_RETRIES = 2
BACKOFF_BASE_S = 0.4
MIN_MOCK_AREA_RATIO = 0.0005  # Minimum region area fraction (~0.05%) for color heuristic.
MIN_BOX_SIZE_NORM = 0.01      # Reject degenerate boxes narrower/shorter than 1% of frame.

# HSV ranges for offline color-keyword fallback (OpenCV H in [0, 179], S/V in [0, 255]).
COLOR_HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 80, 50), (10, 255, 255)), ((170, 80, 50), (179, 255, 255))],
    "orange": [((11, 80, 60), (22, 255, 255))],
    "yellow": [((23, 80, 60), (35, 255, 255))],
    "green": [((36, 60, 50), (85, 255, 255))],
    "cyan": [((86, 60, 50), (102, 255, 255))],
    "teal": [((86, 60, 50), (102, 255, 255))],
    "blue": [((103, 70, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (155, 255, 255))],
    "violet": [((131, 60, 50), (155, 255, 255))],
    "pink": [((156, 60, 60), (169, 255, 255))],
    "magenta": [((156, 60, 60), (169, 255, 255))],
    "white": [((0, 0, 210), (179, 35, 255))],
    "black": [((0, 0, 0), (179, 255, 45))],
}


def build_grounding_prompt(description: str) -> str:
    """Construct a strict JSON grounding prompt for the VLM."""
    return (
        f"Locate the target object described as: \"{description}\".\n"
        "Respond with ONLY a single JSON object matching this exact schema:\n"
        '{"found": true, "bbox": [x1, y1, x2, y2]}\n'
        "Rules:\n"
        "- Coordinates [x1, y1, x2, y2] are [xmin, ymin, xmax, ymax] normalized to [0.0, 1.0].\n"
        "- If the described object is absent, occluded, or not clearly visible, respond ONLY with:\n"
        '{"found": false, "bbox": null}'
    )


def downscale_for_grounding(frame: np.ndarray, max_dim: int = MAX_GROUNDING_DIM) -> np.ndarray:
    """Downscale BGR frame so its longest edge is at most max_dim pixels (~512 px)."""
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or longest <= 0:
        return frame
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _extract_first_json_object(text: str) -> Optional[str]:
    """Strip markdown fences and extract the first balanced {...} JSON object from text."""
    cleaned = text.strip()
    cleaned = re.sub(r"```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()

    start = cleaned.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if not in_string:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    return None


def parse_grounding_response(raw_text: str, is_gemini: bool = False) -> Dict[str, Any]:
    """
    Defensively parse VLM text into {"found": bool, "bbox": [x1,y1,x2,y2] | None, ...}.

    Handles markdown fences, extra prose, 0-1000 scales, [ymin, xmin, ymax, xmax]
    ordering (via box_2d / dict keys / ymin hint / Gemini 0-1000 output), clamping,
    and degenerate box rejection.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return {"found": False, "bbox": None, "error": "Empty response", "raw_text": raw_text}

    json_str = _extract_first_json_object(raw_text)
    if json_str is None:
        return {"found": False, "bbox": None, "error": "No JSON object found", "raw_text": raw_text}

    try:
        payload = json.loads(json_str)
    except json.JSONDecodeError as exc:
        return {"found": False, "bbox": None, "error": f"Invalid JSON: {exc}", "raw_text": raw_text}

    if not isinstance(payload, dict):
        return {"found": False, "bbox": None, "error": "JSON root is not an object", "raw_text": raw_text}

    found_val = payload.get("found")
    if isinstance(found_val, str):
        found_bool = found_val.strip().lower() == "true"
    else:
        found_bool = bool(found_val) if found_val is not None else ("bbox" in payload or "box_2d" in payload)

    if not found_bool:
        return {"found": False, "bbox": None, "error": None, "raw_text": raw_text}

    raw_box = payload.get("bbox")
    box_key = "bbox"
    if raw_box is None and "box_2d" in payload:
        raw_box = payload.get("box_2d")
        box_key = "box_2d"

    # Support explicit dict format e.g. {"ymin": ..., "xmin": ..., "ymax": ..., "xmax": ...}.
    if isinstance(raw_box, dict):
        if all(k in raw_box for k in ("xmin", "ymin", "xmax", "ymax")):
            coords = [raw_box["xmin"], raw_box["ymin"], raw_box["xmax"], raw_box["ymax"]]
            explicit_yxyx = False
        elif all(k in raw_box for k in ("x1", "y1", "x2", "y2")):
            coords = [raw_box["x1"], raw_box["y1"], raw_box["x2"], raw_box["y2"]]
            explicit_yxyx = False
        else:
            return {"found": False, "bbox": None, "error": "Unsupported dict bbox keys", "raw_text": raw_text}
    elif isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        coords = list(raw_box)
        explicit_yxyx = (
            box_key == "box_2d"
            or str(payload.get("format", "")).lower() in ("yxyx", "ymin_xmin_ymax_xmax")
            or bool(re.search(r"\bymin\b\s*,\s*\bxmin\b", raw_text, re.IGNORECASE))
        )
    else:
        return {"found": False, "bbox": None, "error": "Missing or invalid 4-element bbox", "raw_text": raw_text}

    try:
        vals = [float(v) for v in coords]
    except (TypeError, ValueError):
        return {"found": False, "bbox": None, "error": "Non-numeric bbox values", "raw_text": raw_text}

    if any(not np.isfinite(v) for v in vals):
        return {"found": False, "bbox": None, "error": "Non-finite bbox values", "raw_text": raw_text}

    # Detect 0-1000 coordinate scale vs 0-1 normalized scale.
    max_abs = max(abs(v) for v in vals)
    scaled_1000 = False
    if max_abs > 1.5:
        if max_abs <= 1000.0 and min(vals) >= -5.0:
            vals = [v / 1000.0 for v in vals]
            scaled_1000 = True
        else:
            return {"found": False, "bbox": None, "error": "Coordinates out of [0,1] or [0,1000]", "raw_text": raw_text}

    # Convert [ymin, xmin, ymax, xmax] -> [xmin, ymin, xmax, ymax] when detected.
    if explicit_yxyx or (is_gemini and scaled_1000):
        vals = [vals[1], vals[0], vals[3], vals[2]]

    # Clamp to [0.0, 1.0].
    x1, y1, x2, y2 = [max(0.0, min(1.0, v)) for v in vals]

    # Reject degenerate or inverted boxes.
    if (x2 - x1) < MIN_BOX_SIZE_NORM or (y2 - y1) < MIN_BOX_SIZE_NORM:
        return {"found": False, "bbox": None, "error": "Degenerate or inverted bbox", "raw_text": raw_text}

    return {
        "found": True,
        "bbox": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)],
        "error": None,
        "raw_text": raw_text,
    }


def color_keyword_ground(frame: np.ndarray, prompt: str) -> Dict[str, Any]:
    """
    Offline fallback heuristic: find color keyword in prompt and return the largest
    matching HSV color region as a normalized [x1, y1, x2, y2] bbox.
    """
    work = downscale_for_grounding(frame)
    h, w = work.shape[:2]
    prompt_lower = prompt.lower()

    matched_color: Optional[str] = None
    for color in COLOR_HSV_RANGES:
        if re.search(rf"\b{re.escape(color)}\b", prompt_lower):
            matched_color = color
            break

    if matched_color is None:
        return {"found": False, "bbox": None, "error": f"No color keyword in prompt: {prompt!r}"}

    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mask = np.zeros((h, w), dtype=np.uint8)
    for low, high in COLOR_HSV_RANGES[matched_color]:
        mask = cv2.bitwise_or(
            mask,
            cv2.inRange(hsv, np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8)),
        )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(32, int(round(h * w * MIN_MOCK_AREA_RATIO)))

    best_area = 0
    best_rect: Optional[Tuple[int, int, int, int]] = None
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= min_area and area > best_area:
            best_area = area
            bx = int(stats[label, cv2.CC_STAT_LEFT])
            by = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            best_rect = (bx, by, bw, bh)

    if best_rect is None:
        return {"found": False, "bbox": None, "error": None}

    bx, by, bw, bh = best_rect
    bbox_norm = [
        round(max(0.0, bx / float(w)), 5),
        round(max(0.0, by / float(h)), 5),
        round(min(1.0, (bx + bw) / float(w)), 5),
        round(min(1.0, (by + bh) / float(h)), 5),
    ]
    return {"found": True, "bbox": bbox_norm, "error": None}


class VisionGrounder:
    """
    Async background VLM/LLM grounding adapter with live OpenAI/Gemini + offline mock modes.

    Never raises or blocks the caller's video loop when submitting async requests.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        mode: str = "auto",
        mock_json_path: Optional[str] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_retries: int = MAX_HTTP_RETRIES,
        backoff_base_s: float = BACKOFF_BASE_S,
        transport_fn: Optional[Callable[[str, Dict[str, str], Dict[str, Any], float], Tuple[int, Dict[str, Any]]]] = None,
    ) -> None:
        # Load .env cleanly if present (never commits or stores real keys in code).
        load_dotenv(Path(__file__).resolve().parent / ".env")
        load_dotenv()

        self.api_url = (api_url if api_url is not None else os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key if api_key is not None else os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model if model is not None else os.environ.get("VISION_MODEL", "gpt-4o-mini")).strip()
        self.mock_json_path = (
            mock_json_path if mock_json_path is not None else os.environ.get("VISION_MOCK_JSON", "")
        ).strip()

        if mode == "auto":
            if self.mock_json_path or not self.api_key or not self.api_url:
                self.mode = "mock"
            else:
                self.mode = "live"
        else:
            self.mode = mode

        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self._transport_fn = transport_fn

        # Single-slot async worker state (latest request wins, never queues backlog).
        self._cond = threading.Condition()
        self._pending_job: Optional[Tuple[np.ndarray, str, float, Optional[Callable[[Dict[str, Any]], None]]]] = None
        self._busy = False
        self._stopped = False
        self._last_sync_wall_s: Optional[float] = None
        self._last_result: Optional[Dict[str, Any]] = None

        self._worker = threading.Thread(target=self._worker_loop, name="vision-grounder", daemon=True)
        self._worker.start()

    @property
    def is_gemini(self) -> bool:
        """Detect Gemini REST endpoints by URL pattern."""
        lower = self.api_url.lower()
        return "generativelanguage.googleapis.com" in lower or ":generatecontent" in lower

    @property
    def is_busy(self) -> bool:
        with self._cond:
            return self._busy or self._pending_job is not None

    def get_sync_age_ms(self) -> float:
        """Milliseconds since the last completed grounding sync (or -1.0 if never synced)."""
        with self._cond:
            if self._last_sync_wall_s is None:
                return -1.0
            return round((time.monotonic() - self._last_sync_wall_s) * 1000.0, 2)

    def get_last_result(self) -> Optional[Dict[str, Any]]:
        with self._cond:
            return dict(self._last_result) if self._last_result is not None else None

    def close(self) -> None:
        """Shut down background worker thread cleanly."""
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def _default_http_post(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout: float,
    ) -> Tuple[int, Dict[str, Any]]:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        try:
            body = resp.json()
        except ValueError:
            body = {"raw_body": resp.text}
        return resp.status_code, body

    def _load_mock_json(self) -> Dict[str, Any]:
        """Read grounding JSON from disk in file-based mock mode."""
        path = Path(self.mock_json_path)
        if not path.exists():
            return {"found": False, "bbox": None, "error": f"Mock JSON missing: {path}"}
        text = path.read_text(encoding="utf-8")
        return parse_grounding_response(text, is_gemini=False)

    def _call_live_api(self, frame: np.ndarray, prompt_desc: str) -> Dict[str, Any]:
        """Send downscaled JPEG frame to OpenAI-compatible or Gemini REST endpoint with retries."""
        work = downscale_for_grounding(frame)
        ok_enc, buf = cv2.imencode(".jpg", work, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok_enc:
            return {"found": False, "bbox": None, "error": "JPEG encode failed", "source": "live"}
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt_text = build_grounding_prompt(prompt_desc)

        is_gem = self.is_gemini
        if is_gem:
            url = self.api_url
            if ":generatecontent" not in url.lower():
                url = f"{url.rstrip('/')}/models/{self.model}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            }
            payload: Dict[str, Any] = {
                "contents": [
                    {
                        "parts": [
                            {"text": prompt_text},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64_img}},
                        ]
                    }
                ],
                "generationConfig": {"temperature": 0},
            }
        else:
            url = self.api_url
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            payload = {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                        ],
                    }
                ],
            }

        post_fn = self._transport_fn or self._default_http_post
        last_err = "Unknown error"
        for attempt in range(self.max_retries + 1):
            try:
                status, data = post_fn(url, headers, payload, self.timeout_s)
                if status == 200:
                    raw_text = self._extract_model_text(data, is_gemini=is_gem)
                    parsed = parse_grounding_response(raw_text, is_gemini=is_gem)
                    parsed["source"] = "gemini" if is_gem else "openai"
                    return parsed
                last_err = f"HTTP {status}"
                if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    time.sleep(self.backoff_base_s * (2 ** attempt))
                    continue
                break
            except Exception as exc:
                last_err = str(exc)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_s * (2 ** attempt))
                    continue
                break

        return {"found": False, "bbox": None, "error": last_err, "source": "live"}

    @staticmethod
    def _extract_model_text(data: Dict[str, Any], is_gemini: bool) -> str:
        """Extract assistant text content from Gemini REST or OpenAI chat/completions JSON."""
        if not isinstance(data, dict):
            return ""
        if is_gemini:
            candidates = data.get("candidates") or []
            if candidates:
                parts = (candidates[0].get("content") or {}).get("parts") or []
                return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        choices = data.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content", "")
            if isinstance(content, list):
                return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
            return str(content)
        return json.dumps(data)

    def ground_sync(self, frame: np.ndarray, prompt_desc: str, timestamp_s: float = 0.0) -> Dict[str, Any]:
        """Run one synchronous grounding call (used by the worker thread and offline tests)."""
        if self.mode == "mock":
            if self.mock_json_path:
                res = self._load_mock_json()
                res["source"] = "mock_json"
            else:
                res = color_keyword_ground(frame, prompt_desc)
                res["source"] = "mock_color"
        else:
            res = self._call_live_api(frame, prompt_desc)

        res["timestamp_s"] = timestamp_s
        with self._cond:
            self._last_sync_wall_s = time.monotonic()
            self._last_result = dict(res)
        return res

    def request_async(
        self,
        frame: np.ndarray,
        prompt_desc: str,
        timestamp_s: float,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> bool:
        """
        Submit a non-blocking grounding request to the background worker thread.

        If a previous queued job has not started yet, replaces it with the newer frame.
        """
        small_copy = downscale_for_grounding(frame).copy()
        with self._cond:
            if self._stopped:
                return False
            self._pending_job = (small_copy, prompt_desc, timestamp_s, callback)
            self._cond.notify()
        return True

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_job is None and not self._stopped:
                    self._cond.wait()
                if self._stopped:
                    return
                frame_copy, prompt_desc, ts, cb = self._pending_job
                self._pending_job = None
                self._busy = True

            try:
                result = self.ground_sync(frame_copy, prompt_desc, timestamp_s=ts)
            except Exception as exc:
                result = {"found": False, "bbox": None, "error": str(exc), "timestamp_s": ts}

            with self._cond:
                self._busy = False

            if cb is not None:
                try:
                    cb(result)
                except Exception:
                    # Never let callback errors terminate the background worker.
                    pass
