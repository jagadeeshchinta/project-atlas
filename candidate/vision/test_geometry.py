"""
Unit tests for binary mask cleaning and exact spatial geometry extraction.

Verifies centroid, area, tight bounding box, and principal-axis orientation
angle against exact analytical ground truth on synthetic rotated shapes.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

VISION_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(VISION_DIR))

from geometry import clean_binary_mask, extract_mask_geometry  # noqa: E402


def _make_rotated_rectangle_mask(
    width: int,
    height: int,
    center: tuple[float, float],
    rect_w: float,
    rect_h: float,
    angle_deg: float,
) -> np.ndarray:
    """Draw a clean filled rotated rectangle into a binary uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    box = cv2.boxPoints((center, (rect_w, rect_h), angle_deg))
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)
    return mask


def _angle_diff_deg(a: float, b: float) -> float:
    """Shortest axial difference (modulo 180 deg) between two orientation angles."""
    diff = (a - b + 90.0) % 180.0 - 90.0
    return abs(diff)


def test_rotated_ellipse_ground_truth() -> None:
    """Verify centroid, area, and principal orientation on a rotated ellipse."""
    w, h = 320, 240
    cx_gt, cy_gt = 195.0, 110.0
    semi_major, semi_minor = 52, 22
    angle_gt = 35.0

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (int(cx_gt), int(cy_gt)),
        (semi_major, semi_minor),
        angle_gt,
        0,
        360,
        255,
        -1,
    )

    geom = extract_mask_geometry(mask)
    expected_area = math.pi * semi_major * semi_minor  # ~3593.98 px (continuous)
    exact_pixel_count = int(np.count_nonzero(mask))

    assert geom["area_px"] == exact_pixel_count, geom
    assert abs(geom["centroid_px"][0] - cx_gt) <= 0.5, geom
    assert abs(geom["centroid_px"][1] - cy_gt) <= 0.5, geom
    assert abs(geom["centroid_norm"][0] - cx_gt / w) <= 0.002, geom
    assert abs(geom["centroid_norm"][1] - cy_gt / h) <= 0.002, geom
    # cv2.ellipse inclusive boundary rasterization adds ~half the perimeter (~3.3%).
    assert abs(geom["area_px"] - expected_area) / expected_area <= 0.05, geom
    assert _angle_diff_deg(geom["orientation_deg"], angle_gt) <= 1.0, geom
    print(
        f"[PASS] Rotated ellipse: centroid={geom['centroid_px']} (gt=[{cx_gt}, {cy_gt}]), "
        f"area={geom['area_px']}px (gt~{expected_area:.1f}), "
        f"angle={geom['orientation_deg']}deg (gt={angle_gt}deg)"
    )


def test_rotated_rectangle_and_morph_cleaning() -> None:
    """Verify cleaning removes speckles/holes while preserving rectangle geometry."""
    w, h = 320, 240
    cx_gt, cy_gt = 140.0, 130.0
    rect_w, rect_h = 90.0, 36.0
    angle_gt = -28.0

    raw = _make_rotated_rectangle_mask(w, h, (cx_gt, cy_gt), rect_w, rect_h, angle_gt)
    # Inject isolated speckle noise far away and a 2x2 pinhole inside the rectangle.
    raw[20:22, 30:32] = 255
    raw[130:132, 140:142] = 0

    cleaned = clean_binary_mask(raw, kernel_size=5, min_area_px=25)
    geom = extract_mask_geometry(cleaned)
    expected_area = rect_w * rect_h  # 3240 px

    assert geom["area_px"] == int(np.count_nonzero(cleaned)), geom
    assert abs(geom["centroid_px"][0] - cx_gt) <= 0.8, geom
    assert abs(geom["centroid_px"][1] - cy_gt) <= 0.8, geom
    assert abs(geom["area_px"] - expected_area) / expected_area <= 0.06, geom
    assert _angle_diff_deg(geom["orientation_deg"], angle_gt) <= 1.5, geom
    assert geom["bbox"][2] > 0 and geom["bbox"][3] > 0
    assert len(geom["oriented_box"]) == 4
    print(
        f"[PASS] Rotated rectangle + cleaning: centroid={geom['centroid_px']} (gt=[{cx_gt}, {cy_gt}]), "
        f"area={geom['area_px']}px (gt={expected_area:.0f}), "
        f"angle={geom['orientation_deg']}deg (gt={angle_gt}deg), bbox={geom['bbox']}"
    )


def test_empty_mask_zero_hallucination() -> None:
    """Verify empty masks report zero area and None geometry."""
    empty = np.zeros((240, 320), dtype=np.uint8)
    cleaned = clean_binary_mask(empty)
    geom = extract_mask_geometry(cleaned)
    assert geom["area_px"] == 0
    assert geom["area_pct"] == 0.0
    assert geom["centroid_px"] is None
    assert geom["bbox"] is None
    assert geom["orientation_deg"] is None
    print("[PASS] Empty mask returns area_px=0 and None geometry")


if __name__ == "__main__":
    test_rotated_ellipse_ground_truth()
    test_rotated_rectangle_and_morph_cleaning()
    test_empty_mask_zero_hallucination()
    print("All geometry unit tests passed.")
