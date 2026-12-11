"""
Binary mask cleaning and spatial geometry extraction for Level 3 CV.

Computes all spatial measurements (centroid, tight axis-aligned bbox,
oriented bounding box, principal-axis orientation angle, and mask area)
directly from the cleaned binary mask using OpenCV and NumPy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def clean_binary_mask(
    raw_mask: np.ndarray,
    kernel_size: int = 5,
    min_area_px: int = 25,
    search_center: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Denoise a raw binary mask with morphological open/close and keep one clean component.

    - MORPH_OPEN removes isolated speckle noise.
    - MORPH_CLOSE fills small interior holes.
    - Connected components drops blobs smaller than min_area_px and picks the
      largest valid blob (preferring proximity to search_center if provided and
      areas are comparable).
    """
    binary = ((raw_mask > 0).astype(np.uint8)) * 255
    if not np.any(binary):
        return binary

    k = max(3, kernel_size | 1)  # Ensure odd kernel size >= 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        closed, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(binary)

    best_label = -1
    best_score = -1.0
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        score = float(area)
        if search_center is not None:
            dist = math.hypot(
                float(centroids[label, 0]) - search_center[0],
                float(centroids[label, 1]) - search_center[1],
            )
            # Mild tie-breaker toward last known position without overriding much larger blobs.
            score = area / (1.0 + 0.002 * dist)
        if score > best_score:
            best_score = score
            best_label = label

    if best_label < 0:
        return np.zeros_like(binary)

    cleaned = np.zeros_like(binary)
    cleaned[labels == best_label] = 255
    return cleaned


def extract_mask_geometry(mask: np.ndarray) -> Dict[str, Any]:
    """
    Extract exact spatial metrics directly from a binary mask (0 / 255 uint8).

    Returns:
        {
          "area_px": int,
          "area_pct": float,
          "centroid_px": [cx, cy] | None,
          "centroid_norm": [nx, ny] | None,
          "bbox": [x, y, w, h] | None,
          "oriented_box": [[x, y], ...] | None,
          "orientation_deg": float | None,
        }
    """
    height, width = mask.shape[:2]
    frame_area = float(height * width) if height > 0 and width > 0 else 1.0

    binary = (mask > 0).astype(np.uint8)
    moments = cv2.moments(binary, binaryImage=True)
    area_px = int(round(moments["m00"]))

    if area_px <= 0:
        return {
            "area_px": 0,
            "area_pct": 0.0,
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "oriented_box": None,
            "orientation_deg": None,
        }

    # Centroid in pixel and normalized [0, 1] image coordinates.
    cx = float(moments["m10"] / moments["m00"])
    cy = float(moments["m01"] / moments["m00"])

    # Tight axis-aligned bounding box [x, y, w, h] from foreground pixels.
    bx, by, bw, bh = cv2.boundingRect(binary)

    # Principal-axis angle from second-order central image moments (+x right, +y down).
    mu20 = float(moments["mu20"])
    mu02 = float(moments["mu02"])
    mu11 = float(moments["mu11"])
    if abs(mu20 - mu02) < 1e-6 and abs(mu11) < 1e-6:
        orientation_deg = 0.0
    else:
        orientation_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
        orientation_deg = math.degrees(orientation_rad)

    # Minimum-area oriented bounding box corners from foreground coordinates.
    ys, xs = np.nonzero(binary)
    pts = np.column_stack((xs, ys)).astype(np.float32)
    rect = cv2.minAreaRect(pts)
    box_corners: List[List[float]] = [
        [round(float(p[0]), 2), round(float(p[1]), 2)]
        for p in cv2.boxPoints(rect)
    ]

    return {
        "area_px": area_px,
        "area_pct": round((area_px / frame_area) * 100.0, 4),
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / width, 5), round(cy / height, 5)],
        "bbox": [int(bx), int(by), int(bw), int(bh)],
        "oriented_box": box_corners,
        "orientation_deg": round(orientation_deg, 2),
    }
