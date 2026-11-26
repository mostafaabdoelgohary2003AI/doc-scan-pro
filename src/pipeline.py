"""The scanning pipeline.

    photo -> detect page contour -> perspective-correct -> enhance -> scan

Every stage is classic computer vision (no model weights, no network):
contour detection for the page, a homography for the deskew, and adaptive
thresholding for the print-ready black-and-white look.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_PAGE_AREA_RATIO = 0.25  # a real page fills at least a quarter of the photo


def _quadrilateral_candidates(binary: np.ndarray, image_area: int) -> list[np.ndarray]:
    """4-point page candidates from a binary edge/region map."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
    candidates = []
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        for eps in (0.015, 0.025, 0.04):  # relax until the polygon closes to 4 points
            approx = cv2.approxPolyDP(contour, eps * peri, True)
            if len(approx) == 4 and cv2.contourArea(approx) > MIN_PAGE_AREA_RATIO * image_area:
                candidates.append(approx.reshape(4, 2).astype(np.float32))
                break
    return candidates


def detect_page(image: np.ndarray) -> np.ndarray | None:
    """Return the 4 corner points of the page, or None.

    Two passes, standard for document scanners: (1) edge map with gap
    closing, looking for a quadrilateral; (2) brightness segmentation -
    paper is brighter than the desk - with a min-area-rectangle fallback.
    """
    small = cv2.resize(image, None, fx=0.5, fy=0.5)  # smooths noise, 4x faster
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    image_area = gray.shape[0] * gray.shape[1]

    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    candidates = _quadrilateral_candidates(edges, image_area)
    if not candidates:
        # brightness segmentation: paper vs desk
        _, regions = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        regions = cv2.morphologyEx(regions, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
        candidates = _quadrilateral_candidates(regions, image_area)
        if not candidates:
            contours, _ = cv2.findContours(regions, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            if contours and cv2.contourArea(contours[0]) > MIN_PAGE_AREA_RATIO * image_area:
                box = cv2.minAreaRect(contours[0])
                candidates.append(cv2.boxPoints(box).astype(np.float32))
    if not candidates:
        return None
    return candidates[0] * 2.0  # undo the 0.5 downscale


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32)
    s = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([
        points[np.argmin(s)],    # top-left: smallest x+y
        points[np.argmin(diff)], # top-right: smallest x-y
        points[np.argmax(s)],    # bottom-right: largest x+y
        points[np.argmax(diff)], # bottom-left: largest x-y
    ], dtype=np.float32)


def four_point_transform(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Warp the quadrilateral given by *points* into a flat rectangle."""
    rect = order_corners(points)
    tl, tr, br, bl = rect
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    width, height = max(width, 8), max(height, 8)
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    return cv2.warpPerspective(image, matrix, (width, height))


def enhance(image: np.ndarray) -> np.ndarray:
    """Print-ready look: grayscale, background flattening, adaptive threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # divide by a heavy blur to remove shadows/uneven lighting
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=25, sigmaY=25)
    flattened = cv2.divide(gray, background, scale=255)
    clean = cv2.adaptiveThreshold(
        flattened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15
    )
    return clean


def scan_photo(image: np.ndarray) -> dict:
    """Full pipeline. Returns the scan plus diagnostics."""
    corners = detect_page(image)
    if corners is not None:
        flattened = four_point_transform(image, corners)
        detected = True
    else:
        # no reliable page contour: fall back to enhancing the photo as-is
        flattened = image
        detected = False
    clean = enhance(flattened)
    return {"scan": clean, "page_detected": detected, "corners": corners}
