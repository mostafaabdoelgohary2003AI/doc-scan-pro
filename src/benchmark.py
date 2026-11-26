"""Synthetic benchmark: generate messy phone photos of a printed page.

A clean synthetic "page" is rendered (text lines, a table rule, a margin
mark), then degraded the way phone photos actually are: perspective tilt,
rotation, uneven lighting/shadow, and sensor noise. The pipeline must find
and clean it. This measures the real failure mode - detection under
distortion - without needing anyone's private photos.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAGE_W, PAGE_H = 700, 950
PHOTO = 1000


def render_page(seed: int) -> np.ndarray:
    """A synthetic printed sheet (BGR)."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (PAGE_W, PAGE_H), (252, 252, 250))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 26)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except OSError:
        font = small = ImageFont.load_default()
    draw.text((50, 40), f"Exercise Sheet {seed}: The Straight Line", fill=(10, 10, 10), font=font)
    draw.line([(50, 85), (PAGE_W - 50, 85)], fill=(10, 10, 10), width=3)
    y = 120
    for i in range(18):
        indent = int(rng.integers(0, 60))
        words = " ".join(f"word{rng.integers(10, 99)}" for _ in range(int(rng.integers(4, 9))))
        draw.text((50 + indent, y), f"{i + 1}. {words}", fill=(20, 20, 20), font=small)
        y += 44
    draw.rectangle([PAGE_W - 120, 30, PAGE_W - 60, 90], outline=(10, 10, 10), width=2)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def degrade(page: np.ndarray, seed: int) -> np.ndarray:
    """Turn the clean page into a plausible bad phone photo."""
    rng = np.random.default_rng(seed * 7 + 1)
    h, w = page.shape[:2]
    # random perspective: pull each corner inward by a random offset
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    jitter = rng.uniform(-0.07, 0.07, size=(4, 2)) * np.array([w, h], dtype=np.float32)
    dst = src + jitter
    # keep the page fully inside the frame, like any real photo of a sheet
    lo = np.array([0.03 * w, 0.03 * h], dtype=np.float32)
    hi = np.array([0.97 * w, 0.97 * h], dtype=np.float32)
    dst = np.clip(dst, lo, hi).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(page, matrix, (PHOTO, PHOTO),
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(70, 68, 60))
    angle = float(rng.uniform(-4, 4))
    rot = cv2.getRotationMatrix2D((PHOTO / 2, PHOTO / 2), angle, 1.0)
    photo = cv2.warpAffine(photo, rot, (PHOTO, PHOTO),
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(70, 68, 60))
    # lighting: multiplicative shadow gradient + gamma
    gradient = np.linspace(rng.uniform(0.55, 0.8), 1.0, PHOTO, dtype=np.float32)
    if rng.random() < 0.5:
        gradient = gradient[:, None]
    else:
        gradient = gradient[None, :]
    photo = np.clip(photo.astype(np.float32) * gradient[..., None], 0, 255)
    gamma = float(rng.uniform(0.8, 1.25))
    photo = 255.0 * (photo / 255.0) ** gamma
    noise = rng.normal(0, rng.uniform(3, 9), photo.shape)
    return np.clip(photo + noise, 0, 255).astype(np.uint8)


def run_benchmark(n: int = 20) -> dict:
    """Detection rate and speed over *n* synthetic degraded photos."""
    import time

    from .pipeline import scan_photo

    detected = 0
    durations = []
    for seed in range(n):
        photo = degrade(render_page(seed), seed)
        start = time.perf_counter()
        result = scan_photo(photo)
        durations.append(time.perf_counter() - start)
        detected += int(result["page_detected"])
    return {
        "samples": n,
        "page_detection_rate": round(detected / n, 4),
        "avg_seconds_per_photo": round(float(np.mean(durations)), 3),
    }
