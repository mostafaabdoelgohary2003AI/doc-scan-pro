"""Run the synthetic benchmark and save a before/after example.

Usage: python demo.py [--n 20]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.benchmark import degrade, render_page, run_benchmark
from src.pipeline import scan_photo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    report = run_benchmark(args.n)
    print(f"synthetic benchmark over {report['samples']} degraded phone photos:")
    print(f"  page detection rate: {report['page_detection_rate']:.0%}")
    print(f"  avg time per photo:  {report['avg_seconds_per_photo']}s (CPU)")

    # before/after example for the README
    photo = degrade(render_page(3), 3)
    result = scan_photo(photo)
    scan_bgr = cv2.cvtColor(result["scan"], cv2.COLOR_GRAY2BGR)
    scan_bgr = cv2.resize(scan_bgr, (photo.shape[1], photo.shape[0]))
    pair = np.hstack([photo, np.full((photo.shape[0], 12, 3), 30, np.uint8), scan_bgr])
    cv2.putText(pair, "phone photo", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 220), 2)
    cv2.putText(pair, "doc-scan-pro", (photo.shape[1] + 32, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 220), 2)
    out = Path(__file__).parent / "examples" / "before_after.png"
    cv2.imwrite(str(out), pair)
    print(f"  before/after saved:  {out} (page_detected={result['page_detected']})")


if __name__ == "__main__":
    main()
