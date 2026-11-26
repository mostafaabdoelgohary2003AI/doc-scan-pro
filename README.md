<p align="center"><img src="assets/logo.png" width="128" alt="doc-scan-pro logo"></p>

# doc-scan-pro

Turn a messy phone photo of a paper sheet into a flat, print-ready scan —
deskew, perspective correction, shadow removal, clean black-and-white.
Classic OpenCV only: no model weights, no network, ~36 ms per photo on a
laptop CPU.

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![opencv](https://img.shields.io/badge/OpenCV-4.8%2B-blueviolet)
![license](https://img.shields.io/badge/license-MIT-green)

## Why

Teachers send handwritten sheets as phone photos; those sheets have to end
up clean enough to print in a book. Taking a flat, well-lit, perfectly
framed photo every time is not realistic — so the pipeline fixes the photo
after the fact. This is the same job mobile scanner apps do, rebuilt from
first principles with code you can read in one sitting.

![before/after](examples/before_after.png)

## Pipeline

```text
phone photo
   │
   ▼
detect page ───────────── edge map (Canny + gap closing)
   │                      fallback: brightness segmentation + min-area rect
   ▼
order corners (TL, TR, BR, BL)
   ▼
perspective transform (homography → flat rectangle)
   ▼
enhance ── divide-by-background (kills shadows) ── adaptive threshold
   ▼
print-ready scan
```

## Quickstart

```bash
pip install -r requirements.txt
python demo.py --n 20        # synthetic benchmark + writes examples/before_after.png
```

Use it on a real photo:

```python
import cv2
from src.pipeline import scan_photo

result = scan_photo(cv2.imread("sheet.jpg"))
cv2.imwrite("scan.png", result["scan"])
print(result["page_detected"])   # False means it enhanced the photo as-is
```

## Honest benchmark

The benchmark is synthetic on purpose: real client sheets are private.
It renders a printed page, then degrades it the way phone photos actually
fail — perspective tilt, rotation, a shadow gradient, gamma, sensor noise —
and asks the pipeline to recover it.

Real output on this machine (CPU-only):

```text
synthetic benchmark over 20 degraded phone photos:
  page detection rate: 100%
  avg time per photo:  0.036s (CPU)
```

What this proves: detection and correction are robust across the degraded
space the generator covers. What it does not prove: performance on every
real camera, handwriting style, or lighting catastrophe. Real photos need a
real trial — that is the roadmap item, not a hidden caveat.

## Project structure

```text
src/
  pipeline.py    # detect_page, corner ordering, homography, enhancement
  benchmark.py   # synthetic page renderer + photo degrader + benchmark loop
demo.py          # runs the benchmark, writes the before/after image
tests/           # corner ordering, transform geometry, binary output, smoke
examples/        # before_after.png (real output)
```

## Roadmap

- [ ] Batch mode (a whole folder of photos → PDF)
- [ ] Real-photo trial set with consenting samples
- [ ] Optional OCR hook (Arabic) to auto-title scans

## Notes

- Developed with AI pair-programming assistance; the pipeline design and the
  fix loop (first benchmark run caught a 10% detection rate — see git
  history — fixed by gap closing, an epsilon sweep and the segmentation
  fallback) are my own.
- License: MIT.
