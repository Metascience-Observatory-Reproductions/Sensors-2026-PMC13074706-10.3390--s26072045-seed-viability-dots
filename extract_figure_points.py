"""Read the plotted dots of Figure 7 out of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--s26072045.pdf (open access, not redistributed with this repository).
Writes three CSV files that the other scripts read:

  <name>.csv   one row per plotted dot of Figure 7 (page 18): model, dot number, stream position
               (= drawing order), PDF x and y coordinates (pt) and the value read off the y axis
               ("Viability Detection Accuracy (%)")
  axes.csv     the y-axis gridlines (PDF y coordinate and tick label)
  boxes.csv    the box, median line and whisker ends drawn for each model (axis units)

How it works: every dot is a filled circle (eight Bezier curves, 2.356 pt wide); its centre is
the centre of its bounding box. The y axis is calibrated from the six horizontal gridlines
(88, 90, ..., 98), each matched to the tick label printed next to it: value = a + b * y_pt, fitted
by least squares (the largest residual is printed). The 400 dots are kept in the order in which
the PDF draws them. They come in 8 runs of 50, one per model, left to right.

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26072045.pdf"
OUT = HERE / "Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots.csv"
AXES = HERE / "axes.csv"
BOXES = HERE / "boxes.csv"
PAGE = 18
YCOL = "Viability Detection Accuracy (%)"
# left-to-right order of the x-axis labels of Figure 7
MODELS = ["ResNet-50", "DenseNet-121", "EfficientNet-B4", "MoCo v2", "ViT-B/16", "Swin-T",
          "CLIP (ViT-B/32)", "S3-Net (Ours)"]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    dots, grid, boxes, medians, whisk = [], [], [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "rect" not in d:
            continue
        order += 1
        r, ops = d["rect"], "".join(i[0] for i in d["items"])
        if d["type"] == "fs" and ops == "c" * 8 and abs(r.width - 2.356) < 0.01 and abs(r.height - 2.356) < 0.01:
            dots.append({"order": order, "x": (r.x0 + r.x1) / 2, "y": (r.y0 + r.y1) / 2})
        elif d["type"] == "s" and ops == "l" and r.height == 0 and 300 < r.width < 320:
            grid.append(r.y0)
        elif d["type"] == "f" and ops == "llll" and abs(r.width - 5.8) < 0.1:
            boxes.append(r)
        elif d["type"] == "s" and ops == "l" and abs(r.width - 5.8) < 0.1 and r.height == 0:
            medians.append(r)
        elif d["type"] == "s" and ops == "l" and abs(r.width - 2.9) < 0.1 and r.height == 0:
            whisk.append(r)
    # tick labels next to the gridlines
    words = page.get_text("words")
    pts = []
    for y in sorted(set(grid)):
        lab = [w[4] for w in words if abs((w[1] + w[3]) / 2 - y) < 4 and w[2] < 185 and re.fullmatch(r"\d+", w[4])]
        pts.append((y, float(lab[0])))
    yy, vv = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    b, a = np.polyfit(yy, vv, 1)
    print(f"axis: {len(pts)} gridlines, value = {a:.5f} + {b:.6f} * y_pt; "
          f"{-1 / b:.4f} pt per percentage point; largest gridline residual {np.abs(a + b * yy - vv).max():.2e}")
    if len(dots) != 400:
        sys.exit(f"expected 400 dots on page {PAGE}, found {len(dots)}")
    dots.sort(key=lambda d: d["order"])
    rows = []
    for k, dt in enumerate(dots):
        m = k // 50
        rows.append({"figure": "Figure 7", "model": MODELS[m], "dot": k % 50 + 1, "stream_position": k,
                     "x_pt": f"{dt['x']:.3f}", "y_pt": f"{dt['y']:.4f}", YCOL: f"{a + b * dt['y']:.6f}"})
    # each block of 50 must sit in one column: x spread inside a block is small, blocks are 38 pt apart
    cx = [np.mean([float(r["x_pt"]) for r in rows[50 * m:50 * m + 50]]) for m in range(8)]
    assert all(np.ptp([float(r["x_pt"]) for r in rows[50 * m:50 * m + 50]]) < 25 for m in range(8))
    assert all(x2 > x1 for x1, x2 in zip(cx, cx[1:])), "blocks are not left to right"
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tick_y_pt", "tick_label"])
        for y, v in pts:
            w.writerow([f"{y:.4f}", f"{v:g}"])
    # box plot elements, one per model (left to right by x)
    val = lambda y: a + b * y
    boxes.sort(key=lambda r: r.x0)
    medians.sort(key=lambda r: r.x0)
    with open(BOXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "q1", "median", "q3", "whisker_low", "whisker_high"])
        for m, (bx, md) in enumerate(zip(boxes, medians)):
            xc = (bx.x0 + bx.x1) / 2
            caps = [val(c.y0) for c in whisk if abs((c.x0 + c.x1) / 2 - xc) < 3]
            w.writerow([MODELS[m], f"{val(bx.y1):.6f}", f"{val(md.y0):.6f}", f"{val(bx.y0):.6f}",
                        f"{min(caps):.6f}", f"{max(caps):.6f}"])
    print(f"wrote {OUT.name}: {len(rows)} dots in 8 runs of 50; wrote {AXES.name}, {BOXES.name} ({len(boxes)} boxes)")


if __name__ == "__main__":
    main()
