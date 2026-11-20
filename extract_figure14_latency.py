"""Read the per-frame latency trace of Figure 14 (page 28) out of the article PDF.

Writes screen/figure14_latency_ms.csv (4,459 values, in ms, in the order the PDF draws the line).
The y axis is calibrated from the gridlines of the left panel (0, 5, ..., 25 ms). This file was
screened with the rngdetect detector (`rngdetect screen screen/figure14_latency_ms.csv --deep`, CPU,
all generators and seeds of the main index): no match was found; the saved output is
screen/figure14_latency_screen_output.json.

Run:  python extract_figure14_latency.py   (needs PyMuPDF and sources/10.3390--s26072045.pdf)
"""
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
page = fitz.open(HERE / "sources" / "10.3390--s26072045.pdf")[27]
grid, line = [], None
for d in page.get_drawings(extended=True):
    if "rect" not in d or d["type"] != "s":
        continue
    r = d["rect"]
    if r.height == 0 and r.width > 200 and 550 < r.y0 < 720 and d.get("color") and abs(d["color"][0] - 0.8) < 0.01:
        grid.append(r.y0)
    elif len(d["items"]) == 4458:
        line = d
grid = sorted(set(grid), reverse=True)           # 0, 5, ..., 25 ms from the bottom
b, a = np.polyfit(grid, [5.0 * k for k in range(len(grid))], 1)
pts = [it[1].y for it in line["items"] if it[0] == "l"] + [line["items"][-1][2].y]
v = a + b * np.array(pts)
(HERE / "screen").mkdir(exist_ok=True)
(HERE / "screen" / "figure14_latency_ms.csv").write_text("latency_ms\n" + "\n".join(f"{x:.6f}" for x in v) + "\n")
print(f"{len(v)} latency values, {len(grid)} gridlines, {-1 / b:.4f} pt per ms, mean {v.mean():.3f}, max {v.max():.3f}")
