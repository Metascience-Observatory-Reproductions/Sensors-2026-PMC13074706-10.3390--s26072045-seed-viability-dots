"""Regenerate the 400 plotted dots of Figure 7 from NumPy's legacy seeded generator.

Paper: "An AI-Driven Dual-Spectral Vision-Language Sensing Framework for Intelligent Agricultural
Phenotyping", Sensors 26(7), 2045, 2026. https://doi.org/10.3390/s26072045

The values are the heights of the dots of Figure 7 ("Viability Detection Accuracy (%)", eight models,
50 dots each), read from the vector graphics of the article PDF by extract_figure_points.py and written
to the CSV next to this script. This script regenerates them with NumPy only:

    np.random.seed(42)
    for model, mean, sd in [("ResNet-50", 90.2, 0.8), ("DenseNet-121", 91.5, 0.8), ...]:
        accuracy = np.random.normal(mean, sd, 50)

and compares every dot with the generated value. A dot position in a PDF has no printed digits: the
y coordinates are stored as 32-bit floats and the axis calibration is a fit through six gridlines
(residual < 1e-6 percentage points). The comparison therefore uses a tolerance of TOL = 1e-4
percentage points (about 0.0015 pt, 0.07% of the 2.36 pt dot diameter) instead of a printed rounding
step. The means and SDs are not fitted here: they are the means and SDs of the Accuracy column of the
paper's Table 4 (checks.py shows that a least-squares fit of the dots recovers them to 1e-4).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots.csv"
YCOL = "Viability Detection Accuracy (%)"
TOL = 1e-4            # percentage points; see the docstring

SEED = 42
N = 50
# (model, mean, sd), in the order of the stream (= left to right in Figure 7)
RECIPE = [
    ("ResNet-50", 90.2, 0.8),
    ("DenseNet-121", 91.5, 0.8),
    ("EfficientNet-B4", 92.0, 0.7),
    ("MoCo v2", 92.6, 0.6),
    ("ViT-B/16", 93.4, 0.6),
    ("Swin-T", 94.1, 0.5),
    ("CLIP (ViT-B/32)", 95.4, 0.3),
    ("S3-Net (Ours)", 96.8, 0.2),
]


def generate():
    """One program: seed once, draw the eight models in order."""
    np.random.seed(SEED)
    return {model: np.random.normal(mean, sd, N) for model, mean, sd in RECIPE}


def main():
    gen = generate()
    rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
    out, per_model, worst = [], {}, 0.0
    for r in rows:
        model, k = r["model"], int(r["dot"]) - 1
        pub, g = float(r[YCOL]), float(gen[model][k])
        d = pub - g
        ok = abs(d) <= TOL
        t = per_model.setdefault(model, [0, 0])
        t[0] += ok
        t[1] += 1
        worst = max(worst, abs(d))
        out.append({"model": model, "dot": r["dot"], "stream_position": r["stream_position"],
                    "published": r[YCOL], "generated": repr(g), "diff": "0" if d == 0 else f"{d:.2e}"})
    assert [int(r["stream_position"]) for r in out] == list(range(len(out)))

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    for model, (a, n) in per_model.items():
        print(f"{model}: {a} of {n} dots within {TOL} percentage points of the generated draws")
    tot = sum(a for a, n in per_model.values())
    n_all = sum(n for a, n in per_model.values())
    print(f"largest |published - generated| = {worst:.2e} percentage points")
    print(f"\n{tot} of {n_all} plotted accuracy values (Figure 7) within {TOL} percentage points of "
          f"np.random.seed({SEED}); np.random.normal(mean, sd, {N}) draws")
    sys.exit(0 if tot == n_all else 1)


if __name__ == "__main__":
    main()
