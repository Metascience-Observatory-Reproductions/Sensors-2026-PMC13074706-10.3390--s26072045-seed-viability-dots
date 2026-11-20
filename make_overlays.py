"""Overlay the generated values on Figure 7 of the article PDF.

Left, the figure as published; right, the same figure with
  - every dot that replay.py reproduces circled in red,
  - the generated value (mean + sd * z of np.random.seed(42); np.random.normal) drawn as a cross
    at the dot's own x position and the y position of the generated value,
  - dots that are not reproduced circled in grey (there are none in this figure),
  - each reproduced run of 50 labelled with its stream positions and mean/sd.

Writes overlays/figure_7_overlay.png and overlays/figure_7_zoom_s3-net.png. Needs PyMuPDF, NumPy and
matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26072045.pdf"
DOTS = HERE / "Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots.csv"
OUT = HERE / "overlays"
YCOL = "Viability Detection Accuracy (%)"
PAGE = 18
ZOOM = 6  # render scale (pixels per pt)
RED = "#d62728"
N = 50


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    gen = {(r["model"], int(r["dot"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    d = []
    for r in csv.DictReader(open(DOTS)):
        g = gen.get((r["model"], int(r["dot"])))
        d.append({"model": r["model"], "dot": int(r["dot"]), "pos": int(r["stream_position"]),
                  "x": float(r["x_pt"]), "y": float(r["y_pt"]), "value": float(r[YCOL]),
                  "generated": float(g["generated"]), "diff": float(g["diff"])})
    # y position (pt) of a value: linear in the gridline calibration
    ax_ = [(float(a["tick_y_pt"]), float(a["tick_label"])) for a in csv.DictReader(open(HERE / "axes.csv"))]
    b, a = np.polyfit([t[1] for t in ax_], [t[0] for t in ax_], 1)          # y_pt = a + b * value
    for r in d:
        r["y_gen"] = a + b * r["generated"]
    # a dot counts as reproduced when replay.py's tolerance holds (its exit code is the authority)
    from replay import RECIPE, TOL
    for r in d:
        r["ok"] = abs(r["diff"]) <= TOL
    sim = [r for r in d if r["ok"]]
    other = [r for r in d if not r["ok"]]
    xy = lambda rows, k="y": ([r["x"] for r in rows], [r[k] for r in rows])

    page = fitz.open(PDF)[PAGE - 1]
    clip = fitz.Rect(150, 62, 515, 284)      # the whole figure: y axis title, axes, dots, rotated model names
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]

    w_in = 7.5
    h_in = w_in * clip.height / clip.width + 1.0
    fig_, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=110)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 7 as published", fontsize=11)
    axes[1].set_title(f"Figure 7: {len(sim)} of {len(d)} dots reproduced by np.random.seed(42); np.random.normal()",
                      fontsize=11)
    ax = axes[1]
    if other:
        ax.scatter(*xy(other), s=22, facecolors="none", edgecolors="0.55", linewidths=0.7)
    ax.scatter(*xy(sim), s=24, facecolors="none", edgecolors=RED, linewidths=0.8)
    ax.scatter(*xy(sim, "y_gen"), s=11, marker="+", color="black", linewidths=0.6)
    for k, (m, mean, sd) in enumerate(RECIPE):
        col = [r for r in sim if r["model"] == m]
        if not col:
            continue
        ax.annotate(f"draws {k * N}-{k * N + N - 1}\n{mean} + {sd} z", (np.mean([r["x"] for r in col]),
                    min(r["y"] for r in col) - 6), ha="center", va="bottom", fontsize=5.2, color=RED,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value (mean + sd z)"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced"),
    ]
    fig_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig_.text(0.5, 0.045, f"max |published - generated| in this figure: {max(abs(r['diff']) for r in sim):.1e} "
              f"percentage points ({max(abs(r['diff']) for r in sim) * -b:.1e} pt)", ha="center", fontsize=7.5, color="0.3")
    fig_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.1, wspace=0.03)
    fig_.savefig(OUT / "figure_7_overlay.png")
    plt.close(fig_)

    # close-up of the densest run (S3-Net, sd 0.2), to show that the crosses sit on the dots
    col = [r for r in sim if r["model"] == "S3-Net (Ours)"]
    cx, cy = xy(col)
    zc = fitz.Rect(min(cx) - 10, min(cy) - 8, max(cx) + 10, max(cy) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(4.5, 4.5 * zc.height / zc.width + 0.6), dpi=200)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    axz.scatter(cx, cy, s=110, facecolors="none", edgecolors=RED, linewidths=0.8)
    axz.scatter(*xy(col, "y_gen"), s=70, marker="+", color="black", linewidths=0.8)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 7, S3-Net (Ours), close-up\nred ring = published dot, black + = 96.8 + 0.2 z[350:400]", fontsize=7)
    fz.tight_layout()
    fz.savefig(OUT / "figure_7_zoom_s3-net.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
