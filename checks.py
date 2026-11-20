"""Consistency checks on the plotted values of Figure 7; they need no generator beyond NumPy.

Run:  python checks.py        (needs numpy; reads the CSV files written by extract_figure_points.py
                               and table_4_viability_detection.csv, transcribed from the article)
"""

import csv
import re
from collections import defaultdict

import numpy as np

from replay import DATA, HERE, N, RECIPE, SEED, TOL, YCOL

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
val = defaultdict(list)
for r in rows:
    val[r["model"]].append(float(r[YCOL]))
val = {m: np.array(val[m]) for m, _, _ in RECIPE}
z = np.random.RandomState(SEED).standard_normal(6000)      # the seed-42 stream of standard normals

print("1. What was read from the PDF")
axes = [(float(a["tick_y_pt"]), float(a["tick_label"]))
        for a in csv.DictReader(open(HERE / "axes.csv", encoding="utf-8"))]
y, v = np.array([a[0] for a in axes]), np.array([a[1] for a in axes])
b, a = np.polyfit(y, v, 1)
print(f"   {len(rows)} dots in {len(val)} runs of {N}, one run per model, in drawing order (left to right in Figure 7)")
print(f"   y-axis calibration from {len(axes)} gridlines ({v.min():g} to {v.max():g}): "
      f"{-1 / b:.4f} pt per percentage point, largest gridline residual {np.abs(a + b * y - v).max():.1e}")
allv = np.concatenate(list(val.values()))
print(f"   lowest dot {allv.min():.3f}, highest dot {allv.max():.3f} (no dot at or above 100)")

print("\n2. Table 4 (viability detection), Accuracy column, against the constants of the recipe")
t4 = {r["Method"]: r["Accuracy"] for r in csv.DictReader(open(HERE / "table_4_viability_detection.csv", encoding="utf-8"))}
all_eq = True
for m, mean, sd in RECIPE:
    tm, ts = (float(s) for s in re.match(r"([\d.]+)±([\d.]+)", t4[m]).groups())
    eq = (tm, ts) == (mean, sd)
    all_eq &= eq
    print(f"   {m:16s} Table 4 prints {t4[m]:10s} recipe {mean} +/- {sd}  {'equal' if eq else 'DIFFERENT'}")
print(f"   all 8 equal: {all_eq}")
order = [m for m, _, _ in RECIPE]
print(f"   the stream order of the models is ascending in Table 4 Accuracy: "
      f"{[float(t4[m].split('±')[0]) for m in order] == sorted(float(t4[m].split('±')[0]) for m in order)}; "
      f"Table 4's own row order is {list(t4)}")

print("\n3. Mean and SD of the 50 dots of each model against Table 4")
for m, mean, sd in RECIPE:
    d = val[m]
    se = sd / np.sqrt(N)
    print(f"   {m:16s} dots: mean {d.mean():.3f} (Table 4 {mean}, off by {(d.mean() - mean) / se:+.2f} standard errors), "
          f"SD {d.std(ddof=1):.3f} (Table 4 {sd})")

print("\n4. Least-squares fit of each block to its seed-42 draws (not constrained to round numbers)")
for k, (m, mean, sd) in enumerate(RECIPE):
    zz = z[k * N:(k + 1) * N]
    bb, aa = np.polyfit(zz, val[m], 1)
    print(f"   {m:16s} value = {aa:.5f} + {bb:.5f} * z[{k * N}:{(k + 1) * N}]   "
          f"|a - {mean}| = {abs(aa - mean):.1e}, |b - {sd}| = {abs(bb - sd):.1e}; "
          f"correlation {np.corrcoef(zz, val[m])[0, 1]:.6f}")

print("\n5. Controls for the tolerance")
for k, (m, mean, sd) in enumerate(RECIPE):
    best = [(int((np.abs(val[m] - (mean + sd * z[o:o + N])) <= TOL).sum()), o) for o in range(0, len(z) - N + 1)]
    own = [n for n, o in best if o == k * N][0]
    other = max(n for n, o in best if o != k * N)
    print(f"   {m:16s} {own} of {N} dots within {TOL} at stream position {k * N}; the most at any of the other "
          f"{len(best) - 1} start positions 0-{len(z) - N} of the seed-42 stream is {other}")
m, mean, sd = RECIPE[0]
hits = [(int((np.abs(val[m] - (mean + sd * np.random.RandomState(s).standard_normal(N))) <= TOL).sum()), s)
        for s in range(100000)]
print(f"   ResNet-50 block against seeds 0-99999 (legacy standard normals from position 0): "
      f"seeds with all {N} dots within {TOL}: {[s for n, s in hits if n == N]}; "
      f"the most for any other seed is {max(n for n, s in hits if s != SEED)}")
gen = np.concatenate([mean + sd * z[k * N:(k + 1) * N] for k, (_, mean, sd) in enumerate(RECIPE)])
pub = np.concatenate([val[m] for m, _, _ in RECIPE])
for dec in (3, 2, 1):
    print(f"   the generated values rounded to {dec} decimal(s): "
          f"{int((np.abs(pub - np.round(gen, dec)) <= TOL).sum())} of {len(pub)} dots within {TOL}")
print(f"   the unrounded draws: {int((np.abs(pub - gen) <= TOL).sum())} of {len(pub)}")

print("\n6. Box plots and whiskers of Figure 7 against the dots")
bx = {r["model"]: {k: float(x) for k, x in r.items() if k != "model"}
      for r in csv.DictReader(open(HERE / "boxes.csv", encoding="utf-8"))}
worst = 0.0
fence_ok = 0
for m, _, _ in RECIPE:
    d = val[m]
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    iqr = q3 - q1
    inside = d[(d >= q1 - 1.5 * iqr) & (d <= q3 + 1.5 * iqr)]
    diffs = [bx[m]["q1"] - q1, bx[m]["median"] - med, bx[m]["q3"] - q3,
             bx[m]["whisker_low"] - inside.min(), bx[m]["whisker_high"] - inside.max()]
    worst = max(worst, max(abs(x) for x in diffs))
    fence_ok += int(bx[m]["whisker_low"] > d.min() + 1e-6) + int(bx[m]["whisker_high"] < d.max() - 1e-6)
print(f"   quartiles, median and whisker ends (most extreme dot within 1.5 IQR) recomputed from the dots: "
      f"largest difference {worst:.1e} percentage points over 8 boxes")
print(f"   {fence_ok} of 16 whisker ends stop short of the lowest or highest dot (those dots lie beyond the 1.5 IQR fence)")

kit = HERE / "rngdetect_replay_kit" / "published_values.csv"
if kit.exists():
    print("\n7. The screen's replay kit lists dot coordinates (pt); are they among the extracted ones?")
    ys = np.array([float(r["y_pt"]) for r in rows])
    kv = [float(r["published"]) for r in csv.DictReader(open(kit, encoding="utf-8"))]
    near = sum(float(np.abs(ys - x).min()) <= 1e-3 for x in kv)
    print(f"   {near} of {len(kv)} kit coordinates equal a y coordinate extracted from Figure 7 to within 0.001 pt")
