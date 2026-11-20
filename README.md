# Reproducing data in "An AI-Driven Dual-Spectral Vision–Language Sensing Framework for Intelligent Agricultural Phenotyping" with a random number generator

**Summary**

- All 400 dots of Figure 7 (page 18; "Viability Detection Accuracy (%)", eight models, 50 dots each) equal the output of NumPy's legacy seeded generator, `np.random.seed(42)` followed by eight `np.random.normal(mean, sd, 50)` calls, to within 1e-4 percentage points (largest difference 6.2e-06).
- The eight means and SDs of the recipe are, to the printed digit, the "Accuracy" means and SDs of the paper's Table 4 (90.2 ± 0.8, 91.5 ± 0.8, 92.0 ± 0.7, and so on), taken in ascending order of accuracy.
- The paper presents the dots as the "performance distribution" of the models and reads variance and stability off them. It does not say how 50 values per model were obtained, and does not say that they were simulated.
- The box plots of the figure are the quartiles and whiskers of these same 400 values, so the whole panel is consistent with one set of draws.
- Dot positions in a PDF have no printed digits, so the comparison uses a tolerance in axis units (see "Technical notes").

## Paper

Lei Shi, Zhiyuan Chen, Chengze Li, Yang Hu, Xintong Wang, Haibo Wang, Yihong Song. "An AI-Driven Dual-Spectral Vision–Language Sensing Framework for Intelligent Agricultural Phenotyping". *Sensors* (Basel, Switzerland) 26(7), article 2045, 2026.
DOI: [10.3390/s26072045](https://doi.org/10.3390/s26072045) · Europe PMC: [PMC13074706](https://europepmc.org/article/PMC/PMC13074706)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 7 is a raincloud plot (dots, box plot and half violin for each of eight models) of "Viability Detection Accuracy (%)". Its caption reads: "Performance distribution comparison of seed viability detection across different models." The Results (3.3, Comparison with State-of-the-Art Methods) describe it so: "As illustrated in Figure 7, Traditional CNN-based architectures, such as ResNet-50 and DenseNet-121, exhibit long-tail violin shapes with widely dispersed scatter points, indicating high variance and sensitivity to random initialization or data sampling." and "S3-Net demonstrates exceptional stability, characterized by a highly compact box plot and minimal interquartile range."

What the paper says about how its results were obtained (3.3): "All experiments were rigorously executed adhering to identical training strategies and five-fold cross-validation settings." The caption of Table 4 says "Values are reported as Mean ± Standard Deviation (%)", and Table 5 (3.4) says "Mean ± Standard Deviation across 5 independent runs". Nothing in the text says how about 50 accuracy values per model were obtained, or that they were simulated. Data availability: "The data presented in this study are available on request from the corresponding author."

The dots are vector graphics in the article PDF. `extract_figure_points.py` reads them (400 filled circles, in drawing order) and the six gridlines of the y axis (88 to 98) and writes `Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots.csv`. They come in eight runs of 50, left to right: ResNet-50, DenseNet-121, EfficientNet-B4, MoCo v2, ViT-B/16, Swin-T, CLIP (ViT-B/32), S3-Net (Ours). Table 4 is transcribed in `table_4_viability_detection.csv`.

## Finding

The complete generating program (Python, NumPy legacy generator):

```python
import numpy as np

np.random.seed(42)
models = [
    ("ResNet-50", 90.2, 0.8),
    ("DenseNet-121", 91.5, 0.8),
    ("EfficientNet-B4", 92.0, 0.7),
    ("MoCo v2", 92.6, 0.6),
    ("ViT-B/16", 93.4, 0.6),
    ("Swin-T", 94.1, 0.5),
    ("CLIP (ViT-B/32)", 95.4, 0.3),
    ("S3-Net (Ours)", 96.8, 0.2),
]
accuracy = {}
for name, mean, sd in models:
    accuracy[name] = np.random.normal(mean, sd, 50)   # 50 dots per model, drawn in order
    print(name, accuracy[name][:3])
```

- **Distribution.** Each model's 50 dots are `mean + sd * z` with `z` standard normal; the values are not rounded (rounded to 3, 2 or 1 decimals they would match 79, 8 and 1 of the 400 dots, check 5).
- **Stream positions.** One seed, drawn once: model *k* (0 to 7) uses draws 50*k* to 50*k* + 49, so the 400 dots use draws 0 to 399 with no gap. The dots are drawn in the PDF in the same order.
- **Constants.** Means 90.2, 91.5, 92.0, 92.6, 93.4, 94.1, 95.4, 96.8 and SDs 0.8, 0.8, 0.7, 0.6, 0.6, 0.5, 0.3, 0.2. A least-squares fit of each block to its draws returns them to within 4e-06 (check 4); they are exactly the Accuracy means and SDs of Table 4 (check 2). The order of the models follows ascending Table 4 accuracy, not the table's row order.
- **No clipping seen.** The highest dot is 97.24 and the lowest 88.63.

`python replay.py` compares every dot with the generated value; its last line:

```
400 of 400 plotted accuracy values (Figure 7) within 0.0001 percentage points of np.random.seed(42); np.random.normal(mean, sd, 50) draws
```

## Published vs generated values

"Published" is the accuracy read off the y axis at the dot's centre (extracted from the PDF; the figure prints no numbers). First three and last dot of each model; all 400 are in `compare.csv`.

<table>
<tr><th>model</th><th>dot</th><th>stream position</th><th>published (read from the PDF)</th><th>generated</th><th>published &minus; generated</th></tr>
<tr><td>ResNet-50</td><td>1</td><td>0</td><td>90.59737</td><td>90.59737</td><td>-3.22e-07</td></tr>
<tr><td>ResNet-50</td><td>2</td><td>1</td><td>90.08939</td><td>90.08939</td><td>-5.59e-07</td></tr>
<tr><td>ResNet-50</td><td>3</td><td>2</td><td>90.71815</td><td>90.71815</td><td>-8.30e-07</td></tr>
<tr><td>ResNet-50</td><td>50</td><td>49</td><td>88.78957</td><td>88.78957</td><td>-1.88e-06</td></tr>
<tr><td>DenseNet-121</td><td>1</td><td>50</td><td>91.75927</td><td>91.75927</td><td>8.24e-07</td></tr>
<tr><td>DenseNet-121</td><td>2</td><td>51</td><td>91.19194</td><td>91.19193</td><td>8.24e-07</td></tr>
<tr><td>DenseNet-121</td><td>3</td><td>52</td><td>90.95846</td><td>90.95846</td><td>6.00e-07</td></tr>
<tr><td>DenseNet-121</td><td>50</td><td>99</td><td>91.31233</td><td>91.31233</td><td>-1.29e-06</td></tr>
<tr><td>EfficientNet-B4</td><td>1</td><td>100</td><td>91.00924</td><td>91.00924</td><td>5.19e-07</td></tr>
<tr><td>EfficientNet-B4</td><td>2</td><td>101</td><td>91.70555</td><td>91.70555</td><td>7.26e-07</td></tr>
<tr><td>EfficientNet-B4</td><td>3</td><td>102</td><td>91.76010</td><td>91.76010</td><td>1.62e-07</td></tr>
<tr><td>EfficientNet-B4</td><td>50</td><td>149</td><td>92.20789</td><td>92.20789</td><td>-2.71e-07</td></tr>
<tr><td>MoCo v2</td><td>1</td><td>150</td><td>92.75030</td><td>92.75030</td><td>2.90e-07</td></tr>
<tr><td>MoCo v2</td><td>2</td><td>151</td><td>92.80787</td><td>92.80787</td><td>7.43e-08</td></tr>
<tr><td>MoCo v2</td><td>3</td><td>152</td><td>92.19199</td><td>92.19199</td><td>-1.67e-07</td></tr>
<tr><td>MoCo v2</td><td>50</td><td>199</td><td>91.91422</td><td>91.91422</td><td>-1.82e-06</td></tr>
<tr><td>ViT-B/16</td><td>1</td><td>200</td><td>93.61467</td><td>93.61467</td><td>-1.42e-06</td></tr>
<tr><td>ViT-B/16</td><td>2</td><td>201</td><td>93.73647</td><td>93.73647</td><td>-7.16e-07</td></tr>
<tr><td>ViT-B/16</td><td>3</td><td>202</td><td>94.04983</td><td>94.04983</td><td>-7.46e-07</td></tr>
<tr><td>ViT-B/16</td><td>50</td><td>249</td><td>93.64298</td><td>93.64299</td><td>-5.03e-06</td></tr>
<tr><td>Swin-T</td><td>1</td><td>250</td><td>93.46956</td><td>93.46956</td><td>9.77e-07</td></tr>
<tr><td>Swin-T</td><td>2</td><td>251</td><td>94.55893</td><td>94.55893</td><td>1.03e-06</td></tr>
<tr><td>Swin-T</td><td>3</td><td>252</td><td>95.16108</td><td>95.16108</td><td>9.01e-07</td></tr>
<tr><td>Swin-T</td><td>50</td><td>299</td><td>94.41481</td><td>94.41481</td><td>-1.42e-06</td></tr>
<tr><td>CLIP (ViT-B/32)</td><td>1</td><td>300</td><td>95.15130</td><td>95.15130</td><td>-4.97e-07</td></tr>
<tr><td>CLIP (ViT-B/32)</td><td>2</td><td>301</td><td>95.23195</td><td>95.23195</td><td>3.12e-07</td></tr>
<tr><td>CLIP (ViT-B/32)</td><td>3</td><td>302</td><td>95.62419</td><td>95.62419</td><td>-8.15e-08</td></tr>
<tr><td>CLIP (ViT-B/32)</td><td>50</td><td>349</td><td>95.33597</td><td>95.33597</td><td>-8.54e-07</td></tr>
<tr><td>S3-Net (Ours)</td><td>1</td><td>350</td><td>96.86218</td><td>96.86218</td><td>-5.13e-07</td></tr>
<tr><td>S3-Net (Ours)</td><td>2</td><td>351</td><td>97.09507</td><td>97.09507</td><td>-2.43e-07</td></tr>
<tr><td>S3-Net (Ours)</td><td>3</td><td>352</td><td>96.97153</td><td>96.97153</td><td>-9.25e-07</td></tr>
<tr><td>S3-Net (Ours)</td><td>50</td><td>399</td><td>97.04756</td><td>97.04756</td><td>-2.62e-07</td></tr>
</table>

## Figure overlays

Red ring: a published point that the generator reproduces. Black `+`: the generated value, drawn at the point's own horizontal position. Grey ring: a point that is not reproduced (none in this figure).

![Figure 7: 400 of 400 points reproduced](overlays/figure_7_overlay.png)

Figure 7 of Shi et al. 2026 (CC BY 4.0), with markers added.

![Figure 7, S3-Net close-up: 50 of 50 points reproduced](overlays/figure_7_zoom_s3-net.png)

Close-up of the densest run of Figure 7 of Shi et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations

Numbered as in the output of `python checks.py`.

1. **Reading the PDF.** 400 dots in 8 runs of 50; the y axis is calibrated from six gridlines (88 to 98) at 15.3022 pt per percentage point with a largest residual of 5.7e-14.
2. **Table 4.** The Accuracy mean ± SD of all eight models equals the recipe constants (90.2 ± 0.8 up to 96.8 ± 0.2).
3. **Dots against Table 4.** The mean of each model's 50 dots is within 1.6 standard errors of the Table 4 mean, and the dot SDs (0.747, 0.699, 0.711, 0.536, 0.655, 0.540, 0.232, 0.197) scatter around the Table 4 SDs (0.8, 0.8, 0.7, 0.6, 0.6, 0.5, 0.3, 0.2), as a sample of 50 draws would. So the dots are not 50 values whose mean and SD Table 4 reports.
4. **Fit.** Each block fitted freely to its draws gives `a` within 3.8e-06 of the mean and `b` within 3.8e-07 of the SD, correlation 1.000000.
5. **Controls.** For each block the number of dots within the tolerance at every other start position of the first 6,000 seed-42 normal draws is at most 2 (ViT-B/16) or 1; for the ResNet-50 block, across seeds 0 to 99,999 the only seed with all 50 dots within the tolerance is 42 (the most for any other seed is 1).
6. **Box plots.** Quartiles, median and whisker ends (the most extreme dot within 1.5 IQR of the quartiles) recomputed from the dots agree with the drawn boxes to 5.5e-06 percentage points for all eight models.
7. **Figure 14 (latency trace, page 28).** **Figure 14 (latency trace, page 28), not reproduced.** The 4,459 points of the per-frame latency line (`extract_figure14_latency.py`, `screen/figure14_latency_ms.csv`; mean 10.62 ms, maximum 22.99 ms) were screened with `rngdetect screen --deep` against every generator and seed of the main index (CPU; the file screened differs from the committed one by at most 2.7e-05 ms): no match (`screen/figure14_latency_screen_output.json`). The trace has spikes, so a recipe with an added spike step would not be found: a weak negative.

## Not explained

- **How and why the values came to be generated.** The match shows that the plotted values equal the output of the recipe, not whether a program was used to illustrate a distribution, to fill a figure, or for another reason.
- **Replicates.** The text (3.3) speaks of "five-fold cross-validation" and the Table 5 caption (3.4) of "5 independent runs", so five values per model would be expected. The figure shows 50 per model; the paper does not explain the difference.
- **Raw values behind Table 4.** Not in the article ("available on request"); whether per-run accuracies exist is not known from the paper.
- **Other columns of Table 4** and the other tables are printed summaries, not plotted values; they are not tested here. Figures 9 and 10 were not examined beyond what the screen reported, and the half violins were not checked.

## Open checks

- Whether the authors' code or data (on request) contain the seed-42 recipe.
- Whether an earlier version (preprint, thesis) of this work exists with different Figure 7 values; none was searched for here.
- Whether Figures 9 and 10 use the same stream (seed 42, positions from 400).

## Technical notes

- NumPy's legacy `RandomState.normal` draws standard normals in pairs (polar method) and returns `loc + scale * z`. Every block here has 50 draws, an even number, so the next block starts on a pair boundary and the 400 values equal `np.random.RandomState(42).standard_normal(400)` scaled block by block. In the screen's naming the stream is `numpy_legacy:normal:even`, seed 42, positions 0 to 399.
- A plotted dot has no printed digits. Its y coordinate is stored as a 32-bit float (about 1e-5 pt at this page position) and converted to percentage points with a fit through six gridlines. `replay.py` therefore accepts a difference up to 1e-4 percentage points (about 0.0015 pt, 0.07% of the dot diameter); the largest observed difference is 6.2e-06 percentage points (9.4e-05 pt). The "Generator details" section below was written by the screen's replay kit, which compares PDF coordinates in points at float32 precision (tolerance 1.9e-08); there only 3 of 390 claimed coordinates match (its table counts 0 to 2 per block). That is an artefact of the tolerance. Its maps are the same recipe in point units (`196.578 - 12.2418 z` is `90.2 + 0.8 z` at 15.3022 pt per percentage point).
- The replay uses NumPy only. The generator is not MATLAB's or R's, so there is no `replay.m` or `replay.R`.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Related reproductions

No author overlap was confirmed with the reproduction repositories and flagged papers whose folders are on this machine (the GitHub organisation could not be listed from here). Papers that share a name with an author here (for example Xintong Wang, Yihong Song, Haibo Wang) differ in field and affiliation (China Agricultural University and Peking University here).

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `196.5780566890248 + -12.241803119726312 * np.random.standard_normal(50)` | — | 0–49 | 0 of 49 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `176.68511242206344 + -12.241807656800514 * np.random.standard_normal(100)` | — | 50–99 | 0 of 48 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `169.03396614382387 + -10.711579012052445 * np.random.standard_normal(150)` | — | 100–149 | 0 of 49 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `159.85264425431347 + -9.181355831345105 * np.random.standard_normal(200)` | — | 150–199 | 1 of 48 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `147.61087695206356 + -9.181354833411817 * np.random.standard_normal(250)` | — | 200–249 | 0 of 50 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `136.8992514477429 + -7.6511278462234005 * np.random.standard_normal(300)` | — | 250–299 | 0 of 49 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `117.00632075918912 + -4.590677173288405 * np.random.standard_normal(350)` | — | 300–349 | 2 of 48 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13074706.1/PMC13074706.1.pdf [page 18], y 'p18-fam0' | `np.random.seed(42)`, then `95.58316471434598 + -3.0604501404941393 * np.random.standard_normal(400)` | — | 350–399 | 0 of 49 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13074706-10.3390--s26072045-seed-viability-dots.csv` | the 400 plotted accuracy values read from the PDF (with PDF coordinates, model, dot number, stream position) |
| `table_4_viability_detection.csv` | Table 4 transcribed from the article |
| `axes.csv`, `boxes.csv` | y-axis gridlines and the box-plot elements read from the PDF |
| `extract_figure_points.py` | reads the dots, gridlines and boxes from `sources/10.3390--s26072045.pdf` |
| `replay.py` | regenerates the 400 values with NumPy and compares them; writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | published, generated (exact) and difference for every dot |
| `checks.py` | the supporting observations above |
| `extract_figure14_latency.py`, `screen/` | reads the Figure 14 latency trace; the saved `rngdetect screen` output for it (no match) |
| `make_overlays.py`, `overlays/` | the overlay images |
| `requirements.txt` | Python packages |
| `sources/` | the article PDF (not committed) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python extract_figure_points.py   # optional: needs sources/10.3390--s26072045.pdf (open access, not redistributed)
python extract_figure14_latency.py   # optional: same PDF; rewrites screen/figure14_latency_ms.csv
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research was funded by the National Natural Science Foundation of China, grant number 61202479."
