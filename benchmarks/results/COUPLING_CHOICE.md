# How strong should the coupling be?

Script: `benchmarks/coupling_choice.py`, run on 2026-12-22. Raw rows: `coupling_curve_runs.csv`,
`coupling_choice_runs.csv`, `max_margin_runs.csv`, `kernel_real_runs.csv`.

![Choosing the coupling](coupling_choice.png)

- **(a)** For equidistant linear tasks the lowest test risk is at coupling = correlation of the tasks, for every correlation
  tried (0, 0.3, 0.5, 0.7, 0.9; 200 draws). The targets have no noise; with noise and no weight decay the best coupling is
  smaller (see Concepts in the documentation).
- **(b)** `choose_coupling` finds that value from the training data. With 10 samples per task it is noisy. For correlations up to
  0.9 the mean risk was at most 2.6 % above the best coupling in hindsight; for identical tasks at most 6.4 %.
- **Cross-entropy.** Coupled gradient descent converged to the coupled maximum-margin direction (1 − cos below 1e-5 after 100,000
  steps), at least 0.13 away from the separate one.
- **(c)** Real data, below. The model is the kernel limit of a coupled one-hidden-layer network on 28 × 28 images, with squared
  loss. Every method chooses its ridge, and the coupled one its coupling, by the likelihood of the training images. Skin:
  Fed-ISIC2019, six medical centres, 8 diagnoses; 49 repeated images left out of training. 20 draws, 95 % t intervals.

| data | n per group | chosen coupling | metric | separate | pooled | chosen | chosen − separate | chosen − pooled |
|---|---|---|---|---|---|---|---|---|
| organ CT | 25 | 0.88 | accuracy | 30.7 | 37.4 | 36.8 | +6.1 ± 1.2 (20/20) | -0.6 ± 0.5 (4/20) |
| organ CT | 25 | 0.88 | balanced | 29.1 | 35.3 | 34.5 | +5.4 ± 1.2 (20/20) | -0.8 ± 0.6 (3/20) |
| organ CT | 50 | 0.93 | accuracy | 39.1 | 42.2 | 42.2 | +3.1 ± 1.1 (19/20) | +0.0 ± 0.3 (7/20) |
| organ CT | 50 | 0.93 | balanced | 35.9 | 39.2 | 38.9 | +2.9 ± 1.3 (18/20) | -0.3 ± 0.3 (5/20) |
| organ CT | 100 | 0.83 | accuracy | 45.8 | 46.4 | 47.4 | +1.6 ± 0.7 (17/20) | +1.0 ± 0.4 (15/20) |
| organ CT | 100 | 0.83 | balanced | 42.4 | 43.4 | 43.8 | +1.4 ± 0.6 (17/20) | +0.4 ± 0.5 (13/20) |
| skin | 25 | 0.49 | accuracy | 46.5 | 43.5 | 46.4 | -0.1 ± 1.0 (11/20) | +2.9 ± 0.8 (19/20) |
| skin | 25 | 0.49 | balanced | 24.2 | 24.9 | 25.2 | +0.9 ± 0.7 (14/20) | +0.2 ± 0.9 (13/20) |
| skin | 50 | 0.48 | accuracy | 48.1 | 46.6 | 49.0 | +0.9 ± 0.5 (17/20) | +2.4 ± 0.7 (19/20) |
| skin | 50 | 0.48 | balanced | 25.9 | 27.9 | 26.8 | +0.9 ± 0.5 (16/20) | -1.2 ± 0.9 (8/20) |
| skin | 100 | 0.55 | accuracy | 49.7 | 49.9 | 51.0 | +1.2 ± 0.5 (18/20) | +1.0 ± 0.6 (16/20) |
| skin | 100 | 0.55 | balanced | 27.0 | 30.1 | 28.7 | +1.7 ± 0.6 (18/20) | -1.4 ± 0.8 (4/20) |
| skin | 200 | 0.54 | accuracy | 52.6 | 52.9 | 53.5 | +0.9 ± 0.4 (17/20) | +0.7 ± 0.4 (15/20) |
| skin | 200 | 0.54 | balanced | 28.6 | 30.8 | 29.3 | +0.6 ± 0.5 (16/20) | -1.6 ± 1.1 (6/20) |

**Reading.** The chosen coupling is high for three planes of one CT collection and moderate for six centres. In accuracy it beats
separate models except for skin with 25 images per centre (level), and beats pooling for skin at all sizes and for CT with
100 images. In balanced accuracy pooling is better on skin with 50 or more images per centre: centres differ in their mix of
diagnoses, and the likelihood of squared errors does not aim at rare classes.

**Class means (added 2026-12-23).** The scores above come from centred one-hot labels, and the class means are not added back
before the largest score is taken. This favours rare classes. With the means added (`kernel_real_mean_runs.csv`; same draws and
couplings) accuracy on skin rises by 6 to 13 points, and the comparison changes:

| data | n per group | accuracy, chosen | − separate | − pooled | balanced, chosen | − separate | − pooled |
|---|---|---|---|---|---|---|---|
| organ CT | 25 | 36.2 | +3.6 ± 0.9 | -0.3 ± 0.3 | 29.6 | +3.4 ± 0.9 | -0.6 ± 0.5 |
| organ CT | 50 | 40.6 | +1.4 ± 0.8 | +0.1 ± 0.3 | 34.1 | +1.9 ± 1.0 | -0.1 ± 0.3 |
| organ CT | 100 | 45.4 | +0.9 ± 0.6 | +0.9 ± 0.3 | 39.2 | +1.0 ± 0.6 | +0.5 ± 0.3 |
| skin | 25 | 56.5 | +0.3 ± 0.2 | -0.1 ± 0.4 | 21.2 | +0.1 ± 0.2 | -0.0 ± 0.5 |
| skin | 50 | 57.7 | +0.5 ± 0.2 | +0.5 ± 0.4 | 22.1 | +0.1 ± 0.2 | +0.7 ± 0.4 |
| skin | 100 | 59.2 | +0.6 ± 0.2 | +1.3 ± 0.3 | 23.2 | +0.3 ± 0.2 | +1.4 ± 0.5 |
| skin | 200 | 60.6 | +0.3 ± 0.2 | +1.6 ± 0.2 | 24.1 | +0.1 ± 0.2 | +1.3 ± 0.4 |

The gains over separate models are smaller, and pooling is no longer better in balanced accuracy on skin.

**Limits.** Kernel machines on small images, not trained networks; the seeds share the official test images.
