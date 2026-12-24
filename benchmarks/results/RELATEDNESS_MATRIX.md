# One coupling for all pairs of groups, or a whole matrix?

Script: `benchmarks/relatedness_matrix.py`, run on 2026-12-23. Raw rows: `relatedness_matrix_sim_runs.csv`,
`relatedness_matrix_real_runs.csv`. The strength of the prior in `estimate_relatedness` was set on other draws of the
simulation; the settings and the comparison (matrix − single coupling, accuracy) were fixed before these runs.
The runs on images were repeated after a correction: classes that occur in no training image are now left out of the
likelihood. This changed 8 of 280 rows, by at most 0.26 points, and no number in the table below.
They were repeated again on 2026-12-24 after a second correction: up to version 0.7.0, q classes counted as q outputs instead of
q − 1, which multiplied the log-likelihood, and `gain`, by about q/(q − 1) and made the prior weaker by the same factor. The single
coupling was the same in all 140 draws; the accuracy of the matrix changed by at most 0.31 points in a draw and 0.04 points on
average over the draws of a row. The simulation has one real output and is not affected.

## Simulation

Six linear tasks, 100 features, no noise, 50 draws. Mean test risk (lower is better); last column: paired difference with
95 % t interval and draws won by the matrix.

| covariance of the tasks | n per task | separate | pooled | single | matrix | true B | matrix − single |
|---|---|---|---|---|---|---|---|
| two clusters, 0.9 and 0 | 10 | 0.897 | 1.579 | 0.953 | 0.937 | 0.736 | −0.015 ± 0.008 (39/50) |
| | 20 | 0.797 | 3.147 | 0.725 | 0.625 | 0.512 | −0.100 ± 0.013 (50/50) |
| | 40 | 0.594 | 0.910 | 0.490 | 0.249 | 0.189 | −0.241 ± 0.012 (50/50) |
| two clusters, 0.9 and 0.5 | 10 | 0.893 | 1.018 | 0.790 | 0.792 | 0.684 | +0.003 ± 0.005 (26/50) |
| | 20 | 0.790 | 1.701 | 0.553 | 0.527 | 0.439 | −0.026 ± 0.011 (37/50) |
| | 40 | 0.592 | 0.486 | 0.302 | 0.201 | 0.171 | −0.100 ± 0.007 (50/50) |
| chain, 0.8 to the distance | 10 | 0.893 | 1.069 | 0.822 | 0.824 | 0.720 | +0.002 ± 0.003 (29/50) |
| | 20 | 0.787 | 1.941 | 0.582 | 0.575 | 0.503 | −0.007 ± 0.009 (31/50) |
| | 40 | 0.587 | 0.547 | 0.331 | 0.292 | 0.265 | −0.039 ± 0.006 (48/50) |
| one outsider, 0.9 and 0 | 10 | 0.922 | 1.110 | 0.858 | 0.846 | 0.666 | −0.011 ± 0.006 (43/50) |
| | 20 | 0.815 | 1.943 | 0.620 | 0.498 | 0.371 | −0.122 ± 0.021 (50/50) |
| | 40 | 0.605 | 0.563 | 0.349 | 0.200 | 0.189 | −0.149 ± 0.010 (50/50) |
| equal, 0.5 | 10 | 0.895 | 1.273 | 0.887 | 0.888 | 0.793 | +0.002 ± 0.004 (26/50) |
| | 20 | 0.793 | 2.516 | 0.660 | 0.678 | 0.628 | +0.018 ± 0.006 (6/50) |
| | 40 | 0.589 | 0.717 | 0.411 | 0.432 | 0.409 | +0.021 ± 0.004 (3/50) |
| unrelated | 10 | 0.900 | 2.165 | 0.952 | 0.953 | 0.900 | +0.001 ± 0.003 (21/50) |
| | 20 | 0.802 | 4.898 | 0.807 | 0.825 | 0.802 | +0.018 ± 0.004 (7/50) |
| | 40 | 0.595 | 1.436 | 0.597 | 0.623 | 0.595 | +0.025 ± 0.004 (0/50) |

With clusters or an outsider the matrix removes much of the distance to the true B once there are 20 to 40 examples per task.
When one number describes all pairs, the matrix costs 2 to 5 % of the risk.

## Organ CT and skin images

The kernel machine and the 20 draws of [`COUPLING_CHOICE.md`](COUPLING_CHOICE.md), with class means added back. Points with
95 % t intervals.

| data | n per group | accuracy, matrix | − single | − separate | − pooled | balanced, matrix | − single |
|---|---|---|---|---|---|---|---|
| organ CT | 25 | 35.1 | −0.3 ± 0.8 | +2.5 ± 0.9 | −1.5 ± 0.4 | 27.9 | −0.6 ± 1.1 |
| organ CT | 50 | 39.8 | −0.8 ± 0.4 | +0.6 ± 1.0 | −0.7 ± 0.4 | 33.0 | −1.0 ± 0.3 |
| organ CT | 100 | 45.9 | +0.5 ± 0.5 | +1.4 ± 0.6 | +1.4 ± 0.6 | 39.9 | +0.6 ± 0.4 |
| skin | 25 | 56.7 | +0.0 ± 0.4 | +0.5 ± 0.3 | +0.1 ± 0.5 | 21.4 | +0.8 ± 0.3 |
| skin | 50 | 58.2 | +0.6 ± 0.3 | +1.0 ± 0.4 | +1.0 ± 0.6 | 23.1 | +1.3 ± 0.4 |
| skin | 100 | 60.4 | +1.2 ± 0.4 | +1.8 ± 0.4 | +2.5 ± 0.4 | 25.3 | +2.1 ± 0.5 |
| skin | 200 | 62.0 | +1.4 ± 0.2 | +1.6 ± 0.3 | +2.9 ± 0.3 | 26.5 | +2.4 ± 0.3 |

Mean estimated correlations between the six skin centres at n = 200 (centres numbered as in the data set):

| | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| **0** | 0.13 | 0.69 | 0.62 | 0.26 | 0.45 |
| **1** | | 0.12 | 0.02 | −0.03 | 0.38 |
| **2** | | | 0.72 | 0.41 | 0.42 |
| **3** | | | | 0.43 | 0.30 |
| **4** | | | | | −0.03 |

**Reading.** The six centres are not equally related: 0, 2 and 3 belong together and 1 stands almost alone. Using that is worth 0.6 to
1.4 points of accuracy over the best single coupling from 50 images per centre on. For three planes of one CT collection there is little
structure to find, and with 50 images per plane the matrix was worse.

**Limits.** Kernel machines on 28 × 28 images, not trained networks; seeds share the official test images; the matrix also lets groups
differ in the size of their parameters, and part of the gain may come from that.
