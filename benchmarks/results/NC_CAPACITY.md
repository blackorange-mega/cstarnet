# Phase C2: noncommutative net vs capacity-matched independent nets

> **Correction (2026-12-22).** This experiment cannot show what it was meant to show. Its nets have one
> hidden layer, and in that architecture no weight is used by two sub-networks
> (`MatrixAlgebraMLP.shared_parameter_count()` returns 0), so without the off-diagonal penalty the
> "full" net trains exactly like separate networks of a different architecture. The numbers below are
> correct, but they say nothing about interaction. `NC_SHARING.md` repeats the comparison with three
> hidden layers and with a control that shares nothing. The rows `nc-full` in `MEDMNIST.md` (run 1) have
> the same limitation.

Script: `benchmarks/nc_capacity.py`. Data: scikit-learn 8×8 digits; task k = digits rotated by
k·90°, d = 4 tasks; n_train images per task, 500 test images per task. One hidden layer
(h = 16), Adam lr 1e-2, weight decay 1e-4, 600 full-batch steps. 10 seeds; a seed fixes the
data split and the initialisation, so differences between models are paired by seed.
Run on 2026-12-21; raw rows in `nc_capacity_runs.csv`, summary in `nc_capacity_summary.csv`.

Mean test accuracy over the 4 tasks (mean ± sd over 10 seeds):

| n_train | indep-h (4,840 params) | nc-full-h (19,360) | nc-full-h-pen (19,360) | indep-dh (19,240) | pooled (4,810) |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.4726 ± 0.0407 | 0.4783 ± 0.0422 | 0.4781 ± 0.0425 | 0.4777 ± 0.0414 | 0.4675 ± 0.0337 |
| 30 | 0.7326 ± 0.0324 | 0.7392 ± 0.0343 | 0.7385 ± 0.0340 | 0.7401 ± 0.0334 | 0.6583 ± 0.0348 |
| 100 | 0.8897 ± 0.0097 | 0.8916 ± 0.0096 | 0.8909 ± 0.0102 | 0.8946 ± 0.0098 | 0.8177 ± 0.0173 |

Paired differences (mean ± sd over seeds; wins out of 10):

| n_train | nc-full-h − indep-h | nc-full-h − indep-dh | nc-full-h-pen − indep-dh |
|---:|---:|---:|---:|
| 10 | +0.0057 ± 0.0091 (7/10) | +0.0006 ± 0.0028 (7/10) | +0.0004 ± 0.0030 (6/10) |
| 30 | +0.0066 ± 0.0076 (8/10) | −0.0009 ± 0.0042 (4/10) | −0.0016 ± 0.0052 (5/10) |
| 100 | +0.0020 ± 0.0062 (5/10) | −0.0030 ± 0.0012 (0/10) | −0.0037 ± 0.0020 (0/10) |

**Reading.** Against independent nets of the same width h, the full-structure NC net is slightly
better (+0.2 to +0.7 points). Against independent nets of width d·h, which have the same number
of parameters, the advantage disappears; at n_train = 100 the wider independent nets are better
in all 10 seeds. The off-diagonal penalty (β = 0.1) did not change this. In this setting the
NC net's gain over same-width independent nets is explained by its extra capacity, not by
interaction between the tasks. Pooling all tasks into one net of width d·h is worst, so the tasks
are related but not interchangeable.

**Limits.** One dataset, one architecture, one β, no tuning per model. The NC paper's own
experiments (image classification with four-layer MLPs, implicit image representations) were not re-run
here.
