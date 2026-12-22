# Noncommutative net: is the gain interaction or architecture?

Script: `benchmarks/nc_sharing.py`, run on 2026-12-22. Raw rows: `nc_sharing_runs.csv` (600 runs). Matrix nets
with d = 4 sub-networks and three hidden layers of width 16 (28,064 parameters, 8,192 of them used by all
four sub-networks) on scikit-learn's 8×8 digits; n training images per sub-network, 500 test images;
Adam lr 3e-3, weight decay 1e-4, 600 full-batch steps; no off-diagonal penalty. 20 seeds; a seed fixes the data
and the initial weights. "same": all sub-networks learn the same task from their own images. "rot": sub-network k
sees the images rotated by k·90°.

The **unshared control** is d copies of the whole net, with prediction j read from copy j: the same
architecture for every sub-network, the same initial values, and no parameter in common.

Mean test accuracy (%)

| kind | n | separate, width h | matrix net | unshared control | separate, same number of parameters | separate, width d h |
|---|---|---|---|---|---|---|
| rot | 10 | 42.8 | 47.9 | 48.1 | 47.2 | 47.3 |
| rot | 30 | 64.3 | 72.0 | 71.9 | 70.2 | 70.6 |
| rot | 100 | 82.9 | 87.8 | 87.7 | 86.8 | 87.5 |
| same | 10 | 42.9 | 47.8 | 47.7 | 46.7 | 47.3 |
| same | 30 | 63.7 | 71.9 | 71.5 | 70.1 | 71.0 |
| same | 100 | 83.4 | 87.9 | 87.8 | 86.9 | 87.5 |

matrix net minus the method in the column, in points

| kind | n | separate, width h | unshared control | separate, same number of parameters | separate, width d h |
|---|---|---|---|---|---|
| rot | 10 | +5.1 [+4.3, +6.0] (20/20) | -0.2 [-0.4, +0.1] (8/20) | +0.8 [+0.1, +1.4] (15/20) | +0.6 [+0.1, +1.1] (15/20) |
| rot | 30 | +7.7 [+6.7, +8.6] (20/20) | +0.1 [-0.2, +0.4] (9/20) | +1.8 [+1.1, +2.6] (16/20) | +1.4 [+0.6, +2.1] (17/20) |
| rot | 100 | +4.9 [+4.0, +5.7] (20/20) | +0.1 [-0.1, +0.3] (10/20) | +1.0 [+0.4, +1.5] (16/20) | +0.3 [-0.1, +0.7] (11/20) |
| same | 10 | +4.9 [+4.1, +5.8] (20/20) | +0.1 [-0.1, +0.4] (12/20) | +1.1 [+0.6, +1.7] (16/20) | +0.5 [-0.1, +1.2] (15/20) |
| same | 30 | +8.2 [+7.3, +9.2] (20/20) | +0.4 [+0.1, +0.7] (17/20) | +1.9 [+1.2, +2.6] (17/20) | +0.9 [+0.2, +1.6] (13/20) |
| same | 100 | +4.5 [+4.1, +5.0] (20/20) | +0.1 [-0.1, +0.3] (10/20) | +1.0 [+0.5, +1.4] (17/20) | +0.4 [-0.0, +0.8] (13/20) |

**Reading.** The matrix net is far better than separate networks of the same width and better than separate
networks with the same number of parameters. The unshared control does as well as the matrix net: differences
between −0.2 and +0.4 points, one interval of six excluding zero. Here the gain comes from the architecture (each
sub-network has extra linear hidden units), and hardly from interaction. Sharing gives the same accuracy with one
set of weights instead of four.

**Limits.** One small dataset, four sub-networks, one architecture, no tuning. The original experiments use up to
40 sub-networks on larger images; interaction may matter more there.
