# Noncommutative net with 40 sub-networks: how much is the learning rate?

Scripts: `benchmarks/nc_rates.py` (396 runs; raw rows `nc_rates_runs.csv`) and, before it, `benchmarks/nc_forty.py` (`nc_forty_runs.csv`), run on 2026-12-22
on Kaggle GPUs. `nc_rates.py` follows Hataya & Hashimoto (arXiv:2302.01191v2), Tables 1 and 2: 1,000 training images per sub-network, four layers, 30 epochs,
batch size 32, squared error plus off-diagonal penalty, Adam with learning rate 1e-5 for separate networks and 1e-5 √d for the matrix net. The design was
fixed before the runs. Three seeds; accuracy in %, paired differences in points with 95 % t intervals.

![accuracy against learning rate](nc_rates.png)

**At the published rates the published gap is there.** (The comparison at one common rate, last two columns, was added after seeing the results.)

| d | width of the matrix net | data | matrix, 1e-5 √d | separate, 1e-5 | difference | separate, 1e-5 √d | difference |
|---|---|---|---|---|---|---|---|
| 40 | 128 | MNIST | 89.4 | 70.7 | +18.6 [+18.2, +19.1] | 89.3 | +0.1 [+0.0, +0.1] |
| 40 | 128 | Kuzushiji-MNIST | 64.0 | 42.3 | +21.7 [+21.5, +22.0] | 63.4 | +0.6 [+0.3, +1.0] |
| 40 | 128 | Fashion-MNIST | 80.1 | 67.5 | +12.6 [+12.3, +12.9] | 79.6 | +0.6 [+0.4, +0.8] |
| 20 | 8 | MNIST | 80.5 | 71.2 | +9.3 [+7.9, +10.7] | 88.0 | -7.5 [-8.1, -6.8] |
| 20 | 8 | Kuzushiji-MNIST | 48.8 | 42.0 | +6.8 [+4.3, +9.3] | 61.1 | -12.3 [-13.6, -11.0] |
| 20 | 8 | Fashion-MNIST | 71.9 | 67.7 | +4.1 [+3.4, +4.8] | 78.3 | -6.5 [-7.3, -5.6] |

The paper reports 89.2 against 67.9 % on MNIST with d = 40.

**With the best rate for every model** (of seven from 1e-5 to 3e-3, by accuracy on 5,000 training images that no model is trained on; two rates for the unshared
control with d = 40, which is slow) separate networks are better:

| d | data | separate | separate, same number of parameters | unshared control | matrix | matrix minus separate | minus same parameters | minus unshared |
|---|---|---|---|---|---|---|---|---|
| 40 | MNIST | 91.5 | 93.0 | 89.4 | 90.2 | -1.3 [-1.4, -1.2] | -2.8 [-2.9, -2.8] | +0.8 [+0.6, +0.9] |
| 40 | Kuzushiji-MNIST | 69.0 | 72.5 | 61.9 | 65.3 | -3.7 [-4.0, -3.3] | -7.1 [-7.3, -6.9] | +3.4 [+3.1, +3.7] |
| 40 | Fashion-MNIST | 81.1 | 82.3 | 80.0 | 80.4 | -0.7 [-0.9, -0.5] | -1.9 [-2.1, -1.6] | +0.4 [+0.2, +0.7] |
| 20 | MNIST | 91.4 | – | 84.1 | 84.2 | -7.1 [-7.5, -6.8] | – | +0.1 [-0.4, +0.6] |
| 20 | Kuzushiji-MNIST | 69.1 | – | 54.4 | 56.0 | -13.2 [-14.1, -12.2] | – | +1.6 [+1.0, +2.1] |
| 20 | Fashion-MNIST | 81.2 | – | 77.6 | 77.2 | -4.0 [-4.3, -3.6] | – | -0.4 [-0.9, +0.2] |

For d = 20 the separate networks (width 128) have about as many parameters as the matrix net (width 8).

**Reading.** Separate networks at 1e-5 are far from converged after 30 epochs; that is the published gap. Interaction is real with 40 sub-networks: the matrix net beats
its unshared control on all three data sets. It does not make up for what the architecture loses against ordinary networks.

**The earlier runs** (`nc_forty.py`) split the whole training set among the sub-networks and used rates 1e-4 and 1e-3 (settings of an earlier version of the paper). With d = 40 the
matrix net was level with separate networks at 1e-4 (-0.1 to -0.0) and worse at 1e-3 (-0.8 to -4.6). Its advantage over the unshared control was 0.2 to 2.5 points at 1e-4 and 3.3 to 8.7 at
1e-3; without the off-diagonal penalty it was -0.3 to 0.0 and 2.7 to 8.9.

**Limits.** Three seeds, one training length, our own implementation of the published description, image classification only.
