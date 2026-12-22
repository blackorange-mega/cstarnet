# Groups with a known relatedness

Script: `benchmarks/relatedness.py`, run on 2026-12-22 (Kaggle GPU). Raw rows: `relatedness_runs.csv`. The design, in the head of the script, was
fixed before the first run. Six groups with 50 labelled images each fine-tune a pretrained ResNet-18; the names of m classes are permuted at random within
each group, so the correlation of the label maps is known. 10 draws; means in %, paired differences in points with 95 % t intervals.

**Primary outcome**, chosen coupling minus a fixed 0.5, averaged over the five levels:
CIFAR-10 +1.4 [+0.8, +2.0],
PathMNIST +0.5 [-0.1, +1.1].

![coupling and accuracy against relatedness](relatedness.png)

## CIFAR-10

| correlation | chosen c | separate | c = 0.25 | c = 0.5 | c = 0.75 | chosen | pooled | shared trunk | chosen minus 0.5 | chosen minus separate | chosen minus pooled | chosen minus trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.99 | 52.2 | 64.0 | 68.3 | 71.0 | 75.1 | 75.4 | 63.4 | +6.8 [+6.2, +7.5] | +22.9 [+21.8, +24.0] | -0.3 [-0.8, +0.3] | +11.7 [+11.0, +12.4] |
| 0.78 | 0.86 | 52.2 | 61.8 | 65.2 | 64.7 | 64.4 | 62.0 | 63.3 | -0.8 [-1.8, +0.2] | +12.2 [+11.0, +13.3] | +2.3 [+0.3, +4.4] | +1.1 [-0.5, +2.7] |
| 0.55 | 0.55 | 51.8 | 59.6 | 61.0 | 59.2 | 60.6 | 49.2 | 63.5 | -0.4 [-1.2, +0.3] | +8.8 [+7.5, +10.2] | +11.4 [+9.4, +13.4] | -2.9 [-3.9, -1.8] |
| 0.33 | 0.32 | 51.9 | 57.9 | 56.9 | 52.3 | 57.6 | 36.8 | 63.4 | +0.7 [-0.1, +1.6] | +5.8 [+4.2, +7.4] | +20.8 [+19.1, +22.6] | -5.8 [-7.3, -4.2] |
| -0.01 | 0.01 | 52.1 | 54.7 | 51.7 | 43.9 | 52.4 | 20.0 | 63.5 | +0.7 [-0.7, +2.1] | +0.3 [-0.2, +0.9] | +32.5 [+30.9, +34.0] | -11.1 [-12.4, -9.8] |

## PathMNIST

| correlation | chosen c | separate | c = 0.25 | c = 0.5 | c = 0.75 | chosen | pooled | shared trunk | chosen minus 0.5 | chosen minus separate | chosen minus pooled | chosen minus trunk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.00 | 0.99 | 71.2 | 77.7 | 80.8 | 82.8 | 85.9 | 86.0 | 78.8 | +5.1 [+4.2, +6.1] | +14.7 [+12.8, +16.6] | -0.1 [-0.8, +0.6] | +7.2 [+6.1, +8.3] |
| 0.74 | 0.79 | 71.2 | 77.5 | 79.2 | 80.2 | 80.1 | 70.7 | 78.8 | +0.9 [-0.1, +1.9] | +8.9 [+7.1, +10.7] | +9.4 [+5.5, +13.3] | +1.3 [-0.1, +2.6] |
| 0.52 | 0.51 | 71.1 | 77.0 | 78.0 | 77.9 | 77.4 | 53.9 | 78.8 | -0.5 [-1.0, -0.0] | +6.4 [+4.8, +8.0] | +23.6 [+18.8, +28.4] | -1.4 [-2.4, -0.4] |
| 0.23 | 0.23 | 71.0 | 75.2 | 75.6 | 73.8 | 74.7 | 35.4 | 79.0 | -0.9 [-2.1, +0.4] | +3.7 [+2.8, +4.7] | +39.4 [+36.9, +41.8] | -4.3 [-5.8, -2.9] |
| 0.00 | 0.03 | 71.1 | 74.5 | 73.8 | 71.3 | 71.7 | 23.7 | 79.0 | -2.1 [-3.4, -0.8] | +0.6 [-0.0, +1.2] | +48.0 [+46.4, +49.6] | -7.3 [-8.8, -5.8] |

**Reading.** The coupling chosen from the training data follows the known correlation (rank correlation 0.96 and 0.98 over all draws). One net is level with
the pooled network when the tasks are the same and level with separate networks when they are unrelated. Against a fixed 0.5 the gain comes from identical tasks;
in between the two are close, and for unrelated label maps on PathMNIST 0.5 was better. A shared trunk with one output layer per group does not depend on the class names
at all: it is worse for identical tasks and better once the correlation is 0.55 or less. If groups differ only in their labels, use that.

**Limits.** The images do not differ between groups: this tests the coupling and is no model of hospitals. One network, one training budget.
