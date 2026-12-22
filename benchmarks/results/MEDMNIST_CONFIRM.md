# Organ CT from three planes: confirmatory run

Script: `benchmarks/medmnist_confirm.py`, run on 2026-12-22. Raw rows: `medmnist_confirm_runs.csv` (accuracy and
training loss, also at steps 100, 300 and 750 for the methods trained in one phase) and
`medmnist_confirm_dev_runs.csv` (development runs). Data and networks as in [`MEDMNIST.md`](MEDMNIST.md).

What is different from the exploratory runs:

- **Equal label budgets.** Every method sees the same n labelled images per plane and no others.
- **Settings fixed beforehand.** The coupling is 0.7 or 0.95, taken from the exploratory runs. The weight ρ of the
  explicit penalty ρ Σ‖θ_k − mean θ‖² is chosen per n on development draws (seeds 600–604, scored on 1,000 images per plane of the official
  validation split): 0.1, 1e-4, 1e-4 for the MLP at n = 25, 50, 100; 1e-3 and 1e-4 for the CNN at n = 25 and 100
  (fewer development seeds: 600–602 and 600–601).
- **New draws.** Seeds 500–519 (MLP) and 500–509 (CNN); 2,000 random test images per plane.

Methods: *separate*; *pooled* (one network); *shared trunk*; *explicit penalty*; *pooled + fine-tune* (750 steps
pooled, 750 per plane); *C\*-net* (P only, λ = 0); *pooled + C\*-net* (750 steps pooled, 750 coupled). Adam, 1,500
full-batch steps in total. All methods fit the training images almost perfectly (training loss below 0.001).

Differences below are in points with 95 % t intervals over seeds, and the number of seeds won.

## MLP

Mean test accuracy (%)

| n_train | separate | pooled | shared trunk | explicit penalty | pooled + fine-tune | C\*, 0.7 | C\*, 0.95 | pooled + C\*, 0.7 | pooled + C\*, 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 30.1 | 30.1 | 30.4 | 30.9 | 32.2 | 31.8 | 31.9 | 32.1 | 31.9 |
| 50 | 35.8 | 33.5 | 35.8 | 37.3 | 36.4 | 37.4 | 37.1 | 35.9 | 35.6 |
| 100 | 40.8 | 36.2 | 40.7 | 41.9 | 40.1 | 42.0 | 41.4 | 39.2 | 38.8 |

C\*, 0.7 minus the method in the column, in points

| n_train | separate | pooled | shared trunk | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|---|
| 25 | +1.7 [+1.3, +2.2] (20/20) | +1.8 [+1.1, +2.4] (16/20) | +1.4 [+0.9, +2.0] (18/20) | +0.9 [+0.2, +1.6] (15/20) | -0.4 [-0.8, +0.1] (5/20) |
| 50 | +1.5 [+1.2, +1.8] (20/20) | +3.9 [+3.1, +4.6] (20/20) | +1.5 [+1.1, +1.9] (19/20) | +0.0 [-0.3, +0.3] (8/20) | +1.0 [+0.4, +1.5] (16/20) |
| 100 | +1.2 [+0.7, +1.6] (18/20) | +5.8 [+5.3, +6.4] (20/20) | +1.3 [+0.9, +1.7] (18/20) | +0.0 [-0.3, +0.3] (11/20) | +1.9 [+1.4, +2.3] (19/20) |

C\*, 0.95 minus the method in the column, in points

| n_train | separate | pooled | shared trunk | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|---|
| 25 | +1.9 [+1.3, +2.4] (19/20) | +1.9 [+1.3, +2.4] (18/20) | +1.6 [+1.0, +2.1] (19/20) | +1.1 [+0.5, +1.6] (15/20) | -0.3 [-0.7, +0.2] (8/20) |
| 50 | +1.3 [+0.9, +1.7] (19/20) | +3.6 [+3.1, +4.1] (20/20) | +1.3 [+0.8, +1.8] (18/20) | -0.2 [-0.6, +0.1] (8/20) | +0.8 [+0.2, +1.3] (15/20) |
| 100 | +0.5 [+0.1, +1.0] (12/20) | +5.2 [+4.6, +5.8] (20/20) | +0.7 [+0.3, +1.1] (17/20) | -0.6 [-1.0, -0.2] (6/20) | +1.3 [+0.8, +1.7] (18/20) |

pooled + C\*, 0.7 minus the method in the column, in points

| n_train | separate | pooled | shared trunk | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|---|
| 25 | +2.1 [+1.2, +2.9] (17/20) | +2.1 [+1.6, +2.6] (20/20) | +1.8 [+1.0, +2.5] (17/20) | +1.3 [+0.9, +1.6] (19/20) | -0.1 [-0.5, +0.4] (11/20) |
| 50 | +0.1 [-0.4, +0.7] (13/20) | +2.5 [+2.0, +2.9] (20/20) | +0.1 [-0.6, +0.8] (12/20) | -1.4 [-1.9, -0.9] (2/20) | -0.4 [-0.7, -0.1] (7/20) |
| 100 | -1.6 [-2.1, -1.0] (1/20) | +3.1 [+2.8, +3.4] (20/20) | -1.4 [-1.9, -0.9] (2/20) | -2.7 [-3.1, -2.4] (0/20) | -0.9 [-1.2, -0.6] (2/20) |

pooled + C\*, 0.95 minus the method in the column, in points

| n_train | separate | pooled | shared trunk | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|---|
| 25 | +1.8 [+1.0, +2.7] (16/20) | +1.9 [+1.5, +2.3] (20/20) | +1.6 [+0.8, +2.3] (16/20) | +1.0 [+0.7, +1.4] (17/20) | -0.3 [-0.7, +0.2] (9/20) |
| 50 | -0.2 [-0.9, +0.5] (10/20) | +2.1 [+1.8, +2.4] (20/20) | -0.2 [-1.0, +0.6] (8/20) | -1.7 [-2.4, -1.1] (1/20) | -0.8 [-1.2, -0.3] (5/20) |
| 100 | -2.0 [-2.7, -1.4] (1/20) | +2.6 [+2.3, +3.0] (20/20) | -1.9 [-2.4, -1.3] (1/20) | -3.2 [-3.6, -2.7] (0/20) | -1.3 [-1.6, -1.0] (0/20) |

## CNN

Mean test accuracy (%)

| n_train | separate | pooled | explicit penalty | pooled + fine-tune | C\*, 0.95 | pooled + C\*, 0.95 |
|---|---|---|---|---|---|---|
| 25 | 35.6 | 39.8 | 35.2 | 39.6 | 37.9 | 40.5 |
| 100 | 50.2 | 51.1 | 51.1 | 52.7 | 52.7 | 52.1 |

C\*, 0.95 minus the method in the column, in points

| n_train | separate | pooled | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|
| 25 | +2.3 [+1.3, +3.3] (10/10) | -1.9 [-3.4, -0.4] (2/10) | +2.7 [+1.4, +4.0] (10/10) | -1.7 [-2.9, -0.6] (1/10) |
| 100 | +2.6 [+1.7, +3.5] (9/10) | +1.6 [+0.6, +2.7] (8/10) | +1.7 [+0.8, +2.5] (9/10) | +0.1 [-0.9, +1.1] (6/10) |

pooled + C\*, 0.95 minus the method in the column, in points

| n_train | separate | pooled | explicit penalty | pooled + fine-tune |
|---|---|---|---|---|
| 25 | +4.9 [+4.0, +5.8] (10/10) | +0.7 [-0.1, +1.4] (7/10) | +5.3 [+3.8, +6.8] (10/10) | +0.9 [+0.1, +1.7] (9/10) |
| 100 | +1.9 [+0.5, +3.4] (8/10) | +1.0 [+0.6, +1.3] (10/10) | +1.0 [-0.3, +2.3] (7/10) | -0.6 [-0.8, -0.3] (1/10) |

## Reading

![C*-net minus baselines](medmnist_confirm.png)

- **Against separate networks** the C\*-net won in every setting: by 1.2 to 1.7 points (MLP, coupling 0.7), 0.5 to 1.9
  (MLP, 0.95) and 2.3 to 2.6 (CNN, 0.95).
- **Against an explicit penalty** it was level with the MLP at n = 50 and 100 for coupling 0.7 (slightly behind at
  0.95 and n = 100) and ahead elsewhere. The penalty weight needed development runs for each n; a coupling of 0.7
  served at all three sizes. The CNN's penalty weight was tuned on few seeds, which may understate the penalty.
- **Against pooled training and fine-tuning** the answer depends on the setting. With the MLP the C\*-net was
  level with fine-tuning at n = 25 and better from 50 on. With the CNN both pooled training and fine-tuning were better
  at n = 25; at n = 100 the C\*-net beat pooling and was level with fine-tuning.
- **Starting the C\*-net from the pooled network** gave the best mean of all methods for the CNN at n = 25, was no better
  elsewhere, and was clearly worse than a C\*-net from a random start for the MLP at n = 50 and 100. The coupling acts on
  the change of the weights, and a pooled network that already fits its data changes little.
- The advantage over separate networks is present after 100 steps and still there after 1,500.

**Limits.** 28×28 images, small networks, few labels, one dataset family; accuracies are far below what large networks
reach with all labels. The three planes come from the same collection of CT scans. The seeds share the official test
images, so intervals describe variation over training draws, not over patients.
