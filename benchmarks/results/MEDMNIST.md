# Phase C3: organ CT seen from three planes (MedMNIST)

> These are the exploratory runs. Some of their comparisons favour the C\*-net: run 2 reports the best
> coupling with hindsight, and in runs 3 to 6 the C\*-net uses a validation set that the other methods do
> not get. The confirmatory run with equal label budgets and settings fixed in advance is in
> [`MEDMNIST_CONFIRM.md`](MEDMNIST_CONFIRM.md); prefer its numbers.

Script: `benchmarks/medmnist_views.py`. Data: OrganAMNIST, OrganCMNIST, OrganSMNIST (28×28, 11
abdominal organs; axial, coronal and sagittal CT slices), MedMNIST+ v3.0, Zenodo record
10.5281/zenodo.10519652, CC BY 4.0. z = plane (nodes 0, 1, 2). Base network: MLP 784 → 64 → 11,
Adam lr 1e-3, 1500 full-batch steps. Files used (MD5 as listed on Zenodo):
organamnist.npz 68e3f8846a6bd62f0c9bf841c0d9eacc, organcmnist.npz b9ceb9546e10131b32923c5bbeaea2b1,
organsmnist.npz 9ab87b696fb54e2a387ebe992d6ed5f1. Run 1 used a fixed subset of these files
(1,500 train and 1,000 test images per plane, drawn with seed 20261221).

## Run 1: seven methods (fixed subset, 5 seeds)

Subset `organ_small.npz` (1,500 train / 1,000 test images per plane); n_train images per plane,
5 seeds (0–4), a seed fixes the training draw and the initialisation. C\*-net: μ = 0.1, γ = 0.1
(nodes 1 apart, `coupling()` = 0.68). Raw rows: `medmnist_planes_runs.csv`.

Mean test accuracy over the three planes (mean ± sd over 5 seeds):

| n_train / plane | independent | pooled | C\*-net (λ=0.3) | C\*-net (P only) | hypernetwork | NC full (h=64) | indep-wide (h=192) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 0.3438 ± 0.0152 | 0.3381 ± 0.0141 | **0.3768 ± 0.0114** | 0.3759 ± 0.0123 | 0.3321 ± 0.0158 | 0.3551 ± 0.0153 | 0.3543 ± 0.0085 |
| 150 | 0.4287 ± 0.0099 | 0.3677 ± 0.0123 | 0.4349 ± 0.0135 | 0.4364 ± 0.0119 | 0.3887 ± 0.0179 | 0.4354 ± 0.0105 | 0.4343 ± 0.0122 |
| 500 | 0.4890 ± 0.0086 | 0.4199 ± 0.0087 | 0.4949 ± 0.0066 | 0.4963 ± 0.0082 | 0.4892 ± 0.0227 | 0.4984 ± 0.0092 | **0.5073 ± 0.0103** |

Parameters: independent and C\*-net 152,865; pooled 50,955; hypernetwork 3,312,203;
NC full 458,595; indep-wide 458,529.

Paired differences (mean ± sd over seeds; wins out of 5):

| n_train | C\* − independent | C\* − pooled | NC − independent | NC − indep-wide | hyper − independent |
|---:|---:|---:|---:|---:|---:|
| 50 | +0.0330 ± 0.0078 (5/5) | +0.0387 ± 0.0168 (5/5) | +0.0113 ± 0.0094 (4/5) | +0.0009 ± 0.0085 (3/5) | −0.0117 ± 0.0210 (2/5) |
| 150 | +0.0062 ± 0.0123 (3/5) | +0.0672 ± 0.0089 (5/5) | +0.0067 ± 0.0097 (4/5) | +0.0011 ± 0.0076 (3/5) | −0.0400 ± 0.0213 (0/5) |
| 500 | +0.0059 ± 0.0104 (4/5) | +0.0750 ± 0.0113 (5/5) | +0.0094 ± 0.0064 (5/5) | −0.0089 ± 0.0092 (1/5) | +0.0002 ± 0.0178 (2/5) |

**Reading.** With 50 images per plane, the C\*-net is better than three separate models in
every seed (+3.3 points) and better than one pooled model (+3.9), and also better than the
capacity-matched independent models and the NC net, which have three times as many parameters.
The gain shrinks as data grows (+0.6 at 150 and 500), as expected if the coupling acts by
sharing information between planes. λ adds nothing beyond P here. The NC net again matches its
capacity-matched control. The untuned hypernetwork is the weakest coupled method.

## Run 2: coupling strength (full data, 10 new seeds)

Full files (training pool 34,561 / 12,975 / 13,932 images); for each seed, n training images and
2,000 test images per plane drawn at random from the official train and test splits; seeds 100–109
(new draws). (Corrected on 2026-12-22: an earlier version of this page said the full test sets were
used; the script's default draws 2,000 test images per plane.) C\*-net with μ = 0.1, λ = 0 and γ from 10 (no coupling) to 0.01 (`coupling()` from 0 to
0.99); one extra point with μ = 1, γ = 0.1. Raw rows: `medmnist_sweep_runs.csv`.

![Coupling sweep](coupling_sweep.png)

Gain in accuracy over three separate models (same seed), in points; mean over 10 seeds with t 95 %
confidence intervals; n = training images per plane.

| coupling (γ) | n = 25 | n = 50 | n = 100 |
|---|---:|---:|---:|
| 0 (γ = 10) | −0.01 (5/10) | +0.02 (4/10) | −0.01 (4/10) |
| 0.04 (γ = 1) | +0.23 (6/10) | +0.83 (9/10) | +0.49 (9/10) |
| 0.24 (γ = 0.3) | +0.89 (8/10) | +1.61 (10/10) | +1.03 (9/10) |
| 0.68 (γ = 0.1) | +1.92 (9/10) | +2.16 (10/10) | **+1.21** (9/10) |
| 0.94 (γ = 0.03) | +2.74 (9/10) | **+2.20** (10/10) | +0.47 (6/10) |
| 0.99 (γ = 0.01) | **+2.90** (9/10) | +1.78 (10/10) | −0.27 (3/10) |
| 0.88 (γ = 0.1, μ = 1) | +2.60 (9/10) | +1.85 (10/10) | +0.16 (3/10) |
| pooled model | +0.25 (5/10) | −1.73 (0/10) | −5.48 (0/10) |

(in brackets: seeds out of 10 in which the method beat separate models.) Separate models reach
0.2979, 0.3556 and 0.4098 mean accuracy at n = 25, 50, 100.

**Reading.**
- With no coupling (γ = 10) the C\*-net equals the separate models to within 0.0002, as it should:
  with Adam, the uniform shrink (1+μ)⁻¹ that P applies then has no effect. So every gain above
  comes from the coupling itself.
- Gains grow with coupling and are largest when data are scarce. The best coupling moves down as
  data grow: strongest at n = 25, 0.7–0.9 at n = 50, about 0.7 at n = 100, where near-total
  coupling starts to hurt. This is the expected trade-off between sharing (less variance) and
  plane-specific fit (less bias); the coupling strength is a hyperparameter to tune on validation data.
- Pooling all planes into one model, the limit of total sharing, is worse than the best-coupled
  C\*-net at every n and falls behind separate models as soon as n ≥ 50.

**Limits.** One base network (a small MLP on 28×28 images), one dataset family, z is three
discrete planes rather than a continuous variable, no validation-based tuning of γ.

## Run 3: choosing the coupling on validation data

The sweep above reports each fixed γ on the test set, which picks the best γ with hindsight. Here
γ is chosen per seed on a validation set as small as the training set (n images per plane from the
official validation split), among {no coupling, γ = 1, 0.3, 0.1, 0.03, 0.01} (μ = 0.1, λ = 0); ties
go to the weaker coupling. MLP base, seeds 200–209 (new draws), 2,000 random test images per plane.
Raw rows: `medmnist_valsel_mlp_runs.csv`; choices: `medmnist_valsel_mlp_selected.csv`.

| n per plane | separate | pooled | C\*-net, γ chosen on validation | − separate (points) | − pooled (points) |
|---:|---:|---:|---:|---:|---:|
| 25 | 0.3040 | 0.3162 | **0.3224** | +1.83 ± 1.38 (9/10, 1 tie) | +0.62 ± 2.74 (7/10) |
| 50 | 0.3624 | 0.3371 | **0.3735** | +1.12 ± 1.28 (8/10, 1 tie) | +3.64 ± 2.06 (10/10) |
| 100 | 0.4041 | 0.3648 | **0.4127** | +0.86 ± 1.04 (7/10, 3 ties) | +4.79 ± 1.64 (10/10) |

(ties: no coupling was chosen, so the C\*-net is the separate models.) Best fixed γ with hindsight
on these seeds: 0.3294 (γ = 0.01), 0.3762 (γ = 0.1), 0.4192 (γ = 0.1).

**Reading.** With an honest choice of γ the C\*-net still beats separate models at every n, by
less than the hindsight optimum (+1.8 rather than +2.5 points at n = 25), because a validation set
of 25–100 images per plane picks γ noisily. Against pooling it wins clearly from n = 50; at n = 25
pooling is close (+0.6 ± 2.7, 7/10).

## Run 4: a convolutional base network

Same protocol as Run 3 with a small CNN (`cnn(16)`: two 3×3 conv blocks of 16 and 32 channels,
max-pooling, linear head; 22,059 parameters per model), 5 seeds (200–204), n = 25 and 100,
γ ∈ {1, 0.3, 0.1, 0.03} (coupling up to 0.94). Raw rows: `medmnist_valsel_cnn_runs.csv`; choices:
`medmnist_valsel_cnn_selected.csv`.

Mean test accuracy (5 seeds) and paired gain over separate models (points; wins out of 5):

| method | n = 25 | n = 100 |
|---|---:|---:|
| separate | 0.3323 | 0.4845 |
| C\*-net γ = 1 | 0.3356 (+0.33, 5/5) | 0.4876 (+0.30, 4/5) |
| C\*-net γ = 0.3 | 0.3444 (+1.21, 5/5) | 0.4938 (+0.92, 5/5) |
| C\*-net γ = 0.1 | 0.3585 (+2.62, 5/5) | 0.5039 (+1.93, 5/5) |
| C\*-net γ = 0.03 | 0.3661 (+3.38, 5/5) | **0.5092** (+2.47, 5/5) |
| C\*-net, γ chosen on validation | 0.3566 (+2.43 ± 2.14, 4/5) | 0.5075 (+2.30 ± 1.04, 5/5) |
| pooled | **0.3817** (+4.94, 5/5) | 0.5027 (+1.81, 5/5) |

Validation-chosen C\*-net − pooled: −2.51 ± 1.88 points (0/5) at n = 25; +0.49 ± 0.53 (4/5) at n = 100.

**Reading.** With the CNN, every amount of coupling beats separate models at both sizes, and more
coupling helps more within the grid. At n = 25 the pooled CNN is best: convolutional features
(edges, textures) transfer across the three planes so well that full sharing wins when data are
very scarce, and the grid stopped at coupling 0.94, short of pooling. At n = 100 the
validation-chosen C\*-net is ahead of both separate (5/5) and pooled models (4/5, by a small margin).
The C\*-net behaves as a dial between separate and pooled models; which end, or which point in
between, is best depends on how similar the groups are for the model at hand and on the amount of
data, so the pooled baseline must always be reported and the coupling grid should reach close to 1.

## Run 5: multi-task baselines (MLP)

Same seeds and data draws as Run 3 (200–209), so all comparisons are paired. Two standard multi-task
methods: *shared trunk* (shared hidden layer, one output layer per plane; 52,385 parameters) and
*pooled then fine-tune* (pooled training for 750 steps, then each plane fine-tunes its own copy for
750). Raw rows: `medmnist_multitask_mlp_runs.csv`.

| n per plane | separate | pooled | shared trunk | pooled + fine-tune | C\*-net, γ chosen on validation |
|---:|---:|---:|---:|---:|---:|
| 25 | 0.3040 | 0.3162 | 0.2978 | **0.3356** | 0.3224 |
| 50 | 0.3624 | 0.3371 | 0.3614 | 0.3675 | **0.3735** |
| 100 | 0.4041 | 0.3648 | 0.4042 | 0.4008 | **0.4127** |

C\*-net (validation-chosen) minus each baseline, points (wins out of 10):

| n | − shared trunk | − pooled + fine-tune |
|---:|---:|---:|
| 25 | +2.46 ± 1.20 (10/10) | −1.32 ± 1.38 (1/10) |
| 50 | +1.21 ± 1.60 (7/10) | +0.61 ± 1.17 (6/10) |
| 100 | +0.86 ± 0.66 (9/10) | +1.20 ± 1.53 (8/10) |

**Reading.** The C\*-net beats the shared-trunk model at every n. Pooled training followed by
fine-tuning is the strongest baseline: it wins with 25 images per plane, and the C\*-net is ahead
from 50 on (6/10 and 8/10 seeds).

## Run 6: multi-task baselines and the strongest coupling (CNN)

Same seeds and draws as Run 4 (200–204). Added: shared trunk (56,577 parameters), pooled +
fine-tune, and the C\*-net at γ = 0.01 (coupling 0.99), so validation now chooses among
{no coupling, γ = 1, 0.3, 0.1, 0.03, 0.01}. Raw rows: `medmnist_multitask_cnn_runs.csv`; choices:
`medmnist_valsel_cnn_selected_v2.csv`.

| method | n = 25 | n = 100 |
|---|---:|---:|
| separate | 0.3323 | 0.4845 |
| shared trunk | 0.3306 | 0.4812 |
| pooled | **0.3817** | 0.5027 |
| pooled + fine-tune | 0.3761 | **0.5188** |
| C\*-net γ = 0.01 (fixed) | 0.3726 | 0.5112 |
| C\*-net, γ chosen on validation | 0.3663 | 0.5084 |

Validation-chosen C\*-net minus each baseline (points; wins out of 5):

| n | − separate | − shared trunk | − pooled | − pooled + fine-tune |
|---:|---:|---:|---:|---:|
| 25 | +3.40 ± 3.14 (4/5) | +3.56 ± 3.04 (5/5) | −1.54 ± 2.79 (1/5) | −0.98 ± 1.80 (1/5) |
| 100 | +2.39 ± 1.19 (5/5) | +2.72 ± 0.85 (5/5) | +0.57 ± 0.48 (4/5) | −1.04 ± 0.56 (0/5) |

**Reading.** With the CNN the C\*-net clearly beats separate models and the shared-trunk model at
both sizes, and edges out pooling at n = 100, but pooled training followed by fine-tuning is better
at n = 100 (5/5 seeds) and pooling alone is best at n = 25. Pretraining on all planes is what the
C\*-net lacks: it starts every node from the same random initialisation. A natural next variant is
to start the C\*-net from a pooled model and then fine-tune with coupling.
