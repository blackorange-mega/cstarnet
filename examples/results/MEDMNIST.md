# Phase C3: organ CT seen from three planes (MedMNIST)

Script: `examples/medmnist_views.py`. Data: OrganAMNIST, OrganCMNIST, OrganSMNIST (28×28, 11
abdominal organs; axial, coronal and sagittal CT slices), MedMNIST+ v3.0, Zenodo record
10.5281/zenodo.10519652, CC BY 4.0. z = plane (nodes 0, 1, 2). Base network: MLP 784 → 64 → 11,
Adam lr 1e-3, 1500 full-batch steps. Provenance in WORKLOG.md.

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
