# Phase C4: continuous z and unseen z (noise level in CT)

Script: `benchmarks/continuous_z.py`. OrganAMNIST (axial CT, 28×28, 11 organs). z = noise standard
deviation / 0.1, a stand-in for radiation dose. Training: 5 nodes, z = 0, 1, 2, 3, 4 (σ = 0 to 0.4),
n images per node (disjoint draws). Test: 1,000 test images with fresh noise at each z, at the
5 nodes, at 4 points between them (z = 0.5, 1.5, 2.5, 3.5) and at one beyond (z = 5). MLP
784–64–11, Adam lr 1e-3, 1500 full-batch steps, value storage, μ = 0.1, λ = 0, coupling set with
`KernelBasis.with_coupling`. 10 seeds (300–309). Raw rows: `continuous_z_runs.csv`.
Run on 2026-12-22.

Mean test accuracy over the points of each kind:

| method | n = 25: nodes | between | beyond | n = 100: nodes | between | beyond |
|---|---:|---:|---:|---:|---:|---:|
| separate, nearest node | 0.3042 | 0.3082 | 0.2678 | 0.4353 | 0.4371 | 0.3736 |
| hypernetwork at z | 0.3392 | 0.3480 | 0.2804 | 0.4479 | 0.4512 | 0.3658 |
| C\* (0.7), nearest node | 0.3590 | 0.3688 | 0.3010 | 0.4680 | 0.4747 | 0.3867 |
| C\* (0.7), θ(z) at z | 0.3758 | 0.3881 | 0.2220 | 0.4757 | 0.4841 | 0.3187 |
| C\* (0.95), nearest node | 0.3723 | 0.3828 | 0.3057 | 0.4748 | 0.4822 | 0.3841 |
| C\* (0.95), θ(z) at z | 0.3893 | 0.4014 | 0.2490 | 0.4819 | 0.4912 | 0.3233 |
| pooled | **0.4244** | **0.4271** | **0.3711** | **0.4924** | **0.4924** | **0.3883** |

Paired differences for the C\*-net with coupling 0.95, evaluated at z (points; wins out of 10):

| | n = 25 between | n = 25 beyond | n = 100 between | n = 100 beyond |
|---|---:|---:|---:|---:|
| − same net, nearest node | +1.86 ± 0.96 (9/10) | −5.67 ± 2.02 (0/10) | +0.89 ± 0.63 (8/10) | −6.08 ± 1.22 (0/10) |
| − separate, nearest node | +9.32 ± 2.33 (10/10) | −1.88 ± 3.55 (2/10) | +5.41 ± 1.30 (10/10) | −5.03 ± 1.67 (0/10) |
| − hypernetwork | +5.34 ± 3.78 (9/10) | −3.14 ± 5.11 (2/10) | +4.00 ± 2.16 (10/10) | −4.25 ± 2.97 (1/10) |
| − pooled | −2.57 ± 2.05 (1/10) | −12.21 ± 3.80 (0/10) | −0.13 ± 1.59 (4/10) | −6.50 ± 2.66 (0/10) |

**Reading.**
- *Between the training levels* the network θ(z) that the C\*-net produces at the unseen z is better
  than the nearest trained node's network (9/10 and 8/10 seeds), far better than separate models and
  better than the hypernetwork. This is the interpolation that a C(Z)-valued network offers.
- *Even at the training levels*, θ(z_k) (which passes through P) is better than the raw node model:
  the projection smooths the nodes towards each other.
- *Beyond the training range* (z = 5) θ(z) fails: Gaussian basis functions decay away from the nodes,
  so the parameters shrink towards zero. `module_at(z, clamp=True)` (added after this run, not yet
  evaluated here) uses the boundary instead. Extrapolation needs a different basis.
- *The pooled model is best or tied everywhere* on this task: added noise changes the images so
  little that one model trained on all noise levels is the strongest choice, with 25 images per
  level clearly so, with 100 tied between the training levels. Here z is a nuisance variable rather
  than one that changes the best predictor, so sharing everything wins.

## Addendum: two remedies for extrapolation (2026-12-22)

The same nets (same seeds, retrained with version 0.4) evaluated with `module_at(z, clamp=True)` and
`module_at(z, center=True)`. Mean accuracy (%) at coupling 0.95:

| n | points | θ(z) | clamp | center | nearest node of the C\*-net | pooled |
|---|---|---:|---:|---:|---:|---:|
| 25 | nodes | 38.9 | 38.9 | 39.4 | 37.2 | 42.4 |
| 25 | between | 40.1 | 40.1 | 40.2 | 38.3 | 42.7 |
| 25 | beyond (z = 5) | 24.9 | 32.0 | 29.8 | 30.6 | 37.1 |
| 100 | nodes | 48.2 | 48.2 | 48.6 | 47.5 | 49.2 |
| 100 | between | 49.1 | 49.1 | 49.2 | 48.2 | 49.2 |
| 100 | beyond (z = 5) | 32.3 | 38.8 | 37.9 | 38.4 | 38.8 |

Both remove the failure beyond the nodes: clamping gains 7.1 [5.3, 9.0] and 6.5 [5.7, 7.3] points over θ(z)
at z = 5, centring 4.9 [3.6, 6.2] and 5.6 [4.7, 6.5] (n = 25 and 100; 10/10 seeds each). Neither beats the pooled
model there. Retraining two of the original configurations with version 0.4 gave the same accuracies to within
0.002.

**Limits.** One synthetic acquisition variable (additive Gaussian noise, not real dose); one base
network; z one-dimensional; no tuning of coupling on validation data.
