# Phase C1: what couples the nodes? Ablation on density estimation

Script: `benchmarks/density_estimation.py` (`run(..., mu, lam, gamma, storage, model)`). Swiss roll,
MAF (5 layers), 100 train / 900 test points, 9 nodes (paper layout), Adam lr 1e-3, 3000 epochs,
5 seeds (a seed fixes the split and the initialisation, so comparisons are paired).
Run on 2026-12-21; raw rows in `ablation_runs.csv`, summary in `ablation_summary.csv`.
Lower test NLL is better.

| Configuration | NLL @2000 | NLL @2500 | NLL @3000 | Δ vs discrete @3000 (paired) | lower in |
|---|---:|---:|---:|---:|---:|
| discrete (μ=0, λ=0) | 3.724 ± 0.109 | 3.718 ± 0.110 | 3.713 ± 0.114 | — | — |
| P only (μ=0.1, γ=10) | 3.705 ± 0.110 | 3.716 ± 0.108 | 3.715 ± 0.109 | +0.002 ± 0.021 | 3/5 |
| λ only (λ=0.3) | 3.742 ± 0.156 | 3.715 ± 0.151 | 3.731 ± 0.168 | +0.018 ± 0.089 | 3/5 |
| both (μ=0.1, λ=0.3) | 3.742 ± 0.161 | 3.727 ± 0.172 | 3.742 ± 0.170 | +0.029 ± 0.082 | 3/5 |
| P only, γ=0.5 | 3.726 ± 0.112 | 3.754 ± 0.141 | 3.768 ± 0.152 | +0.055 ± 0.068 | 1/5 |
| both, γ=0.5 | 3.711 ± 0.170 | 3.719 ± 0.158 | 3.735 ± 0.158 | +0.022 ± 0.071 | 3/5 |
| λ large (λ=3) | 3.890 ± 0.158 | 3.901 ± 0.134 | 3.911 ± 0.126 | +0.198 ± 0.105 | 0/5 |
| both, coefficient storage | 3.700 ± 0.199 | 3.701 ± 0.196 | 3.706 ± 0.208 | −0.007 ± 0.110 | 3/5 |
| hypernetwork | 3.784 ± 0.091 | 3.775 ± 0.108 | 3.809 ± 0.093 | +0.096 ± 0.053 | 0/5 |

(mean ± sd over 5 seeds; Δ is the mean ± sd of the per-seed difference.)

**Reading.**
- No configuration is reliably better than nine independent flows: every mean difference
  except λ = 3 and the hypernetwork is well inside one paired sd, with 5 seeds.
- P alone at the paper's γ = 10 equals the discrete ensemble (+0.002 ± 0.021), as expected from
  a Gram matrix that is numerically the identity (`KernelBasis.coupling()` ≈ 4e-19).
- Stronger coupling (γ = 0.5, coupling ≈ 1e-2) does not help.
- A large integral term (λ = 3) hurts in all seeds: it pulls every node toward the average
  gradient, which on this task blurs the nine node-specific densities.
- The hypernetwork (one hidden layer of 64, default settings, no tuning) is worse in all seeds.
- Coefficient storage and value storage give the same result within noise.

**Units of λ (added 2026-12-24).** λ is `CStarNet(lam=...)`, which is the paper's λ divided by the learning rate, because Eq. (4) as
printed does not multiply the integral term by it. The paper's 0.3 at learning rate 0.001 is therefore `lam=300` for plain gradient
descent, and the rows above with λ = 0.3 have a much weaker term. With `lam=300` the test NLL at 3000 epochs was 7.61 against 3.71 for
the discrete ensemble, worse in 5 of 5 seeds (`density_lam_runs.csv`). How the original code combines this term with Adam is not
stated, so neither value is certain to be theirs.

**Limits.** One dataset, 5 seeds, the paper's other hyperparameters unknown (we used our own MAF
and optimiser settings), no tuning of the hypernetwork. The paper's reported gain (its Fig. 4)
is not reproduced in this setting.
