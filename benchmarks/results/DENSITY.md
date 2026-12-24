# Results: small-scale re-run of the density-estimation experiment

Test negative log-likelihood per sample (lower is better), mean ± standard deviation
over 5 seeds, 100 training and 900 test points, from `benchmarks/density_estimation.py`
(MAF with 5 MADE layers of 2 × 32 hidden units, Adam lr 1e-3 with polynomial decay
power 0.5, full-batch, 3000 epochs; nine nodes as in Sec. 5.1.3; mu = 0.1, lam = 0.3).
Here `lam` is the paper's λ divided by the learning rate; see "Units of λ" in `ABLATION.md` for the term at the paper's strength.

| dataset | method | 2000 epochs | 2500 epochs | 3000 epochs |
| --- | --- | --- | --- | --- |
| swiss_roll | standard | 7.08 ± 1.44 | 9.30 ± 3.22 | 11.34 ± 3.95 |
| swiss_roll | discrete | 3.72 ± 0.11 | 3.72 ± 0.11 | 3.71 ± 0.11 |
| swiss_roll | ours | 3.74 ± 0.16 | 3.73 ± 0.17 | 3.74 ± 0.17 |
| circles | standard | 9.10 ± 3.26 | 9.51 ± 3.43 | 10.44 ± 3.77 |
| circles | discrete | 3.79 ± 0.07 | 3.82 ± 0.08 | 3.84 ± 0.08 |
| circles | ours | 3.81 ± 0.06 | 3.82 ± 0.09 | 3.84 ± 0.11 |

Per-seed values: `density_runs.csv`.

## Reading

* The single flow ("standard") overfits the 100 training points: its test NLL
  rises with training and varies widely between seeds. Both nine-flow methods
  stay near 3.7 to 3.8 and are stable.
* In this re-run the C*-algebra net ("ours") is **not better** than the
  nine flows trained apart ("discrete"): the differences are well inside one
  standard deviation at every checkpoint. The paper reports a clear advantage
  (e.g. 2.94 vs 4.03 on the swiss roll at 3000 epochs).
* Two reasons are likely, and neither is settled here. With these nine nodes
  the kernel exp(-10 d^2) between any two nodes is at most exp(-40), so P barely
  couples them and the only interaction is the lam term. And the paper does not
  give its data scaling, flow size or batch size, so this setup differs from
  theirs in ways that may matter.
* The authors have released code under a licence for internal evaluation. It was not run or used here,
  so this page is a re-run from the description in the paper, not a verdict on the original result.
* The numbers are not comparable with the paper's Fig. 4 in absolute terms,
  because the data scaling differs.
