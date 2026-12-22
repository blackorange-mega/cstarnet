# Benchmarks

Every number comes from a script in [`benchmarks/`](https://github.com/blackorange-mega/cstarnet/tree/main/benchmarks)
with per-seed results in `benchmarks/results/`; comparisons are paired by seed.

| Experiment | Finding | Details |
| --- | --- | --- |
| Density estimation (paper's Sec. 5.1) | With the paper's node layout and γ = 10, P does not couple the nodes; no gain over independent flows | `benchmarks/results/ABLATION.md` |
| Noncommutative net, rotated digits | The gain over same-width nets disappears against capacity-matched nets | `benchmarks/results/NC_CAPACITY.md` |
| Organ CT from three planes (MedMNIST) | With real coupling the C\*-net beats separate and shared-trunk models; pooled training followed by fine-tuning is stronger with very little data or a CNN | `benchmarks/results/MEDMNIST.md` |
| Continuous z (noise level) | Between training values θ(z) beats the nearest trained model and a hypernetwork; no extrapolation; pooling best when z is a nuisance | `benchmarks/results/CONTINUOUS_Z.md` |

Practical advice drawn from these runs:

1. Report `KernelBasis.coupling()`, or set it with `KernelBasis.with_coupling`; γ alone means nothing
   without the node spacing.
2. Always compare with separate models, one pooled model and pooled training followed by fine-tuning;
   the C\*-net is a dial between separate and pooled.
3. Choose the coupling on validation data.
4. With Adam, use the default `storage="values"`.
