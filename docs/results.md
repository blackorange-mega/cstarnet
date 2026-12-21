# Results

Every number comes from a script in `examples/` and per-seed rows in `examples/results/`; the dated
`WORKLOG.md` records when and why each run was made.

| Experiment | Finding | Details |
| --- | --- | --- |
| Density estimation (paper's Sec. 5.1) | With the paper's node layout and γ = 10, P does not couple the nodes; no gain over independent flows | `examples/results/ABLATION.md` |
| Noncommutative net, rotated digits | The gain over same-width nets disappears against capacity-matched nets | `examples/results/NC_CAPACITY.md` |
| Organ CT from three planes (MedMNIST) | With real coupling the C\*-net beats separate models when data are scarce; the best coupling falls as data grow; with a CNN and 25 images per plane, pooling is better | `examples/results/MEDMNIST.md` |

Practical advice drawn from these runs:

1. Report `KernelBasis.coupling()`, or set it with `KernelBasis.with_coupling`; γ alone means nothing
   without the node spacing.
2. Always compare with separate models and with one pooled model; the C\*-net is a dial between them.
3. Choose the coupling on validation data.
4. With Adam, use the default `storage="values"`.
