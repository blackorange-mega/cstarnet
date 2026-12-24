# Benchmarks

Every number comes from a script in [`benchmarks/`](https://github.com/blackorange-mega/cstarnet/tree/main/benchmarks)
with per-seed results in `benchmarks/results/`; comparisons are paired by seed.

| Experiment | Finding | Details |
| --- | --- | --- |
| What the coupling does (linear models, wide networks) | It leaves the optima of separate training unchanged and biases training towards weights that vary smoothly with z; confirmed to rounding error | `IMPLICIT_BIAS.md` |
| Best coupling | Equals the correlation between the groups for linear models without noise, or with weight decay matched to it; `choose_coupling` estimates it from the training data | `COUPLING_CHOICE.md` |
| A whole matrix of relatedness instead of one coupling | Estimated from the training data. On six skin centres +0.6 to +1.4 points of accuracy over the best single coupling with 50 to 200 images per centre (kernel machine); no gain, or a small loss, when all groups are equally related | `RELATEDNESS_MATRIX.md` |
| Pretrained ResNet-18 on six medical centres | Better than separate networks, level with pooled training and a shared trunk; coupling chosen without validation data | `FED_ISIC.md` |
| Pretrained ResNet-18, six groups with a known relatedness | The chosen coupling follows the relatedness (rank correlation 0.96 and 0.98); +1.4 points over a fixed 0.5 on CIFAR-10, +0.5 on PathMNIST (interval includes zero); a shared trunk is better when label maps differ much | `RELATEDNESS.md` |
| Organ CT from three planes (MedMNIST), equal label budgets | Better than separate networks in every setting (+0.5 to +2.6 points); level with a tuned explicit penalty for an MLP with 50 or 100 images per plane; pooled training better for a CNN with 25 | `MEDMNIST_CONFIRM.md` (exploratory runs: `MEDMNIST.md`) |
| Noncommutative net, digits, three hidden layers | +4.5 to +8.2 points over separate networks of the same width, but a control that shares nothing gains as much | `NC_SHARING.md` |
| Noncommutative net, 40 sub-networks, images | +13 to +22 points at the published learning rates, about 0 at a common rate, -0.7 to -3.7 with the best rate for each; +0.4 to +3.4 over the unshared control | `NC_FORTY.md` |
| Noncommutative net, one hidden layer | Cannot show interaction: this architecture shares no parameter | `NC_CAPACITY.md` |
| Continuous z (noise level) | Between training values θ(z) beats the nearest trained model and a hypernetwork; beyond them use `clamp` or `center`; pooling best when z is a nuisance | `CONTINUOUS_Z.md` |
| Density estimation (paper's Sec. 5.1) | With the paper's node layout and γ = 10, P does not couple the nodes; no gain over independent flows in our setting | `DENSITY.md`, `ABLATION.md` |

The pages are in [`benchmarks/results/`](https://github.com/blackorange-mega/cstarnet/tree/main/benchmarks/results).

Practical advice drawn from these runs:

1. Report `KernelBasis.coupling()`, or set it with `KernelBasis.with_coupling`; γ alone means nothing
   without the node spacing. For groups without an order use `KernelBasis.equidistant`, and
   `choose_coupling` to find the value.
   If the groups differ only in their labels, a shared trunk with one output layer per group is the better tool.
2. Expect a gain when labels are few and the network fits them perfectly. With enough data per group
   the coupling changes only the path of training.
3. Always compare with separate models, one pooled model, pooled training followed by fine-tuning, and
   an explicit penalty, on the same labels.
4. For noncommutative nets, use at least two hidden layers, compare with `unshared()`, and tune the learning rate of every
   model separately.
5. With Adam, use the default `storage="values"`.
