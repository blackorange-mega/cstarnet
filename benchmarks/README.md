# Benchmarks

Scripts that produced the results reported in the documentation and the accompanying paper.
Every comparison is paired: a seed fixes the data draw and the initialisation for all methods.
Per-seed results are in [`results/`](results/).

| Script | Question | Results |
| --- | --- | --- |
| `implicit_bias.py` | What does the coupling do to the solution? | [`IMPLICIT_BIAS.md`](results/IMPLICIT_BIAS.md) |
| `coupling_choice.py` | How strong should the coupling be, and can the training data tell? | [`COUPLING_CHOICE.md`](results/COUPLING_CHOICE.md) |
| `relatedness_matrix.py` | One coupling for all pairs of groups, or a whole matrix estimated from the training data? | [`RELATEDNESS_MATRIX.md`](results/RELATEDNESS_MATRIX.md) |
| `fed_isic.py` | A pretrained ResNet-18 on skin images from six medical centres, against federated-learning baselines (GPU) | [`FED_ISIC.md`](results/FED_ISIC.md) |
| `relatedness.py` | Groups whose relatedness is set by hand: does the chosen coupling follow it, and does it pay? (GPU) | [`RELATEDNESS.md`](results/RELATEDNESS.md) |
| `medmnist_confirm.py` | Abdominal CT from three planes, confirmatory: equal label budgets, settings fixed beforehand | [`MEDMNIST_CONFIRM.md`](results/MEDMNIST_CONFIRM.md) |
| `medmnist_views.py` | The same data, exploratory: coupling sweep, validation-chosen coupling, CNN, multi-task baselines | [`MEDMNIST.md`](results/MEDMNIST.md) |
| `nc_sharing.py` | Is the noncommutative net's gain interaction or architecture? | [`NC_SHARING.md`](results/NC_SHARING.md) |
| `nc_rates.py`, `nc_forty.py` | The same with up to 40 sub-networks on images, and the role of the learning rate (GPU) | [`NC_FORTY.md`](results/NC_FORTY.md) |
| `nc_capacity.py` | An earlier version with one hidden layer, which cannot answer that question | [`NC_CAPACITY.md`](results/NC_CAPACITY.md) |
| `group_fourier.py` | Speed of layers over a group C\*-algebra: direct product against the group Fourier transform | [`GROUP_FOURIER.md`](results/GROUP_FOURIER.md) |
| `continuous_z.py` | A continuous z (noise level) and networks for unseen z | [`CONTINUOUS_Z.md`](results/CONTINUOUS_Z.md) |
| `density_estimation.py` | Does the C\*-net beat independent flows on density estimation? Ablation of P, λ, γ, storage, and a hypernetwork | [`DENSITY.md`](results/DENSITY.md), [`ABLATION.md`](results/ABLATION.md) |

`summarize.py` prints the tables of `MEDMNIST_CONFIRM.md` and `NC_SHARING.md` and `plots.py` draws the figures.

## Running

```bash
pip install "cstarnet[examples]"          # adds scikit-learn, pandas, scipy and matplotlib
python benchmarks/nc_capacity.py          # small smoke run; see run() for the full settings
```

The MedMNIST benchmarks need `organamnist.npz`, `organcmnist.npz` and `organsmnist.npz`
(28×28) from the MedMNIST+ record on Zenodo, https://doi.org/10.5281/zenodo.10519652
(CC BY 4.0), in one folder:

```bash
python benchmarks/medmnist_views.py path/to/folder
python benchmarks/continuous_z.py path/to/folder
python benchmarks/medmnist_confirm.py path/to/folder out.csv --base mlp --seeds 500-519
```

Each script's `run(...)` function trains one method with one seed and returns its metrics; the
result pages state the exact arguments, seeds and sizes used.
