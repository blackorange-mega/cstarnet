# Benchmarks

Scripts that produced the results reported in the documentation and the accompanying paper.
Every comparison is paired: a seed fixes the data draw and the initialisation for all methods.
Per-seed results are in [`results/`](results/).

| Script | Question | Results |
| --- | --- | --- |
| `density_estimation.py` | Does the C\*-net beat independent flows on the original density-estimation task? Ablation of P, λ, γ, storage, and a hypernetwork | [`DENSITY.md`](results/DENSITY.md), [`ABLATION.md`](results/ABLATION.md) |
| `nc_capacity.py` | Does the noncommutative net help beyond its extra capacity? | [`NC_CAPACITY.md`](results/NC_CAPACITY.md) |
| `medmnist_views.py` | Abdominal CT from three planes: coupling sweep, validation-chosen coupling, CNN, multi-task baselines | [`MEDMNIST.md`](results/MEDMNIST.md) |
| `continuous_z.py` | A continuous z (noise level) and networks for unseen z | [`CONTINUOUS_Z.md`](results/CONTINUOUS_Z.md) |

## Running

```bash
pip install "cstarnet[examples]"          # adds scikit-learn and pandas
python benchmarks/nc_capacity.py          # small smoke run; see run() for the full settings
```

The MedMNIST benchmarks need `organamnist.npz`, `organcmnist.npz` and `organsmnist.npz`
(28×28) from the MedMNIST+ record on Zenodo, https://doi.org/10.5281/zenodo.10519652
(CC BY 4.0), in one folder:

```bash
python benchmarks/medmnist_views.py path/to/folder
python benchmarks/continuous_z.py path/to/folder
```

Each script's `run(...)` function trains one method with one seed and returns its metrics; the
result pages state the exact arguments, seeds and sizes used.
