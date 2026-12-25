# Layers over a group C\*-algebra: direct product or group Fourier transform

Script: `benchmarks/group_fourier.py`; rows in `group_fourier_runs.csv`. One `GroupAlgebraLinear`, forward and backward pass, single
precision, two CPU threads, PyTorch 2.16, median of 7 repetitions. Run on 2026-12-25. Times depend on the machine.

**Question.** The direct product of C\*(G) needs |G|² multiplications for every pair of an input and an output unit. The Fourier
transform turns it into products of small matrices. When does that pay?

| Group | Order | Largest block | Batch | Channels | Direct (ms) | Fourier (ms) | Speed-up | Largest temporary, direct (MB) | Fourier (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S3 | 6 | 2 | 32 | 32 | 0.267 | 0.383 | 0.7 | 0.15 | 0.02 |
| S3 | 6 | 2 | 4 | 64 | 0.212 | 0.447 | 0.5 | 0.04 | 0.1 |
| S3 | 6 | 2 | 256 | 8 | 0.353 | 0.393 | 0.9 | 0.29 | 0.05 |
| S4 | 24 | 3 | 32 | 32 | 1.773 | 0.798 | 2.2 | 2.36 | 0.1 |
| S4 | 24 | 3 | 4 | 64 | 0.705 | 1.031 | 0.7 | 0.59 | 0.39 |
| S4 | 24 | 3 | 256 | 8 | 2.671 | 0.819 | 3.3 | 4.72 | 0.2 |
| S5 | 120 | 6 | 32 | 32 | 53.618 | 2.383 | 22.5 | 58.98 | 0.49 |
| S5 | 120 | 6 | 4 | 64 | 12.21 | 3.135 | 3.9 | 14.75 | 1.97 |
| S5 | 120 | 6 | 256 | 8 | 89.784 | 2.361 | 38.0 | 117.96 | 0.98 |
| S6 | 720 | 16 | 4 | 64 | 468.316 | 38.314 | 12.2 | 530.84 | 11.8 |
| Z/24 | 24 | 2 | 32 | 32 | 1.79 | 1.03 | 1.7 | 2.36 | 0.19 |
| Z/24 | 24 | 2 | 4 | 64 | 0.735 | 1.519 | 0.5 | 0.59 | 0.75 |
| Z/24 | 24 | 2 | 256 | 8 | 2.7 | 1.111 | 2.4 | 4.72 | 0.38 |
| Z/120 | 120 | 2 | 32 | 32 | 53.717 | 4.195 | 12.8 | 58.98 | 0.97 |
| Z/120 | 120 | 2 | 4 | 64 | 11.354 | 6.866 | 1.7 | 14.75 | 3.9 |
| Z/120 | 120 | 2 | 256 | 8 | 97.007 | 4.598 | 21.1 | 117.96 | 1.95 |

Outputs and gradients of the two agree to a relative 10⁻⁶, the rounding of single precision.

**Reading.**
- For S₃ (6 elements) the direct product is faster. At 24 elements it depends on the batch size, so the default stays direct there.
- For 120 elements the transform was faster in all six settings, by a factor of 1.7 to 38; least with batches of 4.
- With S₆, batch size 32 and 32 channels, one step of the direct layer took 1.7 s and the process reached 4.7 GB; with the transform
  0.03 s and 0.6 GB (measured once, outside the script).
- The transform does not remove the growth with |G|: a set of n items still has n! values per unit. Finding the basis takes well under
  a second for 720 elements, once per group.
- CPU only. We did not measure a GPU.
