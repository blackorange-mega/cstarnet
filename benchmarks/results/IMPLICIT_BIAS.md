# What the coupling does to the solution: numerical checks

Script: `benchmarks/implicit_bias.py`, run on 2026-12-22 in double precision with plain gradient descent
through `CStarNet`. Raw rows: `implicit_bias_runs.csv`. Three nodes at z = 0, 1, 2, μ = 0.1.
The statements checked are explained in the documentation (Concepts, "What the coupling does to the
solution").

| Statement | Setting | Result |
|---|---|---|
| Coupled and separate nets have the same optimum when it is unique | 40 samples, 10 features; coupling 0.7 and 0.95, and 0.7 with λ = 1 | largest difference from separate least squares 8 × 10⁻¹¹ |
| With weight decay the coupling is a penalty | same data, weight decay 5 | differs from the penalised solution by at most 3 × 10⁻¹⁵, from separate ridge regression by 0.12 (coupling 0.7) and 0.23 (0.95) |
| With more features than samples, gradient descent finds the interpolant with the least ‖δ‖² + μ‖δ‖²_H | 10 samples, 60 features, 5 draws; coupling 0.3, 0.7, 0.95 | largest difference from the closed form 7 × 10⁻¹³; from separate training 0.04 to 0.22 |
| Wide networks follow the kernel formula | one hidden layer of width 32 to 2048, 5 seeds | rms gap to kernel regression falls from 0.099 to 0.003 at coupling 0.7 (0.095 to 0.003 at coupling 0) |

![Implicit bias](implicit_bias.png)

**(a)** Distance of the solution to the separate and to the pooled solution, tasks of similarity 0.5.
**(b)** Test risk for tasks that share a fraction (the similarity) of their weight vector's variance.
**(c)** Gap between trained networks and kernel regression with kernel P_jk · NTK(x, x′).
Means over 20 draws (a, b) and 5 seeds (c, dots: single seeds). The coupling axis is spaced by
−log₁₀(1 − coupling).

**Reading.** The coupling moves the solution from separate towards pooled, and the best value depends on
how alike the tasks are: none for unrelated tasks, near 1 for almost identical ones. A coupling of 0.7 beat
separate training in 1, 17, 20 and 20 of 20 draws at similarity 0, 0.5, 0.9 and 1. The measure saturates:
at coupling 0.95 the solution is still far from the pooled one, which is reached only as the coupling
approaches 1 closely (0.99 to 0.999).

**Limits.** Squared loss and plain gradient descent. Adam, used in the image benchmarks, rescales every
coordinate, so there these results are a guide only.
