<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SinisterRob/actuarial-core/main/assets/banner.png" />
  <img src="https://raw.githubusercontent.com/SinisterRob/actuarial-core/main/assets/banner-light.png" alt="" width="100%" />
</picture>

# actuarial-core — Shared Numerical & Risk Primitives for Actuarial Kernels

`actuarial-core` provides shared numerical primitives for P&C libraries, including [pricing-kernels](https://github.com/SinisterRob/pricing-kernels) and [reserving-kernels](https://github.com/SinisterRob/reserving-kernels).

It has `serde` as its only runtime dependency, forbids `unsafe` code (`#![forbid(unsafe_code)]`), and carries no external BLAS, LAPACK, or FFTW dependencies—so identical numerical routines run natively, in WebAssembly (`wasm32`), and inside Excel XLL bindings.

## Modules

| Module | Scope |
| --- | --- |
| `linalg` | Householder QR (column-norm rank test, L2 ridge, reusable workspace), Cholesky, Jacobi eigensolver, SPD inverse, quadratic forms |
| `quadrature` | Globally adaptive 15-point Gauss–Kronrod (G7–K15) quadrature with geometric endpoint and anchor grading |
| `special` | Cody `erfc`, normal CDF/PDF/inv-CDF, Student-*t* CDF/PDF, `ln_gamma`, incomplete gamma `P`/`Q`, `digamma`, incomplete beta, scale-normalized Pearson/Spearman |
| `rng` | Deterministic Xoshiro256\*\* (scalar + 4-wide SoA) PRNG with 256-strip Ziggurat normal, Marsaglia–Tsang Gamma, and Hörmann PTRD Poisson |
| `correlation` | Correlation validation, Higham (2002) nearest-correlation repair, Kendall/Spearman conversions, rank-match reordering |
| `copulas` | Multivariate Student-*t*, Clayton, Gumbel, and nested Gumbel HAC copulas |
| `distribution` | `EmpiricalDistribution`, least-quantile VaR, tie-symmetric coherent TVaR, RVaR, empirical risk summaries, CRPS/PIT |
| `distortions` | Concave distortions (`Ccoc`, `ProportionalHazard`, `Wang`, `WangT`, `DualMoment`, `Tvar`), `esscher_weights`, empirical Choquet `spectral_risk_measure` |
| `capital_allocation` | Tasche (2008) Euler TVaR / RVaR / SD allocations, scenario tail weights, Myers & Read (2001) default-put allocation |
| `frequency` | Panjer `(a, b, 0)` PMF/CDF/sampling/fitting and zero-modified / zero-truncated `(a, b, 1)` claim-count models |
| `severity` & `layers` | 9 parametric `SeverityDistribution` families (Lognormal, Pareto, Single-Parameter Pareto, Exponential, Mixed Exponential, GPD, Gamma, Weibull, Loglogistic) with exact LEV/excess ratios, `quantile`, `sample`, `LayerSpec`, lognormal layer models |
| `fitting` & `optimize` | Left-truncated / right-censored severity MLE with KS/AD/AIC/BIC diagnostics, Brent root/minimization, and Nelder–Mead simplex |
| `aggregate_loss` | Panjer `(a, b, 0)` recursion with scaling-and-squaring, Robertson (1992) tilted radix-2 FFT, rounding & mean-preserving discretization |

## Quick Example

```rust
use actuarial_core::prelude::*;

let line_a = [100.0, 120.0, 150.0, 320.0];
let line_b = [80.0, 110.0, 140.0, 260.0];
let euler = euler_tvar_allocation(&[&line_a, &line_b], 0.75)?;
let sum_alloc: f64 = euler.allocated_total.iter().sum();
assert!((sum_alloc - euler.portfolio_risk_measure).abs() < 1e-12);
# Ok::<(), CoreError>(())
```

## License

Dual-licensed under MIT or Apache-2.0, at your option.
