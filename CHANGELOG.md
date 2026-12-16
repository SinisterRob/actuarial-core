# Changelog

All notable changes to `actuarial-core` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.6] - 2026-12-16

### Fixed

- **`special`**: add Temme's (1979) `O(1)` uniform asymptotic expansion (`gamma_p_temme`, `gamma_q_temme`, `log_gamma_q_temme`) for `a >= 1e7`, eliminating premature 50,000-iteration series truncation (previously `gamma_p(1e10, 1e10)` returned `~0.19` instead of `~0.50`) while preserving continuity across `a = 1e7` and finite log-space upper tails.

### Verification

- Added AC18–AC19 regressions in `tests/core_audit.rs` (closing surviving `cargo mutants` boundaries in `distortions.rs` and huge-shape incomplete gamma), expanded the 256-bit MPFR suite to 536 checks, and verified `rk-audit` Core profile on `v0.2.6`.

## [0.2.5] - 2026-12-16

### Fixed

- **`layers`**: reject subnormal `sigma` values whose `1 / sigma` overflows in `LognormalLayerModel::try_new`; eliminate prefix-sum cancellation in `LognormalLayerSampler::simulated_layer` and intermediate `(n - k) * limit` overflow in `simulated_lev`.
- **`rng` & `copulas`**: guard `DeterministicRng::sample_gamma_ge1`, `DeterministicRng4::sample_gamma_ge1_x4`, and `copulas::sample_ln_gamma` against `shape < 1` / non-positive / non-finite shapes (eliminating `NaN` returns and infinite loops); avoid premature `u^(1/shape)` underflow in `sample_gamma`.
- **`fitting`**: validate observation finiteness, positivity, and `amount >= left_truncation` in `severity_log_likelihood`, compensate log-likelihood and Anderson–Darling sums, and use `(-u_rev).ln_1p()` in `compute_gof`.
- **`special`**: lower the `ln_gamma_ratio` Stirling switch from `a = 1000` to `a = 32` with the `z^-7` term, eliminating 100× cancellation near `a = 1000` and passing `cargo +nightly miri test --lib` (31/31).

### Verification

- Expanded `tests/core_audit.rs` to 19 adversarial regressions (`100 / 100` locked tests), `verification/` to 530 256-bit MPFR checks, and verified `cargo +nightly miri test --locked --lib` (`31 / 31` passed).

## [0.2.4] - 2026-12-16

### Fixed

- **`capital_allocation`**: use compensated, overflow-safe means and conditional tail expectations in `myers_read_allocation` and `myers_read_from_default_ratio`, validate output finiteness, scale the piecewise-linear default-ratio scan, and use `s_max.next_down()` so tiny positive scales never turn negative.
- **`special`**: delegate `regularized_upper_gamma` to `gamma_q` (fixing large-`df` truncation in `chi_square_survival` and small-shape cancellation), reject `x < 0` in `gamma_p`, and enforce finite positive shape parameters in `gamma_p`, `gamma_q`, `log_gamma_q`, and `regularized_incomplete_beta`.
- **`aggregate_loss`**: validate `step`, `pmf`, `cdf`, `total_mass`, and `aliasing_error_estimate` in `lattice_*` helpers and `check_tail_coverage` so `NaN` values cannot bypass tail-coverage guards; compensate `tvar_with_tolerance` and `stop_loss_premium_with_tolerance`.
- **`distribution`**: scale-normalize and compensate `crps_empirical` (preventing `inf - inf` from clamping to `0.0` on extreme spreads) and reject non-finite `interval_score` outputs.
- **`quadrature`**: remove the `mid.abs().max(1.0)` floor in `integrate_panels` for scale-invariant bisection on tiny intervals, validate `abs_tol` and breakpoints, avoid `b - a` overflow in `gk15_panel`, and verify finite compensated totals.
- **`distortions`**: evaluate `Distortion::DualMoment` via `-(beta * (-s).ln_1p()).exp_m1()` to preserve tiny tail probabilities, and compute `spectral_risk_measure` via `checked_weighted_mean`.
- **`severity`**: avoid `cv * cv` overflow in `lognormal_from_mean_cv` and `inf * 0.0` `NaN` in `Gamma::limited_expected_value`.
- **`frequency`**: eliminate cancellation and `mu^2` overflow in `ZeroModifiedFrequency::variance` using `c * var_base + c * (1 - c) * mu^2` and a 6-term Bernoulli expansion for `ZTP` at `lambda < 0.25`.
- **`correlation`**: use centered, scale-normalized compensated dot products in `correlation_matrix` (matching `scaled_pearson`), propagate `NaN` in Spearman mode, and scale Frobenius norms in `nearest_correlation_matrix` to prevent overflow.
- **`optimize` & `linalg`**: avoid `b - a` overflow in `brent_minimize`, use scale-relative simplex convergence in `nelder_mead`, and reject non-finite elimination multipliers in `solve_general`.

### Verification

- Added `tests/core_audit.rs` (16 adversarial regressions), extended `tests/invariants.rs`, and expanded the 256-bit MPFR differential suite in `verification/` to 514 checks.
- Refreshed dev-dependency `serde_json` in `Cargo.lock` to resolve RUSTSEC-2026-0649/0650/0659.

## [0.2.3] - 2026-12-15

### Performance

- Avoid redundant validation passes over portfolio lines while preserving nonfinite-input rejection.

### Verification

- Add a standalone 256-bit MPFR differential suite and cross-module invariant tests.
- Exercise 64-dimensional dependence, seeded severity round trips, extreme aggregate-loss scales, and portable reference probabilities on each CI platform.

### Fixed

- Preserve small severity probabilities and improve Gamma and mixed-exponential quantiles in both tails.
- Stabilize Gumbel upper-tail dependence near independence and exponential fitting at extreme scales.
- Use a shared compensated mean for empirical distributions and Euler allocations. Full-interval RVaR and zero-threshold TVaR now return zero capital even with signed cancellation.
- Preserve small line contributions when aggregating opposing exposures. Reject nonfinite Euler results and retry overflowing sums with power-of-two scaling.
- Stabilize dispersion and correlation for large offsets, and compensate aggregate loss moments without renormalizing truncated distributions.

## [0.2.2] - 2026-12-15

### Fixed

- Reduce floating-point drift in Euler RVaR, TVaR and standard deviation allocations by compensating weighted sums, variances and covariances.

## [0.2.1] - 2026-12-04

### Fixed (adversarial hardening pass)

- **`frequency`**: replaced unbounded `O(k)` loop in `frequency_cdf` with exact
  `O(1)` regularized incomplete gamma / beta closed forms; exploited Binomial
  symmetry (`1 - q`) in `sample_frequency` to eliminate hang for large `m` with
  `q -> 1`; fixed `ZeroModifiedFrequency` `1 - p0` cancellation via
  `-ln_pgf_real(0.0).exp_m1()` and unbounded tail sampling via exact CDF
  bisection; checked `u64` conversion bounds.
- **`special` & `distortions`**: added `+inf` guards in `gamma_q`/`log_gamma_q`;
  added Stirling-safe `log_student_t_pdf` and log-space `Wang`/`WangT`
  derivatives; fixed `NaN` propagation in `Distortion::eval`/`eval_slice` and
  overflow error reporting in `esscher_weights`.
- **`severity` & `layers`**: added log-space `ln_pdf` and `ln_survival`,
  overflow-safe `Weibull`/`Loglogistic` PDF/LEV/excess, quantile-anchored
  `layer_expected_loss`, scale-relative `quantile` bisection, and
  `#[serde(try_from)]` validation on `LognormalLayerModel`.
- **`optimize` & `fitting`**: sanitized `-NaN`/non-finite vertices in
  `nelder_mead`; fixed narrow-interval tolerance in `brent_minimize` and huge
  bracket overflow in `brent_root`; switched `severity_log_likelihood` to log
  space; scale-normalized Gamma MLE initialization; rejected sentinel penalty
  convergence and propagated validation errors in `rank_severity_candidates`.

## [0.2.0] - 2026-12-04

### Added

- `frequency`: exact `frequency_pmf`, `frequency_cdf`, `sample_frequency`,
  `fit_poisson`, `fit_negative_binomial_mom` for Panjer `(a, b, 0)` counts, plus
  `ZeroModifiedFrequency` for zero-modified and zero-truncated `(a, b, 1)` counts.
- `distortions`: canonical concave distortion functions (`Ccoc`,
  `ProportionalHazard`, `Wang`, `WangT`, `DualMoment`, `Tvar` with `eval`,
  `derivative`, `eval_slice`), Esscher exponential tilting (`esscher_weights`),
  and exact empirical Choquet `spectral_risk_measure`.
- `severity`: added `Gamma`, `Weibull`, and `Loglogistic` (Fisk) families with
  closed-form LEV/excess ratios, plus `quantile(p)` and `sample(&mut DeterministicRng)`
  across all 9 severity families.
- `optimize`: Brent (1973) 1D root finder (`brent_root`), 1D minimizer
  (`brent_minimize`), and derivative-free Nelder–Mead simplex minimizer (`nelder_mead`).
- `fitting`: left-truncated / right-censored parametric severity MLE
  (`fit_severity_mle`, `severity_log_likelihood`, `rank_severity_candidates`)
  with KS, Anderson–Darling, AIC, and BIC goodness-of-fit diagnostics.

## [0.1.0] - 2026-12-04

Initial extraction of shared pure-Rust numerical primitives and actuarial risk
building blocks from the P&C actuarial kernel family.

### Added

- `error` (`CoreError`, `Result`) and `validate` (ingress slice validators).
- `linalg`: Householder QR (column-norm rank test, L2 ridge augmentation, reusable
  `QrWorkspace`), Cholesky, Jacobi symmetric eigensolver, SPD inverse, dense LU
  solver, and quadratic forms.
- `quadrature`: globally adaptive 15-point Gauss–Kronrod (G7–K15) quadrature
  with geometric endpoint and anchor grading.
- `special`: Cody `erfc`, normal CDF/PDF/inv-CDF, `log_normal_survival`,
  Student-*t* CDF (log-space tail) and PDF, `ln_gamma` (with small-`z` zeta
  series), `gamma_p`, `gamma_q`, `log_gamma_q`, `digamma`,
  `regularized_incomplete_beta`, and scale-normalized Pearson/Spearman.
- `rng`: deterministic Xoshiro256\*\* (`DeterministicRng`) and 4-wide SoA
  Xoshiro256++ (`DeterministicRng4`) with 256-strip Ziggurat normal,
  Marsaglia–Tsang Gamma, and Hörmann PTRD Poisson samplers.
- `correlation`: validation, Kendall/Spearman conversions, rank-match
  reordering, and Higham (2002) nearest-correlation repair.
- `copulas`: Student-*t*, Clayton, Gumbel, and nested `GumbelHac` copulas with
  `#[serde(try_from)]` validation and `MAX_COPULA_SAMPLES` bounds.
- `distribution`: `EmpiricalDistribution`, least-quantile VaR, tie-symmetric
  coherent TVaR, RVaR, CRPS/PIT, and Winkler interval score.
- `capital_allocation`: Tasche (2008) Euler TVaR / RVaR / scale-normalized SD
  allocations, `tvar_scenario_weights`, and Myers & Read (2001) default-put
  allocation.
- `severity` & `layers`: parametric `SeverityDistribution` (Lognormal, Pareto,
  Single-Parameter Pareto, Exponential, Mixed Exponential, GPD), exact LEV and
  excess ratios, `LayerSpec`, `LognormalLayerModel`, and `LognormalLayerSampler`.
- `aggregate_loss`: Panjer `(a, b, 0)` recursion with scaling-and-squaring,
  Robertson (1992) tilted radix-2 FFT, rounding and mean-preserving
  discretization with `MAX_AGGREGATE_GRID_SIZE` bounds.
