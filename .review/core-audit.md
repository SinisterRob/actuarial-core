# Actuarial core source review · 2026-12-16

**Baseline** — `actuarial-core` 0.2.3 at `907cdcd` (`Point readers to the independently available actuarial libraries`). The locked baseline passed 80 tests across 10 binaries, 1 doctest, `cargo fmt`, `clippy --all-targets -D warnings`, `clippy --lib -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic`, MSRV `1.97.0`, `wasm32-unknown-unknown`, `rustdoc -D warnings`, and 452 256-bit MPFR differential checks in `verification/`. `cargo deny check` failed on dev-dependency `serde_json 1.0.154` (RUSTSEC-2026-0649, RUSTSEC-2026-0650, RUSTSEC-2026-0659; upgrade to `>= 1.0.157` tracked in backlog).

**Scope & runner** — Added an explicit `Kernel::Core` profile and zero-allocation `core-probe` (`severity_layer_sweep` over 10–200 contiguous mixed-exponential layers) in sibling `rk-audit` (`src/stages.rs`, `src/graph.rs`, `src/mir.rs`, `core-probe/`). Verified `core-probe` resolves strictly to `../actuarial-core` via canonical path check. Initial `rk-audit` inventory covered 34 of 44 tracked files (`477` rustdoc API entries; `0` Rust files outside compiler builds across `default`, `all`, `wasm`, `windows`; `33,605` SCIP occurrences and `6,791` MIR calls per build). The MIR screen flagged 145 panic candidates per configuration (predominantly slice/indexing bounds checks, zero `unwrap`/`expect`/`panic!` in library source, zero FFI entries). The [manual ledger](ledger.tsv) has no sign-offs.

**Downstream caller map** — Audited against all four sibling kernels:
- 4 callers: `special` (`pricing`, `reserving`, `reinsurance`, `esg`)
- 3 callers: `linalg` (`pricing`, `reserving`, `esg`), `aggregate_loss` (`pricing`, `reserving`, `reinsurance`)
- 2 callers: `distribution`, `capital_allocation`, `severity` (`pricing`, `reserving`)
- 1 caller: `quadrature` (`pricing` + internal `severity`/`layers`), `layers`, `copulas`, `correlation`, `rng` (`reserving`), `distortions` (`reinsurance`), `optimize` (`pricing` + internal `fitting`)

## Sprint 1: What changed and why (AC01–AC08)

On unmodified `907cdcd`, the [13 Sprint 1 audit tests](../tests/core_audit.rs) reproduced 11 immediate failures (and 2 additional edge-case tightening checks). All 94 tests and 502 256-bit MPFR checks (`max_ulp_new = 1`) now pass.

| ID | Callers | Reproducer or contract | Resolution |
| --- | --- | --- | --- |
| **AC01** | `pricing`, `reserving` | [Myers–Read](../src/capital_allocation.rs) used uncompensated `.sum()` and did not validate output finiteness. Large losses (`1e308`) overflowed `portfolio_liability` to `+inf` and returned `Ok(...)` filled with `NaN`/`inf`; signed cancellation (`[1e16, 1, -1e16, 3]`) dropped `1.0` (reporting `0.75` instead of `1.0`); `myers_read_from_default_ratio` turned `safe_assets` negative on tiny positive scales (`1e-20`) when `assets >= s_max`. | Use `mean` and `checked_weighted_mean` for liabilities and conditional tail expectations, validate finiteness of every output field, scale the downward piecewise-linear scan by `max(|S|)` with compensated sums, and use `s_max.next_down()` when `assets >= s_max`. |
| **AC02** | `pricing`, `reserving`, `reinsurance`, `esg` | [Special functions](../src/special.rs): `regularized_upper_gamma` (called by `chi_square_survival`) duplicated `gamma_q` with a fixed `MAX_ITER = 500` and no small-shape branch, truncating early for large `df` (`chi_square_survival(20_000, 20_000)`) and losing 0.3% accuracy at `a = 1e-12, x = 0.5`. `gamma_p(2.0, -1.0)` returned `0.0` instead of `NaN`, and `gamma_p`/`gamma_q`/`log_gamma_q`/`regularized_incomplete_beta` did not reject `+inf` shape parameters. | Delegate `regularized_upper_gamma` to `gamma_q`, reject `x < 0` in `gamma_p`, and enforce finite positive shape parameters across `gamma_p`, `gamma_q`, `log_gamma_q`, and `regularized_incomplete_beta`. |
| **AC03** | `pricing`, `reserving`, `reinsurance` | [Aggregate lattice helpers](../src/aggregate_loss.rs): `lattice_var_with_tolerance`, `lattice_tvar_with_tolerance`, and `lattice_stop_loss_with_tolerance` did not validate `step`, `pmf`, `cdf`, `total_mass`, or `aliasing_error_estimate`. `NaN` in `total_mass` or `aliasing_error_estimate` silently bypassed `check_tail_coverage`; `tvar_with_tolerance` and `stop_loss_premium_with_tolerance` used uncompensated sums without finiteness checks. | Add `validate_lattice_inputs` on all `lattice_*` entry points, reject non-finite or negative `total_mass` / `aliasing_error_estimate` inside `check_tail_coverage`, and use `Compensated` accumulation with `finite(...)` checks in `tvar_with_tolerance` and `stop_loss_premium_with_tolerance`. |
| **AC04** | `pricing`, `reserving` | [Empirical scoring](../src/distribution.rs): `crps_empirical(&[-1e308, 1e308], 0.0)` overflowed both terms to `+inf`, formed `inf - inf = NaN`, and `.max(0.0)` silently returned `Ok(0.0)` (exact answer `0.5e308`). `interval_score` returned `Ok(inf)` on overflowing widths/penalties. | Scale `crps_empirical` by `max(|x|, |observed|)` with compensated sums before rescaling and checking finiteness; check `finite(width + penalty)` in `interval_score`. |
| **AC05** | `pricing` + internal | [Quadrature](../src/quadrature.rs): `too_narrow` used `mid.abs().max(1.0)`, refusing to bisect panels narrower than `64 * eps ≈ 1.4e-14` and failing with `NonConvergence` on tiny intervals (`[0, 1e-18]`). `abs_tol` and `pts` were unvalidated (`NaN` `abs_tol` silently ignored, unsorted `pts` silently skipped), and `0.5 * (b - a)` could overflow on wide intervals. | Replace `mid.abs().max(1.0)` with `mid == worst.a \|\| mid == worst.b \|\| (worst.b - worst.a) <= 64 * eps * mid.abs()`, validate `abs_tol >= 0` and finite non-decreasing `pts`, compute `half = 0.5 * b - 0.5 * a`, and use compensated finite sums for `total`/`err`. |
| **AC06** | `reinsurance` | [Distortions](../src/distortions.rs): `Distortion::DualMoment::eval` computed `1.0 - (1.0 - s).powf(beta)`, returning `0.0` at `s = 1e-20, beta = 2.0` (exact `2e-20`). `spectral_risk_measure` used uncompensated summation. | Evaluate `DualMoment` via `-(beta * (-s).ln_1p()).exp_m1()`, and compute `spectral_risk_measure` via `checked_weighted_mean`. |
| **AC07** | `pricing`, `reserving` | [Severity](../src/severity.rs): `lognormal_from_mean_cv(1000.0, 1e200)` overflowed `cv * cv` and returned `Ok(Lognormal { mu: -inf, sigma: +inf })`. `Gamma::limited_expected_value(1.0)` for `shape = 1e200, scale = 1e200` formed `inf * 0.0 = NaN` instead of `1.0`. | Compute `ln_1p(cv^2) = 2 ln(cv) + ln_1p(1/cv^2)` for `cv > 1e100` and validate finiteness; guard `p1 == 0.0` and fall back to log-space `exp(ln shape + ln scale + ln p1)` when `shape * scale` overflows in Gamma LEV. |
| **AC08** | Public API | [Zero-modified frequency](../src/frequency.rs): `ZeroModifiedFrequency::variance` used `scale * (var + mu^2) - m^2`, cancelling to `0.0` for `ZTP(1e-16)` (exact `0.5e-16`), losing 728 ULP at `lambda = 2^-10`, and overflowing `mu^2` for `ZTP(1e160)` (exact `1e160`). | Rewrite as `c * var_base + c * (1 - c) * mu^2`, handle `lambda >= 710` directly, and use the 6-term Bernoulli expansion of `1 - lambda / (exp(lambda) - 1)` for `lambda < 0.25` (max 1 ULP vs 256-bit MPFR). |

## Sprint 2: What changed and why (AC09–AC12)

| ID | Callers | Reproducer or contract | Resolution |
| --- | --- | --- | --- |
| **AC09** | `reserving` | [Correlation matrix](../src/correlation.rs): `correlation_matrix` used naive column mean/SS (drifting under large offsets/cancellation vs `scaled_pearson`) and ignored `NaN` in Spearman mode (`average_ranks` sorted `NaN` to the end, returning `0.5` instead of `NaN`). | Precompute centered, scale-normalized unit vectors via `scaled_mean` + `Centered` with `Compensated` dot products, and propagate `NaN` in Spearman mode. |
| **AC10** | `reserving` | [Higham repair](../src/correlation.rs): `frobenius_norm` and `frobenius_diff` squared unscaled entries, overflowing to `+inf` on large matrices (`1e200`). | Scale both norms by `max_abs` before squaring. |
| **AC11** | `pricing` + internal | [Optimization](../src/optimize.rs): `brent_minimize` overflowed `b - a` on `[-1e308, 1e308]`, and `nelder_mead` used an absolute `max_span <= tol.sqrt()` check that could never converge when coordinates sit at `1e16`. | Use `0.5 * b - 0.5 * a` in `brent_minimize` and scale-relative `|a - b| / max(|a|, |b|, 1)` in `nelder_mead`. |
| **AC12** | `pricing`, `reserving`, `esg` | [Linear algebra](../src/linalg.rs): `solve_general` could misclassify an overflowing elimination multiplier as singular; `serde_json` dev-dep in `Cargo.lock` failed `cargo deny check`. | Reject non-finite `factor` with `NotFinite` in `solve_general`, add `solve_general` and `jacobi_eigen_symmetric` 256-bit MPFR checks, and refresh dev-dependency `serde_json` to `>= 1.0.157`. |

## Sprint 3: What changed and why (AC13–AC17)

| ID | Callers | Reproducer or contract | Resolution |
| --- | --- | --- | --- |
| **AC13** | `reserving` | [Lognormal layers](../src/layers.rs): `LognormalLayerModel::try_new(1000.0, 1e-315)` accepted subnormal `sigma` whose `inv_sigma` overflowed to `+inf`; `LognormalLayerSampler::simulated_layer` differenced `simulated_lev(top) - simulated_lev(att)`, cancelling `prefix_sums` on high thin layers; `simulated_lev` could overflow `(n - k) * limit` before dividing by `n`. | Validate `inv_sigma` and `pdf_scale` finiteness in `try_new`, evaluate `simulated_layer` directly over `[k_a..k_t)` and `[k_t..n)` with compensated sums, and scale `(n - k) * inv_n` before multiplying by `limit`. |
| **AC14** | `reserving` | [RNG gamma samplers](../src/rng.rs): public `sample_gamma_ge1(0.3)` and `sample_gamma_ge1_x4` returned `NaN` or looped on `shape < 1` / invalid shapes; `sample_gamma` underflowed `u.powf(1/shape)` for tiny shapes. | Guard `!(shape >= 1.0) \|\| !shape.is_finite()` by delegating to `sample_gamma`; fall back to log-space `exp(ln g + ln u / shape + ln scale)` when `u.powf(1/shape) == 0`. |
| **AC15** | Public API | [Severity fitting](../src/fitting.rs): `severity_log_likelihood` did not validate observations (`NaN` returned `Ok(-inf)`, `amount < left_truncation` returned finite bogus log-likelihood); `compute_gof` used `(1 - u_rev).ln()` and uncompensated sums. | Validate every observation in `severity_log_likelihood`, compensate log-likelihood and Anderson–Darling sums, and use `(-u_rev).ln_1p()`. |
| **AC16** | `reserving` | [Copula frailty](../src/copulas.rs): public `sample_ln_gamma` returned `NaN`/looped on `shape <= 0` or non-finite `shape`. | Return `f64::NAN` immediately when `!(shape > 0.0) \|\| !shape.is_finite()`. |
| **AC17** | all 4 kernels | [Special functions](../src/special.rs): `cargo +nightly miri test --lib` exposed ~2000× libm error amplification in `ln_gamma_ratio(999.999, 0.5)` from differencing `ln_gamma(a + b) - ln_gamma(a)` below `a = 1000`. | Lower the Stirling switch to `a >= 32` with the `z^-7` term (truncation `< 3e-17`); `cargo +nightly miri test --locked --lib` now passes **31 / 31** and all 16 `ln_gamma_ratio` MPFR checks pass. |

## Sprint 4: What changed and why (AC18–AC19)

| ID | Callers | Reproducer or contract | Resolution |
| --- | --- | --- | --- |
| **AC18** | all 4 kernels | [Incomplete gamma](../src/special.rs): for `a >= 1e7`, the 50,000-iteration cap in `gamma_p` / `gamma_q` truncated far before convergence (`gamma_p(1e10, 1e10)` returned `0.1915` instead of `0.50000133` — 62% error). | Switch to Temme's (1979) `O(1)` uniform asymptotic expansion (`gamma_p_temme`, `gamma_q_temme`, `log_gamma_q_temme`) for `a >= 1e7` with saddle-point log-tail cancellation; verified continuity across `a = 1e7` and 536/536 256-bit MPFR checks. |
| **AC19** | `reinsurance` | [Distortions](../src/distortions.rs): `cargo mutants` identified untested boundary mutations in `Distortion::validate`, `Ccoc::eval`, `Tvar::derivative`, and `eval_slice`. | Added exact boundary and formula assertions in `tests/core_audit.rs` (`ac19_distortion_validation_ccoc_and_derivative_boundaries`). |

## Verification & downstream isolation

- **Unit & regression tests**: `94 passed, 0 failed` (`80` baseline + `13` in `tests/core_audit.rs` + `1` new invariant test in `tests/invariants.rs`).
- **256-bit MPFR oracle (`verification/`)**: `502 / 502` checks passed (`+50` new checks covering `DualMoment`, `ZTP::variance`, `crps_empirical`, `myers_read_allocation`, `lognormal_from_mean_cv`, and tiny-interval `quadrature`; max ULP across all 50 new checks = `1`).
- **Downstream isolated checkouts** (patched via `[patch.crates-io]` to local `actuarial-core`, confirmed via `cargo tree -p actuarial-core`):
  - `reserving-kernels` (`main`): **100% passed** (all nextest targets + 7/7 doctests).
  - `pricing-kernels`: **284 / 285 passed**, 12/12 doctests passed. The single failure, `pricing_workflows::tower_propagates_individual_tail_integration_errors`, intentionally relied on core's pre-AC05 `mid.abs().max(1.0)` quadrature failure on `Gamma(100, 1e-20)` over `[1e-17, 2e-17]` to force `NonConvergence`; with AC05 fixed, quadrature now converges to the true subnormal value `5.357923326e-314`. Update that test's trigger in `pricing-kernels` when bumping its core dependency.
- **Performance & allocations**:
  - `rk-audit` `core-probe` (`severity_layer_sweep`, `n = 10..200`): **0 heap allocation blocks**, scaling exponent `~0.62–0.71` (budget `<= 1.35`).
  - `benches/euler.rs`: baseline and post-fix medians recorded in `rk-audit` evidence.
- **Skipped / unresolved checks**:
  - `cargo deny check`: fails on dev-dependency `serde_json 1.0.154` (3 advisories; no runtime dependency affected).
  - `rk-audit mir`: 145 panic candidates per config (slice bounds checks in optimized MIR) remain unreviewed in the manual ledger; Stage 1 MIR gate is not yet closed.
  - `cargo +nightly miri` and `cargo mutants`: not run in Sprint 1 (scheduled for Sprint 2).

## Repeat the checks

```sh
cargo fmt --all -- --check
cargo nextest run --locked
cargo test --locked --doc
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --lib -- -D warnings -D clippy::unwrap_used -D clippy::expect_used -D clippy::panic
cargo +1.97.0 check --locked --all-targets
cargo check --locked --target wasm32-unknown-unknown --lib
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
cargo package --locked --allow-dirty --no-verify
cargo run --release --locked --features system --manifest-path verification/Cargo.toml > /dev/null
```

With the sibling `rk-audit` runner (dedicated state directory under `target/rk-audit/core`):

```sh
audit_core() {
    ../rk-audit/target/debug/rk-audit --root "$PWD" --state "$PWD/target/rk-audit/core" "$@"
}
audit_core status
for check in msrv stable api bench allocations; do audit_core run 0 "$check" || exit 1; done
audit_core gate 0
audit_core run 2 properties
audit_core run 10 wasm
audit_core run 10 windows
audit_core run 11 allocations
audit_core run 11 scaling
audit_core report
```

## Ranked backlog (Next concrete priority: Sprint 2)

1. **`linalg.rs` numerical conditioning & accuracy (3 downstream callers)**: Audit `cholesky_lower`, `solve_general`, `invert_spd`, `jacobi_eigen_symmetric`, and `qr_factorize_a_cm_in_place` for compensated dot products, large/small scale overflow in `jacobi_eigen_symmetric` and `solve_general`, and ill-conditioned regression tests against 256-bit MPFR.
2. **`correlation.rs` & `copulas.rs` extreme-scale & convergence hardening (1 downstream caller)**: Audit `correlation_matrix` naive mean/variance fast path on large offsets (`1e12 + [0, 1, 2]`), Higham `frobenius_norm` scaling, `student_t_tail_dependence` at `nu = 1e308`, and `GumbelHac` / `sample_log_positive_stable` extreme parameters.
3. **`optimize.rs` & `fitting.rs` scale-relative convergence & GOF stability (1 downstream caller + internal)**: Audit `nelder_mead` absolute `max_span <= tol.sqrt()` criterion on extreme scales, `brent_minimize` large-bracket `b - a` overflow, and `compute_gof` Anderson–Darling precision.
4. **Dev-dependency advisory & mutation/Miri assurance**: Refresh `serde_json` dev-dependency in `Cargo.lock` to `>= 1.0.157` so `cargo deny check` passes cleanly, and run targeted `cargo mutants` + `cargo +nightly miri` on core primitives.
