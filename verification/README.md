# High-precision verification

This standalone crate compares the local actuarial-core source with deterministic
256-bit MPFR calculations. The oracle and its dependencies are excluded from the
published library. From the repository root, run

```sh
cargo run --release --locked --manifest-path verification/Cargo.toml > results.json
cargo test --locked --test invariants
```

The default build compiles GMP and MPFR. Add `--features system` if compatible
GMP and MPFR development libraries are installed. An oracle run writes a JSON
array to stdout and exits unsuccessfully on any budget violation. Each row
identifies its method, input case, observed and reference values, ULP distance
and budget. A nonfinite result fails the check.

## Reference calculations

The oracle uses the exact binary64 inputs promoted to 256 bits. It evaluates
closed forms for severity probabilities, layer integrals, the exponential MLE,
Esscher weights and Gumbel tail dependence. It uses the complementary error
function for Gaussian probabilities, a forward recurrence for Poisson masses
and cumulative probabilities, and a two-by-two determinant for the Cholesky
solve. The final reference is rounded once to binary64.

The fixed comparisons cover positive results and zero. Both signed zeros compare
equal. Exponent cases are powers of two, with negative exponents for small
severity arguments and positive exponents for Gumbel offsets of 2^(-i).
Poisson cases give the rate and integer count. Cholesky cases give the scale
exponent and solution component.

| Family | ULP budget |
| --- | ---: |
| Closed forms, sample moments and small SPD solves | 8 |
| Numerical quadrature | 16 |
| Gaussian probabilities | 128 |
| Poisson mass and cumulative probability | 512 |

The wider budgets allow for numerical integration, special-function approximations
and the amplification of log-space rounding in small Poisson probabilities.
These are fixture-specific regression limits. They provide no universal error
bound. Compare the same inputs and budgets across revisions.
