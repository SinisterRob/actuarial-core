//! Shared correlation utilities for the capital-modelling dependence layer.
//!
//! This module is the shared leaf dependency of [`crate::copulas`] and
//! downstream multi-line dependence models. It provides:
//!
//! * [`CorrelationType`] target semantics and their conversion to a latent
//!   (Gaussian / elliptical) correlation matrix.
//! * Pearson, tie-adjusted Spearman, and correlation-matrix helpers.
//! * A single (crate-internal) rank-matching reorder helper used by both
//!   Iman–Conover and copula reordering, with one tie-handling policy: both
//!   sorts are total and deterministic (ties ordered by original index), and
//!   runs of equal *values* are additionally shuffled with the caller's seeded
//!   RNG only when the caller exposes source indices (Iman–Conover
//!   permutations). Copula reordering returns values only, for which the
//!   within-tie order is provably irrelevant, so it uses no RNG.
//! * Higham (2002) nearest-correlation-matrix repair via alternating
//!   projections with Dykstra's correction ([`nearest_correlation_matrix`]),
//!   and the explicit [`CorrelationRepair`] policy shared by every sampler that
//!   consumes a target correlation matrix.
//!
//! Reference: N. J. Higham, *"Computing the nearest correlation matrix — a
//! problem from finance"*, IMA Journal of Numerical Analysis 22 (2002),
//! pp. 329–343 (Algorithm 3.3).

use std::f64::consts::PI;

use crate::error::CoreError;
use crate::linalg::{cholesky_lower, jacobi_eigen_symmetric};
use crate::numerics::{Centered, Compensated, scaled_mean};
use crate::rng::DeterministicRng;

/// Semantic interpretation of a supplied target correlation matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum CorrelationType {
    /// Target matrix is directly the Pearson correlation of latent Gaussian
    /// van der Waerden reference scores (Mildenhall 2006, §3) or the latent
    /// elliptical correlation `Σ` of a Student-$t$ copula.
    #[default]
    LatentGaussian,
    /// Target matrix specifies Spearman rank correlations `ρ_S`, converted via
    /// the **Gaussian-copula** relation `ρ = 2 · sin(π · ρ_S / 6)`.
    ///
    /// This map is exact only for the Gaussian copula (Iman–Conover); it is
    /// rejected by the Student-$t$ copula sampler, whose Spearman–`ρ` relation
    /// depends on `ν`.
    SpearmanTarget,
    /// Target matrix specifies Kendall's tau `τ`, converted via
    /// `ρ = sin(π · τ / 2)` — exact for every elliptical copula (Gaussian and
    /// Student-$t$ alike; Lindskog, McNeil & Schmock 2003).
    KendallTarget,
}

// ===========================================================================
// Pearson / Spearman Helpers
// ===========================================================================

// The single implementation lives in `crate::special` (shared with the Mack
// diagnostics); re-exported here to keep the public `capital` paths.
pub use crate::special::{average_ranks, scaled_pearson};
pub use crate::special::{pearson_correlation, spearman_correlation};

/// Row-major `K × K` Pearson (or Spearman when `spearman`) correlation matrix of `columns`.
pub fn correlation_matrix(columns: &[Vec<f64>], spearman: bool) -> Vec<f64> {
    let k = columns.len();
    let mut out = vec![0.0; k * k];
    let mut valid = vec![true; k];
    let ranked: Vec<Vec<f64>> = if spearman {
        columns
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if c.len() < 2 || c.iter().any(|v| v.is_nan()) {
                    valid[i] = false;
                    Vec::new()
                } else {
                    average_ranks(c)
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let slice_at = |idx: usize| -> &[f64] {
        if spearman {
            &ranked[idx]
        } else {
            &columns[idx]
        }
    };

    // Precompute centered, scale-normalized unit vectors and their norms once so every
    // pair is a compensated dot product that matches `scaled_pearson` even under large
    // offsets, signed cancellation, or extreme scales.
    let mut unit_cols: Vec<Vec<f64>> = vec![Vec::new(); k];
    let mut inv_norms = vec![f64::NAN; k];
    for i in 0..k {
        if !valid[i] {
            continue;
        }
        let col = slice_at(i);
        if col.len() < 2 {
            continue;
        }
        let Ok(m) = scaled_mean(col) else {
            continue;
        };
        let center = Centered::new(col, m);
        if center.scale == 0.0 || !center.scale.is_finite() {
            continue;
        }
        let mut norm_sq = Compensated::new();
        let mut u = Vec::with_capacity(col.len());
        for &v in col {
            let d = center.unit(v);
            norm_sq.add(d * d);
            u.push(d);
        }
        let n2 = norm_sq.value();
        if n2 > 0.0 && n2.is_finite() {
            unit_cols[i] = u;
            inv_norms[i] = 1.0 / n2.sqrt();
        }
    }

    for i in 0..k {
        out[i * k + i] = 1.0;
        let ni = inv_norms[i];
        let ui = &unit_cols[i];
        for j in (i + 1)..k {
            let nj = inv_norms[j];
            let uj = &unit_cols[j];
            let r = if ni.is_finite() && nj.is_finite() && ui.len() == uj.len() {
                let mut dot = Compensated::new();
                for (&a, &b) in ui.iter().zip(uj.iter()) {
                    dot.add(a * b);
                }
                (dot.value() * ni * nj).clamp(-1.0, 1.0)
            } else {
                f64::NAN
            };
            out[i * k + j] = r;
            out[j * k + i] = r;
        }
    }
    out
}

/// Validate a row-major `k × k` target matrix (unit diagonal, symmetric,
/// entries in `[-1, 1]`) and convert it to a latent correlation matrix
/// according to `corr_type`.
pub fn validate_and_convert_correlation_matrix(
    target_corr: &[f64],
    k: usize,
    corr_type: CorrelationType,
) -> Result<Vec<f64>, CoreError> {
    if target_corr.len() != k * k {
        return Err(CoreError::ShapeMismatch);
    }
    let mut s = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let v = target_corr[i * k + j];
            if !v.is_finite() {
                return Err(CoreError::NotFinite);
            }
            if i == j {
                if (v - 1.0).abs() > 1e-10 {
                    return Err(CoreError::InvalidParameter(
                        "correlation matrix diagonal entries must equal 1.0",
                    ));
                }
                s[i * k + j] = 1.0;
            } else {
                let sym = target_corr[j * k + i];
                if (v - sym).abs() > 1e-10 {
                    return Err(CoreError::InvalidParameter(
                        "correlation matrix must be symmetric",
                    ));
                }
                if !(-1.0..=1.0).contains(&v) {
                    return Err(CoreError::InvalidParameter(
                        "correlation matrix entries must lie in [-1, 1]",
                    ));
                }
                s[i * k + j] = match corr_type {
                    CorrelationType::LatentGaussian => v,
                    CorrelationType::SpearmanTarget => 2.0 * (PI * v / 6.0).sin(),
                    CorrelationType::KendallTarget => (PI * v / 2.0).sin(),
                };
            }
        }
    }
    Ok(s)
}

// ===========================================================================
// Rank-Matching Reorder (shared by Iman–Conover and copula reordering)
// ===========================================================================

/// Reorder `values` so that their ranks match the ranks of `scores`.
///
/// Returns `(perm, reordered)` with `reordered[row] = values[perm[row]]`, where
/// the `r`-th smallest score position receives the `r`-th smallest value.
///
/// **Tie policy (single policy for the whole crate):**
///
/// * Both sorts are total and deterministic: ties are ordered by
///   `(value.total_cmp, original index)`, so results never depend on the
///   sort algorithm or platform.
/// * When `tie_rng` is `Some`, each run of *equal values* is additionally
///   shuffled with that seeded RNG (Fisher–Yates). This only changes *which
///   source index* fills a tied slot, never the reordered values themselves,
///   so it matters only when callers consume `perm` (Iman–Conover returns
///   whole-scenario permutations; copula reordering returns values only and
///   therefore passes `None`).
pub fn rank_match_reorder(
    values: &[f64],
    scores: &[f64],
    tie_rng: Option<&mut DeterministicRng>,
) -> (Vec<usize>, Vec<f64>) {
    let n = values.len().min(scores.len());
    let mut score_order: Vec<usize> = (0..n).collect();
    score_order.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
    let mut value_order: Vec<usize> = (0..n).collect();
    value_order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));

    if let Some(rng) = tie_rng {
        let mut tie_start = 0usize;
        while tie_start < n {
            let v0 = values[value_order[tie_start]];
            let mut tie_end = tie_start + 1;
            while tie_end < n && values[value_order[tie_end]] == v0 {
                tie_end += 1;
            }
            if tie_end - tie_start > 1 {
                for m in (tie_start + 1..tie_end).rev() {
                    let swap_idx = tie_start + rng.next_index(m - tie_start + 1);
                    value_order.swap(m, swap_idx);
                }
            }
            tie_start = tie_end;
        }
    }

    let mut perm = vec![0usize; n];
    let mut reordered = vec![0.0; n];
    for rank in 0..n {
        let dst = score_order[rank];
        let src = value_order[rank];
        perm[dst] = src;
        reordered[dst] = values[src];
    }
    (perm, reordered)
}

// ===========================================================================
// Higham (2002) Nearest Correlation Matrix
// ===========================================================================

/// Tunables for Higham (2002) alternating-projections nearest-correlation repair.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HighamOptions {
    /// Relative Frobenius convergence tolerance on successive iterates and on
    /// the gap between the PSD and unit-diagonal projections (default `1e-10`).
    pub tolerance: f64,
    /// Maximum number of alternating-projection iterations (default `10_000`).
    pub max_iterations: usize,
    /// Eigenvalue floor `δ >= 0` of the PSD projection `{X : λ_min(X) >= δ}`
    /// (default `1e-8`). `δ > 0` keeps the repaired matrix strictly positive
    /// definite so it admits a Cholesky factor; `δ = 0` is Higham's original
    /// positive-semidefinite projection. Repairs that feed a sampler (copulas,
    /// Iman–Conover) use `max(δ, SAMPLING_MIN_EIGENVALUE)` because a singular
    /// matrix has no Cholesky factor.
    pub min_eigenvalue: f64,
}

impl Default for HighamOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-10,
            max_iterations: 10_000,
            min_eigenvalue: 1e-8,
        }
    }
}

/// Output of [`nearest_correlation_matrix`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NearestCorrelationResult {
    /// Repaired row-major `dim × dim` correlation matrix (unit diagonal, symmetric).
    pub matrix: Vec<f64>,
    /// Frobenius distance `‖repaired − input‖_F` (the repair magnitude).
    pub frobenius_distance: f64,
    /// Number of alternating-projection iterations performed.
    pub iterations: usize,
}

/// Explicit policy for a target correlation matrix that is not positive definite.
#[derive(Debug, Clone, Copy, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum CorrelationRepair {
    /// Reject non-positive-definite targets with
    /// [`CoreError::InvalidParameter`] (default for every sampler).
    #[default]
    Reject,
    /// Repair via Higham (2002) nearest correlation matrix and report the
    /// Frobenius repair distance in the sampler output.
    Higham(HighamOptions),
}

fn frobenius_diff(a: &[f64], b: &[f64]) -> f64 {
    let scale = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (0.5 * x - 0.5 * y).abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (0.5 * x - 0.5 * y) / scale;
            d * d
        })
        .sum();
    2.0 * scale * sum_sq.sqrt()
}

fn frobenius_norm(a: &[f64]) -> f64 {
    let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let sum_sq: f64 = a
        .iter()
        .map(|&x| {
            let s = x / scale;
            s * s
        })
        .sum();
    scale * sum_sq.sqrt()
}

/// Project symmetric `r` onto `{X : λ_min(X) >= floor}` by eigenvalue clipping.
fn project_psd(r: &[f64], dim: usize, floor: f64) -> Result<Vec<f64>, CoreError> {
    let (eigvals, q) = jacobi_eigen_symmetric(r, dim)?;
    let clipped: Vec<f64> = eigvals.iter().map(|&v| v.max(floor)).collect();
    let mut x = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut sum = 0.0;
            for k in 0..dim {
                sum += q[i * dim + k] * clipped[k] * q[j * dim + k];
            }
            x[i * dim + j] = sum;
            x[j * dim + i] = sum;
        }
    }
    Ok(x)
}

/// Compute the nearest correlation matrix (unweighted Frobenius norm) to the
/// symmetric `dim × dim` matrix `corr` via Higham's (2002, Algorithm 3.3)
/// alternating projections with Dykstra's correction:
///
/// `R_k = Y_{k-1} − ΔS_{k-1}`, `X_k = P_S(R_k)`, `ΔS_k = X_k − R_k`,
/// `Y_k = P_U(X_k)`,
///
/// where `P_S` clips eigenvalues at `options.min_eigenvalue` and `P_U` resets
/// the diagonal to one. Fully deterministic (cyclic Jacobi eigensolver, fixed
/// iteration order). Returns [`CoreError::InvalidParameter`] when the
/// iteration does not reach `options.tolerance` within
/// `options.max_iterations`.
pub fn nearest_correlation_matrix(
    corr: &[f64],
    dim: usize,
    options: &HighamOptions,
) -> Result<NearestCorrelationResult, CoreError> {
    if dim == 0 || dim.checked_mul(dim) != Some(corr.len()) {
        return Err(CoreError::ShapeMismatch);
    }
    if corr.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    if !options.tolerance.is_finite()
        || !(options.tolerance > 0.0)
        || !options.min_eigenvalue.is_finite()
        || options.min_eigenvalue < 0.0
        || options.min_eigenvalue >= 1.0
        || options.max_iterations == 0
    {
        return Err(CoreError::InvalidParameter(
            "Higham options require tolerance > 0, max_iterations >= 1 and min_eigenvalue in [0, 1)",
        ));
    }

    // Symmetrize the input once; the target A of the projection problem.
    let mut a = vec![0.0; dim * dim];
    for i in 0..dim {
        a[i * dim + i] = corr[i * dim + i];
        for j in (i + 1)..dim {
            let s = f64::midpoint(corr[i * dim + j], corr[j * dim + i]);
            a[i * dim + j] = s;
            a[j * dim + i] = s;
        }
    }

    let mut y = a.clone();
    let mut x_prev = a.clone();
    let mut delta_s = vec![0.0; dim * dim];
    let mut r = vec![0.0; dim * dim];
    for iter in 1..=options.max_iterations {
        for ((ri, &yi), &di) in r.iter_mut().zip(y.iter()).zip(delta_s.iter()) {
            *ri = yi - di;
        }
        let x = project_psd(&r, dim, options.min_eigenvalue)?;
        for ((di, &xi), &ri) in delta_s.iter_mut().zip(x.iter()).zip(r.iter()) {
            *di = xi - ri;
        }
        let y_prev = std::mem::replace(&mut y, x.clone());
        for i in 0..dim {
            y[i * dim + i] = 1.0;
        }

        let norm_x = frobenius_norm(&x).max(f64::MIN_POSITIVE);
        let norm_y = frobenius_norm(&y).max(f64::MIN_POSITIVE);
        let rel_x = frobenius_diff(&x, &x_prev) / norm_x;
        let rel_y = frobenius_diff(&y, &y_prev) / norm_y;
        let rel_xy = frobenius_diff(&y, &x) / norm_y;
        x_prev = x;
        if rel_x.max(rel_y).max(rel_xy) <= options.tolerance {
            // Enforce exact symmetry and clamp to [-1, 1].
            for i in 0..dim {
                for j in (i + 1)..dim {
                    let v = f64::midpoint(y[i * dim + j], y[j * dim + i]).clamp(-1.0, 1.0);
                    y[i * dim + j] = v;
                    y[j * dim + i] = v;
                }
            }
            let frobenius_distance = frobenius_diff(&y, &a);
            return Ok(NearestCorrelationResult {
                matrix: y,
                frobenius_distance,
                iterations: iter,
            });
        }
    }
    Err(CoreError::InvalidParameter(
        "Higham nearest-correlation iteration did not converge within max_iterations",
    ))
}

/// Repair a symmetric `dim × dim` correlation matrix to the nearest valid
/// positive-definite correlation matrix using Higham (2002) alternating
/// projections with default [`HighamOptions`].
///
/// Use [`nearest_correlation_matrix`] to control tolerances and to obtain the
/// Frobenius repair distance.
pub fn repair_correlation_matrix(corr: &[f64], dim: usize) -> Result<Vec<f64>, CoreError> {
    nearest_correlation_matrix(corr, dim, &HighamOptions::default()).map(|r| r.matrix)
}

/// Eigenvalue floor applied to [`HighamOptions::min_eigenvalue`] when a repair
/// feeds a sampler. A `δ = 0` repair is singular and cannot be
/// Cholesky-factored, so sampling paths raise it to this value.
pub const SAMPLING_MIN_EIGENVALUE: f64 = 1e-8;

/// Latent correlation prepared for sampling: `(sigma, cholesky_lower, repair_distance)`.
pub type PreparedCorrelation = (Vec<f64>, Vec<f64>, Option<f64>);

/// Cholesky-factor a latent correlation matrix, applying `repair` when it is
/// not positive definite. Returns the (possibly repaired) matrix, its lower
/// Cholesky factor, and the Frobenius repair distance (`None` if unrepaired).
pub fn prepare_latent_correlation(
    latent: Vec<f64>,
    dim: usize,
    repair: CorrelationRepair,
) -> Result<PreparedCorrelation, CoreError> {
    match cholesky_lower(&latent, dim) {
        Ok(chol) => Ok((latent, chol, None)),
        Err(err) => match repair {
            CorrelationRepair::Reject => Err(err),
            CorrelationRepair::Higham(mut opts) => {
                // Sampling needs a Cholesky factor, which a merely
                // positive-semidefinite (δ = 0) projection does not admit.
                opts.min_eigenvalue = opts.min_eigenvalue.max(SAMPLING_MIN_EIGENVALUE);
                let repaired = nearest_correlation_matrix(&latent, dim, &opts)?;
                let chol = cholesky_lower(&repaired.matrix, dim)?;
                Ok((repaired.matrix, chol, Some(repaired.frobenius_distance)))
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_match_reorder_matches_score_ranks_and_preserves_multiset() {
        let values = [5.0, 1.0, 3.0, 3.0, 9.0];
        let scores = [0.9, 0.1, 0.5, 0.3, 0.7];
        let (perm, reordered) = rank_match_reorder(&values, &scores, None);
        assert_eq!(reordered, vec![9.0, 1.0, 3.0, 3.0, 5.0]);
        for (row, &src) in perm.iter().enumerate() {
            assert_eq!(reordered[row], values[src]);
        }
    }
}
