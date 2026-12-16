//! Tail-dependent copulas for multi-line reserve capital aggregation.
//!
//! Complements Iman–Conover (which has zero extreme tail dependence) with:
//!
//! * **Multivariate Student-$t$ copula (`t_{ν, Σ}`)** with exact Kendall `τ`
//!   calibration (`ρ = sin(πτ/2)`, valid for every elliptical copula),
//!   explicit Spearman rejection (the Gaussian map is inexact for `t_ν`),
//!   opt-in Higham (2002) nearest-correlation repair,
//!   Lentz continued-fraction regularized incomplete beta `I_x(a, b)`, and
//!   exact analytical tail dependence `λ_U = λ_L`.
//! * **$d$-Dimensional Clayton and Gumbel Archimedean copulas** via exact
//!   Marshall–Olkin frailty sampling (log-space Gamma frailty for Clayton; log-domain
//!   Chambers–Mallows–Stuck positive `α`-stable draws for Gumbel).
//! * **Hierarchical / Nested Archimedean Copulas (HAC)** for multi-line
//!   aggregation enforcing McNeil's (2008) sufficient nesting condition
//!   `θ_parent <= θ_child`.

use std::f64::consts::PI;

use crate::correlation::{
    CorrelationRepair, CorrelationType, PreparedCorrelation, prepare_latent_correlation,
    rank_match_reorder, validate_and_convert_correlation_matrix,
};
use crate::error::CoreError;
use crate::rng::{DeterministicRng, MAX_SIMULATION_SAMPLES};

/// Maximum total copula sample cells (`dim * n_samples`) accepted by copula samplers
/// to prevent unbounded allocations on untrusted inputs.
pub const MAX_COPULA_SAMPLES: usize = MAX_SIMULATION_SAMPLES;

fn validate_copula_sample_budget(dim: usize, n_samples: usize) -> Result<(), CoreError> {
    if n_samples == 0
        || n_samples > MAX_COPULA_SAMPLES
        || dim
            .checked_mul(n_samples)
            .is_none_or(|cells| cells > MAX_COPULA_SAMPLES)
    {
        return Err(CoreError::InvalidIterations);
    }
    Ok(())
}

pub use crate::correlation::repair_correlation_matrix;
/// Student-$t$ CDF (shared crate-wide special-function implementation).
pub use crate::special::student_t_cdf;

/// Exact analytical symmetric upper/lower tail-dependence coefficient
/// `λ_U = λ_L = 2 * F_{t_{ν+1}}(-sqrt((ν + 1)(1 - ρ) / (1 + ρ)))`
/// for a bivariate Student-$t$ copula with `ν > 0` and `ρ ∈ (-1, 1)`.
pub fn student_t_tail_dependence(nu: f64, rho: f64) -> Result<f64, CoreError> {
    if !nu.is_finite() || !rho.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if nu <= 0.0 {
        return Err(CoreError::NonPositive("degrees of freedom nu"));
    }
    if !(-1.0..=1.0).contains(&rho) {
        return Err(CoreError::InvalidParameter(
            "correlation rho must lie in [-1, 1]",
        ));
    }
    if rho >= 1.0 {
        return Ok(1.0);
    }
    if rho <= -1.0 {
        return Ok(0.0);
    }
    let arg = -(((nu + 1.0) * (1.0 - rho)) / (1.0 + rho)).sqrt();
    Ok(2.0 * student_t_cdf(arg, nu + 1.0))
}

// ===========================================================================
// Log-Space Gamma Sampling (frailty / chi-square mixing variables)
// ===========================================================================

/// Draw `ln G` for `G ~ Gamma(shape, 1)` entirely in log space.
///
/// * `shape >= 1`: Marsaglia & Tsang (2000) squeeze/acceptance, returning
///   `ln(d) + 3 ln(v)`.
/// * `shape < 1`: boosting identity `G = G_{shape+1} · U^{1/shape}` evaluated
///   as `ln G_{shape+1} + ln(U) / shape`, which stays finite for arbitrarily
///   small `shape` (e.g. Clayton frailty `shape = 1/θ` with `θ >> 200`), where
///   the linear-domain product underflows to zero.
pub fn sample_ln_gamma(rng: &mut DeterministicRng, shape: f64) -> f64 {
    if !(shape > 0.0) || !shape.is_finite() {
        return f64::NAN;
    }
    if shape < 1.0 {
        let ln_g = sample_ln_gamma_ge1(rng, shape + 1.0);
        let ln_u = rng.next_open01().ln();
        return ln_g + ln_u / shape;
    }
    sample_ln_gamma_ge1(rng, shape)
}

fn sample_ln_gamma_ge1(rng: &mut DeterministicRng, shape: f64) -> f64 {
    let d = shape - (1.0 / 3.0);
    let c = (1.0 / 3.0) / d.sqrt();
    loop {
        let z = rng.next_standard_normal();
        let v_root = 1.0 + c * z;
        if v_root <= 0.0 {
            continue;
        }
        let ln_v = 3.0 * v_root.ln();
        let v = v_root * v_root * v_root;
        let u = rng.next_open01();
        let z2 = z * z;
        if u < 1.0 - 0.0331 * z2 * z2 || u.ln() < 0.5 * z2 + d * (1.0 - v + ln_v) {
            return d.ln() + ln_v;
        }
    }
}

/// Numerically stable softplus `ln(1 + e^x)`.
#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Clamp a copula draw into the open unit interval without collapsing tails:
/// `[f64::MIN_POSITIVE, 1 - 2^-53]`.
#[inline]
fn clamp_open_unit(u: f64) -> f64 {
    u.clamp(f64::MIN_POSITIVE, 1.0 - 0.5 * f64::EPSILON)
}

// ===========================================================================
// Copula Sample Output & Empirical Marginal Application
// ===========================================================================

/// Uniform `[0, 1]^d` draws produced by a copula sampler.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CopulaSampleResult {
    /// Dimension `d` (number of variables/lines).
    pub dim: usize,
    /// Number of simulated scenarios `N`.
    pub n_samples: usize,
    /// Column-major uniform draws: `columns[var][scenario] ∈ (0, 1)`.
    pub columns: Vec<Vec<f64>>,
    /// Effective correlation matrix (populated for Student-$t$ copulas; empty
    /// for Archimedean / HAC copulas).
    pub effective_correlation: Vec<f64>,
    /// Frobenius distance `‖Σ_repaired − Σ_target‖_F` when the latent target
    /// was repaired under [`CorrelationRepair::Higham`]; `None` otherwise.
    #[serde(default)]
    pub repair_frobenius_distance: Option<f64>,
}

/// Apply copula uniform draws to empirical marginal scenario vectors by rank
/// matching, preserving each marginal multiset exactly.
pub fn apply_copula_reordering(
    marginals: &[&[f64]],
    copula_uniforms: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, CoreError> {
    let d = marginals.len();
    if d == 0 || copula_uniforms.len() != d {
        return Err(CoreError::ShapeMismatch);
    }
    let n = marginals[0].len();
    if n == 0 {
        return Err(CoreError::ShapeMismatch);
    }
    for col in marginals {
        if col.len() != n {
            return Err(CoreError::ShapeMismatch);
        }
        if col.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NotFinite);
        }
    }
    for u in copula_uniforms {
        if u.len() != n {
            return Err(CoreError::ShapeMismatch);
        }
        if u.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::NotFinite);
        }
    }

    // Values-only output: within-value tie order is irrelevant, so no RNG is
    // used (see `rank_match_reorder` tie policy).
    let out = marginals
        .iter()
        .zip(copula_uniforms.iter())
        .map(|(vals, u)| rank_match_reorder(vals, u, None).1)
        .collect();
    Ok(out)
}

// ===========================================================================
// 3.1 Multivariate Student-t Copula
// ===========================================================================

/// Sample `n_samples` vectors from a `dim`-dimensional Student-$t$ copula
/// `t_{ν, Σ}`, rejecting non-positive-definite latent targets.
///
/// Equivalent to [`student_t_copula_sample_with_repair`] with
/// [`CorrelationRepair::Reject`].
pub fn student_t_copula_sample(
    target_corr: &[f64],
    dim: usize,
    nu: f64,
    corr_type: CorrelationType,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, CoreError> {
    student_t_copula_sample_with_repair(
        target_corr,
        dim,
        nu,
        corr_type,
        n_samples,
        seed,
        CorrelationRepair::Reject,
    )
}

/// Sample `n_samples` vectors from a `dim`-dimensional Student-$t$ copula
/// `t_{ν, Σ}` with an explicit non-positive-definite [`CorrelationRepair`] policy.
///
/// * [`CorrelationType::LatentGaussian`]: `target_corr` is `Σ` directly.
/// * [`CorrelationType::KendallTarget`]: `Σ_ij = sin(π τ_ij / 2)`, exact for
///   every elliptical copula including `t_ν` (Lindskog, McNeil & Schmock 2003).
/// * [`CorrelationType::SpearmanTarget`] is **rejected**: the Gaussian map
///   `2 sin(π ρ_S / 6)` is not the Student-$t$ relation (it depends on `ν`;
///   e.g. at `ν = 2` a `ρ_S = 0.5` target achieves only `≈ 0.47`). Supply
///   Kendall's `τ` instead.
///
/// The chi-square mixing variable is drawn in log space, so tiny `ν` cannot
/// underflow the radial scale.
pub fn student_t_copula_sample_with_repair(
    target_corr: &[f64],
    dim: usize,
    nu: f64,
    corr_type: CorrelationType,
    n_samples: usize,
    seed: u64,
    repair: CorrelationRepair,
) -> Result<CopulaSampleResult, CoreError> {
    if dim < 2 || target_corr.len() != dim * dim {
        return Err(CoreError::ShapeMismatch);
    }
    validate_copula_sample_budget(dim, n_samples)?;
    if !nu.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if nu <= 0.0 {
        return Err(CoreError::NonPositive("degrees of freedom nu"));
    }
    if corr_type == CorrelationType::SpearmanTarget {
        return Err(CoreError::InvalidParameter(
            "Spearman targets are not supported for the Student-t copula (the Gaussian map 2 sin(pi rho_S / 6) is inexact for t_nu); use CorrelationType::KendallTarget, which is exact for elliptical copulas",
        ));
    }

    let latent = validate_and_convert_correlation_matrix(target_corr, dim, corr_type)?;
    let (sigma, chol, repair_frobenius_distance): PreparedCorrelation =
        prepare_latent_correlation(latent, dim, repair)?;

    let mut rng = DeterministicRng::from_seed(seed);
    let mut columns: Vec<Vec<f64>> = (0..dim).map(|_| Vec::with_capacity(n_samples)).collect();
    let mut z = vec![0.0; dim];
    let ln_nu = nu.ln();

    for _ in 0..n_samples {
        for zi in &mut z {
            *zi = rng.next_standard_normal();
        }
        // W ~ Chi^2(nu) = 2 * Gamma(nu / 2, 1), drawn as ln W.
        let ln_w = std::f64::consts::LN_2 + sample_ln_gamma(&mut rng, 0.5 * nu);
        let scale = (0.5 * (ln_nu - ln_w)).exp();

        for i in 0..dim {
            let mut lx = 0.0;
            let row = &chol[i * dim..i * dim + (i + 1)];
            for (&lik, &zk) in row.iter().zip(z[..=i].iter()) {
                lx += lik * zk;
            }
            let x_i = scale * lx;
            let u = if scale.is_finite() && x_i.is_finite() {
                student_t_cdf(x_i, nu)
            } else if lx >= 0.0 {
                1.0
            } else {
                0.0
            };
            columns[i].push(clamp_open_unit(u));
        }
    }

    Ok(CopulaSampleResult {
        dim,
        n_samples,
        columns,
        effective_correlation: sigma,
        repair_frobenius_distance,
    })
}

// ===========================================================================
// 3.2 d-Dimensional Clayton & Gumbel Archimedean Copulas (Marshall–Olkin)
// ===========================================================================

/// Convert Kendall's `τ ∈ (0, 1)` to Clayton parameter `θ = 2τ / (1 - τ)`.
pub fn clayton_theta_from_tau(tau: f64) -> Result<f64, CoreError> {
    if !tau.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if !(0.0..1.0).contains(&tau) {
        return Err(CoreError::InvalidParameter(
            "Clayton Kendall tau must lie in [0, 1)",
        ));
    }
    Ok(2.0 * tau / (1.0 - tau))
}

/// Analytical lower tail-dependence coefficient `λ_L = 2^{-1/θ}` for Clayton (`θ > 0`).
pub fn clayton_lower_tail_dependence(theta: f64) -> Result<f64, CoreError> {
    if !theta.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if theta < 0.0 {
        return Err(CoreError::Negative);
    }
    if theta < 1e-12 {
        return Ok(0.0);
    }
    Ok(2.0_f64.powf(-1.0 / theta))
}

/// Convert Kendall's `τ ∈ [0, 1)` to Gumbel parameter `θ = 1 / (1 - τ)`.
pub fn gumbel_theta_from_tau(tau: f64) -> Result<f64, CoreError> {
    if !tau.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if !(0.0..1.0).contains(&tau) {
        return Err(CoreError::InvalidParameter(
            "Gumbel Kendall tau must lie in [0, 1)",
        ));
    }
    Ok(1.0 / (1.0 - tau))
}

/// Analytical upper tail-dependence coefficient `λ_U = 2 - 2^{1/θ}` for Gumbel (`θ >= 1`).
pub fn gumbel_upper_tail_dependence(theta: f64) -> Result<f64, CoreError> {
    if !theta.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if theta < 1.0 {
        return Err(CoreError::InvalidParameter(
            "Gumbel parameter theta must be >= 1.0",
        ));
    }
    // Factor out 2 before subtracting so theta close to 1 retains its small tail.
    let exponent = ((1.0 - theta) / theta) * std::f64::consts::LN_2;
    Ok(-2.0 * exponent.exp_m1())
}

/// Draw `ln V` for a positive `α`-stable random variable (`α ∈ (0, 1]`) via
/// log-domain Chambers–Mallows–Stuck (1976) with underflow/overflow guards.
#[inline]
fn sample_log_positive_stable(alpha: f64, rng: &mut DeterministicRng) -> f64 {
    if alpha >= 1.0 - 1e-12 {
        return 0.0; // Degenerate point mass at V = 1 (ln V = 0).
    }
    let phi = (rng.next_open01() * PI).clamp(1e-12, PI - 1e-12);
    let w = (-rng.next_open01().ln()).max(1e-300);
    let one_minus_a = 1.0 - alpha;
    let term1 = (alpha * phi).sin().max(1e-300).ln();
    let term2 = phi.sin().max(1e-300).ln() / alpha;
    let term3 = (one_minus_a / alpha) * ((one_minus_a * phi).sin().max(1e-300).ln() - w.ln());
    term1 - term2 + term3
}

/// Sample `n_samples` vectors from a `dim`-dimensional Clayton copula (`θ >= 0`)
/// via exact Marshall–Olkin Gamma frailty sampling.
pub fn clayton_copula_sample(
    dim: usize,
    theta: f64,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, CoreError> {
    if dim < 2 {
        return Err(CoreError::InvalidParameter(
            "Clayton copula requires dim >= 2",
        ));
    }
    validate_copula_sample_budget(dim, n_samples)?;
    if !theta.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if theta < 0.0 {
        return Err(CoreError::Negative);
    }

    let mut rng = DeterministicRng::from_seed(seed);
    let mut columns: Vec<Vec<f64>> = (0..dim).map(|_| Vec::with_capacity(n_samples)).collect();

    if theta < 1e-9 {
        for _ in 0..n_samples {
            for col in &mut columns {
                col.push(rng.next_open01());
            }
        }
        return Ok(CopulaSampleResult {
            dim,
            n_samples,
            columns,
            effective_correlation: Vec::new(),
            repair_frobenius_distance: None,
        });
    }

    // Marshall–Olkin: V ~ Gamma(1/θ, 1), E_j ~ Exp(1), U_j = ψ(E_j / V) with
    // ψ(t) = (1 + t)^{-1/θ}. Everything is evaluated in log space:
    // ln(1 + E/V) = softplus(ln E − ln V), so huge θ (V ≈ e^{-θ}) never
    // underflows.
    let inv_theta = 1.0 / theta;
    for _ in 0..n_samples {
        let ln_v = sample_ln_gamma(&mut rng, inv_theta);
        for col in &mut columns {
            let ln_e = (-rng.next_open01().ln()).ln();
            let u = (-inv_theta * softplus(ln_e - ln_v)).exp();
            col.push(clamp_open_unit(u));
        }
    }

    Ok(CopulaSampleResult {
        dim,
        n_samples,
        columns,
        effective_correlation: Vec::new(),
        repair_frobenius_distance: None,
    })
}

/// Sample `n_samples` vectors from a `dim`-dimensional Gumbel copula (`θ >= 1`)
/// via log-domain Chambers–Mallows–Stuck Marshall–Olkin sampling.
pub fn gumbel_copula_sample(
    dim: usize,
    theta: f64,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, CoreError> {
    if dim < 2 {
        return Err(CoreError::InvalidParameter(
            "Gumbel copula requires dim >= 2",
        ));
    }
    validate_copula_sample_budget(dim, n_samples)?;
    if !theta.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if theta < 1.0 {
        return Err(CoreError::InvalidParameter(
            "Gumbel parameter theta must be >= 1.0",
        ));
    }

    let mut rng = DeterministicRng::from_seed(seed);
    let mut columns: Vec<Vec<f64>> = (0..dim).map(|_| Vec::with_capacity(n_samples)).collect();

    if theta < 1.0 + 1e-9 {
        for _ in 0..n_samples {
            for col in &mut columns {
                col.push(rng.next_open01());
            }
        }
        return Ok(CopulaSampleResult {
            dim,
            n_samples,
            columns,
            effective_correlation: Vec::new(),
            repair_frobenius_distance: None,
        });
    }

    let alpha = 1.0 / theta;
    for _ in 0..n_samples {
        let ln_v = sample_log_positive_stable(alpha, &mut rng);
        for col in &mut columns {
            let e = (-rng.next_open01().ln()).max(1e-300);
            let inner = (alpha * (e.ln() - ln_v)).clamp(-700.0, 700.0);
            let u = (-inner.exp()).exp();
            col.push(clamp_open_unit(u));
        }
    }

    Ok(CopulaSampleResult {
        dim,
        n_samples,
        columns,
        effective_correlation: Vec::new(),
        repair_frobenius_distance: None,
    })
}

// ===========================================================================
// 3.3 Hierarchical / Nested Archimedean Copula (Gumbel HAC)
// ===========================================================================

/// A cluster (child branch) in a two-level Gumbel Hierarchical Archimedean
/// Copula (HAC).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GumbelHacCluster {
    /// Child Gumbel parameter `θ_c >= θ_root`.
    pub theta: f64,
    /// Number of leaf variables/lines belonging to this cluster (`>= 1`).
    pub size: usize,
}

#[derive(serde::Deserialize)]
struct RawGumbelHac {
    root_theta: f64,
    clusters: Vec<GumbelHacCluster>,
}

impl TryFrom<RawGumbelHac> for GumbelHac {
    type Error = CoreError;

    fn try_from(raw: RawGumbelHac) -> Result<Self, Self::Error> {
        Self::try_new(raw.root_theta, raw.clusters)
    }
}

/// Two-level Gumbel Hierarchical Archimedean Copula (McNeil 2008) enforcing
/// the sufficient nesting condition `1.0 <= θ_root <= θ_c` for all clusters.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RawGumbelHac")]
pub struct GumbelHac {
    root_theta: f64,
    clusters: Vec<GumbelHacCluster>,
    total_dim: usize,
}

impl GumbelHac {
    /// Construct and validate a Gumbel HAC tree, enforcing `1 <= θ_root <= θ_c`.
    pub fn try_new(root_theta: f64, clusters: Vec<GumbelHacCluster>) -> Result<Self, CoreError> {
        if !root_theta.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if root_theta < 1.0 {
            return Err(CoreError::InvalidParameter(
                "Gumbel HAC root_theta must be >= 1.0",
            ));
        }
        if clusters.is_empty() {
            return Err(CoreError::InvalidParameter(
                "Gumbel HAC requires at least one cluster",
            ));
        }
        let mut total_dim = 0usize;
        for c in &clusters {
            if !c.theta.is_finite() {
                return Err(CoreError::NotFinite);
            }
            if c.size == 0 {
                return Err(CoreError::InvalidParameter(
                    "Gumbel HAC cluster size must be >= 1",
                ));
            }
            if c.theta < root_theta {
                return Err(CoreError::InvalidParameter(
                    "nesting condition violated: child theta must be >= parent root_theta",
                ));
            }
            total_dim = total_dim
                .checked_add(c.size)
                .ok_or(CoreError::ShapeMismatch)?;
        }
        if total_dim < 2 {
            return Err(CoreError::InvalidParameter(
                "Gumbel HAC requires at least 2 total variables",
            ));
        }
        Ok(Self {
            root_theta,
            clusters,
            total_dim,
        })
    }

    /// Root Gumbel parameter `θ_0`.
    pub const fn root_theta(&self) -> f64 {
        self.root_theta
    }

    /// Total number of leaf variables across all clusters.
    pub const fn total_dim(&self) -> usize {
        self.total_dim
    }

    /// Cluster definitions.
    pub fn clusters(&self) -> &[GumbelHacCluster] {
        &self.clusters
    }

    /// Draw `n_samples` vectors from the Gumbel HAC in log-domain.
    pub fn sample(&self, n_samples: usize, seed: u64) -> Result<CopulaSampleResult, CoreError> {
        validate_copula_sample_budget(self.total_dim, n_samples)?;
        let mut rng = DeterministicRng::from_seed(seed);
        let mut columns: Vec<Vec<f64>> = (0..self.total_dim)
            .map(|_| Vec::with_capacity(n_samples))
            .collect();

        let alpha_0 = 1.0 / self.root_theta;
        for _ in 0..n_samples {
            let ln_v0 = sample_log_positive_stable(alpha_0, &mut rng);
            let mut col_idx = 0usize;
            for c in &self.clusters {
                let alpha_c = 1.0 / c.theta;
                let alpha_0c = (self.root_theta / c.theta).clamp(1e-12, 1.0);
                let ln_s = sample_log_positive_stable(alpha_0c, &mut rng);
                let ln_v0c = ln_s + ln_v0 / alpha_0c;
                for _ in 0..c.size {
                    let e = (-rng.next_open01().ln()).max(1e-300);
                    let inner = (alpha_c * (e.ln() - ln_v0c)).clamp(-700.0, 700.0);
                    let u = (-inner.exp()).exp();
                    columns[col_idx].push(clamp_open_unit(u));
                    col_idx += 1;
                }
            }
        }

        Ok(CopulaSampleResult {
            dim: self.total_dim,
            n_samples,
            columns,
            effective_correlation: Vec::new(),
            repair_frobenius_distance: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_psd_correlation_repair_produces_valid_spd_correlation() {
        #[rustfmt::skip]
        let bad = [
            1.0,  0.9,  0.9,
            0.9,  1.0, -0.9,
            0.9, -0.9,  1.0,
        ];
        assert!(crate::linalg::cholesky_lower(&bad, 3).is_err());
        let fixed = repair_correlation_matrix(&bad, 3).expect("repair");
        assert!(crate::linalg::cholesky_lower(&fixed, 3).is_ok());
        for i in 0..3 {
            assert!((fixed[i * 3 + i] - 1.0).abs() < 1e-12);
        }
    }
}
