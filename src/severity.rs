//! Severity kernels: empirical claim-count ratios and parametric severity
//! distributions for Limited Expected Values (LEV), excess ratios, and
//! layer loss development.
//!
//! Parametric closed-form formulas follow:
//!
//! * Klugman, Panjer & Willmot, *Loss Models: From Data to Decisions* (5th ed.),
//!   Appendix A.
//! * Miccolis (1977), *On the Theory of Increased Limits and Excess of Loss
//!   Pricing*, PCAS Vol. LXIV, pp. 27–59.
//! * Lee (1988), *The Mathematics of Excess of Loss Coverages and Retrospective
//!   Rating — A Graphical Approach*, PCAS Vol. LXXV, pp. 49–77.
//! * Keatinge (1999), *Modeling Losses with the Mixed Exponential Distribution*,
//!   PCAS Vol. LXXXVI, pp. 654–698.

use std::f64::consts::TAU;

use crate::error::CoreError;
use crate::quadrature::integrate_finite;
use crate::rng::DeterministicRng;
use crate::special::{
    gamma_p, gamma_q, inv_normal_cdf, ln_gamma, log_gamma_q, log_normal_survival, normal_cdf,
    regularized_incomplete_beta,
};
use crate::validate::validate_nonnegative_finite_vector;

fn divide_vectors(numerator: &[f64], denominator: &[f64]) -> Result<Vec<f64>, CoreError> {
    let n = numerator.len();
    validate_nonnegative_finite_vector(numerator, n)?;
    validate_nonnegative_finite_vector(denominator, denominator.len())?;
    if denominator.len() != n {
        return Err(CoreError::ShapeMismatch);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if denominator[i] <= 0.0 {
            return Err(CoreError::DivideByZero("count"));
        }
        let ratio = numerator[i] / denominator[i];
        if !ratio.is_finite() {
            return Err(CoreError::NotFinite);
        }
        out.push(ratio);
    }
    Ok(out)
}

/// Paid severity by origin, `paid / counts`.
pub fn paid_severity(paid: &[f64], counts: &[f64]) -> Result<Vec<f64>, CoreError> {
    divide_vectors(paid, counts)
}

/// Incurred severity by origin, `incurred / counts`.
pub fn incurred_severity(incurred: &[f64], counts: &[f64]) -> Result<Vec<f64>, CoreError> {
    divide_vectors(incurred, counts)
}

/// Ultimate severity by origin, `ultimate_loss / ultimate_count`.
pub fn ultimate_severity(
    ultimate_loss: &[f64],
    ultimate_count: &[f64],
) -> Result<Vec<f64>, CoreError> {
    divide_vectors(ultimate_loss, ultimate_count)
}

/// Open-claim severity by origin, `case_reserve / open_claims`.
pub fn open_claim_severity(
    case_reserve: &[f64],
    open_claims: &[f64],
) -> Result<Vec<f64>, CoreError> {
    divide_vectors(case_reserve, open_claims)
}

/// Closed-claim severity by origin, `paid / closed_claims`.
pub fn closed_claim_severity(paid: &[f64], closed_claims: &[f64]) -> Result<Vec<f64>, CoreError> {
    divide_vectors(paid, closed_claims)
}

/// Frequency-severity ultimate by origin, `ultimate_count * severity`.
pub fn frequency_severity_ultimate(
    ultimate_count: &[f64],
    severity: &[f64],
) -> Result<Vec<f64>, CoreError> {
    let n = ultimate_count.len();
    validate_nonnegative_finite_vector(ultimate_count, n)?;
    validate_nonnegative_finite_vector(severity, severity.len())?;
    if severity.len() != n {
        return Err(CoreError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(n);
    for (&count, &sev) in ultimate_count.iter().zip(severity.iter()) {
        let prod = count * sev;
        if !prod.is_finite() {
            return Err(CoreError::NotFinite);
        }
        out.push(prod);
    }
    Ok(out)
}

// ===========================================================================
// Parametric Severity Distributions, Limited Expected Values & Excess Ratios
// ===========================================================================

// ===========================================================================
// Direct Survival-Integral Closed Forms (cancellation-free layers)
// ===========================================================================

/// `|ξ|` below which the GPD is treated as exponential with mean `β`.
const GPD_EXPONENTIAL_XI: f64 = 1e-10;

/// Relative layer width `l / a` below which lognormal layers use Gauss–Legendre.
const LOGNORMAL_NARROW_LAYER_RATIO: f64 = 1e-2;

/// 8-point Gauss–Legendre nodes (positive half) and weights on `[-1, 1]`.
const GL8_NODES: [f64; 4] = [
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];
const GL8_WEIGHTS: [f64; 4] = [
    0.362_683_783_378_362,
    0.313_706_645_877_887_3,
    0.222_381_034_453_374_5,
    0.101_228_536_290_376_3,
];

/// Exponential layer `∫_a^{a+l} e^{-x/θ} dx = θ e^{-a/θ} (1 − e^{-l/θ})`.
#[inline]
fn exponential_layer(theta: f64, a: f64, l: f64) -> f64 {
    theta * (-a / theta).exp() * -((-l / theta).exp_m1())
}

/// Lomax survival `S(a) = (1 + a/θ)^{-α}`.
#[inline]
fn lomax_survival(alpha: f64, theta: f64, a: f64) -> f64 {
    (-alpha * (a / theta).ln_1p()).exp()
}

/// Lomax layer `(a + θ) S(a) (1 − r^{1-α}) / (α − 1)` with `r = 1 + l / (a + θ)`.
fn lomax_layer(alpha: f64, theta: f64, a: f64, l: f64) -> f64 {
    let base = a + theta;
    let s_a = lomax_survival(alpha, theta, a);
    let ln_r = (l / base).ln_1p();
    if (alpha - 1.0).abs() <= 1e-10 {
        base * s_a * ln_r
    } else {
        let am1 = alpha - 1.0;
        base * s_a * -((-am1 * ln_r).exp_m1()) / am1
    }
}

/// Single-parameter Pareto layer above the threshold (`a >= θ`):
/// `a S(a) (1 − (1 + l/a)^{1-α}) / (α − 1)`.
fn spp_tail_layer(alpha: f64, theta: f64, a: f64, l: f64) -> f64 {
    let s_a = (theta / a).powf(alpha);
    let ln_r = (l / a).ln_1p();
    if (alpha - 1.0).abs() <= 1e-10 {
        a * s_a * ln_r
    } else {
        let am1 = alpha - 1.0;
        a * s_a * -((-am1 * ln_r).exp_m1()) / am1
    }
}

/// GPD survival `S(a) = (1 + ξ a / β)^{-1/ξ}` (`ξ > 0`).
#[inline]
fn gpd_survival(xi: f64, beta: f64, a: f64) -> f64 {
    (-((xi * a / beta).ln_1p()) / xi).exp()
}

/// GPD layer `(β + ξ a) S(a) (1 − r^{-(1-ξ)/ξ}) / (1 − ξ)` with `r = 1 + ξ l / (β + ξ a)`.
fn gpd_layer(xi: f64, beta: f64, a: f64, l: f64) -> f64 {
    if xi.abs() <= GPD_EXPONENTIAL_XI {
        return exponential_layer(beta, a, l);
    }
    let base = beta + xi * a;
    let s_a = gpd_survival(xi, beta, a);
    let ln_r = (xi * l / base).ln_1p();
    if (xi - 1.0).abs() <= 1e-10 {
        base * s_a * ln_r / xi
    } else {
        let omx = 1.0 - xi;
        base * s_a * -((-(omx / xi) * ln_r).exp_m1()) / omx
    }
}

/// `exp(log_mean) * Q(w)` with `Q(w) = 1 − Φ(w)`, evaluated in log space so
/// neither factor overflows or underflows on its own.
fn lognormal_scaled_tail(log_mean: f64, w: f64) -> f64 {
    let q = normal_cdf(-w);
    let ln_q = if q > 1e-300 {
        q.ln()
    } else if w > 0.0 {
        // Mills-ratio asymptotic Q(w) ≈ φ(w)/w · (1 − 1/w² + 3/w⁴) for w >= ~37.
        let inv_w2 = 1.0 / (w * w);
        -0.5 * w * w - (w * TAU.sqrt()).ln() + (1.0 - inv_w2 * (1.0 - 3.0 * inv_w2)).ln()
    } else {
        return 0.0;
    };
    (log_mean + ln_q).exp()
}

/// Lognormal limited expected value `E[X ∧ L]` (single shared implementation,
/// also used by [`crate::layers::LognormalLayerModel`]).
pub fn lognormal_lev(mu: f64, sigma: f64, limit: f64) -> f64 {
    if limit.is_nan() {
        return f64::NAN;
    }
    if limit <= 0.0 {
        return 0.0;
    }
    let log_mean = mu + 0.5 * sigma * sigma;
    if !limit.is_finite() {
        return log_mean.exp();
    }
    let z = (limit.ln() - mu) / sigma;
    let term1 = if log_mean <= 700.0 {
        let cdf_shifted = normal_cdf(z - sigma);
        if cdf_shifted == 0.0 {
            0.0
        } else {
            log_mean.exp() * cdf_shifted
        }
    } else {
        // exp(log_mean) overflows: evaluate exp(log_mean) * Phi(z - sigma)
        // = exp(log_mean + ln Q(sigma - z)) in log space. The shared helper
        // uses the exact Q and switches to the Mills-ratio series only deep in
        // the tail, where it is accurate (the series alone is not for O(1)
        // arguments). The final `min(limit)` bounds any overflow.
        lognormal_scaled_tail(log_mean, sigma - z)
    };
    (term1 + limit * normal_cdf(-z)).min(limit)
}

/// Lognormal expected excess `E[(X − c)_+] = e^{μ+σ²/2} Q(z_c − σ) − c Q(z_c)`.
pub fn lognormal_excess(mu: f64, sigma: f64, c: f64) -> f64 {
    let log_mean = mu + 0.5 * sigma * sigma;
    if c <= 0.0 {
        return log_mean.exp();
    }
    if !c.is_finite() {
        return 0.0;
    }
    let z = (c.ln() - mu) / sigma;
    (lognormal_scaled_tail(log_mean, z - sigma) - c * normal_cdf(-z)).max(0.0)
}

/// Lognormal layer `∫_a^{a+l} S(x) dx` without `LEV` differencing.
pub fn lognormal_layer(mu: f64, sigma: f64, a: f64, l: f64) -> f64 {
    if !(l > 0.0) {
        return 0.0;
    }
    if a > 0.0 && l <= LOGNORMAL_NARROW_LAYER_RATIO * a {
        // Narrow layer: S is smooth on [a, a + l]; 8-point Gauss–Legendre is
        // accurate to ~machine precision and avoids differencing two excesses.
        let half = 0.5 * l;
        let mid = a + half;
        let surv = |x: f64| normal_cdf(-((x.ln() - mu) / sigma));
        let mut acc = 0.0;
        for (&node, &w) in GL8_NODES.iter().zip(GL8_WEIGHTS.iter()) {
            acc += w * (surv(mid - half * node) + surv(mid + half * node));
        }
        return (half * acc).clamp(0.0, l);
    }
    // Below the median LEV values are far from E[X], so differencing LEVs is
    // benign; above the median difference the (small) complementary excesses.
    let s_a = normal_cdf(-((a.ln() - mu) / sigma));
    if a <= 0.0 || s_a >= 0.5 {
        (lognormal_lev(mu, sigma, a + l) - lognormal_lev(mu, sigma, a)).clamp(0.0, l)
    } else {
        (lognormal_excess(mu, sigma, a) - lognormal_excess(mu, sigma, a + l)).clamp(0.0, l)
    }
}

/// Parametric P&C claim severity distributions with exact closed-form Limited
/// Expected Values `E[X ∧ L]`, survival functions, layer losses, and excess ratios.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SeverityDistribution {
    /// Lognormal `ln(X) ~ N(mu, sigma^2)` (`sigma > 0`).
    Lognormal {
        /// Log-scale location parameter `μ`.
        mu: f64,
        /// Log-scale standard deviation `σ > 0`.
        sigma: f64,
    },
    /// Two-parameter Pareto (Type II / Lomax): `S(x) = (θ / (x + θ))^α`
    /// for `x >= 0` (`α > 0`, `θ > 0`).
    Pareto {
        /// Tail shape parameter `α > 0`.
        alpha: f64,
        /// Scale parameter `θ > 0`.
        theta: f64,
    },
    /// Single-parameter Pareto: `S(x) = (θ / x)^α` for `x >= θ` (`α > 0`, `θ > 0`).
    SingleParameterPareto {
        /// Tail shape parameter `α > 0`.
        alpha: f64,
        /// Threshold scale parameter `θ > 0`.
        theta: f64,
    },
    /// Exponential with mean `θ > 0`: `S(x) = exp(-x / θ)`.
    Exponential {
        /// Mean severity `θ > 0`.
        mean: f64,
    },
    /// Mixed Exponential (Keatinge 1999; ISO ILF standard):
    /// `S(x) = Σ_k w_k · exp(-x / θ_k)` with `w_k > 0`, `Σ w_k = 1`, `θ_k > 0`.
    MixedExponential {
        /// Positive mixture weights summing to `1.0`.
        weights: Vec<f64>,
        /// Positive component exponential means `θ_k`.
        means: Vec<f64>,
    },
    /// Generalized Pareto Distribution (GPD, Peaks-Over-Threshold):
    /// `S(x) = (1 + ξ · x / β)^{-1/ξ}` (`β > 0`, `ξ >= 0` heavy/exponential tail).
    GeneralizedPareto {
        /// Shape parameter `ξ` (`ξ = 0` is exponential; `ξ > 0` is heavy-tailed).
        xi: f64,
        /// Scale parameter `β > 0`.
        beta: f64,
    },
    /// Gamma distribution (`shape > 0`, `scale > 0`):
    /// `f(x) = x^{shape - 1} exp(-x / scale) / (Γ(shape) scale^{shape})`.
    Gamma {
        /// Shape parameter `shape > 0`.
        shape: f64,
        /// Scale parameter `scale > 0`.
        scale: f64,
    },
    /// Weibull distribution (`shape > 0`, `scale > 0`):
    /// `S(x) = exp(-(x / scale)^{shape})`.
    Weibull {
        /// Shape parameter `shape > 0`.
        shape: f64,
        /// Scale parameter `scale > 0`.
        scale: f64,
    },
    /// Log-logistic (Fisk) distribution (`alpha > 0`, `beta > 0`):
    /// `S(x) = 1 / (1 + (x / beta)^{alpha})`.
    Loglogistic {
        /// Shape parameter `alpha > 0` (`> 1` for finite mean).
        alpha: f64,
        /// Scale (median) parameter `beta > 0`.
        beta: f64,
    },
}

impl SeverityDistribution {
    /// Construct a Lognormal severity `ln(X) ~ N(mu, sigma^2)`.
    pub const fn lognormal(mu: f64, sigma: f64) -> Self {
        Self::Lognormal { mu, sigma }
    }

    /// Construct a two-parameter Pareto Type II (Lomax) severity.
    pub const fn pareto(alpha: f64, theta: f64) -> Self {
        Self::Pareto { alpha, theta }
    }

    /// Construct a single-parameter Pareto severity (`x >= theta`).
    pub const fn single_parameter_pareto(alpha: f64, theta: f64) -> Self {
        Self::SingleParameterPareto { alpha, theta }
    }

    /// Construct an Exponential severity with given `mean`.
    pub const fn exponential(mean: f64) -> Self {
        Self::Exponential { mean }
    }

    /// Construct a Mixed Exponential severity from weights and component means.
    pub fn mixed_exponential(weights: impl Into<Vec<f64>>, means: impl Into<Vec<f64>>) -> Self {
        Self::MixedExponential {
            weights: weights.into(),
            means: means.into(),
        }
    }

    /// Construct a Generalized Pareto (GPD) severity with shape `xi` and scale `beta`.
    pub const fn gpd(xi: f64, beta: f64) -> Self {
        Self::GeneralizedPareto { xi, beta }
    }

    /// Construct a Gamma severity with `shape > 0` and `scale > 0`.
    pub const fn gamma(shape: f64, scale: f64) -> Self {
        Self::Gamma { shape, scale }
    }

    /// Construct a Weibull severity with `shape > 0` and `scale > 0`.
    pub const fn weibull(shape: f64, scale: f64) -> Self {
        Self::Weibull { shape, scale }
    }

    /// Construct a Log-logistic (Fisk) severity with shape `alpha > 0` and scale `beta > 0`.
    pub const fn loglogistic(alpha: f64, beta: f64) -> Self {
        Self::Loglogistic { alpha, beta }
    }

    /// Discretize onto `0, step, ..., max_index * step` via the Method of Rounding.
    pub fn discretize_rounding(
        &self,
        step: f64,
        max_index: usize,
        capture_upper_tail: bool,
    ) -> Result<Vec<f64>, CoreError> {
        crate::aggregate_loss::discretize_rounding(self, step, max_index, capture_upper_tail)
    }

    /// Discretize onto `0, step, ..., max_index * step` via mean-preserving LEV local moment matching.
    pub fn discretize_mean_preserving(
        &self,
        step: f64,
        max_index: usize,
    ) -> Result<Vec<f64>, CoreError> {
        crate::aggregate_loss::discretize_mean_preserving(self, step, max_index)
    }

    /// Construct a Lognormal distribution from ground-up mean and coefficient
    /// of variation `cv = sd / mean > 0`.
    pub fn lognormal_from_mean_cv(mean: f64, cv: f64) -> Result<Self, CoreError> {
        if !mean.is_finite() || !cv.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if mean <= 0.0 || cv <= 0.0 {
            return Err(CoreError::InvalidParameter(
                "lognormal mean and CV must be strictly positive",
            ));
        }
        let ln_1p_cv2 = if cv > 1e100 {
            2.0 * cv.ln() + (1.0 / cv).powi(2).ln_1p()
        } else {
            (cv * cv).ln_1p()
        };
        let sigma = ln_1p_cv2.sqrt();
        let mu = mean.ln() - 0.5 * ln_1p_cv2;
        if !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
            return Err(CoreError::NotFinite);
        }
        Ok(Self::Lognormal { mu, sigma })
    }

    /// Validate distribution parameters.
    pub fn validate(&self) -> Result<(), CoreError> {
        match self {
            Self::Lognormal { mu, sigma } => {
                if !mu.is_finite() || !sigma.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *sigma <= 0.0 {
                    return Err(CoreError::InvalidParameter("lognormal sigma must be > 0"));
                }
            }
            Self::Pareto { alpha, theta } | Self::SingleParameterPareto { alpha, theta } => {
                if !alpha.is_finite() || !theta.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *alpha <= 0.0 || *theta <= 0.0 {
                    return Err(CoreError::InvalidParameter(
                        "Pareto alpha and theta must be > 0",
                    ));
                }
            }
            Self::Exponential { mean } => {
                if !mean.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *mean <= 0.0 {
                    return Err(CoreError::InvalidParameter("exponential mean must be > 0"));
                }
            }
            Self::MixedExponential { weights, means } => {
                if weights.is_empty() || weights.len() != means.len() {
                    return Err(CoreError::ShapeMismatch);
                }
                let mut sum_w = 0.0;
                for (&w, &m) in weights.iter().zip(means.iter()) {
                    if !w.is_finite() || !m.is_finite() {
                        return Err(CoreError::NotFinite);
                    }
                    if w <= 0.0 || m <= 0.0 {
                        return Err(CoreError::InvalidParameter(
                            "mixed exponential weights and means must be > 0",
                        ));
                    }
                    sum_w += w;
                }
                if (sum_w - 1.0).abs() > 1e-6 {
                    return Err(CoreError::InvalidParameter(
                        "mixed exponential weights must sum to 1.0",
                    ));
                }
            }
            Self::GeneralizedPareto { xi, beta } => {
                if !xi.is_finite() || !beta.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *beta <= 0.0 {
                    return Err(CoreError::InvalidParameter("GPD scale beta must be > 0"));
                }
                if *xi < 0.0 {
                    return Err(CoreError::InvalidParameter(
                        "GPD shape xi must be >= 0 for unbounded positive support",
                    ));
                }
            }
            Self::Gamma { shape, scale } | Self::Weibull { shape, scale } => {
                if !shape.is_finite() || !scale.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *shape <= 0.0 || *scale <= 0.0 {
                    return Err(CoreError::InvalidParameter(
                        "Gamma/Weibull shape and scale must be > 0",
                    ));
                }
            }
            Self::Loglogistic { alpha, beta } => {
                if !alpha.is_finite() || !beta.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if *alpha <= 0.0 || *beta <= 0.0 {
                    return Err(CoreError::InvalidParameter(
                        "Loglogistic alpha and beta must be > 0",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Survival probability `S(x) = P(X > x)`.
    pub fn survival(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        match self {
            Self::Lognormal { mu, sigma } => {
                let z = (x.ln() - mu) / sigma;
                normal_cdf(-z)
            }
            Self::Pareto { alpha, theta } => (theta / (x + theta)).powf(*alpha),
            Self::SingleParameterPareto { alpha, theta } => {
                if x <= *theta {
                    1.0
                } else {
                    (theta / x).powf(*alpha)
                }
            }
            Self::Exponential { mean } => (-x / mean).exp(),
            Self::MixedExponential { weights, means } => weights
                .iter()
                .zip(means.iter())
                .map(|(&w, &m)| w * (-x / m).exp())
                .sum(),
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= 1e-12 {
                    (-x / beta).exp()
                } else {
                    (-((xi * x / beta).ln_1p()) / xi).exp()
                }
            }
            Self::Gamma { shape, scale } => gamma_q(*shape, x / scale),
            Self::Weibull { shape, scale } => (-(x / scale).powf(*shape)).exp(),
            Self::Loglogistic { alpha, beta } => {
                if x.is_infinite() {
                    0.0
                } else {
                    1.0 / (1.0 + (x / beta).powf(*alpha))
                }
            }
        }
    }

    /// Cumulative distribution function `F(x) = P(X <= x)`.
    pub fn cdf(&self, x: f64) -> f64 {
        // Subtracting survival from one loses the entire lower tail when
        // survival rounds to one. Evaluate the smaller probability directly.
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_nan() {
            return f64::NAN;
        }
        if x.is_infinite() {
            return 1.0;
        }
        match self {
            Self::Lognormal { mu, sigma } => normal_cdf((x.ln() - mu) / sigma),
            Self::Gamma { shape, scale } => gamma_p(*shape, x / scale),
            Self::MixedExponential { weights, means } => crate::numerics::compensated_sum(
                weights
                    .iter()
                    .zip(means)
                    .map(|(&w, &m)| -w * (-x / m).exp_m1()),
            )
            .clamp(0.0, 1.0),
            Self::SingleParameterPareto { alpha, theta } => {
                if x <= *theta {
                    0.0
                } else {
                    -(-alpha * ((x - theta) / theta).ln_1p()).exp_m1()
                }
            }
            Self::Weibull { shape, scale } => -(-(x / scale).powf(*shape)).exp_m1(),
            Self::Loglogistic { alpha, beta } => {
                let odds = (x / beta).powf(*alpha);
                if odds <= 1.0 {
                    odds / (1.0 + odds)
                } else {
                    1.0 / (1.0 + odds.recip())
                }
            }
            Self::Exponential { .. } | Self::Pareto { .. } | Self::GeneralizedPareto { .. } => {
                -self.ln_survival(x).exp_m1()
            }
        }
    }

    /// Probability density function `f(x)`.
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || !x.is_finite() {
            return 0.0;
        }
        match self {
            Self::Lognormal { mu, sigma } => {
                let ln_x = x.ln();
                let z = (ln_x - mu) / sigma;
                (-0.5 * z * z - ln_x - (sigma * TAU.sqrt()).ln()).exp()
            }
            Self::Pareto { alpha, theta } => {
                // Avoid intermediate theta^alpha overflow on realistic dollar scales.
                (alpha / (x + theta)) * (theta / (x + theta)).powf(*alpha)
            }
            Self::SingleParameterPareto { alpha, theta } => {
                if x < *theta {
                    0.0
                } else {
                    (alpha / x) * (theta / x).powf(*alpha)
                }
            }
            Self::Exponential { mean } => (-x / mean).exp() / mean,
            Self::MixedExponential { weights, means } => weights
                .iter()
                .zip(means.iter())
                .map(|(&w, &m)| w * (-x / m).exp() / m)
                .sum(),
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= 1e-12 {
                    (-x / beta).exp() / beta
                } else {
                    (-(1.0 / xi + 1.0) * (xi * x / beta).ln_1p()).exp() / beta
                }
            }
            Self::Gamma { shape, scale } => {
                let ln_u = x.ln() - scale.ln();
                let u = x / scale;
                if !u.is_finite() {
                    return 0.0;
                }
                ((shape - 1.0) * ln_u - u - ln_gamma(*shape) - scale.ln()).exp()
            }
            Self::Weibull { shape, scale } => {
                let ln_u = x.ln() - scale.ln();
                let u_pow = (shape * ln_u).exp();
                if !u_pow.is_finite() {
                    return 0.0;
                }
                (shape.ln() - scale.ln() + (shape - 1.0) * ln_u - u_pow).exp()
            }
            Self::Loglogistic { alpha, beta } => {
                let ln_u = x.ln() - beta.ln();
                let t = alpha * ln_u;
                let log_denom = if t > 0.0 {
                    t + (-t).exp().ln_1p()
                } else {
                    t.exp().ln_1p()
                };
                (alpha.ln() - beta.ln() + (alpha - 1.0) * ln_u - 2.0 * log_denom).exp()
            }
        }
    }

    /// Log probability density `ln f(x)` evaluated directly in log-space without
    /// linear-space underflow. Returns `-∞` outside the positive support and `NaN` for `NaN`.
    pub fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        match self {
            Self::Lognormal { mu, sigma } => {
                let ln_x = x.ln();
                let z = (ln_x - mu) / sigma;
                -0.5 * z * z - ln_x - (sigma * TAU.sqrt()).ln()
            }
            Self::Pareto { alpha, theta } => {
                let ln_ratio = (x / theta).ln_1p();
                alpha.ln() - theta.ln() - (alpha + 1.0) * ln_ratio
            }
            Self::SingleParameterPareto { alpha, theta } => {
                if x < *theta {
                    f64::NEG_INFINITY
                } else {
                    alpha.ln() + alpha * theta.ln() - (alpha + 1.0) * x.ln()
                }
            }
            Self::Exponential { mean } => -x / mean - mean.ln(),
            Self::MixedExponential { weights, means } => {
                let mut max_t = f64::NEG_INFINITY;
                for (&w, &m) in weights.iter().zip(means.iter()) {
                    let t = w.ln() - m.ln() - x / m;
                    if t > max_t {
                        max_t = t;
                    }
                }
                if !max_t.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sum: f64 = weights
                    .iter()
                    .zip(means.iter())
                    .map(|(&w, &m)| (w.ln() - m.ln() - x / m - max_t).exp())
                    .sum();
                max_t + sum.ln()
            }
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= 1e-12 {
                    -x / beta - beta.ln()
                } else {
                    -(1.0 / xi + 1.0) * (xi * x / beta).ln_1p() - beta.ln()
                }
            }
            Self::Gamma { shape, scale } => {
                let ln_u = x.ln() - scale.ln();
                let u = x / scale;
                if u.is_finite() {
                    (shape - 1.0) * ln_u - u - ln_gamma(*shape) - scale.ln()
                } else {
                    f64::NEG_INFINITY
                }
            }
            Self::Weibull { shape, scale } => {
                let ln_u = x.ln() - scale.ln();
                let u_pow = (shape * ln_u).exp();
                if u_pow.is_finite() {
                    shape.ln() - scale.ln() + (shape - 1.0) * ln_u - u_pow
                } else {
                    f64::NEG_INFINITY
                }
            }
            Self::Loglogistic { alpha, beta } => {
                let ln_u = x.ln() - beta.ln();
                let t = alpha * ln_u;
                let log_denom = if t > 0.0 {
                    t + (-t).exp().ln_1p()
                } else {
                    t.exp().ln_1p()
                };
                alpha.ln() - beta.ln() + (alpha - 1.0) * ln_u - 2.0 * log_denom
            }
        }
    }

    /// Log survival probability `ln S(x)` evaluated directly in log-space without
    /// linear-space underflow.
    pub fn ln_survival(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        if x.is_infinite() {
            return f64::NEG_INFINITY;
        }
        match self {
            Self::Lognormal { mu, sigma } => {
                let z = (x.ln() - mu) / sigma;
                log_normal_survival(z)
            }
            Self::Pareto { alpha, theta } => -alpha * (x / theta).ln_1p(),
            Self::SingleParameterPareto { alpha, theta } => {
                if x <= *theta {
                    0.0
                } else {
                    alpha * (theta.ln() - x.ln())
                }
            }
            Self::Exponential { mean } => -x / mean,
            Self::MixedExponential { weights, means } => {
                let mut max_t = f64::NEG_INFINITY;
                for (&w, &m) in weights.iter().zip(means.iter()) {
                    let t = w.ln() - x / m;
                    if t > max_t {
                        max_t = t;
                    }
                }
                if !max_t.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let sum: f64 = weights
                    .iter()
                    .zip(means.iter())
                    .map(|(&w, &m)| (w.ln() - x / m - max_t).exp())
                    .sum();
                max_t + sum.ln()
            }
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= 1e-12 {
                    -x / beta
                } else {
                    -(xi * x / beta).ln_1p() / xi
                }
            }
            Self::Gamma { shape, scale } => log_gamma_q(*shape, x / scale),
            Self::Weibull { shape, scale } => {
                let u_pow = (shape * (x.ln() - scale.ln())).exp();
                if u_pow.is_finite() {
                    -u_pow
                } else {
                    f64::NEG_INFINITY
                }
            }
            Self::Loglogistic { alpha, beta } => {
                let t = alpha * (x.ln() - beta.ln());
                if t > 0.0 {
                    -(t + (-t).exp().ln_1p())
                } else {
                    -(t.exp().ln_1p())
                }
            }
        }
    }

    /// Ground-up unlimited mean `E[X]`, or `None` when the first moment diverges
    /// (Pareto `alpha <= 1` or GPD `xi >= 1`).
    pub fn unbounded_mean(&self) -> Option<f64> {
        let mean = match self {
            Self::Lognormal { mu, sigma } => Some((mu + 0.5 * sigma * sigma).exp()),
            Self::Pareto { alpha, theta } => {
                if *alpha > 1.0 {
                    Some(theta / (alpha - 1.0))
                } else {
                    None
                }
            }
            Self::SingleParameterPareto { alpha, theta } => {
                if *alpha > 1.0 {
                    Some(alpha * theta / (alpha - 1.0))
                } else {
                    None
                }
            }
            Self::Exponential { mean } => Some(*mean),
            Self::MixedExponential { weights, means } => {
                Some(weights.iter().zip(means.iter()).map(|(&w, &m)| w * m).sum())
            }
            Self::GeneralizedPareto { xi, beta } => {
                if *xi < 1.0 {
                    Some(beta / (1.0 - xi))
                } else {
                    None
                }
            }
            Self::Gamma { shape, scale } => Some(shape * scale),
            Self::Weibull { shape, scale } => Some(scale * ln_gamma(1.0 + 1.0 / shape).exp()),
            Self::Loglogistic { alpha, beta } => {
                if *alpha > 1.0 {
                    let ratio = std::f64::consts::PI / alpha;
                    Some(beta * ratio / ratio.sin())
                } else {
                    None
                }
            }
        };
        mean.filter(|m| m.is_finite())
    }

    /// Exact closed-form Limited Expected Value `E[X ∧ limit]`
    /// (Klugman, Panjer & Willmot, Appendix A; Lee 1988).
    pub fn limited_expected_value(&self, limit: f64) -> Result<f64, CoreError> {
        self.validate()?;
        if !limit.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if limit < 0.0 {
            return Err(CoreError::Negative);
        }
        if limit == 0.0 {
            return Ok(0.0);
        }

        let lev = match self {
            Self::Lognormal { mu, sigma } => lognormal_lev(*mu, *sigma, limit),
            Self::Pareto { alpha, theta } => {
                let ln_ratio = (limit / theta).ln_1p();
                if (alpha - 1.0).abs() <= 1e-10 {
                    theta * ln_ratio
                } else {
                    let am1 = alpha - 1.0;
                    theta * -((-am1 * ln_ratio).exp_m1()) / am1
                }
            }
            Self::SingleParameterPareto { alpha, theta } => {
                if limit <= *theta {
                    limit
                } else {
                    let ln_ratio = (limit / theta).ln();
                    if (alpha - 1.0).abs() <= 1e-10 {
                        theta * (1.0 + ln_ratio)
                    } else {
                        let am1 = alpha - 1.0;
                        theta + theta * -((-am1 * ln_ratio).exp_m1()) / am1
                    }
                }
            }
            Self::Exponential { mean } => mean * -((-limit / mean).exp_m1()),
            Self::MixedExponential { weights, means } => weights
                .iter()
                .zip(means.iter())
                .map(|(&w, &m)| w * m * -((-limit / m).exp_m1()))
                .sum(),
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= 1e-10 {
                    beta * -((-limit / beta).exp_m1())
                } else {
                    let ln_u = (xi * limit / beta).ln_1p();
                    if (xi - 1.0).abs() <= 1e-10 {
                        beta * ln_u
                    } else {
                        let omx = 1.0 - xi;
                        beta * -(((-omx / xi) * ln_u).exp_m1()) / omx
                    }
                }
            }
            Self::Gamma { shape, scale } => {
                let u = limit / scale;
                let p1 = gamma_p(shape + 1.0, u);
                let term1 = if p1 == 0.0 {
                    0.0
                } else {
                    let m = shape * scale;
                    if m.is_finite() {
                        m * p1
                    } else {
                        (shape.ln() + scale.ln() + p1.ln()).exp()
                    }
                };
                term1 + limit * gamma_q(*shape, u)
            }
            Self::Weibull { shape, scale } => {
                let a = 1.0 + 1.0 / shape;
                let ln_m = scale.ln() + ln_gamma(a);
                let u = (shape * (limit.ln() - scale.ln())).exp();
                if ln_m.is_finite() && ln_m < 700.0 && u.is_finite() {
                    ln_m.exp() * gamma_p(a, u) + limit * (-u).exp()
                } else {
                    let anchors = [(*scale).min(limit)];
                    integrate_finite(|x| self.survival(x), 0.0, limit, &anchors, 0.0)?
                }
            }
            Self::Loglogistic { alpha, beta } => {
                if *alpha > 1.0 {
                    let u_pow = (alpha * (limit.ln() - beta.ln())).exp();
                    let ratio = std::f64::consts::PI / alpha;
                    let mean = beta * ratio / ratio.sin();
                    if u_pow.is_infinite() {
                        mean
                    } else {
                        let w = u_pow / (1.0 + u_pow);
                        mean * regularized_incomplete_beta(w, 1.0 + 1.0 / alpha, 1.0 - 1.0 / alpha)
                            + limit / (1.0 + u_pow)
                    }
                } else {
                    integrate_finite(|x| self.survival(x), 0.0, limit, &[*beta], 0.0)?
                }
            }
        };
        if !lev.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(lev.clamp(0.0, limit))
    }

    /// Expected loss in layer `[attachment, attachment + limit]`:
    /// `E[min(max(X - attachment, 0), limit)] = ∫_a^{a+l} S(x) dx`.
    ///
    /// Evaluated with **direct closed forms** of the survival integral (never
    /// as the difference `LEV(a + l) − LEV(a)` of two nearly equal numbers), so
    /// high layers retain full relative precision:
    ///
    /// * Exponential / Mixed Exponential: `θ e^{-a/θ} (1 − e^{-l/θ})` via `exp_m1`.
    /// * Pareto (Lomax): `(a + θ) S(a) (1 − r^{1-α}) / (α − 1)`, `r = 1 + l / (a + θ)`,
    ///   via `ln_1p` / `exp_m1` (`α = 1`: `(a + θ) S(a) ln r`).
    /// * Single-parameter Pareto: the same form above `θ` plus the flat
    ///   `S = 1` segment below `θ`.
    /// * GPD: `(β + ξ a) S(a) (1 − r^{-(1-ξ)/ξ}) / (1 − ξ)`, `r = 1 + ξ l / (β + ξ a)`.
    /// * Lognormal: complementary-tail form
    ///   `E[(X − a)_+] − E[(X − a − l)_+]` with `E[(X − c)_+] = e^{μ+σ²/2} Q(z_c − σ) − c Q(z_c)`
    ///   evaluated in log space (no `e^{μ+σ²/2}` overflow); narrow layers
    ///   (`l <= 0.01 a`) use 8-point Gauss–Legendre on `S`.
    pub fn layer_expected_loss(&self, attachment: f64, limit: f64) -> Result<f64, CoreError> {
        self.validate()?;
        if !attachment.is_finite() || !limit.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if attachment < 0.0 || limit < 0.0 {
            return Err(CoreError::Negative);
        }
        if limit == 0.0 {
            return Ok(0.0);
        }
        let a = attachment;
        let l = limit;
        let layer = match self {
            Self::Lognormal { mu, sigma } => lognormal_layer(*mu, *sigma, a, l),
            Self::Pareto { alpha, theta } => lomax_layer(*alpha, *theta, a, l),
            Self::SingleParameterPareto { alpha, theta } => {
                let top = a + l;
                if top <= *theta {
                    l
                } else if a >= *theta {
                    spp_tail_layer(*alpha, *theta, a, l)
                } else {
                    (theta - a) + spp_tail_layer(*alpha, *theta, *theta, top - theta)
                }
            }
            Self::Exponential { mean } => exponential_layer(*mean, a, l),
            Self::MixedExponential { weights, means } => weights
                .iter()
                .zip(means.iter())
                .map(|(&w, &m)| w * exponential_layer(m, a, l))
                .sum(),
            Self::GeneralizedPareto { xi, beta } => gpd_layer(*xi, *beta, a, l),
            Self::Gamma { .. } | Self::Weibull { .. } | Self::Loglogistic { .. } => {
                let top = a + l;
                if !top.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                let mut anchors = Vec::with_capacity(6);
                for &p in &[0.1, 0.5, 0.9, 0.99, 0.999] {
                    if let Ok(q) = self.quantile(p)
                        && q > a
                        && q < top
                    {
                        anchors.push(q);
                    }
                }
                if let Some(m) = self.unbounded_mean()
                    && m > a
                    && m < top
                {
                    anchors.push(m);
                }
                integrate_finite(|x| self.survival(x), a, top, &anchors, 0.0)?
            }
        };
        if !layer.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(layer.clamp(0.0, l))
    }

    /// Expected loss in the typed [`crate::layers::LayerSpec`] layer.
    pub fn layer_expected_loss_spec(
        &self,
        layer: crate::layers::LayerSpec,
    ) -> Result<f64, CoreError> {
        self.layer_expected_loss(layer.attachment, layer.limit)
    }

    /// Expected excess loss `E[(X - retention)_+] = ∫_retention^∞ S(x) dx`,
    /// computed directly from the survival-integral closed form (no
    /// `E[X] − E[X ∧ retention]` cancellation).
    ///
    /// Returns [`CoreError::InvalidParameter`] when the unlimited mean
    /// diverges (Pareto `α <= 1`, GPD `ξ >= 1`).
    pub fn excess_expected_value(&self, retention: f64) -> Result<f64, CoreError> {
        self.validate()?;
        if !retention.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if retention < 0.0 {
            return Err(CoreError::Negative);
        }
        let mean = self.unbounded_mean().ok_or(CoreError::InvalidParameter(
            "excess expected value requires a finite unbounded mean",
        ))?;
        let a = retention;
        let excess = match self {
            Self::Lognormal { mu, sigma } => lognormal_excess(*mu, *sigma, a),
            Self::Pareto { alpha, theta } => {
                (a + theta) * lomax_survival(*alpha, *theta, a) / (alpha - 1.0)
            }
            Self::SingleParameterPareto { alpha, theta } => {
                if a >= *theta {
                    a * (theta / a).powf(*alpha) / (alpha - 1.0)
                } else {
                    (theta - a) + theta / (alpha - 1.0)
                }
            }
            Self::Exponential { mean } => mean * (-a / mean).exp(),
            Self::MixedExponential { weights, means } => weights
                .iter()
                .zip(means.iter())
                .map(|(&w, &m)| w * m * (-a / m).exp())
                .sum(),
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= GPD_EXPONENTIAL_XI {
                    beta * (-a / beta).exp()
                } else {
                    (beta + xi * a) * gpd_survival(*xi, *beta, a) / (1.0 - xi)
                }
            }
            Self::Gamma { shape, scale } => {
                let u = a / scale;
                (shape * scale * gamma_q(shape + 1.0, u) - a * gamma_q(*shape, u)).max(0.0)
            }
            Self::Weibull { shape, scale } => {
                let k = 1.0 + 1.0 / shape;
                let u = (a / scale).powf(*shape);
                (scale * ln_gamma(k).exp() * gamma_q(k, u) - a * (-u).exp()).max(0.0)
            }
            Self::Loglogistic { alpha, beta } => {
                let u_pow = (alpha * (a.ln() - beta.ln())).exp();
                if u_pow.is_infinite() {
                    0.0
                } else {
                    let one_minus_w = 1.0 / (1.0 + u_pow);
                    let ratio = std::f64::consts::PI / alpha;
                    let m = beta * ratio / ratio.sin();
                    (m * regularized_incomplete_beta(
                        one_minus_w,
                        1.0 - 1.0 / alpha,
                        1.0 + 1.0 / alpha,
                    ) - a * one_minus_w)
                        .max(0.0)
                }
            }
        };
        if !excess.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(excess.clamp(0.0, mean))
    }

    /// Excess ratio `R(retention) = E[(X - retention)_+] / E[X]`, computed
    /// from [`Self::excess_expected_value`] (full relative precision for high
    /// retentions).
    pub fn excess_ratio(&self, retention: f64) -> Result<f64, CoreError> {
        self.validate()?;
        let mean = self.unbounded_mean().ok_or(CoreError::InvalidParameter(
            "excess ratio requires a finite unbounded mean",
        ))?;
        let excess = self.excess_expected_value(retention)?;
        Ok((excess / mean).clamp(0.0, 1.0))
    }

    /// Layer loss share `(R(a) − R(a + l)) = E[layer] / E[X]`, computed from the
    /// direct layer closed form (no difference of excess ratios).
    pub fn layer_ratio(&self, attachment: f64, limit: f64) -> Result<f64, CoreError> {
        self.validate()?;
        let mean = self.unbounded_mean().ok_or(CoreError::InvalidParameter(
            "layer ratio requires a finite unbounded mean",
        ))?;
        let layer = self.layer_expected_loss(attachment, limit)?;
        Ok((layer / mean).clamp(0.0, 1.0))
    }

    /// Shorthand for [`Self::limited_expected_value`] (`E[X ∧ limit]`).
    #[inline]
    pub fn lev(&self, limit: f64) -> Result<f64, CoreError> {
        self.limited_expected_value(limit)
    }

    /// Shorthand for [`Self::layer_expected_loss_spec`] (`E[min(max(X - a, 0), L)]`).
    #[inline]
    pub fn layer(&self, spec: crate::layers::LayerSpec) -> Result<f64, CoreError> {
        self.layer_expected_loss_spec(spec)
    }

    /// Increased Limit Factor `ILF(limit, basic_limit) = E[X ∧ limit] / E[X ∧ basic_limit]`.
    pub fn ilf(&self, limit: f64, basic_limit: f64) -> Result<f64, CoreError> {
        if !basic_limit.is_finite() || basic_limit <= 0.0 {
            return Err(CoreError::InvalidParameter("basic_limit must be > 0"));
        }
        let num = self.limited_expected_value(limit)?;
        let den = self.limited_expected_value(basic_limit)?;
        if den <= 0.0 || !den.is_finite() {
            return Err(CoreError::DivideByZero("basic limit LEV"));
        }
        Ok(num / den)
    }

    /// Quantile function `F⁻¹(p)` for `p in (0, 1)` (`0.0` at `p = 0.0`).
    pub fn quantile(&self, p: f64) -> Result<f64, CoreError> {
        self.validate()?;
        if !p.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if !(0.0..1.0).contains(&p) {
            return Err(CoreError::InvalidProbability { value: p });
        }
        if p == 0.0 {
            return Ok(match self {
                Self::SingleParameterPareto { theta, .. } => *theta,
                _ => 0.0,
            });
        }
        let q = match self {
            Self::Lognormal { mu, sigma } => (mu + sigma * inv_normal_cdf(p)).exp(),
            Self::Pareto { alpha, theta } => theta * ((-(-p).ln_1p() / alpha).exp_m1()),
            Self::SingleParameterPareto { alpha, theta } => theta * (1.0 - p).powf(-1.0 / alpha),
            Self::Exponential { mean } => -mean * (-p).ln_1p(),
            Self::GeneralizedPareto { xi, beta } => {
                if xi.abs() <= GPD_EXPONENTIAL_XI {
                    -beta * (-p).ln_1p()
                } else {
                    (beta / xi) * ((-xi * (-p).ln_1p()).exp_m1())
                }
            }
            Self::Weibull { shape, scale } => scale * (-(-p).ln_1p()).powf(1.0 / shape),
            Self::Loglogistic { alpha, beta } => beta * (p / (1.0 - p)).powf(1.0 / alpha),
            Self::Gamma { .. } | Self::MixedExponential { .. } => {
                // Nonnegative IEEE-754 encodings preserve numeric order. Bisection
                // over the encodings also reaches subnormals within 63 steps.
                let below = |x| {
                    if p <= 0.5 {
                        self.cdf(x) < p
                    } else {
                        self.survival(x) > 1.0 - p
                    }
                };
                if below(f64::MAX) {
                    return Err(CoreError::NotFinite);
                }
                let mut lo = 0_u64;
                let mut hi = f64::MAX.to_bits();
                while hi - lo > 1 {
                    let mid = lo + (hi - lo) / 2;
                    if below(f64::from_bits(mid)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                f64::from_bits(hi)
            }
        };
        if !q.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(q)
    }

    /// Draw one random severity variate using [`DeterministicRng`].
    pub fn sample(&self, rng: &mut DeterministicRng) -> Result<f64, CoreError> {
        self.validate()?;
        let x = match self {
            Self::Lognormal { mu, sigma } => (mu + sigma * rng.next_standard_normal()).exp(),
            Self::Gamma { shape, scale } => rng.sample_gamma(*shape, *scale),
            Self::MixedExponential { weights, means } => {
                let u = rng.next_open01();
                let mut acc = 0.0;
                let mut chosen = *means.last().ok_or(CoreError::ShapeMismatch)?;
                for (&w, &m) in weights.iter().zip(means.iter()) {
                    acc += w;
                    if u <= acc {
                        chosen = m;
                        break;
                    }
                }
                -chosen * rng.next_open01().ln()
            }
            _ => self.quantile(rng.next_open01())?,
        };
        if !x.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(x)
    }
}
