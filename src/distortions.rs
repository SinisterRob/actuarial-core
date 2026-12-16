//! Canonical concave distortion functions (CAS Monograph No. 15, Table 4.5),
//! Wang-*t* (parameter uncertainty), Esscher exponential tilting, and empirical
//! spectral risk measures.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::numerics::checked_weighted_mean;
use crate::special::{inv_normal_cdf, log_student_t_pdf, normal_cdf, student_t_cdf};
use crate::validate::validate_finite_slice;

/// Concave distortion function `g: [0, 1] -> [0, 1]` with `g(0) = 0` and `g(1) = 1`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Distortion {
    /// Constant Cost of Capital (CCoC): `g(s) = ν s + ι` for `s > 0`,
    /// where `ι = r / (1 + r)` and `ν = 1 / (1 + r)` (`r >= 0`).
    Ccoc {
        /// Target return on capital `r >= 0`.
        r: f64,
    },
    /// Proportional Hazard (PH) transform: `g(s) = s^α` with `0 < α <= 1`.
    ProportionalHazard {
        /// Shape parameter `α in (0, 1]`.
        alpha: f64,
    },
    /// Wang transform: `g(s) = Φ(Φ⁻¹(s) + λ)` with `λ >= 0`.
    Wang {
        /// Market price of risk `λ >= 0`.
        lambda: f64,
    },
    /// Wang-*t* transform (accounting for parameter uncertainty):
    /// `g(s) = T_ν(Φ⁻¹(s) + λ)` with `ν > 0` and `λ >= 0`.
    WangT {
        /// Market price of risk `λ >= 0`.
        lambda: f64,
        /// Student-*t* degrees of freedom `ν > 0`.
        df: f64,
    },
    /// Dual Moment transform: `g(s) = 1 - (1 - s)^β` with `β >= 1`.
    DualMoment {
        /// Shape parameter `β >= 1`.
        beta: f64,
    },
    /// Tail Value-at-Risk (TVaR) distortion: `g(s) = min(1, s / (1 - p))` with `p in [0, 1)`.
    Tvar {
        /// Confidence threshold `p in [0, 1)`.
        p: f64,
    },
}

impl Distortion {
    /// Validate distortion parameters.
    pub fn validate(&self) -> Result<(), CoreError> {
        match *self {
            Self::Ccoc { r } => {
                if !r.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if r < 0.0 {
                    return Err(CoreError::Negative);
                }
            }
            Self::ProportionalHazard { alpha } => {
                if !alpha.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if alpha <= 0.0 || alpha > 1.0 {
                    return Err(CoreError::InvalidParameter(
                        "ProportionalHazard alpha must lie in (0, 1]",
                    ));
                }
            }
            Self::Wang { lambda } => {
                if !lambda.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if lambda < 0.0 {
                    return Err(CoreError::Negative);
                }
            }
            Self::WangT { lambda, df } => {
                if !lambda.is_finite() || !df.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if lambda < 0.0 {
                    return Err(CoreError::Negative);
                }
                if df <= 0.0 {
                    return Err(CoreError::NonPositive("df"));
                }
            }
            Self::DualMoment { beta } => {
                if !beta.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if beta < 1.0 {
                    return Err(CoreError::InvalidParameter(
                        "DualMoment beta must be >= 1.0",
                    ));
                }
            }
            Self::Tvar { p } => {
                if !p.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if !(0.0..1.0).contains(&p) {
                    return Err(CoreError::InvalidProbability { value: p });
                }
            }
        }
        Ok(())
    }

    /// Evaluate `g(s)` for exceedance probability `s in [0, 1]`.
    #[inline]
    pub fn eval(&self, s: f64) -> f64 {
        if s.is_nan() {
            return f64::NAN;
        }
        if s <= 0.0 {
            return 0.0;
        }
        if s >= 1.0 {
            return 1.0;
        }
        match *self {
            Self::Ccoc { r } => {
                let nu = 1.0 / (1.0 + r);
                let iota = r / (1.0 + r);
                (nu * s + iota).clamp(0.0, 1.0)
            }
            Self::ProportionalHazard { alpha } => s.powf(alpha),
            Self::Wang { lambda } => normal_cdf(inv_normal_cdf(s) + lambda),
            Self::WangT { lambda, df } => student_t_cdf(inv_normal_cdf(s) + lambda, df),
            Self::DualMoment { beta } => -(beta * (-s).ln_1p()).exp_m1(),
            Self::Tvar { p } => (s / (1.0 - p)).min(1.0),
        }
    }

    /// Evaluate the closed-form derivative `g'(s)` for `s in (0, 1)`.
    #[inline]
    pub fn derivative(&self, s: f64) -> f64 {
        if s.is_nan() {
            return f64::NAN;
        }
        if !(s > 0.0 && s < 1.0) {
            return 0.0;
        }
        match *self {
            Self::Ccoc { r } => 1.0 / (1.0 + r),
            Self::ProportionalHazard { alpha } => alpha * s.powf(alpha - 1.0),
            Self::Wang { lambda } => {
                // φ(z + λ) / φ(z) = exp(-λ z - λ² / 2) in log-space (no underflow of φ(z)).
                let z = inv_normal_cdf(s);
                (-lambda * z - 0.5 * lambda * lambda).exp()
            }
            Self::WangT { lambda, df } => {
                // f_t(z + λ; df) / φ(z) evaluated in log-space.
                let z = inv_normal_cdf(s);
                let log_num = log_student_t_pdf(z + lambda, df);
                let log_den = -0.5 * z * z - 0.5 * std::f64::consts::TAU.ln();
                (log_num - log_den).exp()
            }
            Self::DualMoment { beta } => beta * (1.0 - s).powf(beta - 1.0),
            Self::Tvar { p } => {
                if s < 1.0 - p {
                    1.0 / (1.0 - p)
                } else {
                    0.0
                }
            }
        }
    }

    /// Zero-allocation slice evaluation writing `g(s[i])` into `out[i]`.
    pub fn eval_slice(&self, s: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        self.validate()?;
        if s.len() != out.len() {
            return Err(CoreError::ShapeMismatch);
        }
        for i in 0..s.len() {
            if s[i].is_nan() {
                return Err(CoreError::NotFinite);
            }
            out[i] = self.eval(s[i]);
        }
        Ok(())
    }
}

/// Evaluate the exact Choquet / spectral risk measure `ρ_g(X) = ∫ g(S_X(x)) dx`
/// on an equally-weighted empirical sample `samples`:
/// `ρ_g(X) = sum_{i=0}^{n-1} [g((n - i) / n) - g((n - i - 1) / n)] * x_(i)`.
pub fn spectral_risk_measure(samples: &[f64], distortion: &Distortion) -> Result<f64, CoreError> {
    distortion.validate()?;
    if samples.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(samples)?;
    let mut sorted = samples.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let nf = n as f64;
    let mut prev_g = distortion.eval(1.0);
    let mut pairs = Vec::with_capacity(n);
    for (i, &x) in sorted.iter().enumerate() {
        let next_s = (n - 1 - i) as f64 / nf;
        let next_g = distortion.eval(next_s);
        pairs.push((x, (prev_g - next_g).max(0.0)));
        prev_g = next_g;
    }
    checked_weighted_mean(pairs.into_iter())
}

/// Esscher exponential tilting weights `q_i = p_i exp(θ x_i) / sum_j p_j exp(θ x_j)`
/// using log-sum-exp shifting for numerical stability.
pub fn esscher_weights(losses: &[f64], probs: &[f64], theta: f64) -> Result<Vec<f64>, CoreError> {
    if losses.is_empty() || losses.len() != probs.len() {
        return Err(CoreError::ShapeMismatch);
    }
    if !theta.is_finite() {
        return Err(CoreError::NotFinite);
    }

    let mut max_exp = f64::NEG_INFINITY;
    for (&x, &p) in losses.iter().zip(probs) {
        if !x.is_finite() || !p.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if p < 0.0 {
            return Err(CoreError::Negative);
        }
        if p > 0.0 {
            let e = theta * x;
            if !e.is_finite() {
                return Err(CoreError::NotFinite);
            }
            if e > max_exp {
                max_exp = e;
            }
        }
    }
    if !max_exp.is_finite() {
        return Err(CoreError::InvalidParameter(
            "at least one state must have positive probability",
        ));
    }

    let mut unnorm = Vec::with_capacity(losses.len());
    let mut denom = 0.0;
    for (&x, &p) in losses.iter().zip(probs) {
        let w = if p > 0.0 {
            p * (theta * x - max_exp).exp()
        } else {
            0.0
        };
        unnorm.push(w);
        denom += w;
    }

    if denom <= 0.0 || !denom.is_finite() {
        return Err(CoreError::InvalidParameter(
            "Esscher normalizing constant underflowed or overflowed",
        ));
    }

    Ok(unnorm.into_iter().map(|w| w / denom).collect())
}
