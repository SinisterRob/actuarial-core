//! Claim-count frequency distributions: Panjer `(a, b, 0)` class, zero-modified /
//! zero-truncated `(a, b, 1)` class, exact PMF/CDF/PGF evaluation, deterministic
//! sampling, and count-data parameter fitting (Klugman, Panjer & Willmot, Ch. 6).

use crate::error::CoreError;
use crate::rng::DeterministicRng;
use crate::special::{gamma_q, ln_gamma, regularized_incomplete_beta};

/// Upper exclusive `f64` bound for exact conversion to `u64` (`2^64`).
const U64_EXCLUSIVE_BOUND: f64 = 18_446_744_073_709_551_616_u128 as f64;

pub use crate::aggregate_loss::FrequencyDistribution;

/// Evaluate the exact probability mass `P(N = k)` for a Panjer `(a, b, 0)`
/// [`FrequencyDistribution`].
pub fn frequency_pmf(freq: FrequencyDistribution, k: u64) -> Result<f64, CoreError> {
    freq.validate()?;
    let kf = k as f64;
    let p = match freq {
        FrequencyDistribution::Poisson { lambda } => {
            (-lambda + kf * lambda.ln() - ln_gamma(kf + 1.0)).exp()
        }
        FrequencyDistribution::Binomial { m, q } => {
            if k > m {
                return Ok(0.0);
            }
            let mf = m as f64;
            let ln_binom = ln_gamma(mf + 1.0) - ln_gamma(kf + 1.0) - ln_gamma(mf - kf + 1.0);
            (ln_binom + kf * q.ln() + (mf - kf) * (-q).ln_1p()).exp()
        }
        FrequencyDistribution::NegativeBinomial { r, beta } => {
            let ln_coeff = ln_gamma(r + kf) - ln_gamma(r) - ln_gamma(kf + 1.0);
            let ln_p = -beta.ln_1p();
            let ln_q = (beta / (1.0 + beta)).ln();
            (ln_coeff + r * ln_p + kf * ln_q).exp()
        }
    };
    Ok(if p.is_finite() {
        p.clamp(0.0, 1.0)
    } else {
        0.0
    })
}

/// Evaluate the exact cumulative probability `P(N <= k)` for a Panjer `(a, b, 0)`
/// [`FrequencyDistribution`] in `O(1)` time via regularized incomplete gamma / beta functions.
pub fn frequency_cdf(freq: FrequencyDistribution, k: u64) -> Result<f64, CoreError> {
    freq.validate()?;
    if k == u64::MAX {
        return Ok(1.0);
    }
    let kf = k as f64;
    let cdf = match freq {
        FrequencyDistribution::Poisson { lambda } => gamma_q(kf + 1.0, lambda),
        FrequencyDistribution::Binomial { m, q } => {
            if k >= m {
                return Ok(1.0);
            }
            regularized_incomplete_beta(1.0 - q, (m - k) as f64, kf + 1.0)
        }
        FrequencyDistribution::NegativeBinomial { r, beta } => {
            regularized_incomplete_beta(1.0 / (1.0 + beta), r, kf + 1.0)
        }
    };
    if !cdf.is_finite() {
        return Err(CoreError::NotFinite);
    }
    Ok(cdf.clamp(0.0, 1.0))
}

fn checked_f64_to_u64(v: f64) -> Result<u64, CoreError> {
    if !v.is_finite() || v < 0.0 || v >= U64_EXCLUSIVE_BOUND {
        return Err(CoreError::NotFinite);
    }
    Ok(v as u64)
}

/// Draw one random claim count from a Panjer `(a, b, 0)` [`FrequencyDistribution`]
/// using [`DeterministicRng`].
pub fn sample_frequency(
    freq: FrequencyDistribution,
    rng: &mut DeterministicRng,
) -> Result<u64, CoreError> {
    freq.validate()?;
    match freq {
        FrequencyDistribution::Poisson { lambda } => {
            checked_f64_to_u64(rng.sample_poisson(lambda).round())
        }
        FrequencyDistribution::Binomial { m, q } => {
            if m <= 64 {
                let mut count = 0u64;
                for _ in 0..m {
                    if rng.next_open01() < q {
                        count += 1;
                    }
                }
                Ok(count)
            } else {
                // Exploit symmetry Bin(m, q) == m - Bin(m, 1 - q) so the
                // inverse-CDF branch always has mean <= 30.0 near k = 0.
                let flipped = q > 0.5;
                let q_eff = if flipped { 1.0 - q } else { q };
                let mf = m as f64;
                let mean = mf * q_eff;
                let draw = if mean > 30.0 {
                    let sd = (mean * (1.0 - q_eff)).sqrt();
                    let z = rng.next_standard_normal();
                    let raw = (mean + sd * z).round();
                    if raw <= 0.0 {
                        0
                    } else if raw >= mf || raw >= U64_EXCLUSIVE_BOUND {
                        m
                    } else {
                        (raw as u64).min(m)
                    }
                } else {
                    let u = rng.next_open01();
                    let eff_freq = FrequencyDistribution::Binomial { m, q: q_eff };
                    let mut cdf = 0.0;
                    let mut chosen = m;
                    for k in 0..=m {
                        cdf += frequency_pmf(eff_freq, k)?;
                        if u <= cdf || cdf >= 1.0 - 1e-15 {
                            chosen = k;
                            break;
                        }
                    }
                    chosen
                };
                Ok(if flipped { m - draw } else { draw })
            }
        }
        FrequencyDistribution::NegativeBinomial { r, beta } => {
            // Gamma-Poisson mixture: Lambda ~ Gamma(r, beta), N | Lambda ~ Poisson(Lambda).
            let lam = rng.sample_gamma(r, beta);
            if !lam.is_finite() {
                return Err(CoreError::NotFinite);
            }
            checked_f64_to_u64(rng.sample_poisson(lam).round())
        }
    }
}

/// Fit a `Poisson(lambda)` distribution by exact MLE (`lambda = mean(counts)`).
pub fn fit_poisson(counts: &[u64]) -> Result<FrequencyDistribution, CoreError> {
    if counts.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let sum: f64 = counts.iter().map(|&c| c as f64).sum();
    let lambda = sum / counts.len() as f64;
    if !(lambda > 0.0) || !lambda.is_finite() {
        return Err(CoreError::NonPositive("sample mean claim count"));
    }
    Ok(FrequencyDistribution::Poisson { lambda })
}

/// Fit a `NegativeBinomial(r, beta)` distribution by method of moments
/// (requires overdispersion: sample variance strictly greater than sample mean).
pub fn fit_negative_binomial_mom(counts: &[u64]) -> Result<FrequencyDistribution, CoreError> {
    if counts.len() < 2 {
        return Err(CoreError::ShapeMismatch);
    }
    let n = counts.len() as f64;
    let mean = counts.iter().map(|&c| c as f64).sum::<f64>() / n;
    let var = counts
        .iter()
        .map(|&c| {
            let d = c as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    FrequencyDistribution::negative_binomial_from_mean_variance(mean, var)
}

/// Zero-modified and zero-truncated `(a, b, 1)` frequency distributions
/// (Klugman, Panjer & Willmot, §6.6).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ZeroModifiedFrequency {
    /// Zero-truncated Poisson(`lambda > 0`): `P(N = 0) = 0`.
    ZeroTruncatedPoisson {
        /// Underlying Poisson rate `lambda > 0`.
        lambda: f64,
    },
    /// Zero-modified Poisson(`p0 in [0, 1)`, `lambda > 0`): `P(N = 0) = p0`.
    ZeroModifiedPoisson {
        /// Modified probability mass at zero `p0 in [0, 1)`.
        p0: f64,
        /// Underlying Poisson rate `lambda > 0`.
        lambda: f64,
    },
    /// Zero-truncated Negative Binomial(`r > 0`, `beta > 0`): `P(N = 0) = 0`.
    ZeroTruncatedNegativeBinomial {
        /// Shape parameter `r > 0`.
        r: f64,
        /// Scale parameter `beta > 0`.
        beta: f64,
    },
    /// Zero-modified Negative Binomial(`p0 in [0, 1)`, `r > 0`, `beta > 0`): `P(N = 0) = p0`.
    ZeroModifiedNegativeBinomial {
        /// Modified probability mass at zero `p0 in [0, 1)`.
        p0: f64,
        /// Shape parameter `r > 0`.
        r: f64,
        /// Scale parameter `beta > 0`.
        beta: f64,
    },
}

impl ZeroModifiedFrequency {
    /// Validate distribution parameters.
    pub fn validate(&self) -> Result<(), CoreError> {
        match *self {
            Self::ZeroTruncatedPoisson { lambda } => {
                FrequencyDistribution::Poisson { lambda }.validate()
            }
            Self::ZeroModifiedPoisson { p0, lambda } => {
                if !p0.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if !(0.0..1.0).contains(&p0) {
                    return Err(CoreError::InvalidProbability { value: p0 });
                }
                FrequencyDistribution::Poisson { lambda }.validate()
            }
            Self::ZeroTruncatedNegativeBinomial { r, beta } => {
                FrequencyDistribution::NegativeBinomial { r, beta }.validate()
            }
            Self::ZeroModifiedNegativeBinomial { p0, r, beta } => {
                if !p0.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                if !(0.0..1.0).contains(&p0) {
                    return Err(CoreError::InvalidProbability { value: p0 });
                }
                FrequencyDistribution::NegativeBinomial { r, beta }.validate()
            }
        }
    }

    fn base_and_p0(self) -> (FrequencyDistribution, f64) {
        match self {
            Self::ZeroTruncatedPoisson { lambda } => {
                (FrequencyDistribution::Poisson { lambda }, 0.0)
            }
            Self::ZeroModifiedPoisson { p0, lambda } => {
                (FrequencyDistribution::Poisson { lambda }, p0)
            }
            Self::ZeroTruncatedNegativeBinomial { r, beta } => {
                (FrequencyDistribution::NegativeBinomial { r, beta }, 0.0)
            }
            Self::ZeroModifiedNegativeBinomial { p0, r, beta } => {
                (FrequencyDistribution::NegativeBinomial { r, beta }, p0)
            }
        }
    }

    /// Stable evaluation of `1 - P_base(N = 0) = -expm1(ln P_base(0))`.
    #[inline]
    fn one_minus_base_p0(base: FrequencyDistribution) -> Result<f64, CoreError> {
        let om = -base.ln_pgf_real(0.0).exp_m1();
        if !(om > 0.0) || !om.is_finite() {
            return Err(CoreError::DivideByZero("1 - p_0"));
        }
        Ok(om)
    }

    /// Exact probability mass `P(N = k)`.
    pub fn pmf(self, k: u64) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        if k == 0 {
            return Ok(p0_mod);
        }
        let one_minus_base_p0 = Self::one_minus_base_p0(base)?;
        let pk = frequency_pmf(base, k)?;
        Ok(((1.0 - p0_mod) / one_minus_base_p0 * pk).clamp(0.0, 1.0))
    }

    /// Exact theoretical mean `E[N]`.
    pub fn mean(self) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        let one_minus_base_p0 = Self::one_minus_base_p0(base)?;
        let m = (1.0 - p0_mod) * (base.mean() / one_minus_base_p0);
        if !m.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(m)
    }

    /// Exact theoretical variance `Var(N)`.
    pub fn variance(self) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        let one_minus_base_p0 = Self::one_minus_base_p0(base)?;
        let c = (1.0 - p0_mod) / one_minus_base_p0;
        let var = if let FrequencyDistribution::Poisson { lambda } = base {
            // Var(N) = c * lambda * (1 + lambda * (1 - c)), where
            // 1 - c = (p0_mod - e^{-lambda}) / (1 - e^{-lambda}).
            if p0_mod == 0.0 {
                if lambda >= 710.0 {
                    lambda
                } else if lambda < 0.25 {
                    // Exact Bernoulli-number expansion of 1 - lambda / (exp(lambda) - 1)
                    // avoids catastrophic cancellation as lambda -> 0 (truncation < 4e-17).
                    let l2 = lambda * lambda;
                    let factor = lambda
                        * (0.5
                            - lambda
                                * (1.0 / 12.0
                                    - l2 * (1.0 / 720.0
                                        - l2 * (1.0 / 30_240.0
                                            - l2 * (1.0 / 1_209_600.0 - l2 / 47_900_160.0)))));
                    (c * lambda) * factor
                } else {
                    let exp_neg = (-lambda).exp();
                    (c * lambda) * (1.0 - (lambda * exp_neg) / one_minus_base_p0)
                }
            } else {
                let exp_neg = (-lambda).exp();
                let one_minus_c = (p0_mod - exp_neg) / one_minus_base_p0;
                c * lambda * (1.0 + lambda * one_minus_c)
            }
        } else {
            let base_mean = base.mean();
            let base_var = base.variance();
            let p0_base = base.pgf_real(0.0);
            let one_minus_c = (p0_mod - p0_base) / one_minus_base_p0;
            if one_minus_c == 0.0 {
                c * base_var
            } else {
                c * base_var + c * one_minus_c * (base_mean * base_mean)
            }
        };
        if !var.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(var.max(0.0))
    }

    /// Real probability generating function `P_N^M(z)` for `z in [0, 1]`.
    pub fn pgf_real(self, z: f64) -> Result<f64, CoreError> {
        self.validate()?;
        if !z.is_finite() {
            return Err(CoreError::NotFinite);
        }
        let (base, p0_mod) = self.base_and_p0();
        let one_minus_base_p0 = Self::one_minus_base_p0(base)?;
        let ln_p0 = base.ln_pgf_real(0.0);
        let ln_pz = base.ln_pgf_real(z);
        let diff = if ln_p0 > -700.0 && (ln_pz - ln_p0).is_finite() {
            ln_p0.exp() * (ln_pz - ln_p0).exp_m1()
        } else {
            base.pgf_real(z) - base.pgf_real(0.0)
        };
        let val = p0_mod + (1.0 - p0_mod) * (diff / one_minus_base_p0);
        if !val.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(val)
    }

    /// Draw one random claim count using [`DeterministicRng`].
    pub fn sample(self, rng: &mut DeterministicRng) -> Result<u64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        if p0_mod > 0.0 && rng.next_open01() < p0_mod {
            return Ok(0);
        }
        // Draw from the zero-truncated base distribution via rejection or exact inverse-CDF.
        let base_p0 = base.pgf_real(0.0);
        if base_p0 < 0.9 {
            loop {
                let k = sample_frequency(base, rng)?;
                if k > 0 {
                    return Ok(k);
                }
            }
        }
        // Rare-event regime (p0_base >= 0.9): fast linear scan then O(log k) exact CDF bisection.
        let u = rng.next_open01();
        let one_minus_base_p0 = Self::one_minus_base_p0(base)?;
        let scale = 1.0 / one_minus_base_p0;
        let mut cdf = 0.0;
        for k in 1..=1_024_u64 {
            cdf += scale * frequency_pmf(base, k)?;
            if u <= cdf {
                return Ok(k);
            }
        }
        // Bracket upper tail via O(1) exact `frequency_cdf`.
        let target = base_p0 + u * one_minus_base_p0;
        let mut lo = 1_024_u64;
        let mut hi = 2_048_u64;
        while hi < (u64::MAX / 2) && frequency_cdf(base, hi)? < target {
            lo = hi;
            hi *= 2;
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if frequency_cdf(base, mid)? < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(hi)
    }
}
