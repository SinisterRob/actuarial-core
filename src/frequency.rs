//! Claim-count frequency distributions: Panjer `(a, b, 0)` class, zero-modified /
//! zero-truncated `(a, b, 1)` class, exact PMF/CDF/PGF evaluation, deterministic
//! sampling, and count-data parameter fitting (Klugman, Panjer & Willmot, Ch. 6).

use crate::error::CoreError;
use crate::rng::DeterministicRng;
use crate::special::ln_gamma;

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
/// [`FrequencyDistribution`].
pub fn frequency_cdf(freq: FrequencyDistribution, k: u64) -> Result<f64, CoreError> {
    freq.validate()?;
    let mut acc = 0.0;
    for j in 0..=k {
        acc += frequency_pmf(freq, j)?;
        if acc >= 1.0 {
            return Ok(1.0);
        }
    }
    Ok(acc.clamp(0.0, 1.0))
}

/// Draw one random claim count from a Panjer `(a, b, 0)` [`FrequencyDistribution`]
/// using [`DeterministicRng`].
pub fn sample_frequency(
    freq: FrequencyDistribution,
    rng: &mut DeterministicRng,
) -> Result<u64, CoreError> {
    freq.validate()?;
    match freq {
        FrequencyDistribution::Poisson { lambda } => Ok(rng.sample_poisson(lambda).round() as u64),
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
                // Inverse-CDF walk starting from mode or Normal approx for huge m.
                let mean = m as f64 * q;
                let sd = (mean * (1.0 - q)).sqrt();
                if mean > 30.0 && (m as f64 - mean) > 30.0 {
                    let z = rng.next_standard_normal();
                    Ok((mean + sd * z).round().clamp(0.0, m as f64) as u64)
                } else {
                    let u = rng.next_open01();
                    let mut cdf = 0.0;
                    for k in 0..=m {
                        cdf += frequency_pmf(freq, k)?;
                        if u <= cdf {
                            return Ok(k);
                        }
                    }
                    Ok(m)
                }
            }
        }
        FrequencyDistribution::NegativeBinomial { r, beta } => {
            // Gamma-Poisson mixture: Lambda ~ Gamma(r, beta), N | Lambda ~ Poisson(Lambda).
            let lam = rng.sample_gamma(r, beta);
            if !lam.is_finite() {
                return Err(CoreError::NotFinite);
            }
            Ok(rng.sample_poisson(lam).round() as u64)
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

    /// Exact probability mass `P(N = k)`.
    pub fn pmf(self, k: u64) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        if k == 0 {
            return Ok(p0_mod);
        }
        let base_p0 = base.pgf_real(0.0);
        let one_minus_base_p0 = 1.0 - base_p0;
        if !(one_minus_base_p0 > 0.0) {
            return Err(CoreError::DivideByZero("1 - p_0"));
        }
        let pk = frequency_pmf(base, k)?;
        Ok(((1.0 - p0_mod) / one_minus_base_p0 * pk).clamp(0.0, 1.0))
    }

    /// Exact theoretical mean `E[N]`.
    pub fn mean(self) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        let scale = (1.0 - p0_mod) / (1.0 - base.pgf_real(0.0));
        Ok(scale * base.mean())
    }

    /// Exact theoretical variance `Var(N)`.
    pub fn variance(self) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        let scale = (1.0 - p0_mod) / (1.0 - base.pgf_real(0.0));
        let base_mean = base.mean();
        let base_e_n2 = base.variance() + base_mean * base_mean;
        let m = scale * base_mean;
        Ok((scale * base_e_n2 - m * m).max(0.0))
    }

    /// Real probability generating function `P_N^M(z)` for `z in [0, 1]`.
    pub fn pgf_real(self, z: f64) -> Result<f64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        let base_p0 = base.pgf_real(0.0);
        let scale = (1.0 - p0_mod) / (1.0 - base_p0);
        Ok(p0_mod + scale * (base.pgf_real(z) - base_p0))
    }

    /// Draw one random claim count using [`DeterministicRng`].
    pub fn sample(self, rng: &mut DeterministicRng) -> Result<u64, CoreError> {
        self.validate()?;
        let (base, p0_mod) = self.base_and_p0();
        if p0_mod > 0.0 && rng.next_open01() < p0_mod {
            return Ok(0);
        }
        // Draw from the zero-truncated base distribution via exact inverse-CDF / rejection.
        let base_p0 = base.pgf_real(0.0);
        if base_p0 < 0.9 {
            loop {
                let k = sample_frequency(base, rng)?;
                if k > 0 {
                    return Ok(k);
                }
            }
        }
        // Rare-event regime (p0_base >= 0.9): direct inverse-CDF on k >= 1.
        let u = rng.next_open01();
        let scale = 1.0 / (1.0 - base_p0);
        let mut cdf = 0.0;
        for k in 1..=10_000_u64 {
            cdf += scale * frequency_pmf(base, k)?;
            if u <= cdf {
                return Ok(k);
            }
        }
        Ok(1)
    }
}
