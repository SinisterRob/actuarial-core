//! Parametric severity MLE fitting under left-truncation (deductibles) and
//! right-censoring (policy limits), with KS, Anderson–Darling, AIC, and BIC
//! goodness-of-fit diagnostics (Klugman, Panjer & Willmot, Ch. 13–15).

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::numerics::Compensated;
use crate::optimize::nelder_mead;
use crate::severity::SeverityDistribution;

/// A single individual claim severity observation, optionally left-truncated
/// (deductible / reporting threshold `left_truncation`) and/or right-censored
/// (policy limit hit when `right_censored == true`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SeverityObservation {
    /// Observed loss amount `x > 0` (at policy limit if `right_censored`).
    pub amount: f64,
    /// Optional left-truncation threshold `d >= 0` (`X > d` to be observed).
    pub left_truncation: f64,
    /// `true` if the loss was capped at `amount` (right-censored at policy limit).
    pub right_censored: bool,
}

impl SeverityObservation {
    /// Construct an uncensored, ground-up observation (`left_truncation = 0`, `right_censored = false`).
    #[inline]
    pub const fn uncensored(amount: f64) -> Self {
        Self {
            amount,
            left_truncation: 0.0,
            right_censored: false,
        }
    }

    /// Construct a right-censored (policy-limit) observation at `limit`.
    #[inline]
    pub const fn censored(limit: f64) -> Self {
        Self {
            amount: limit,
            left_truncation: 0.0,
            right_censored: true,
        }
    }

    /// Construct a left-truncated (excess of deductible) observation.
    #[inline]
    pub const fn truncated(amount: f64, deductible: f64, right_censored: bool) -> Self {
        Self {
            amount,
            left_truncation: deductible,
            right_censored,
        }
    }
}

/// Candidate parametric severity family for MLE fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SeverityFamily {
    /// Exponential(`mean`).
    Exponential,
    /// Lognormal(`mu`, `sigma`).
    Lognormal,
    /// Gamma(`shape`, `scale`).
    Gamma,
    /// Weibull(`shape`, `scale`).
    Weibull,
    /// Pareto Type II / Lomax(`alpha`, `theta`).
    Pareto,
    /// Log-logistic / Fisk(`alpha`, `beta`).
    Loglogistic,
    /// Generalized Pareto Distribution(`xi`, `beta`).
    GeneralizedPareto,
}

impl SeverityFamily {
    /// Number of free parameters `k` (used for AIC and BIC).
    #[inline]
    pub const fn n_params(self) -> usize {
        match self {
            Self::Exponential => 1,
            Self::Lognormal
            | Self::Gamma
            | Self::Weibull
            | Self::Pareto
            | Self::Loglogistic
            | Self::GeneralizedPareto => 2,
        }
    }
}

/// Goodness-of-fit diagnostics for a fitted severity distribution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GoodnessOfFit {
    /// Maximized log-likelihood `ℓ(θ̂)`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion `2 k - 2 ℓ`.
    pub aic: f64,
    /// Bayesian Information Criterion `k ln(n) - 2 ℓ`.
    pub bic: f64,
    /// Kolmogorov–Smirnov statistic `sup_x |F_n(x) - F(x)|` over uncensored observations (`NaN` if none).
    pub ks_statistic: f64,
    /// Anderson–Darling statistic `A²` over uncensored observations (`NaN` if none).
    pub ad_statistic: f64,
    /// Number of observations used in the fit.
    pub n_obs: usize,
    /// Number of right-censored observations.
    pub n_censored: usize,
}

/// Output of fitting one [`SeverityFamily`] by maximum likelihood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeverityFitResult {
    /// Fitted family tag.
    pub family: SeverityFamily,
    /// Fitted [`SeverityDistribution`].
    pub distribution: SeverityDistribution,
    /// Goodness-of-fit metrics (`log_likelihood`, `aic`, `bic`, `ks_statistic`, `ad_statistic`).
    pub gof: GoodnessOfFit,
    /// Whether the MLE optimizer converged cleanly.
    pub converged: bool,
}

fn validate_observations(obs: &[SeverityObservation]) -> Result<(usize, usize), CoreError> {
    if obs.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let mut n_uncensored = 0usize;
    let mut n_censored = 0usize;
    for o in obs {
        if !o.amount.is_finite() || !o.left_truncation.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if o.amount <= 0.0 {
            return Err(CoreError::NonPositive("observation amount"));
        }
        if o.left_truncation < 0.0 {
            return Err(CoreError::Negative);
        }
        if o.amount < o.left_truncation {
            return Err(CoreError::InvalidParameter(
                "observation amount must be >= left_truncation",
            ));
        }
        if o.right_censored {
            n_censored += 1;
        } else {
            n_uncensored += 1;
        }
    }
    if n_uncensored == 0 {
        return Err(CoreError::InvalidParameter(
            "severity MLE requires at least one uncensored observation",
        ));
    }
    Ok((n_uncensored, n_censored))
}

/// Evaluate exact left-truncated, right-censored log-likelihood for `dist` over `obs`
/// directly in log-space (no linear-space density/survival underflow).
pub fn severity_log_likelihood(
    dist: &SeverityDistribution,
    obs: &[SeverityObservation],
) -> Result<f64, CoreError> {
    dist.validate()?;
    let mut ll = Compensated::new();
    for o in obs {
        if !o.amount.is_finite() || !o.left_truncation.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if o.amount <= 0.0 {
            return Err(CoreError::NonPositive("observation amount"));
        }
        if o.left_truncation < 0.0 {
            return Err(CoreError::Negative);
        }
        if o.amount < o.left_truncation {
            return Err(CoreError::InvalidParameter(
                "observation amount must be >= left_truncation",
            ));
        }
        let mut contrib = if o.right_censored {
            dist.ln_survival(o.amount)
        } else {
            dist.ln_pdf(o.amount)
        };
        if !contrib.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        if o.left_truncation > 0.0 {
            let ln_s_trunc = dist.ln_survival(o.left_truncation);
            if !ln_s_trunc.is_finite() {
                return Ok(f64::NEG_INFINITY);
            }
            contrib -= ln_s_trunc;
        }
        ll.add(contrib);
    }
    Ok(ll.value())
}

/// Compute KS and Anderson–Darling statistics on uncensored observations (evaluating
/// conditional CDF `(F(x) - F(d)) / S(d)` when `d > 0`).
fn compute_gof(
    dist: &SeverityDistribution,
    obs: &[SeverityObservation],
    family: SeverityFamily,
    log_likelihood: f64,
    n_censored: usize,
) -> GoodnessOfFit {
    let n = obs.len();
    let k = family.n_params() as f64;
    let aic = 2.0 * k - 2.0 * log_likelihood;
    let bic = k * (n as f64).ln() - 2.0 * log_likelihood;

    let mut u_vals: Vec<f64> = obs
        .iter()
        .filter(|o| !o.right_censored)
        .map(|o| {
            let u = if o.left_truncation > 0.0 {
                let log_d = dist.ln_survival(o.left_truncation);
                if log_d.is_finite() {
                    -(dist.ln_survival(o.amount) - log_d).exp_m1()
                } else {
                    1.0
                }
            } else {
                dist.cdf(o.amount)
            };
            u.clamp(1e-15, 1.0 - 1e-15)
        })
        .collect();

    if u_vals.is_empty() {
        return GoodnessOfFit {
            log_likelihood,
            aic,
            bic,
            ks_statistic: f64::NAN,
            ad_statistic: f64::NAN,
            n_obs: n,
            n_censored,
        };
    }

    u_vals.sort_unstable_by(f64::total_cmp);
    let m = u_vals.len();
    let mf = m as f64;

    let mut ks = 0.0_f64;
    let mut ad_sum = Compensated::new();
    for (i, &ui) in u_vals.iter().enumerate() {
        let emp_hi = (i + 1) as f64 / mf;
        let emp_lo = i as f64 / mf;
        ks = ks.max((emp_hi - ui).abs()).max((ui - emp_lo).abs());

        let u_rev = u_vals[m - 1 - i];
        let coeff = (2 * i + 1) as f64;
        ad_sum.add(coeff * (ui.ln() + (-u_rev).ln_1p()));
    }
    let ad = -mf - ad_sum.value() / mf;

    GoodnessOfFit {
        log_likelihood,
        aic,
        bic,
        ks_statistic: ks,
        ad_statistic: ad.max(0.0),
        n_obs: n,
        n_censored,
    }
}

fn build_from_unconstrained(
    family: SeverityFamily,
    params: &[f64],
) -> Option<SeverityDistribution> {
    let valid_pos = |v: f64| v.is_finite() && v > 0.0;
    match family {
        SeverityFamily::Exponential => {
            let mean = params[0].exp();
            valid_pos(mean).then_some(SeverityDistribution::Exponential { mean })
        }
        SeverityFamily::Lognormal => {
            let mu = params[0];
            let sigma = params[1].exp();
            (mu.is_finite() && valid_pos(sigma))
                .then_some(SeverityDistribution::Lognormal { mu, sigma })
        }
        SeverityFamily::Gamma => {
            let shape = params[0].exp();
            let scale = params[1].exp();
            (valid_pos(shape) && valid_pos(scale))
                .then_some(SeverityDistribution::Gamma { shape, scale })
        }
        SeverityFamily::Weibull => {
            let shape = params[0].exp();
            let scale = params[1].exp();
            (valid_pos(shape) && valid_pos(scale))
                .then_some(SeverityDistribution::Weibull { shape, scale })
        }
        SeverityFamily::Pareto => {
            let alpha = params[0].exp();
            let theta = params[1].exp();
            (valid_pos(alpha) && valid_pos(theta))
                .then_some(SeverityDistribution::Pareto { alpha, theta })
        }
        SeverityFamily::Loglogistic => {
            let alpha = params[0].exp();
            let beta = params[1].exp();
            (valid_pos(alpha) && valid_pos(beta))
                .then_some(SeverityDistribution::Loglogistic { alpha, beta })
        }
        SeverityFamily::GeneralizedPareto => {
            let xi = params[0].exp();
            let beta = params[1].exp();
            (valid_pos(xi) && valid_pos(beta))
                .then_some(SeverityDistribution::GeneralizedPareto { xi, beta })
        }
    }
}

/// Fit a single [`SeverityFamily`] by maximum likelihood to (possibly left-truncated
/// and right-censored) [`SeverityObservation`] records.
pub fn fit_severity_mle(
    obs: &[SeverityObservation],
    family: SeverityFamily,
) -> Result<SeverityFitResult, CoreError> {
    let (n_uncensored, n_censored) = validate_observations(obs)?;
    let any_truncated = obs.iter().any(|o| o.left_truncation > 0.0);

    // Closed-form exact MLE for Exponential under arbitrary truncation & censoring:
    // θ̂ = sum_i (x_i - d_i) / n_uncensored.
    if family == SeverityFamily::Exponential {
        let excess = obs.iter().map(|o| o.amount - o.left_truncation);
        let sum = crate::numerics::compensated_sum(excess.clone());
        let n = n_uncensored as f64;
        let mean = if sum.is_finite() {
            sum / n
        } else {
            // Divide before summation only if the unscaled exposure overflowed.
            crate::numerics::compensated_sum(excess.map(|x| x / n))
        };
        if !(mean > 0.0) || !mean.is_finite() {
            return Err(CoreError::NonPositive("exponential MLE mean"));
        }
        let dist = SeverityDistribution::Exponential { mean };
        let ll = severity_log_likelihood(&dist, obs)?;
        let gof = compute_gof(&dist, obs, family, ll, n_censored);
        return Ok(SeverityFitResult {
            family,
            distribution: dist,
            gof,
            converged: true,
        });
    }

    // Closed-form exact MLE for uncensored, untruncated Lognormal.
    let uncensored_amounts: Vec<f64> = obs
        .iter()
        .filter(|o| !o.right_censored)
        .map(|o| o.amount)
        .collect();
    let m = uncensored_amounts.len() as f64;
    let log_mean = uncensored_amounts.iter().map(|x| x.ln()).sum::<f64>() / m;
    let log_var = uncensored_amounts
        .iter()
        .map(|x| (x.ln() - log_mean).powi(2))
        .sum::<f64>()
        / m;
    let log_sd = log_var.max(1e-8).sqrt();

    if family == SeverityFamily::Lognormal && n_censored == 0 && !any_truncated {
        let dist = SeverityDistribution::Lognormal {
            mu: log_mean,
            sigma: log_sd,
        };
        let ll = severity_log_likelihood(&dist, obs)?;
        let gof = compute_gof(&dist, obs, family, ll, n_censored);
        return Ok(SeverityFitResult {
            family,
            distribution: dist,
            gof,
            converged: true,
        });
    }

    // Scale-normalized moments avoid sample_mean^2 / sample_var overflow at ~1e200.
    let max_x = uncensored_amounts
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let scaled_mean = uncensored_amounts.iter().map(|&x| x / max_x).sum::<f64>() / m;
    let scaled_var = (uncensored_amounts
        .iter()
        .map(|&x| (x / max_x - scaled_mean).powi(2))
        .sum::<f64>()
        / m)
        .max(1e-8 * scaled_mean * scaled_mean);
    let ln_sample_mean = scaled_mean.max(f64::MIN_POSITIVE).ln() + max_x.ln();

    let init: Vec<f64> = match family {
        SeverityFamily::Exponential => unreachable!(),
        SeverityFamily::Lognormal => vec![log_mean, log_sd.ln()],
        SeverityFamily::Gamma => {
            let shape = (scaled_mean * scaled_mean / scaled_var).clamp(0.1, 100.0);
            let ln_scale = ln_sample_mean - shape.ln();
            vec![shape.ln(), ln_scale]
        }
        SeverityFamily::Weibull => {
            let shape = (1.28 / log_sd).clamp(0.2, 20.0);
            vec![shape.ln(), ln_sample_mean]
        }
        SeverityFamily::Pareto => {
            let alpha = 2.5_f64;
            let ln_theta = ln_sample_mean + (alpha - 1.0).ln();
            vec![alpha.ln(), ln_theta]
        }
        SeverityFamily::Loglogistic => {
            let alpha = (std::f64::consts::PI / (3.0_f64.sqrt() * log_sd)).clamp(0.5, 20.0);
            vec![alpha.ln(), log_mean]
        }
        SeverityFamily::GeneralizedPareto => {
            let xi = 0.25_f64;
            let ln_beta = ln_sample_mean + (1.0 - xi).ln();
            vec![xi.ln(), ln_beta]
        }
    };

    let steps = vec![0.25; init.len()];
    let opt = nelder_mead(
        |p| {
            let Some(dist) = build_from_unconstrained(family, p) else {
                return f64::INFINITY;
            };
            match severity_log_likelihood(&dist, obs) {
                Ok(ll) if ll.is_finite() => -ll,
                _ => f64::INFINITY,
            }
        },
        &init,
        &steps,
        1e-10,
        2_000,
    )?;

    if !opt.value.is_finite() {
        return Err(CoreError::NonConvergence(
            "severity MLE log-likelihood non-finite",
        ));
    }
    let dist = build_from_unconstrained(family, &opt.x)
        .ok_or(CoreError::NonConvergence("severity MLE failed to converge"))?;
    let ll = severity_log_likelihood(&dist, obs)?;
    if !ll.is_finite() {
        return Err(CoreError::NonConvergence(
            "severity MLE log-likelihood non-finite",
        ));
    }
    let gof = compute_gof(&dist, obs, family, ll, n_censored);
    Ok(SeverityFitResult {
        family,
        distribution: dist,
        gof,
        converged: opt.converged,
    })
}

/// Fit all requested candidate [`SeverityFamily`] models and return them sorted
/// by ascending AIC (best model first).
pub fn rank_severity_candidates(
    obs: &[SeverityObservation],
    families: &[SeverityFamily],
) -> Result<Vec<SeverityFitResult>, CoreError> {
    if families.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    // Propagate input validation errors immediately rather than masking as NonConvergence.
    validate_observations(obs)?;
    let mut results = Vec::new();
    for &fam in families {
        if let Ok(fit) = fit_severity_mle(obs, fam) {
            results.push(fit);
        }
    }
    if results.is_empty() {
        return Err(CoreError::NonConvergence(
            "no candidate severity family converged",
        ));
    }
    results.sort_by(|a, b| a.gof.aic.total_cmp(&b.gof.aic));
    Ok(results)
}
