//! Shared summary math, risk measures, and proper predictive-scoring rules for
//! reserve-simulation output.
//!
//! Includes both the legacy upper-rank empirical quantile / TCE helpers
//! ([`quantile`], [`tvar`]), the exact discrete risk-measure algorithms from
//! CAS Monograph No. 15 (Mildenhall & Major, *Introduction to Capital Modeling
//! and Portfolio Management*, §3.2–§3.4), and stateless proper scoring rules
//! (Gneiting & Raftery 2007) for out-of-sample predictive validation:
//!
//! * [`var_least`] — Algorithm 3.4.2 (least quantile `F^-(p)`).
//! * [`tvar_coherent`] — Algorithm 3.4.3 (exact integral Tail Value at Risk
//!   `TVaR_p(X) = (1 / (1 - p)) ∫_p^1 F^-(s) ds`, guaranteed subadditive even
//!   on discrete / tied empirical distributions).
//! * [`rvar`] — Range Value at Risk `RVaR_{p_low, p_high}(X)` (Cont et al.
//!   2010; CAS Monograph No. 15, §3.3; note general RVaR is not subadditive).
//! * [`crps_empirical`], [`pit_empirical`], [`interval_score`] — exact
//!   empirical Continuous Ranked Probability Score, Probability Integral
//!   Transform, and Winkler interval score for evaluating forecast draws
//!   against realized outcomes.

use crate::error::CoreError;
use crate::numerics::{Dispersion, checked_weighted_mean, compensated_sum, finite, scaled_mean};
use crate::validate::validate_finite_slice;

/// Borrowed view over an empirical reserve-distribution sample vector with
/// direct coherent risk-measure and proper-scoring methods (CAS Monograph No. 15).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmpiricalDistribution<'a> {
    samples: &'a [f64],
}

impl<'a> EmpiricalDistribution<'a> {
    /// Wrap a slice of simulated reserve samples.
    #[inline]
    pub const fn new(samples: &'a [f64]) -> Self {
        Self { samples }
    }

    /// Underlying sample slice.
    #[inline]
    pub const fn samples(&self) -> &'a [f64] {
        self.samples
    }

    /// Sample arithmetic mean.
    #[inline]
    pub fn mean(&self) -> Result<f64, CoreError> {
        mean(self.samples)
    }

    /// Unbiased sample variance.
    #[inline]
    pub fn variance(&self) -> Result<f64, CoreError> {
        variance(self.samples)
    }

    /// Unbiased sample standard deviation.
    #[inline]
    pub fn std_dev(&self) -> Result<f64, CoreError> {
        std_dev(self.samples)
    }

    /// Empirical quantile at probability `p in [0, 1]`.
    #[inline]
    pub fn quantile(&self, p: f64) -> Result<f64, CoreError> {
        quantile(self.samples, p)
    }

    /// Least-quantile Value at Risk at level `p in [0, 1]` (CAS Monograph 15, Alg. 3.4.2).
    #[inline]
    pub fn var(&self, p: f64) -> Result<f64, CoreError> {
        var_least(self.samples, p)
    }

    /// Exact subadditive coherent Tail Value at Risk at level `p in [0, 1]` (CAS Monograph 15, Alg. 3.4.3).
    #[inline]
    pub fn tvar(&self, p: f64) -> Result<f64, CoreError> {
        tvar_coherent(self.samples, p)
    }

    /// Range Value at Risk over `[p_low, p_high]` (CAS Monograph 15).
    #[inline]
    pub fn rvar(&self, p_low: f64, p_high: f64) -> Result<f64, CoreError> {
        rvar(self.samples, p_low, p_high)
    }

    /// Empirical exceedance probability `P(X > threshold)`.
    #[inline]
    pub fn prob_exceeding(&self, threshold: f64) -> Result<f64, CoreError> {
        probability_exceeding(self.samples, threshold)
    }

    /// Exact empirical Continuous Ranked Probability Score against realized `actual`.
    #[inline]
    pub fn crps(&self, actual: f64) -> Result<f64, CoreError> {
        crps_empirical(self.samples, actual)
    }

    /// Empirical Probability Integral Transform `F_n(actual)`.
    #[inline]
    pub fn pit(&self, actual: f64) -> Result<f64, CoreError> {
        pit_empirical(self.samples, actual)
    }

    /// Full summary of moments, quantiles, and coherent risk measures.
    #[inline]
    pub fn summary(&self) -> Result<EmpiricalDistributionSummary, CoreError> {
        summarize(self.samples)
    }
}

/// Summary statistics for a reserve sample distribution.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EmpiricalDistributionSummary {
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample variance.
    pub variance: f64,
    /// Sample standard deviation.
    pub std_dev: f64,
    /// 50th percentile.
    pub p50: f64,
    /// 75th percentile.
    pub p75: f64,
    /// 90th percentile.
    pub p90: f64,
    /// 95th percentile.
    pub p95: f64,
    /// 99th percentile.
    pub p99: f64,
}

impl std::fmt::Display for EmpiricalDistributionSummary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ReserveDistribution(mean={:.2}, sd={:.2}, p50={:.2}, p95={:.2}, p99={:.2})",
            self.mean, self.std_dev, self.p50, self.p95, self.p99
        )
    }
}

/// Validate that probability `p` is finite and lies in `[0, 1]`.
pub fn validate_prob(p: f64) -> Result<(), CoreError> {
    if !p.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(CoreError::InvalidProbability { value: p });
    }
    Ok(())
}

fn sorted(values: &[f64]) -> Result<Vec<f64>, CoreError> {
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(values)?;
    let mut out = values.to_vec();
    out.sort_unstable_by(f64::total_cmp);
    Ok(out)
}

#[inline]
fn quantile_rank_index(len: usize, p: f64) -> usize {
    if p <= 0.0 {
        return 0;
    }
    if p >= 1.0 {
        return len - 1;
    }
    let size = len as f64;
    let nearest = (p * size).round();
    // Compare to the empirical CDF boundary in probability space. The product
    // can land just above an integer even when p equals the rounded CDF value,
    // or round to the same integer for the adjacent probability floats.
    let rank = (nearest as usize).saturating_add(usize::from(p > nearest / size));
    rank.saturating_sub(1).min(len - 1)
}

#[inline]
fn select_quantile_in_place(buf: &mut [f64], p: f64) -> f64 {
    let idx = quantile_rank_index(buf.len(), p);
    let (_, nth, _) = buf.select_nth_unstable_by(idx, f64::total_cmp);
    *nth
}

/// Arithmetic mean of a reserve sample (`O(n)` without sorting).
pub fn mean(values: &[f64]) -> Result<f64, CoreError> {
    scaled_mean(values)
}

/// Sample variance of a reserve sample.
pub fn variance(values: &[f64]) -> Result<f64, CoreError> {
    Dispersion::sample(values, mean(values)?).variance()
}

/// Sample standard deviation of a reserve sample.
pub fn std_dev(values: &[f64]) -> Result<f64, CoreError> {
    Dispersion::sample(values, mean(values)?).sd()
}

/// Empirical quantile with upper-rank selection (`ceil(p * N) - 1`) in `O(n)`.
pub fn quantile(values: &[f64], p: f64) -> Result<f64, CoreError> {
    validate_prob(p)?;
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(values)?;
    let mut buf = values.to_vec();
    Ok(select_quantile_in_place(&mut buf, p))
}

/// Discrete least-quantile Value at Risk `VaR_p(X) = F^-(p) = inf { x : F(x) >= p }`
/// (CAS Monograph No. 15, Algorithm 3.4.2). Selects the result in `O(n)`,
/// comparing `p` to empirical CDF boundaries as in [`var_least_index`].
pub fn var_least(values: &[f64], p: f64) -> Result<f64, CoreError> {
    quantile(values, p)
}

/// Zero-based index of [`var_least`] in a sample sorted in ascending order.
///
/// Each empirical CDF boundary is the fraction `rank / sample_count` rounded
/// to `f64`. At a boundary, this returns that rank's index; immediately above
/// it, the next index. Probabilities `0` and `1` select the endpoints.
pub fn var_least_index(sample_count: usize, p: f64) -> Result<usize, CoreError> {
    validate_prob(p)?;
    if sample_count == 0 {
        return Err(CoreError::ShapeMismatch);
    }
    Ok(quantile_rank_index(sample_count, p))
}

/// Tail Conditional Expectation (average of observations `>= quantile(values, p)`).
///
/// Note: on discrete distributions with ties or non-integer `(1 - p) * N`,
/// this TCE convention can differ from the exact subadditive integral TVaR.
/// Use [`tvar_coherent`] for the CAS Monograph No. 15 coherent TVaR.
pub fn tvar(values: &[f64], p: f64) -> Result<f64, CoreError> {
    let threshold = quantile(values, p)?;
    checked_weighted_mean(
        values
            .iter()
            .copied()
            .filter(|&x| x >= threshold)
            .map(|x| (x, 1.0)),
    )
}

/// Exact coherent Tail Value at Risk `TVaR_p(X) = (1 / (1 - p)) ∫_p^1 F^-(s) ds`
/// for equally likely discrete outcomes (CAS Monograph No. 15, Algorithm 3.4.3).
///
/// Guaranteed subadditive on all finite discrete distributions, including
/// distributions with ties or non-integer tail counts `N · (1 - p)`.
pub fn tvar_coherent(values: &[f64], p: f64) -> Result<f64, CoreError> {
    validate_prob(p)?;
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(values)?;
    let n_len = values.len();
    if p <= 0.0 {
        return mean(values);
    }
    if p >= 1.0 {
        return Ok(values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    }
    let pn = p * n_len as f64;
    let n_idx = (pn.floor() as usize).min(n_len - 1);
    if n_idx + 1 >= n_len {
        return Ok(values.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    }
    // O(n) partial selection: buf[n_idx] == ordered[n_idx] and buf[n_idx+1..] is
    // the exact upper-tail multiset (sum is order-invariant).
    let mut buf = values.to_vec();
    let (_, nth, upper) = buf.select_nth_unstable_by(n_idx, f64::total_cmp);
    let fractional = (n_idx + 1) as f64 - pn;
    checked_weighted_mean(upper.iter().map(|&x| (x, 1.0)).chain([(*nth, fractional)]))
}

/// Range Value at Risk `RVaR_{p_low, p_high}(X)` (Cont et al. 2010; CAS
/// Monograph No. 15, §3.3): exact average of the quantile function `F^-(s)`
/// between `p_low` and `p_high` (`0 <= p_low < p_high <= 1`).
pub fn rvar(values: &[f64], p_low: f64, p_high: f64) -> Result<f64, CoreError> {
    validate_prob(p_low)?;
    validate_prob(p_high)?;
    if !(p_low < p_high) {
        return Err(CoreError::InvalidParameter("rvar requires p_low < p_high"));
    }
    validate_finite_slice(values)?;
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let n_len = values.len();
    if p_low == 0.0 && p_high == 1.0 {
        return mean(values);
    }
    let n = n_len as f64;
    let lo_idx = ((p_low * n).floor() as usize).min(n_len - 1);
    let hi_idx = ((p_high * n).ceil() as usize)
        .saturating_sub(1)
        .min(n_len - 1);
    let mut work = values.to_vec();
    if lo_idx >= hi_idx {
        // The band lies inside a single order statistic's probability cell, on
        // which the quantile function is constant. `lo_idx > hi_idx` happens
        // when `p_low` and `p_high` are adjacent floats whose products with `n`
        // round to the same integer: locate the cell from the band midpoint.
        let idx = if lo_idx == hi_idx {
            hi_idx
        } else {
            let mid = f64::midpoint(p_low, p_high) * n;
            (mid.ceil() as usize).saturating_sub(1).min(n_len - 1)
        };
        let (_, value, _) = work.select_nth_unstable_by(idx, f64::total_cmp);
        return Ok(*value);
    }
    // Cascading O(n) partial selection isolates the exact [lo_idx..=hi_idx] band.
    let (_, hi_val_ref, _) = work.select_nth_unstable_by(hi_idx, f64::total_cmp);
    let hi_val = *hi_val_ref;
    let (_, lo_val, mid_slice) = work[..hi_idx].select_nth_unstable_by(lo_idx, f64::total_cmp);
    let lo_w = ((lo_idx + 1) as f64 / n - p_low).max(0.0);
    let hi_w = (p_high - hi_idx as f64 / n).max(0.0);
    checked_weighted_mean(
        mid_slice
            .iter()
            .map(|&x| (x, 1.0 / n))
            .chain([(*lo_val, lo_w), (hi_val, hi_w)]),
    )
}

/// Empirical probability that reserve exceeds `threshold`.
pub fn probability_exceeding(values: &[f64], threshold: f64) -> Result<f64, CoreError> {
    if !threshold.is_finite() {
        return Err(CoreError::NotFinite);
    }
    validate_finite_slice(values)?;
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let count = values.iter().filter(|value| **value > threshold).count();
    Ok(count as f64 / values.len() as f64)
}

/// Build a standard reserve-distribution summary bundle in `O(n)` via cascading
/// partial selection (no full `O(n log n)` sort required).
pub fn summarize(values: &[f64]) -> Result<EmpiricalDistributionSummary, CoreError> {
    let mut scratch = Vec::with_capacity(values.len());
    summarize_with_scratch(values, &mut scratch, false)
}

/// Allocation-reusing internal variant of [`summarize`] that shares a caller-
/// provided scratch buffer across repeated summary calls (e.g., portfolio total
/// plus every origin year) and optionally skips redundant finiteness validation
/// when the caller has already enforced finiteness on every element.
pub fn summarize_with_scratch(
    values: &[f64],
    buf: &mut Vec<f64>,
    already_finite: bool,
) -> Result<EmpiricalDistributionSummary, CoreError> {
    if values.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let len = values.len();
    let first = values[0];

    // Fast O(1)-probed constant-series shortcut (e.g., fully developed origin 0
    // when tail == 1.0, or zero-dispersion fixtures): skips variance, copy, and
    // all five partial selections.
    if first.is_finite()
        && first == values[len - 1]
        && first == values[len / 2]
        && values.iter().all(|&v| v == first)
    {
        return Ok(EmpiricalDistributionSummary {
            mean: first,
            variance: 0.0,
            std_dev: 0.0,
            p50: first,
            p75: first,
            p90: first,
            p95: first,
            p99: first,
        });
    }

    if !already_finite {
        validate_finite_slice(values)?;
    }
    let avg = scaled_mean(values)?;
    let dispersion = Dispersion::sample(values, avg);
    let sd = dispersion.sd()?;
    let var = dispersion.variance()?;

    buf.clear();
    buf.extend_from_slice(values);
    let i50 = quantile_rank_index(len, 0.50);
    let i75 = quantile_rank_index(len, 0.75);
    let i90 = quantile_rank_index(len, 0.90);
    let i95 = quantile_rank_index(len, 0.95);
    let i99 = quantile_rank_index(len, 0.99);

    // Every element is verified finite above, so a direct `<`/`>` comparator
    // lowers to a single `ucomisd` instead of `f64::total_cmp` bit manipulation.
    let cmp_finite = |a: &f64, b: &f64| {
        if *a < *b {
            std::cmp::Ordering::Less
        } else if *a > *b {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    };

    let (_, p50_ref, rest) = buf.select_nth_unstable_by(i50, cmp_finite);
    let p50 = *p50_ref;
    let (p75, rest) = if i75 == i50 {
        (p50, rest)
    } else {
        let (_, r, next) = rest.select_nth_unstable_by(i75 - i50 - 1, cmp_finite);
        (*r, next)
    };
    let (p90, rest) = if i90 == i75 {
        (p75, rest)
    } else {
        let (_, r, next) = rest.select_nth_unstable_by(i90 - i75 - 1, cmp_finite);
        (*r, next)
    };
    let (p95, rest) = if i95 == i90 {
        (p90, rest)
    } else {
        let (_, r, next) = rest.select_nth_unstable_by(i95 - i90 - 1, cmp_finite);
        (*r, next)
    };
    let p99 = if i99 == i95 {
        p95
    } else {
        let (_, r, _) = rest.select_nth_unstable_by(i99 - i95 - 1, cmp_finite);
        *r
    };

    Ok(EmpiricalDistributionSummary {
        mean: avg,
        variance: var,
        std_dev: sd,
        p50,
        p75,
        p90,
        p95,
        p99,
    })
}

/// Exact empirical Continuous Ranked Probability Score (Gneiting & Raftery 2007)
/// for a predictive sample `draws` evaluated at realized outcome `observed`:
///
/// ```text
/// CRPS(F_hat, y) = (1 / N) sum_i |x_i - y| - (1 / (2 N^2)) sum_{i,j} |x_i - x_j|
/// ```
///
/// Computed in `O(N log N)` via the sorted order-statistic identity
/// `sum_{i,j} |x_i - x_j| = 2 sum_{k=0}^{N-1} (2k - N + 1) x_{(k)}`.
/// Lower is better; reduces to `|x - y|` for a degenerate point forecast.
pub fn crps_empirical(draws: &[f64], observed: f64) -> Result<f64, CoreError> {
    if !observed.is_finite() {
        return Err(CoreError::NotFinite);
    }
    let xs = sorted(draws)?;
    let n = xs.len() as f64;
    let scale = xs[0].abs().max(xs[xs.len() - 1].abs()).max(observed.abs());
    if scale == 0.0 {
        return Ok(0.0);
    }
    let y = observed / scale;
    let term1 = compensated_sum(xs.iter().map(|&x| (x / scale - y).abs())) / n;
    let shift = xs[0] / scale;
    let spread = compensated_sum(
        xs.iter()
            .enumerate()
            .map(|(k, &x)| (2.0 * k as f64 - n + 1.0) * (x / scale - shift)),
    ) / (n * n);
    finite((term1 - spread).max(0.0) * scale)
}

/// Empirical Probability Integral Transform `F_hat(observed) = (1 / N) #{x_i <= observed}`
/// in `[0, 1]` for evaluating predictive calibration of `draws` against `observed`.
pub fn pit_empirical(draws: &[f64], observed: f64) -> Result<f64, CoreError> {
    if !observed.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if draws.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(draws)?;
    let count = draws.iter().filter(|&&x| x <= observed).count();
    Ok(count as f64 / draws.len() as f64)
}

/// Proper central `(1 - alpha)` Winkler / Gneiting–Raftery interval score
/// evaluated at `observed` using empirical quantiles `[q_{alpha/2}, q_{1 - alpha/2}]`:
///
/// ```text
/// S_alpha(l, u; y) = (u - l) + (2 / alpha) * max(l - y, 0) + (2 / alpha) * max(y - u, 0)
/// ```
///
/// Requires `0 < alpha < 1`. Lower is better.
pub fn interval_score(draws: &[f64], observed: f64, alpha: f64) -> Result<f64, CoreError> {
    if !observed.is_finite() || !alpha.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if alpha <= 0.0 || alpha >= 1.0 {
        return Err(CoreError::InvalidProbability { value: alpha });
    }
    validate_finite_slice(draws)?;
    if draws.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let n = draws.len();
    let idx_lo = quantile_rank_index(n, 0.5 * alpha);
    let idx_hi = quantile_rank_index(n, 1.0 - 0.5 * alpha);
    let mut work = draws.to_vec();
    let (_, upper_ref, _) = work.select_nth_unstable_by(idx_hi, f64::total_cmp);
    let upper = *upper_ref;
    let lower = if idx_lo == idx_hi {
        upper
    } else {
        *work[..idx_hi]
            .select_nth_unstable_by(idx_lo, f64::total_cmp)
            .1
    };
    let width = upper - lower;
    let penalty = (2.0 / alpha) * ((lower - observed).max(0.0) + (observed - upper).max(0.0));
    finite(width + penalty)
}
