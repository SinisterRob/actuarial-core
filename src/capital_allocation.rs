//! Coherent capital allocation via Tasche's (2008) Euler principle and
//! Myers & Read's (2001) marginal default-put allocation.
//!
//! Implements:
//!
//! * D. Tasche, *"Capital Allocation to Business Units and Sub-Portfolios: the
//!   Euler Principle"*, in *Pillar II in the New Basel Accord* (2008),
//!   pp. 423–453.
//! * S. C. Myers & J. A. Read, *"Capital Allocation for Insurance Companies"*,
//!   *Journal of Risk and Insurance*, Vol. 68, No. 4 (2001), pp. 545–580.
//! * S. J. Mildenhall & J. A. Major, *Introduction to Capital Modeling and
//!   Portfolio Management*, CAS Monograph No. 15, §5.
//!
//! ## Exact Conservation Identities
//!
//! For aligned multi-line scenario samples `X_0, ..., X_{d-1}` (each of length
//! `N`) with aggregate portfolio loss `S_k = sum_{i=0}^{d-1} X_{i, k}`:
//!
//! * **Euler TVaR (`euler_tvar_allocation`)**:
//!   `AC_i(TVaR_alpha) = E[X_i | S >= VaR_alpha(S)]` using exact tie-symmetric
//!   quantile-integral weights matching [`crate::distribution::tvar_coherent`]
//!   (CAS Monograph No. 15, Algorithm 3.4.3). Guarantees exact full allocation
//!   `sum_i AC_i == tvar_coherent(S, alpha)` even on discrete distributions
//!   with ties or non-integer `(1 - alpha) * N`.
//! * **Euler RVaR (`euler_rvar_allocation`)**:
//!   exact tie-symmetric allocation for Range VaR `RVaR_{p_low, p_high}(S)`,
//!   conserving `sum_i AC_i == rvar(S, p_low, p_high)`.
//! * **Euler Standard Deviation (`euler_sd_allocation`)**:
//!   `AC_i = E[X_i] + kappa * Cov(X_i, S) / sigma(S)`, conserving
//!   `sum_i AC_i == E[S] + kappa * sigma(S)`.
//! * **Myers & Read (2001) (`myers_read_allocation`)**:
//!   marginal default-value allocation equalizing `dD / dL_i = D / L` at asset
//!   level `A = L + Q`:
//!   `Q_i = L_i * (Q / L) + (E[X_i | S > A] - (L_i / L) * E[S | S > A])`,
//!   conserving `sum_i Q_i == Q` and `sum_i (L_i + Q_i) == A` identically.

use crate::distribution::{mean, rvar, tvar_coherent, validate_prob};
use crate::error::CoreError;
use crate::numerics::{
    Centered, Compensated, checked_sum, checked_weighted_mean, compensated_sum, finite,
    normalized_moments,
};
use crate::validate::validate_finite_slice;

/// Output of an Euler coherent risk-measure capital allocation across `d` lines.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EulerAllocationResult {
    /// Portfolio aggregate risk measure `rho(S)`.
    pub portfolio_risk_measure: f64,
    /// Portfolio expected loss `E[S]`.
    pub portfolio_mean: f64,
    /// Portfolio risk capital above mean `rho(S) - E[S]`.
    pub portfolio_risk_capital: f64,
    /// Standalone expected loss `E[X_i]` per line (length `d`).
    pub standalone_means: Vec<f64>,
    /// Standalone risk measure `rho(X_i)` per line (length `d`).
    pub standalone_risk_measures: Vec<f64>,
    /// Euler allocated total risk measure `AC_i` per line (`sum_i AC_i == rho(S)`).
    pub allocated_total: Vec<f64>,
    /// Euler allocated risk capital above mean `AC_i - E[X_i]` per line.
    pub allocated_capital: Vec<f64>,
    /// Allocation shares `AC_i / rho(S)` per line (summing to `1.0` when `rho(S) != 0`).
    pub allocation_shares: Vec<f64>,
    /// Diversification credit per line: `standalone_risk_measures[i] - allocated_total[i]`.
    pub diversification_credit: Vec<f64>,
    /// Portfolio diversification ratio `rho(S) / sum_i rho(X_i)`.
    pub diversification_ratio: f64,
}

/// Output of Myers & Read (2001) marginal default-put surplus allocation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MyersReadAllocationResult {
    /// Total portfolio expected liabilities `L = E[S]`.
    pub portfolio_liability: f64,
    /// Total portfolio assets `A = L + Q`.
    pub portfolio_assets: f64,
    /// Total portfolio surplus `Q = A - L`.
    pub portfolio_surplus: f64,
    /// Portfolio insolvency probability `P(S > A)`.
    pub default_probability: f64,
    /// Insolvency default put value `D(A) = E[(S - A)_+]`.
    pub default_put_value: f64,
    /// Portfolio default-value-to-liability ratio `d = D(A) / L`.
    pub default_value_ratio: f64,
    /// Expected liability `L_i = E[X_i]` per line (length `d`).
    pub line_liabilities: Vec<f64>,
    /// Conditional tail expectation `E[X_i | S > A]` per line (length `d`).
    pub conditional_tail_losses: Vec<f64>,
    /// Allocated assets `A_i = L_i + Q_i` per line (`sum_i A_i == A`).
    pub allocated_assets: Vec<f64>,
    /// Allocated surplus `Q_i` per line (`sum_i Q_i == Q`).
    pub allocated_surplus: Vec<f64>,
    /// Allocated surplus-to-liability ratio `s_i = Q_i / L_i` per line.
    pub surplus_ratios: Vec<f64>,
    /// Portfolio aggregate surplus-to-liability ratio `s = Q / L`.
    pub portfolio_surplus_ratio: f64,
}

/// Compute exact coherent Euler allocation of `TVaR_alpha(S)` across `lines`
/// (Tasche 2008; CAS Monograph No. 15, §5).
///
/// Scenario weights match [`crate::distribution::tvar_coherent`]
/// (Algorithm 3.4.3) and distribute boundary-tie mass symmetrically across all
/// tied scenarios, ensuring exact permutation invariance and
/// `sum_i allocated_total[i] == tvar_coherent(S, alpha)`.
pub fn euler_tvar_allocation(
    lines: &[&[f64]],
    alpha: f64,
) -> Result<EulerAllocationResult, CoreError> {
    validate_prob(alpha)?;
    let (d, _, total) = validate_and_sum_lines(lines)?;
    let (sparse_weights, portfolio_risk_measure) =
        coherent_interval_sparse_weights(&total, alpha, 1.0)?;

    let standalone_risk_measures = lines
        .iter()
        .map(|col| tvar_coherent(col, alpha))
        .collect::<Result<Vec<_>, _>>()?;

    build_euler_result(
        lines,
        &total,
        &sparse_weights,
        d,
        alpha == 0.0,
        portfolio_risk_measure,
        standalone_risk_measures,
    )
}

/// Return coherent TVaR weights in the original scenario order.
///
/// The input contains one aggregate loss per equally likely scenario. Weights
/// sum to one and reproduce [`tvar_coherent`] when applied to the input.
/// Applying them to any aligned component yields its contribution to the same
/// portfolio tail. A tie at the boundary shares its included mass equally.
/// At `alpha = 0` weights are uniform; at `alpha = 1` they are shared by all
/// scenarios tied for the maximum.
pub fn tvar_scenario_weights(portfolio_losses: &[f64], alpha: f64) -> Result<Vec<f64>, CoreError> {
    validate_prob(alpha)?;
    if portfolio_losses.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    validate_finite_slice(portfolio_losses)?;
    let (sparse, _) = coherent_interval_sparse_weights(portfolio_losses, alpha, 1.0)?;
    let mut weights = vec![0.0; portfolio_losses.len()];
    for (scenario, weight) in sparse {
        weights[scenario] = weight;
    }
    Ok(weights)
}

/// Compute exact tie-symmetric Euler allocation of Range VaR
/// `RVaR_{p_low, p_high}(S)` across `lines` (Cont et al. 2010; CAS Monograph 15).
pub fn euler_rvar_allocation(
    lines: &[&[f64]],
    p_low: f64,
    p_high: f64,
) -> Result<EulerAllocationResult, CoreError> {
    if !p_low.is_finite() || !p_high.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if !(0.0..=1.0).contains(&p_low) {
        return Err(CoreError::InvalidProbability { value: p_low });
    }
    if !(0.0..=1.0).contains(&p_high) {
        return Err(CoreError::InvalidProbability { value: p_high });
    }
    if !(p_low < p_high) {
        return Err(CoreError::InvalidParameter(
            "euler_rvar_allocation requires p_low < p_high",
        ));
    }
    let (d, _, total) = validate_and_sum_lines(lines)?;
    let (sparse_weights, portfolio_risk_measure) =
        coherent_interval_sparse_weights(&total, p_low, p_high)?;

    let standalone_risk_measures = lines
        .iter()
        .map(|col| rvar(col, p_low, p_high))
        .collect::<Result<Vec<_>, _>>()?;

    build_euler_result(
        lines,
        &total,
        &sparse_weights,
        d,
        p_low == 0.0 && p_high == 1.0,
        portfolio_risk_measure,
        standalone_risk_measures,
    )
}

/// Compute exact Euler allocation under the Standard Deviation principle
/// `rho_kappa(S) = E[S] + kappa * sigma(S)` (Tasche 2008, Example 2.3):
///
/// `AC_i = E[X_i] + kappa * Cov(X_i, S) / sigma(S)`.
pub fn euler_sd_allocation(
    lines: &[&[f64]],
    kappa: f64,
) -> Result<EulerAllocationResult, CoreError> {
    if !kappa.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if kappa < 0.0 {
        return Err(CoreError::Negative);
    }
    let (d, n, mut total) = validate_and_sum_lines(lines)?;
    let nf = n as f64;
    let denom = if n > 1 { nf - 1.0 } else { 1.0 };

    let portfolio_mean = mean(&total)?;
    let portfolio = Centered::new(&total, portfolio_mean);
    let total_scale = portfolio.scale;
    let total_sd = if n > 1 && total_scale > 0.0 {
        // Reuse the portfolio buffer for all line covariances.
        for s in &mut total {
            *s = portfolio.unit(*s);
        }
        let scaled_var = compensated_sum(total.iter().map(|s| s * s)) / denom;
        total_scale * scaled_var.sqrt()
    } else {
        total.fill(0.0);
        0.0
    };
    let portfolio_risk_measure = portfolio_mean + kappa * total_sd;
    if !portfolio_risk_measure.is_finite() {
        return Err(CoreError::NotFinite);
    }

    let mut standalone_means = Vec::with_capacity(d);
    let mut standalone_risk_measures = Vec::with_capacity(d);
    let mut allocated_total = Vec::with_capacity(d);
    let mut allocated_capital = Vec::with_capacity(d);

    for &col in lines {
        let mu_i = mean(col)?;
        let center = Centered::new(col, mu_i);
        let col_scale = center.scale;
        let (sd_i, cap_i) = if n > 1 && col_scale > 0.0 {
            let (variance, covariance) = normalized_moments(col, center, &total);
            let sd = col_scale * (variance / denom).sqrt();
            let capital = if total_sd > 0.0 {
                kappa * (col_scale * ((covariance / denom) / (total_sd / total_scale)))
            } else {
                0.0
            };
            (sd, capital)
        } else {
            (0.0, 0.0)
        };
        let standalone_rm = mu_i + kappa * sd_i;
        let alloc_tot = mu_i + cap_i;
        if !standalone_rm.is_finite() || !cap_i.is_finite() || !alloc_tot.is_finite() {
            return Err(CoreError::NotFinite);
        }
        standalone_means.push(mu_i);
        standalone_risk_measures.push(standalone_rm);
        allocated_capital.push(cap_i);
        allocated_total.push(alloc_tot);
    }

    finalize_euler_struct(
        kappa * total_sd,
        portfolio_risk_measure,
        portfolio_mean,
        standalone_means,
        standalone_risk_measures,
        allocated_total,
        allocated_capital,
    )
}

/// Compute Myers & Read (2001) marginal default-put surplus allocation across
/// `lines` at explicit total portfolio assets `total_assets` (`A = L + Q`).
///
/// Requires `total_assets < max(S)` so that the insolvency event `{S > A}` has
/// strictly positive empirical probability (`P(S > A) > 0`).
pub fn myers_read_allocation(
    lines: &[&[f64]],
    total_assets: f64,
) -> Result<MyersReadAllocationResult, CoreError> {
    if !total_assets.is_finite() {
        return Err(CoreError::NotFinite);
    }
    let (d, n, total) = validate_and_sum_lines(lines)?;
    myers_read_allocation_with_total(lines, d, n, &total, total_assets)
}

fn myers_read_allocation_with_total(
    lines: &[&[f64]],
    d: usize,
    n: usize,
    total: &[f64],
    total_assets: f64,
) -> Result<MyersReadAllocationResult, CoreError> {
    let nf = n as f64;

    let portfolio_liability = mean(total)?;
    if !(portfolio_liability > 0.0) {
        return Err(CoreError::InvalidParameter(
            "Myers & Read allocation requires strictly positive expected portfolio liability",
        ));
    }
    let line_liabilities: Vec<f64> = lines
        .iter()
        .map(|col| mean(col))
        .collect::<Result<Vec<_>, _>>()?;

    let mut tail_indices = Vec::new();
    for (k, &sk) in total.iter().enumerate() {
        if sk > total_assets {
            tail_indices.push(k);
        }
    }
    if tail_indices.is_empty() {
        return Err(CoreError::InvalidParameter(
            "Myers & Read allocation requires total_assets < max(S) for positive default probability",
        ));
    }

    let n_tail = tail_indices.len() as f64;
    let default_probability = n_tail / nf;
    let cond_tail_total = checked_weighted_mean(tail_indices.iter().map(|&idx| (total[idx], 1.0)))?;
    let tail_excess_mean = checked_weighted_mean(
        tail_indices
            .iter()
            .map(|&idx| (total[idx] - total_assets, 1.0)),
    )
    .unwrap_or(cond_tail_total - total_assets);
    let default_put_value = finite(default_probability * tail_excess_mean)?;
    let default_value_ratio = finite(default_put_value / portfolio_liability)?;
    let portfolio_surplus = finite(total_assets - portfolio_liability)?;
    let portfolio_surplus_ratio = finite(portfolio_surplus / portfolio_liability)?;

    let mut conditional_tail_losses = Vec::with_capacity(d);
    let mut allocated_surplus = Vec::with_capacity(d);
    let mut allocated_assets = Vec::with_capacity(d);
    let mut surplus_ratios = Vec::with_capacity(d);

    for (i, &col) in lines.iter().enumerate() {
        let e_xi_tail = checked_weighted_mean(tail_indices.iter().map(|&idx| (col[idx], 1.0)))?;
        let li = line_liabilities[i];
        let li_share = li / portfolio_liability;

        // Myers & Read (2001) Eq. (11):
        // Q_i = L_i * (Q / L) + (E[X_i | S > A] - (L_i / L) * E[S | S > A]).
        let qi = finite(li * portfolio_surplus_ratio + (e_xi_tail - li_share * cond_tail_total))?;
        let ai = finite(li + qi)?;
        let sr = finite(if li.abs() > 0.0 { qi / li } else { 0.0 })?;
        conditional_tail_losses.push(e_xi_tail);
        allocated_surplus.push(qi);
        allocated_assets.push(ai);
        surplus_ratios.push(sr);
    }

    Ok(MyersReadAllocationResult {
        portfolio_liability,
        portfolio_assets: total_assets,
        portfolio_surplus,
        default_probability,
        default_put_value,
        default_value_ratio,
        line_liabilities,
        conditional_tail_losses,
        allocated_assets,
        allocated_surplus,
        surplus_ratios,
        portfolio_surplus_ratio,
    })
}

/// Solve for the portfolio asset level `A` matching a target default-value-to-
/// liability ratio `target_default_ratio = E[(S - A)_+] / E[S]` and compute
/// the resulting Myers & Read (2001) surplus allocation.
pub fn myers_read_from_default_ratio(
    lines: &[&[f64]],
    target_default_ratio: f64,
) -> Result<MyersReadAllocationResult, CoreError> {
    if !target_default_ratio.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if !(target_default_ratio > 0.0 && target_default_ratio < 1.0) {
        return Err(CoreError::InvalidParameter(
            "target_default_ratio must lie strictly inside (0, 1)",
        ));
    }
    let (d, n, total) = validate_and_sum_lines(lines)?;
    let nf = n as f64;
    let l = mean(&total)?;
    if !(l > 0.0) {
        return Err(CoreError::InvalidParameter(
            "Myers & Read allocation requires positive expected liability",
        ));
    }
    let mut sorted_total = total.clone();
    sorted_total.sort_unstable_by(f64::total_cmp);
    let s_max = sorted_total[n - 1];
    let scale = sorted_total[0]
        .abs()
        .max(s_max.abs())
        .max(f64::MIN_POSITIVE);
    let target_sum_excess = target_default_ratio * (l / scale) * nf;

    // Exact closed-form solver for piecewise-linear G(A) = sum_k max(s_k - A, 0) = target_sum_excess.
    // Scan from the largest outcome downward in scaled compensated coordinates to avoid overflow.
    let mut tail_sum = Compensated::new();
    let mut assets = None;
    for (tail_count, m) in (0..n).rev().enumerate() {
        let um = sorted_total[m] / scale;
        let g_at_sm = tail_sum.value() - (tail_count as f64) * um;
        if g_at_sm >= target_sum_excess && tail_count > 0 {
            assets = Some(((tail_sum.value() - target_sum_excess) / tail_count as f64) * scale);
            break;
        }
        tail_sum.add(um);
    }
    let assets = finite(assets.unwrap_or(((tail_sum.value() - target_sum_excess) / nf) * scale))?;
    // Guarantee strictly below s_max so at least one scenario has S > A without sign flip.
    let safe_assets = if assets >= s_max {
        s_max.next_down()
    } else {
        assets
    };
    myers_read_allocation_with_total(lines, d, n, &total, safe_assets)
}

fn validate_and_sum_lines(lines: &[&[f64]]) -> Result<(usize, usize, Vec<f64>), CoreError> {
    if lines.is_empty() {
        return Err(CoreError::ShapeMismatch);
    }
    let n = lines[0].len();
    if n == 0 {
        return Err(CoreError::ShapeMismatch);
    }
    for &col in lines {
        if col.len() != n {
            return Err(CoreError::ShapeMismatch);
        }
    }
    // Nonfinite inputs propagate through every sum, including the scaled
    // overflow retry. Validate the totals once instead of rescanning each line.
    // Avoid an accumulator per scenario. Two terms already round just once.
    let total: Vec<_> = match lines {
        [one] => one.to_vec(),
        [a, b] => a.iter().zip(*b).map(|(x, y)| x + y).collect(),
        _ => {
            // Traverse each line contiguously and keep both the partial
            // sums and their corrections in a small reusable stack buffer.
            const BLOCK: usize = 128;
            let mut result = Vec::with_capacity(n);
            for start in (0..n).step_by(BLOCK) {
                let end = n.min(start + BLOCK);
                let mut sums = [const { Compensated::new() }; BLOCK];
                for line in lines {
                    for (acc, &x) in sums.iter_mut().zip(&line[start..end]) {
                        acc.add(x);
                    }
                }
                for (i, acc) in sums[..end - start].iter().enumerate() {
                    let value = acc.value();
                    result.push(if value.is_finite() {
                        value
                    } else {
                        checked_sum(lines.iter().map(|col| col[start + i]))?
                    });
                }
            }
            result
        }
    };
    validate_finite_slice(&total)?;
    Ok((lines.len(), n, total))
}

/// Exact O(N) tie-symmetric sparse scenario weights `(idx, w_idx)` (`sum w == 1`)
/// and exact portfolio risk measure `sum w_idx * total[idx]`, matching
/// `(1 / (p_high - p_low)) * int_{p_low}^{p_high} F^-(u) du`.
fn coherent_interval_sparse_weights(
    total: &[f64],
    p_low: f64,
    p_high: f64,
) -> Result<(Vec<(usize, f64)>, f64), CoreError> {
    let n = total.len();
    let nf = n as f64;

    if p_low == 0.0 && p_high == 1.0 {
        let weight = 1.0 / nf;
        let sparse = (0..n).map(|idx| (idx, weight)).collect();
        let portfolio_risk = mean(total)?;
        return Ok((sparse, portfolio_risk));
    }

    if p_low >= 1.0 {
        // Put equal weight on all scenarios tied at the maximum in O(N).
        let mut max_val = f64::NEG_INFINITY;
        for &v in total {
            if v > max_val {
                max_val = v;
            }
        }
        let mut sparse = Vec::new();
        for (idx, &v) in total.iter().enumerate() {
            if v == max_val {
                sparse.push((idx, 0.0));
            }
        }
        let w = 1.0 / sparse.len() as f64;
        for pair in &mut sparse {
            pair.1 = w;
        }
        return Ok((sparse, max_val));
    }

    let width = p_high - p_low;
    let k_lo = ((p_low * nf).floor() as usize).min(n - 1);
    let k_hi = ((p_high * nf).ceil() as usize).clamp(k_lo + 1, n);

    // Find the boundary order statistics v_lo = S_{(k_lo)} and v_hi = S_{(k_hi - 1)} in O(N).
    let mut scratch = total.to_vec();
    let (_, pivot_lo, right) = scratch.select_nth_unstable_by(k_lo, f64::total_cmp);
    let v_lo = *pivot_lo;
    let v_hi = if k_hi - 1 == k_lo {
        v_lo
    } else {
        let rel = k_hi - 1 - k_lo - 1;
        let (_, pivot_hi, _) = right.select_nth_unstable_by(rel, f64::total_cmp);
        *pivot_hi
    };

    let interior_w = 1.0 / (nf * width);
    let mut sparse = Vec::with_capacity(k_hi - k_lo + 8);

    if v_lo == v_hi {
        // Entire quantile interval lies within a single tie value v_lo.
        let mut count_eq = 0usize;
        for (idx, &v) in total.iter().enumerate() {
            if v == v_lo {
                sparse.push((idx, 0.0));
                count_eq += 1;
            }
        }
        let w = 1.0 / count_eq as f64;
        for pair in &mut sparse {
            pair.1 = w;
        }
        return Ok((sparse, v_lo));
    }

    // Single O(N) pass: collect interior elements (v_lo < v < v_hi) directly with exact
    // weight 1 / (N * width), and track boundary tie groups at v_lo and v_hi.
    let mut n_lt_lo = 0usize;
    let mut eq_lo = Vec::new();
    let mut n_lt_hi = 0usize;
    let mut eq_hi = Vec::new();

    for (idx, &v) in total.iter().enumerate() {
        if v < v_lo {
            n_lt_lo += 1;
            n_lt_hi += 1;
        } else if v == v_lo {
            eq_lo.push(idx);
            n_lt_hi += 1;
        } else if v < v_hi {
            sparse.push((idx, interior_w));
            n_lt_hi += 1;
        } else if v == v_hi {
            eq_hi.push(idx);
        }
    }

    // Tie-symmetric mass for the lower boundary group spanning sorted ranks [n_lt_lo, n_lt_lo + eq_lo.len()).
    let lo_start = (n_lt_lo as f64 / nf).max(p_low);
    let lo_end = ((n_lt_lo + eq_lo.len()) as f64 / nf).min(p_high);
    if lo_end > lo_start && !eq_lo.is_empty() {
        let group_mass = (lo_end - lo_start) / width;
        let w_lo = group_mass / eq_lo.len() as f64;
        for idx in eq_lo {
            sparse.push((idx, w_lo));
        }
    }

    // Tie-symmetric mass for the upper boundary group spanning sorted ranks [n_lt_hi, n_lt_hi + eq_hi.len()).
    let hi_start = (n_lt_hi as f64 / nf).max(p_low);
    let hi_end = ((n_lt_hi + eq_hi.len()) as f64 / nf).min(p_high);
    if hi_end > hi_start && !eq_hi.is_empty() {
        let group_mass = (hi_end - hi_start) / width;
        let w_hi = group_mass / eq_hi.len() as f64;
        for idx in eq_hi {
            sparse.push((idx, w_hi));
        }
    }

    let portfolio_risk = checked_weighted_mean(sparse.iter().map(|&(i, w)| (total[i], w)))?;
    Ok((sparse, portfolio_risk))
}

fn build_euler_result(
    lines: &[&[f64]],
    total: &[f64],
    sparse_weights: &[(usize, f64)],
    d: usize,
    full_interval: bool,
    portfolio_risk_measure: f64,
    standalone_risk_measures: Vec<f64>,
) -> Result<EulerAllocationResult, CoreError> {
    let portfolio_mean = mean(total)?;
    let mut standalone_means = Vec::with_capacity(d);
    let mut allocated_total = Vec::with_capacity(d);
    let mut allocated_capital = Vec::with_capacity(d);

    for &col in lines {
        let mu_i = mean(col)?;
        let ac_i = if full_interval {
            mu_i
        } else {
            checked_weighted_mean(sparse_weights.iter().map(|&(idx, w)| (col[idx], w)))?
        };
        standalone_means.push(mu_i);
        allocated_total.push(ac_i);
        allocated_capital.push(ac_i - mu_i);
    }

    finalize_euler_struct(
        portfolio_risk_measure - portfolio_mean,
        portfolio_risk_measure,
        portfolio_mean,
        standalone_means,
        standalone_risk_measures,
        allocated_total,
        allocated_capital,
    )
}

fn finalize_euler_struct(
    portfolio_risk_capital: f64,
    portfolio_risk_measure: f64,
    portfolio_mean: f64,
    standalone_means: Vec<f64>,
    standalone_risk_measures: Vec<f64>,
    allocated_total: Vec<f64>,
    allocated_capital: Vec<f64>,
) -> Result<EulerAllocationResult, CoreError> {
    finite(portfolio_risk_capital)?;
    let allocation_shares: Vec<f64> = allocated_total
        .iter()
        .map(|&ac| {
            if portfolio_risk_measure.abs() > 0.0 {
                ac / portfolio_risk_measure
            } else {
                0.0
            }
        })
        .collect();
    let diversification_credit: Vec<f64> = standalone_risk_measures
        .iter()
        .zip(allocated_total.iter())
        .map(|(&s, &a)| s - a)
        .collect();
    let sum_standalone = checked_sum(standalone_risk_measures.iter().copied())?;
    let diversification_ratio = if sum_standalone.abs() > 0.0 {
        portfolio_risk_measure / sum_standalone
    } else {
        1.0
    };

    for field in [
        &allocated_capital,
        &allocation_shares,
        &diversification_credit,
    ] {
        validate_finite_slice(field)?;
    }
    finite(diversification_ratio)?;
    Ok(EulerAllocationResult {
        portfolio_risk_measure,
        portfolio_mean,
        portfolio_risk_capital,
        standalone_means,
        standalone_risk_measures,
        allocated_total,
        allocated_capital,
        allocation_shares,
        diversification_credit,
        diversification_ratio,
    })
}

#[cfg(test)]
mod precision_tests {
    use super::*;

    #[test]
    fn sd_includes_partial_blocks() {
        for n in 2..=11 {
            let line: Vec<_> = (1..=n).map(f64::from).collect();
            let result = euler_sd_allocation(&[&line, &line], 1.0).unwrap();
            let sd = (f64::from(n * (n + 1)) / 12.0).sqrt();
            assert!(result.allocated_capital[0].to_bits().abs_diff(sd.to_bits()) <= 8);
            assert!(
                result.standalone_risk_measures[0]
                    .to_bits()
                    .abs_diff((f64::from(n + 1) / 2.0 + sd).to_bits())
                    <= 8
            );
        }
    }

    #[test]
    fn sd_is_invariant_to_a_large_location_shift() {
        // Identical lines contribute their own sample SD to capital.
        let sd = (38.0_f64 / 3.0).sqrt();
        for offset in [0.0, 1e12] {
            let line = [0.0, 1.0, 3.0, 8.0].map(|x| x + offset);
            let result = euler_sd_allocation(&[&line, &line], 1.0).unwrap();
            assert_eq!(result.standalone_risk_measures[0], offset + 3.0 + sd);
            assert!(result.allocated_capital[0].to_bits().abs_diff(sd.to_bits()) <= 8);
        }
    }

    #[test]
    fn signed_cancellation_retains_small_terms_in_both_orders() {
        for terms in [[1e20, 1.0, -1e20], [1.0, 1e20, -1e20]] {
            assert_eq!(compensated_sum(terms.into_iter()), 1.0);
        }
    }

    #[test]
    fn tied_scenarios_with_a_signed_hedge_preserve_capital() {
        let mut gross = Vec::new();
        let mut hedge = Vec::new();
        for i in 0..4096 {
            let shock = f64::from(i % 64);
            let shift = f64::from(i / 64 % 8);
            gross.push(128.0 + shock + shift);
            hedge.push(-shift - shock / 2.0);
        }
        // S is uniform on 128, 128.5, ..., 159.5, each repeated 64 times.
        // The RVaR interval includes 0.4, 1, 1, 1, 1, 0.4 atoms at ranks 58..63.
        let lines = [gross.as_slice(), hedge.as_slice()];
        let sd_capital = 2.0 * (4096.0_f64 / 48.0).sqrt();
        for (result, expected) in [
            (euler_rvar_allocation(&lines, 0.9, 0.975).unwrap(), 14.0_f64),
            (euler_sd_allocation(&lines, 2.0).unwrap(), sd_capital),
        ] {
            let allocated = result.allocated_capital.iter().sum::<f64>();
            let reported = result.portfolio_risk_capital;
            for (x, y) in [
                (reported, expected),
                (allocated, expected),
                (allocated, reported),
            ] {
                assert!(x.to_bits().abs_diff(y.to_bits()) <= 8, "{x} vs {y}");
            }
        }
    }
}
