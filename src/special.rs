//! Neutral special-function and rank-statistic helpers.
//!
//! This module sits below every actuarial layer (`deterministic`,
//! `diagnostics`, `stochastic`, `capital`, `excess`) so diagnostics can use
//! normal / chi-square tail probabilities and rank correlations without
//! importing sibling-layer internals.
//!
//! All functions are pure, allocation-light, and panic-free.

use std::f64::consts::{SQRT_2, TAU};

/// Standard normal CDF `Φ(z)` via the Cody (1969) rational `erfc`
/// approximation (max absolute error `< 1e-15`).
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc(-z / SQRT_2)
}

/// Two-sided normal p-value `2 · (1 − Φ(|z|))`, clamped to `[0, 1]`.
/// Returns `NaN` for `NaN` input.
pub fn two_sided_normal_p_value(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    (2.0 * normal_cdf(-z.abs())).clamp(0.0, 1.0)
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 (Cody 1969).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 0.46875 {
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_02e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_171e3,
        ];
        let y = x * x;
        let num = (((A[4] * y + A[0]) * y + A[1]) * y + A[2]) * y + A[3];
        let den = (((y + B[0]) * y + B[1]) * y + B[2]) * y + B[3];
        1.0 - x * num / den
    } else if x <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_701e-1,
            8.883_149_794_388_375,
            6.611_919_063_714_163e1,
            2.986_351_381_974_001e2,
            8.819_522_212_417_69e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_125e2,
            5.371_811_018_620_099e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        // Horner form: (((C8 x + C0) x + C1) x + ... ) x + C7.
        let mut num = C[8] * x + C[0];
        for &c in &C[1..8] {
            num = num * x + c;
        }
        // Horner form: ((x + D0) x + D1) x + ... + D7.
        let mut den = x + D[0];
        for &d in &D[1..8] {
            den = den * x + d;
        }
        (-x * x).exp() * num / den
    } else if x < 26.5 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_228e-2,
            6.587_491_615_298_378e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822,
            1.872_952_849_923_460_5e0,
            5.279_051_029_514_285e-1,
            6.051_834_131_244_132e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let y = 1.0 / (x * x);
        let num = ((((P[5] * y + P[0]) * y + P[1]) * y + P[2]) * y + P[3]) * y + P[4];
        let den = ((((y + Q[0]) * y + Q[1]) * y + Q[2]) * y + Q[3]) * y + Q[4];
        let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
        (-x * x).exp() / x * (inv_sqrt_pi - y * num / den)
    } else {
        0.0
    }
}

/// Natural log of the gamma function for `z > 0` (Lanczos, `g = 7`, `n = 9`).
/// Returns `NaN` for non-positive or non-finite input.
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if !(z > 0.0) || !z.is_finite() {
        return f64::NAN;
    }
    if z < 1.0 {
        return ln_gamma_1p(z) - z.ln();
    }
    let x = z - 1.0;
    let mut sum = COEFFS[0];
    for (idx, &coeff) in COEFFS.iter().enumerate().skip(1) {
        sum += coeff / (x + idx as f64);
    }
    let t = x + 7.5;
    0.5 * TAU.ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// `ln Γ(a + b) − ln Γ(a)` for `a, b > 0`, without the catastrophic
/// cancellation of differencing two large `ln Γ` values when `a ≫ 1`.
///
/// For `a ≥ 1000` the Stirling series (through `z⁻⁵`) is differenced
/// analytically: `(a+b−½)·ln a + (a+b−½)·ln1p(b/a) − (a−½)·ln a − b + …`
/// is rewritten as `b·ln a + (a+b−½)·ln1p(b/a) − b + Δ(1/(12z) − 1/(360z³) + 1/(1260z⁵))`,
/// whose terms are all well conditioned (truncation error `< 1e-24`).
pub fn ln_gamma_ratio(a: f64, b: f64) -> f64 {
    if !(a > 0.0) || !(b > 0.0) || !a.is_finite() || !b.is_finite() {
        return f64::NAN;
    }
    if a < 1000.0 {
        return ln_gamma(a + b) - ln_gamma(a);
    }
    let c = a + b;
    let tail = |z: f64| {
        let z2 = z * z;
        1.0 / (12.0 * z) - 1.0 / (360.0 * z * z2) + 1.0 / (1260.0 * z * z2 * z2)
    };
    b * a.ln() + ((c - 0.5) * (b / a).ln_1p() - b) + (tail(c) - tail(a))
}

/// Regularized incomplete beta function `I_x(a, b)` for `x ∈ (0, 1)`,
/// `a > 0`, `b > 0` via Lentz's modified continued fraction
/// (Numerical Recipes §6.4), taking caller-supplied `ln x` and `ln(1 − x)`
/// (callers that know `x` only as a ratio compute these without rounding `x`
/// first). The prefactor `ln B(a, b)` uses [`ln_gamma_ratio`], so it stays
/// accurate for very large shape parameters.
/// Regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x.is_nan() || a.is_nan() || b.is_nan() || a <= 0.0 || b <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    regularized_incomplete_beta_ln(x, 1.0 - x, x.ln(), (-x).ln_1p(), a, b)
}

fn regularized_incomplete_beta_ln(
    x: f64,
    one_minus_x: f64,
    ln_x: f64,
    ln_1mx: f64,
    a: f64,
    b: f64,
) -> f64 {
    let ln_beta = if a >= b {
        ln_gamma_ratio(a, b) - ln_gamma(b)
    } else {
        ln_gamma_ratio(b, a) - ln_gamma(a)
    };
    let bt = (a * ln_x + b * ln_1mx + ln_beta).exp();
    // Compare with the complement form so neither branch depends on a
    // rounded `1 − x` (critical when `x` is within ~1e-8 of 1).
    if x * (b + 1.0) < one_minus_x * (a + 1.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, one_minus_x) / b
    }
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 20_000;
    const EPS: f64 = 1.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step.
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Student-$t$ cumulative distribution function `F_{t_ν}(x)` for `ν > 0`.
///
/// `x = ±∞` returns `1` / `0`; non-finite or non-positive `ν` and `NaN` `x`
/// return `NaN`. Uses `F = 1 − ½ I_{ν/(ν+x²)}(ν/2, ½)` with `ln(ν/(ν+x²))`
/// evaluated as `−ln1p(x²/ν)` and a cancellation-free `ln B(ν/2, ½)`, so the
/// result stays below `Φ(x)` for `x > 0` and converges to it as `ν → ∞`
/// (beyond `ν = 1e12` the normal CDF is returned; the gap is `< 1e-12`).
pub fn student_t_cdf(x: f64, nu: f64) -> f64 {
    if x.is_nan() || !nu.is_finite() || nu <= 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    if nu > 1.0e12 {
        return normal_cdf(x);
    }
    let r = x * x / nu;
    if r == 0.0 {
        return 0.5;
    }
    // t = ν / (ν + x²) = 1 / (1 + r) and 1 − t = r / (1 + r), both formed
    // without subtracting from 1. When `x²` overflows, work with
    // `1/r = ν/x²` from `ln r = 2 ln|x| − ln ν` instead.
    let (t_arg, one_minus_t, ln_t, ln_1mt) = if r.is_finite() {
        (
            1.0 / (1.0 + r),
            r / (1.0 + r),
            -r.ln_1p(),
            r.ln() - r.ln_1p(),
        )
    } else {
        let ln_r = 2.0 * x.abs().ln() - nu.ln();
        let inv_r = (-ln_r).exp();
        (
            inv_r / (1.0 + inv_r),
            1.0 / (1.0 + inv_r),
            -ln_r - inv_r.ln_1p(),
            -inv_r.ln_1p(),
        )
    };
    let ib = regularized_incomplete_beta_ln(t_arg, one_minus_t, ln_t, ln_1mt, 0.5 * nu, 0.5);
    if x >= 0.0 { 1.0 - 0.5 * ib } else { 0.5 * ib }
}

/// Inverse standard normal CDF `Φ⁻¹(p)` for `p ∈ (0, 1)`: Acklam's (2003)
/// rational approximation (relative error `< 1.15e-9`) refined by one Halley
/// step on the accurate [`normal_cdf`], giving close to full double precision.
/// Returns `NaN` outside `(0, 1)`; `0` and `1` map to `∓∞`.
pub fn inv_normal_cdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p.is_nan() || !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p == 1.0 {
        return f64::INFINITY;
    }
    let x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // Halley refinement. In the upper tail work with the complement so the
    // residual keeps relative precision.
    let (e, sign) = if p > 0.5 {
        (normal_cdf(-x) - (1.0 - p), -1.0)
    } else {
        (normal_cdf(x) - p, 1.0)
    };
    let u = sign * e * TAU.sqrt() * (0.5 * x * x).exp();
    let refined = x - u / (1.0 + 0.5 * x * u);
    if refined.is_finite() { refined } else { x }
}

/// Regularized upper incomplete gamma `Q(a, x) = Γ(a, x) / Γ(a)` for
/// `a > 0`, `x >= 0` (series for `x < a + 1`, Lentz continued fraction
/// otherwise; Numerical Recipes §6.2). Returns `NaN` on invalid input.
pub fn regularized_upper_gamma(a: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 500;
    const EPS: f64 = 1e-15;
    const TINY: f64 = 1e-300;
    if !(a > 0.0) || !(x >= 0.0) || !a.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let log_prefactor = -x + a * x.ln() - ln_gamma(a);
    if x < a + 1.0 {
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..MAX_ITER {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * EPS {
                break;
            }
        }
        (1.0 - (log_prefactor + sum.ln()).exp()).clamp(0.0, 1.0)
    } else {
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / TINY;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=MAX_ITER {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < TINY {
                d = TINY;
            }
            c = b + an / c;
            if c.abs() < TINY {
                c = TINY;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < EPS {
                break;
            }
        }
        if h > 0.0 {
            (log_prefactor + h.ln()).exp().clamp(0.0, 1.0)
        } else {
            (log_prefactor.exp() * h).clamp(0.0, 1.0)
        }
    }
}

/// Upper-tail chi-square probability `P(χ²_k > x)`.
pub fn chi_square_survival(x: f64, degrees_of_freedom: usize) -> f64 {
    if degrees_of_freedom == 0 {
        return f64::NAN;
    }
    regularized_upper_gamma(0.5 * degrees_of_freedom as f64, 0.5 * x)
}

/// 1-based average (mid) ranks with ties sharing their mean rank.
///
/// The sort breaks equal values by index, so the result is deterministic.
/// This is the crate's single rank implementation (diagnostics and capital
/// both use it).
pub fn average_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && values[order[j]] == values[order[i]] {
            j += 1;
        }
        // 1-based midrank for indices i..j is (i + 1 + j) / 2.
        let avg_rank = f64::midpoint((i + 1) as f64, j as f64);
        for &idx in &order[i..j] {
            ranks[idx] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Sample Pearson correlation between two equal-length slices (`NaN` when
/// undefined: fewer than 2 points, length mismatch, a constant column, or
/// non-finite data). Falls back to a rescaled computation when the direct
/// sums overflow or underflow, so extreme monetary scales are handled.
pub fn pearson_correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 || n != y.len() {
        return f64::NAN;
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxy = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let dx = a - mx;
        let dy = b - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let denom = (sxx * syy).sqrt();
    if sxx.is_normal()
        && syy.is_normal()
        && denom.is_normal()
        && sxy.is_finite()
        && x.iter().any(|&value| value != x[0])
        && y.iter().any(|&value| value != y[0])
    {
        (sxy / denom).clamp(-1.0, 1.0)
    } else {
        scaled_pearson(x, y)
    }
}

/// Pearson after rescaling each column to avoid overflow or underflow.
pub fn scaled_pearson(x: &[f64], y: &[f64]) -> f64 {
    let max_abs = |values: &[f64]| {
        values.iter().try_fold(0.0_f64, |scale, &value| {
            value.is_finite().then(|| scale.max(value.abs()))
        })
    };
    let (Some(scale_x), Some(scale_y)) = (max_abs(x), max_abs(y)) else {
        return f64::NAN;
    };
    if scale_x == 0.0 || scale_y == 0.0 {
        return f64::NAN;
    }

    // Centering near the first observation keeps small differences between
    // large, nearly equal values when shifting by that observation is finite.
    let shifted = |value: f64, anchor: f64, scale: f64| {
        let delta = value - anchor;
        if delta.is_finite() {
            delta / scale
        } else {
            value / scale - anchor / scale
        }
    };
    let scaled_x = |value| shifted(value, x[0], scale_x);
    let scaled_y = |value| shifted(value, y[0], scale_y);
    let n = x.len() as f64;
    let mx = x.iter().copied().map(scaled_x).sum::<f64>() / n;
    let my = y.iter().copied().map(scaled_y).sum::<f64>() / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        let dx = scaled_x(a) - mx;
        let dy = scaled_y(b) - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    (sxy / (sxx.sqrt() * syy.sqrt())).clamp(-1.0, 1.0)
}

/// Tie-adjusted Spearman rank correlation between two equal-length slices
/// (`NaN` when undefined or when either slice contains `NaN`).
pub fn spearman_correlation(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 || x.len() != y.len() {
        return f64::NAN;
    }
    if x.iter().any(|v| v.is_nan()) || y.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    pearson_correlation(&average_ranks(x), &average_ranks(y))
}

// ===========================================================================
// High-Accuracy Incomplete Gamma, Digamma & PDFs
// ===========================================================================

/// Standard normal CDF alias (evaluates [`normal_cdf`] via Cody 1969 `erfc`).
#[inline]
pub fn normal_cdf_exact(z: f64) -> f64 {
    normal_cdf(z)
}

/// Standard normal probability density function `φ(x) = exp(-x² / 2) / sqrt(2π)`.
#[inline]
pub fn normal_pdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    (-0.5 * x * x).exp() / std::f64::consts::TAU.sqrt()
}

/// Log Student-*t* probability density function with `df > 0` degrees of freedom.
pub fn log_student_t_pdf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    let log_norm = if df > 1e8 {
        // Stirling expansion of ln Γ((df+1)/2) - ln Γ(df/2) - 0.5 ln(df * pi)
        // avoids catastrophic cancellation and df * PI overflow.
        let inv_df = 1.0 / df;
        -0.5 * std::f64::consts::TAU.ln() - 0.25 * inv_df + (inv_df * inv_df * inv_df) / 24.0
    } else {
        let half_df = 0.5 * df;
        ln_gamma(half_df + 0.5)
            - ln_gamma(half_df)
            - f64::midpoint(df.ln(), std::f64::consts::PI.ln())
    };
    let ratio = if x.abs() > 1e100 {
        let ln_r = 2.0 * x.abs().ln() - df.ln();
        if ln_r > 700.0 {
            return log_norm - f64::midpoint(df, 1.0) * ln_r;
        }
        ln_r.exp()
    } else {
        (x * x) / df
    };
    let log_kernel = -f64::midpoint(df, 1.0) * ratio.ln_1p();
    log_norm + log_kernel
}

/// Student-*t* probability density function with `df > 0` degrees of freedom.
pub fn student_t_pdf(x: f64, df: f64) -> f64 {
    let lp = log_student_t_pdf(x, df);
    if lp.is_nan() {
        f64::NAN
    } else {
        lp.exp()
    }
}

/// Log standard normal survival `ln Φ(-z)` without underflow for large `z > 0`.
///
/// For `z <= 25.0`, evaluates `ln(Φ(-z))` directly via Cody's `erfc` (`< 1e-15` accuracy,
/// well above `f64::MIN_POSITIVE`). For `z > 25.0`, evaluates the asymptotic Mills-ratio
/// expansion directly in log-space (`< 2e-13` relative error, avoiding underflow to `0.0`).
pub fn log_normal_survival(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z > 25.0 {
        let inv_z2 = 1.0 / (z * z);
        let series = 1.0
            - inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - inv_z2 * (105.0 - 945.0 * inv_z2))));
        -0.5 * z * z - 0.5 * std::f64::consts::TAU.ln() - z.ln() + series.max(1e-300).ln()
    } else {
        normal_cdf_exact(-z).max(1e-300).ln()
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)` for `a > 0, x >= 0`.
pub fn gamma_q(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.is_infinite() {
        return 0.0;
    }
    if a < 1.0 && x <= SMALL_SHAPE_MAX_X {
        gamma_q_small_shape(a, x).clamp(0.0, 1.0)
    } else if x >= a + 1.0 {
        gamma_q_cf_log(a, x).exp().clamp(0.0, 1.0)
    } else {
        (1.0 - gamma_p(a, x)).clamp(0.0, 1.0)
    }
}

/// Log regularized upper incomplete gamma `ln Q(a, x)` for `a > 0, x >= 0`
/// without right-tail underflow for large `x`.
pub fn log_gamma_q(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return f64::NEG_INFINITY;
    }
    if a < 1.0 && x <= SMALL_SHAPE_MAX_X {
        gamma_q_small_shape(a, x).clamp(f64::MIN_POSITIVE, 1.0).ln()
    } else if x >= a + 1.0 {
        gamma_q_cf_log(a, x).min(0.0)
    } else {
        (1.0 - gamma_p(a, x)).clamp(1e-300, 1.0).ln()
    }
}

/// Upper end of the `x` range handled by [`gamma_q_small_shape`] for `a < 1`
/// (DiDonato & Morris 1986 use the analogous series for `x <= 1.5`).
const SMALL_SHAPE_MAX_X: f64 = 1.5;
/// Largest `a` for which `ln Γ(1 + a)` uses the zeta Taylor series (`0.2^k` truncation
/// `< 1e-17` after [`LN_GAMMA_1P_TERMS`] terms).
const LN_GAMMA_1P_SERIES_MAX: f64 = 0.2;
/// Number of Taylor terms in [`ln_gamma_1p`].
const LN_GAMMA_1P_TERMS: usize = 26;
/// Relative truncation of the alternating series in [`gamma_q_small_shape`].
const SMALL_SHAPE_SERIES_EPS: f64 = 1e-17;
/// Hard cap on series terms (`x <= 1.5` converges in < 30 terms).
const SMALL_SHAPE_SERIES_MAX_TERMS: usize = 200;

/// Riemann zeta `ζ(k)` for integer `k >= 2` (closed forms / tabulated odd values for `k < 10`,
/// direct summation, which converges geometrically fast, for `k >= 10`).
fn zeta_int(k: usize) -> f64 {
    use std::f64::consts::PI;
    match k {
        2 => PI * PI / 6.0,
        3 => 1.202_056_903_159_594_3,
        4 => PI.powi(4) / 90.0,
        5 => 1.036_927_755_143_37,
        6 => PI.powi(6) / 945.0,
        7 => 1.008_349_277_381_922_8,
        8 => PI.powi(8) / 9450.0,
        9 => 1.002_008_392_826_082_2,
        _ => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let e = k as i32;
            let mut sum = 0.0;
            // n^-k < 1e-18 for n >= 64 when k >= 10; sum small terms first.
            for n in (2..=64_u32).rev() {
                sum += f64::from(n).powi(-e);
            }
            1.0 + sum
        }
    }
}

/// `ln Γ(1 + a)` with full *relative* accuracy as `a -> 0`, for `0 <= a < 1`.
///
/// For `a <= LN_GAMMA_1P_SERIES_MAX`: `ln Γ(1 + a) = -γ a + sum_{k>=2} (-a)^k ζ(k) / k`
/// (Abramowitz & Stegun 6.1.33). Otherwise the Lanczos value, whose magnitude there is
/// `>= 0.08`, has no damaging cancellation.
fn ln_gamma_1p(a: f64) -> f64 {
    if a > LN_GAMMA_1P_SERIES_MAX {
        return ln_gamma(1.0 + a);
    }
    let mut acc = 0.0;
    for k in (2..=LN_GAMMA_1P_TERMS).rev() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let term = sign * a.powi(k as i32) * zeta_int(k) / k as f64;
        acc += term;
    }
    -std::f64::consts::EULER_GAMMA * a + acc
}

/// `Q(a, x)` for `0 < a < 1`, `0 < x <= SMALL_SHAPE_MAX_X` without the `1 - P` cancellation
/// (`Q ≈ a E1(x)` as `a -> 0`; DiDonato & Morris 1986, *ACM TOMS* 12(4), small-`a` branch).
///
/// From `P = x^a / Γ(1 + a) · (1 - J)` with `J = -a sum_{n>=1} (-x)^n / (n! (a + n))`:
/// `Q = -expm1(L) + e^L J`, `L = a ln x - ln Γ(1 + a)`, with `ln Γ(1 + a)` from
/// [`ln_gamma_1p`] so `L = O(a)` keeps full relative accuracy.
fn gamma_q_small_shape(a: f64, x: f64) -> f64 {
    let l = a * x.ln() - ln_gamma_1p(a);
    let mut sum = 0.0;
    let mut pow = 1.0; // (-x)^n / n!
    for n in 1..=SMALL_SHAPE_SERIES_MAX_TERMS {
        let nf = n as f64;
        pow *= -x / nf;
        let term = pow / (a + nf);
        sum += term;
        if term.abs() <= SMALL_SHAPE_SERIES_EPS * sum.abs() {
            break;
        }
    }
    let j = -a * sum;
    -l.exp_m1() + l.exp() * j
}

/// Digamma function `ψ(x) = d/dx ln Γ(x)` for `x > 0` via recurrence shift and
/// asymptotic Bernoulli series (accurate to `< 1e-14`).
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut acc = 0.0;
    while x < 12.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv_x = 1.0 / x;
    let inv_x2 = inv_x * inv_x;
    acc + x.ln()
        - 0.5 * inv_x
        - inv_x2
            * (1.0 / 12.0
                - inv_x2
                    * (1.0 / 120.0
                        - inv_x2 * (1.0 / 252.0 - inv_x2 * (1.0 / 240.0 - inv_x2 / 132.0))))
}

/// Regularized lower incomplete gamma `P(a, x) = γ(a, x) / Γ(a)` for `a > 0, x >= 0`.
pub fn gamma_p(a: f64, x: f64) -> f64 {
    if a.is_nan() || x.is_nan() || a <= 0.0 {
        return f64::NAN;
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    if x < a + 1.0 {
        // Series representation: P(a, x) = e^{-x} x^a sum_{n=0}^∞ x^n / Γ(a + n + 1).
        let max_iter = 2_000_usize
            .max((12.0 * a.sqrt()).ceil() as usize)
            .min(50_000);
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..max_iter {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        (sum * ln_gamma_prefactor(a, x).exp()).clamp(0.0, 1.0)
    } else {
        (1.0 - gamma_q_cf(a, x)).clamp(0.0, 1.0)
    }
}

/// Log of regularized upper incomplete gamma `ln Q(a, x)` via modified Lentz
/// continued fraction for `x >= a + 1` (avoids underflow for large `x`).
fn gamma_q_cf_log(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    let max_iter = 2_000_usize
        .max((12.0 * a.sqrt()).ceil() as usize)
        .min(50_000);
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=max_iter {
        let fi = i as f64;
        let an = -fi * (fi - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    ln_gamma_prefactor(a, x) + h.max(TINY).ln()
}

/// `ln(x^a e^{-x} / Γ(a))` for `a > 0, x > 0`, the common prefactor of the incomplete-gamma
/// series and continued fraction.
///
/// For `a >= STIRLING_MIN_SHAPE` the direct form `-x + a ln x - ln Γ(a)` loses ~`|ln Γ(a)|·ε`
/// absolute (relative error 1e-11 at `a = 1e4`, 2e-9 at `a = 1e6`). Writing
/// `ln Γ(a) = (a - 1/2) ln a - a + ln(2π)/2 + δ(a)` and `u = (x - a) / a` gives the
/// cancellation-free form (Temme 1979; DiDonato & Morris 1986, *ACM TOMS* 12(4), `rcomp`):
/// `-a·rlog1(u) + ln(a / 2π)/2 - δ(a)` with `rlog1(u) = u - ln(1 + u)`.
fn ln_gamma_prefactor(a: f64, x: f64) -> f64 {
    if a >= STIRLING_MIN_SHAPE {
        let u = (x - a) / a;
        -a * rlog1(u) + 0.5 * (a / std::f64::consts::TAU).ln() - stirling_correction(a)
    } else {
        -x + a * x.ln() - ln_gamma(a)
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)` via modified Lentz
/// continued fraction for `x >= a + 1`.
fn gamma_q_cf(a: f64, x: f64) -> f64 {
    gamma_q_cf_log(a, x).exp().clamp(0.0, 1.0)
}

const STIRLING_MIN_SHAPE: f64 = 10.0;

/// Stirling-series remainder `δ(z) = ln Γ(z) - [(z - 1/2) ln z - z + ln(2π) / 2]` for
/// `z >= STIRLING_MIN_SHAPE` (R `lgammacor`; DiDonato & Morris 1992, *ACM TOMS* 18(3)).
fn stirling_correction(z: f64) -> f64 {
    // B_{2k} / (2k (2k - 1)) for k = 1..=7
    const C: [f64; 7] = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360_360.0,
        1.0 / 156.0,
    ];
    let inv_z2 = 1.0 / (z * z);
    let mut acc = 0.0;
    for &c in C.iter().rev() {
        acc = acc * inv_z2 + c;
    }
    acc / z
}

/// `u - ln(1 + u)` for `u > -1` without cancellation near `u = 0` (DiDonato & Morris `rlog1`).
///
/// For `|u| <= 1/2`, with `r = u / (2 + u)`: `ln(1 + u) = 2 atanh(r)` and `u - 2r = r u`, so
/// `u - ln(1 + u) = r u - 2 sum_{k>=1} r^(2k+1) / (2k + 1)` with `|r| <= 1/3`.
fn rlog1(u: f64) -> f64 {
    const SERIES_MAX_ABS_U: f64 = 0.5;
    const MAX_TERMS: usize = 40;
    if u.abs() > SERIES_MAX_ABS_U {
        return u - u.ln_1p();
    }
    let r = u / (2.0 + u);
    let r2 = r * r;
    let mut power = r * r2;
    let mut series = 0.0;
    for k in 1..=MAX_TERMS {
        let term = power / ((2 * k + 1) as f64);
        series += term;
        if term.abs() <= f64::EPSILON * series.abs() {
            break;
        }
        power *= r2;
    }
    r * u - 2.0 * series
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_cdf_matches_reference_points() {
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
        assert!((normal_cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-12);
        assert!((normal_cdf(-1.0) - 0.158_655_253_931_457_05).abs() < 1e-13);
        assert!((normal_cdf(3.0) - 0.998_650_101_968_369_9).abs() < 1e-13);
        assert!((two_sided_normal_p_value(1.959_963_984_540_054) - 0.05).abs() < 1e-12);
        assert!(two_sided_normal_p_value(f64::NAN).is_nan());
    }

    /// Reference values from mpmath at 50 digits.
    #[test]
    fn student_t_cdf_matches_high_precision_references_including_huge_nu() {
        let cases = [
            (1.0, 9e7, 0.841_344_744_724_261_1),
            (1.0, 4.0, 0.813_049_516_849_970_6),
            (-5.0, 5.0, 0.002_052_357_990_026_661),
            (2.5, 30.0, 0.990_942_175_465_966_7),
            (-30.0, 3.0, 4.067_640_213_581_979e-5),
            (0.3, 1e5, 0.617_911_110_404_831_2),
        ];
        for (x, nu, reference) in cases {
            let got = student_t_cdf(x, nu);
            assert!(
                ((got - reference) / reference).abs() < 1e-11,
                "t_cdf({x}, {nu}) = {got}, reference {reference}"
            );
        }
        // Heavier tails than the normal: F_t(1) < Phi(1) for any finite nu.
        assert!(student_t_cdf(1.0, 9e7) < normal_cdf(1.0));
        assert_eq!(student_t_cdf(f64::INFINITY, 3.0), 1.0);
        assert_eq!(student_t_cdf(f64::NEG_INFINITY, 3.0), 0.0);
        assert_eq!(student_t_cdf(0.0, 3.0), 0.5);
        assert!(student_t_cdf(f64::NAN, 3.0).is_nan());
        assert!(student_t_cdf(1.0, 0.0).is_nan());
    }

    /// `x²` overflows for `|x| > ~1.34e154`; the CDF must still return the
    /// endpoint probabilities. For `ν = 1` (Cauchy), `F(x) = ½ + atan(x)/π`,
    /// so `F(−x) ≈ 1/(πx)` for large `x`.
    #[test]
    fn student_t_cdf_handles_overflowing_squares() {
        for x in [1.0e155, 1.0e200, 1.0e300] {
            let lower = student_t_cdf(-x, 1.0);
            let expected = 1.0 / (std::f64::consts::PI * x);
            assert!(
                (lower - expected).abs() <= 1e-12 * expected,
                "x={x}: {lower} vs {expected}"
            );
            assert_eq!(student_t_cdf(x, 1.0), 1.0);
            for nu in [0.05, 0.5, 3.0, 30.0] {
                let lo = student_t_cdf(-x, nu);
                let hi = student_t_cdf(x, nu);
                assert!((0.0..=0.5).contains(&lo), "nu={nu}, x={x}: {lo}");
                assert!((0.5..=1.0).contains(&hi), "nu={nu}, x={x}: {hi}");
            }
        }
        let at_max = student_t_cdf(-f64::MAX, 1.0);
        assert!(at_max > 0.0 && at_max < 2e-309, "{at_max}");
        assert_eq!(student_t_cdf(f64::MAX, 0.5), 1.0);
        // Continuity across the overflow switch.
        let below = student_t_cdf(-1.3e154, 1.0);
        let above = student_t_cdf(-1.4e154, 1.0);
        assert!(((below / above) - 1.4 / 1.3).abs() < 1e-12);
    }

    /// References from mpmath `loggamma(a + b) − loggamma(a)` at 40 digits,
    /// on both sides of the asymptotic switch at `a = 1000`.
    #[test]
    fn ln_gamma_ratio_matches_references_on_both_sides_of_the_switch() {
        let cases = [
            (999.999, 0.5, 3.453_752_139_371_027),
            (999.999, 2.5, 17.271_259_450_497_193),
            (1000.0, 0.5, 3.453_752_639_496_277),
            (1000.0, 1.0, 6.907_755_278_982_137),
            (1000.0, 2.5, 17.271_261_948_625_938),
        ];
        for (a, b, reference) in cases {
            let got = ln_gamma_ratio(a, b);
            assert!(
                ((got - reference) / reference).abs() < 1e-12,
                "ln_gamma_ratio({a}, {b}) = {got}, reference {reference}"
            );
        }
        // Γ(n + 1) / Γ(n) = n.
        assert!((ln_gamma_ratio(5e7, 1.0) - 5e7_f64.ln()).abs() < 1e-12);
    }

    /// Reference quantiles from mpmath at 50 digits, evaluated at the exact
    /// binary value of each `f64` probability (e.g. `0.999_999_f64` is
    /// `1 − 1.0000000000267e-6`, which moves the quantile by ~5e-12).
    #[test]
    fn inv_normal_cdf_is_accurate_to_near_double_precision() {
        let cases = [
            (0.975, 1.959_963_984_540_053_9),
            (1e-10, -6.361_340_902_404_056),
            (0.999_999, 4.753_424_308_817_088),
            (0.3, -0.524_400_512_708_040_8),
        ];
        for (p, reference) in cases {
            let got = inv_normal_cdf(p);
            assert!(
                ((got - reference) / reference).abs() < 1e-13,
                "inv_normal_cdf({p}) = {got}, reference {reference}"
            );
        }
        assert_eq!(inv_normal_cdf(0.5), 0.0);
        assert_eq!(inv_normal_cdf(0.0), f64::NEG_INFINITY);
        assert_eq!(inv_normal_cdf(1.0), f64::INFINITY);
        assert!(inv_normal_cdf(1.5).is_nan());
    }

    #[test]
    fn ln_gamma_matches_factorials() {
        assert!(ln_gamma(1.0).abs() < 1e-12);
        assert!((ln_gamma(5.0) - 24.0_f64.ln()).abs() < 1e-12);
        assert!((ln_gamma(0.5) - std::f64::consts::PI.sqrt().ln()).abs() < 1e-12);
    }

    #[test]
    fn chi_square_survival_matches_tables() {
        // χ²_1 > 3.841459 has probability 0.05; χ²_2 survival is exp(-x/2).
        assert!((chi_square_survival(3.841_458_820_694_124, 1) - 0.05).abs() < 1e-10);
        assert!((chi_square_survival(5.0, 2) - (-2.5_f64).exp()).abs() < 1e-12);
        // χ²_10 > 18.307038 has probability 0.05 (both series & CF branches).
        assert!((chi_square_survival(18.307_038_053_275_14, 10) - 0.05).abs() < 1e-9);
        assert!((chi_square_survival(3.940_299_136_119_247, 10) - 0.95).abs() < 1e-9);
        assert!((chi_square_survival(0.0, 3) - 1.0).abs() < 1e-15);
        assert!(chi_square_survival(1.0, 0).is_nan());
    }

    #[test]
    fn spearman_handles_ties_and_monotone_maps() {
        assert!((spearman_correlation(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) - 1.0).abs() < 1e-15);
        assert!((spearman_correlation(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-15);
        assert_eq!(average_ranks(&[5.0, 1.0, 5.0]), vec![2.5, 1.0, 2.5]);
        assert!(spearman_correlation(&[1.0], &[1.0]).is_nan());
    }

    #[test]
    fn regularized_upper_gamma_large_a_and_pearson_extreme_scale_stay_finite() {
        // Large degrees of freedom across both series (x < a + 1) and CF (x >= a + 1).
        let q_lo = regularized_upper_gamma(500.0, 480.0);
        let q_hi = regularized_upper_gamma(500.0, 520.0);
        assert!(q_lo.is_finite() && q_lo > 0.5 && q_lo < 1.0, "q_lo={q_lo}");
        assert!(q_hi.is_finite() && q_hi > 0.0 && q_hi < 0.5, "q_hi={q_hi}");

        // Large-magnitude inputs where sxx and syy are finite (~1e200) or would overflow (~1e400).
        let x = [1e100, 2e100, 3e100];
        let y = [1e100, 2e100, 3e100];
        assert!((pearson_correlation(&x, &y) - 1.0).abs() < 1e-12);

        let x_huge = [1e200, 2e200, 3e200];
        let y_unit = [1.0, 2.0, 3.0];
        assert!((pearson_correlation(&x_huge, &y_unit) - 1.0).abs() < 1e-12);

        let x_tiny = [1e-200, 2e-200, 3e-200];
        assert!((pearson_correlation(&x_tiny, &y_unit) - 1.0).abs() < 1e-12);

        // Domain guards for ln_gamma.
        for bad in [0.0, -0.5, -10.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(ln_gamma(bad).is_nan(), "ln_gamma({bad}) should be NaN");
        }
    }
}
