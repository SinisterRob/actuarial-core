//! Adversarial audit regressions for actuarial-core Sprint 1 (AC01–AC08).
//! Each test reproduces a silent numerical failure or validation bypass on v0.2.3 (907cdcd).

use actuarial_core::aggregate_loss::{
    lattice_stop_loss_with_tolerance, lattice_tvar_with_tolerance, lattice_var_with_tolerance,
};
use actuarial_core::capital_allocation::{myers_read_allocation, myers_read_from_default_ratio};
use actuarial_core::copulas::sample_ln_gamma;
use actuarial_core::correlation::{HighamOptions, correlation_matrix, nearest_correlation_matrix};
use actuarial_core::distortions::{Distortion, spectral_risk_measure};
use actuarial_core::distribution::{crps_empirical, interval_score};
use actuarial_core::error::CoreError;
use actuarial_core::fitting::{SeverityObservation, severity_log_likelihood};
use actuarial_core::frequency::ZeroModifiedFrequency;
use actuarial_core::layers::{LognormalLayerModel, LognormalLayerSampler};
use actuarial_core::optimize::{brent_minimize, nelder_mead};
use actuarial_core::quadrature::{integrate_finite, integrate_panels};
use actuarial_core::rng::DeterministicRng;
use actuarial_core::severity::SeverityDistribution;
use actuarial_core::special::{
    chi_square_survival, gamma_p, gamma_q, log_gamma_q, regularized_incomplete_beta,
    regularized_upper_gamma,
};

// ===========================================================================
// AC01: Myers-Read overflow, signed cancellation, and small-scale safe_assets
// ===========================================================================

#[test]
fn ac01_myers_read_handles_large_scales_without_nan_or_inf() {
    let a = [0.5e308, 1.0e308];
    let b = [0.5e308, 0.5e308];
    // Total S = [1.0e308, 1.5e308], mean L = 1.25e308, assets = 1.25e308.
    let res = myers_read_allocation(&[&a, &b], 1.25e308).unwrap();
    assert!(res.portfolio_liability.is_finite());
    assert!((res.portfolio_liability - 1.25e308).abs() <= 1e-12 * 1.25e308);
    assert!(res.allocated_surplus.iter().all(|v| v.is_finite()));
    assert!(res.allocated_assets.iter().all(|v| v.is_finite()));
    assert!(res.surplus_ratios.iter().all(|v| v.is_finite()));
    assert!(res.portfolio_surplus_ratio.is_finite());
    let sum_assets: f64 = res.allocated_assets.iter().sum();
    assert!((sum_assets - 1.25e308).abs() <= 1e-12 * 1.25e308);
}

#[test]
fn ac01_myers_read_preserves_signed_cancellation() {
    // Line 1 has mean (1e16 + 1 - 1e16 + 3) / 4 = 1.0.
    // Line 2 has mean (10 + 10 + 10 + 10) / 4 = 10.0.
    let l1 = [1e16, 1.0, -1e16, 3.0];
    let l2 = [10.0, 10.0, 10.0, 10.0];
    let res = myers_read_allocation(&[&l1, &l2], 12.0).unwrap();
    assert!(
        (res.line_liabilities[0] - 1.0).abs() < 1e-12,
        "lost small term in line_liabilities[0]: {}",
        res.line_liabilities[0]
    );
    assert!((res.portfolio_liability - 11.0).abs() < 1e-12);
}

#[test]
fn ac01_myers_read_from_default_ratio_tiny_scale_stays_positive() {
    // Tiny positive losses with ultra-small target ratio: safe_assets must remain positive and < s_max.
    let l1 = [1e-20, 2e-20, 3e-20, 4e-20];
    let l2 = [1e-20, 1e-20, 2e-20, 6e-20];
    for ratio in [1e-14, 1e-18] {
        let res = myers_read_from_default_ratio(&[&l1, &l2], ratio).unwrap();
        assert!(
            res.portfolio_assets > 0.0 && res.portfolio_assets < 10e-20,
            "ratio={ratio:e}, portfolio_assets={:e}",
            res.portfolio_assets
        );
        assert!(res.default_probability > 0.0);
    }
}

// ===========================================================================
// AC02: Incomplete gamma & beta domain guards and large-df convergence
// ===========================================================================

#[test]
fn ac02_chi_square_and_regularized_upper_gamma_converge_for_large_df() {
    // For X ~ chi^2_k with k = 20_000, P(X > k) ≈ 0.5 - sqrt(2/(9*pi*k)) ≈ 0.4981.
    // Fixed MAX_ITER=500 in regularized_upper_gamma previously truncated far too early (~1.0).
    let p = chi_square_survival(20_000.0, 20_000);
    assert!(
        (p - 0.5).abs() < 0.01,
        "chi_square_survival(20000, 20000) = {p} (expected ~0.498)"
    );
    // Small-shape cancellation check: Q(a, x) vs gamma_q(a, x).
    let q1 = regularized_upper_gamma(1e-12, 0.5);
    let q2 = gamma_q(1e-12, 0.5);
    assert!(
        q1 > 0.0 && (q1 - q2).abs() <= 1e-12 * q2,
        "q1={q1}, q2={q2}"
    );
}

#[test]
fn ac02_gamma_and_beta_reject_invalid_domains() {
    assert!(gamma_p(2.0, -1.0).is_nan());
    assert!(gamma_p(f64::INFINITY, 1.0).is_nan());
    assert!(gamma_q(f64::INFINITY, 1.0).is_nan());
    assert!(log_gamma_q(f64::INFINITY, 1.0).is_nan());
    assert!(regularized_incomplete_beta(0.5, f64::INFINITY, 2.0).is_nan());
    assert!(regularized_incomplete_beta(0.5, 2.0, f64::INFINITY).is_nan());
}

// ===========================================================================
// AC03: Lattice validation and NaN coverage bypass
// ===========================================================================

#[test]
fn ac03_lattice_helpers_reject_nan_and_invalid_shapes() {
    // NaN aliasing or total_mass must never bypass tail coverage checks.
    assert!(matches!(
        lattice_var_with_tolerance(1.0, &[0.5, 0.5], &[0.5, 1.0], 1.0, f64::NAN, 0.5, 0.01),
        Err(CoreError::NotFinite)
    ));
    assert!(matches!(
        lattice_tvar_with_tolerance(1.0, &[0.5, 0.5], &[0.5, 1.0], f64::NAN, 0.0, 0.5, 0.01),
        Err(CoreError::NotFinite)
    ));
    assert!(matches!(
        lattice_stop_loss_with_tolerance(1.0, &[0.5, 0.5], f64::NAN, 0.0, 0.5, 0.01),
        Err(CoreError::NotFinite)
    ));
    // Negative or NaN step, mismatched pmf/cdf lengths, negative/NaN pmf entries.
    assert!(
        lattice_var_with_tolerance(-1.0, &[0.5, 0.5], &[0.5, 1.0], 1.0, 0.0, 0.5, 0.01).is_err()
    );
    assert!(lattice_var_with_tolerance(1.0, &[0.5, 0.5], &[0.5], 1.0, 0.0, 0.9, 0.01).is_err());
    assert!(
        lattice_tvar_with_tolerance(1.0, &[f64::NAN, 1.0], &[0.0, 1.0], 1.0, 0.0, 0.5, 0.01)
            .is_err()
    );
    assert!(lattice_stop_loss_with_tolerance(1.0, &[-0.1, 1.1], 1.0, 0.0, 0.0, 0.01).is_err());
}

// ===========================================================================
// AC04: CRPS & interval_score overflow and NaN-clamping-to-zero
// ===========================================================================

#[test]
fn ac04_crps_and_interval_score_do_not_return_zero_or_inf_on_extreme_scales() {
    // True CRPS for {-1e308, +1e308} at y = 0:
    // term1 = 1e308, spread = (1 / 8) * 2 * (2e308) = 0.5e308 => CRPS = 0.5e308.
    let crps = crps_empirical(&[-1e308, 1e308], 0.0).unwrap();
    assert!(
        crps.is_finite() && (crps - 0.5e308).abs() <= 1e-12 * 0.5e308,
        "crps={crps}"
    );
    // interval_score must reject overflow instead of returning Ok(inf).
    assert!(matches!(
        interval_score(&[-1e308, 1e308], 0.0, 0.1),
        Err(CoreError::NotFinite)
    ));
}

// ===========================================================================
// AC05: Quadrature small-scale invariance and input validation
// ===========================================================================

#[test]
fn ac05_quadrature_is_scale_invariant_on_tiny_intervals_and_validates_inputs() {
    // Integrate a sharp Gaussian bump on [0, 1e-18] centered at 5e-19 with width 1e-20.
    // Exact integral ≈ sqrt(2*pi) * 1e-20.
    let mu = 5e-19;
    let sig = 1e-20;
    let val = integrate_finite(
        |x| {
            let z = (x - mu) / sig;
            (-0.5 * z * z).exp()
        },
        0.0,
        1e-18,
        &[mu],
        0.0,
    )
    .unwrap();
    let expected = std::f64::consts::TAU.sqrt() * sig;
    assert!(
        (val - expected).abs() <= 1e-9 * expected,
        "tiny-interval integral={val:e}, expected={expected:e}"
    );
    // Reject NaN or negative abs_tol and unsorted/NaN breakpoints.
    assert!(integrate_finite(|x| x, 0.0, 1.0, &[], f64::NAN).is_err());
    assert!(integrate_finite(|x| x, 0.0, 1.0, &[], -1e-6).is_err());
    assert!(integrate_panels(&|x| x, &[0.0, f64::NAN, 1.0], 0.0).is_err());
    assert!(integrate_panels(&|x| x, &[1.0, 0.0], 0.0).is_err());
}

// ===========================================================================
// AC06: DualMoment small-s cancellation & spectral_risk_measure compensation
// ===========================================================================

#[test]
fn ac06_dual_moment_preserves_tiny_tail_probabilities() {
    let d = Distortion::DualMoment { beta: 2.0 };
    let s = 1e-20;
    let g = d.eval(s);
    // g(s) = 1 - (1 - s)^2 = 2s - s^2 ≈ 2e-20.
    assert!(
        (g - 2e-20).abs() <= 1e-12 * 2e-20,
        "DualMoment(2.0).eval(1e-20) = {g:e}"
    );
}

#[test]
fn ac06_spectral_risk_measure_preserves_signed_cancellation_and_large_scale() {
    let d = Distortion::Tvar { p: 0.0 };
    let val = spectral_risk_measure(&[1e17, 1.0, -1e17, 3.0], &d).unwrap();
    assert!((val - 1.0).abs() < 1e-12, "spectral_risk_measure={val}");
    let big = spectral_risk_measure(&[1e308, 1e308], &d).unwrap();
    assert!((big - 1e308).abs() <= 1e-12 * 1e308, "big={big}");
}

// ===========================================================================
// AC07: Lognormal from mean/CV overflow & Gamma LEV overflow
// ===========================================================================

#[test]
fn ac07_lognormal_from_mean_cv_handles_large_cv() {
    let dist = SeverityDistribution::lognormal_from_mean_cv(1000.0, 1e200).unwrap();
    dist.validate().unwrap();
    if let SeverityDistribution::Lognormal { mu, sigma } = dist {
        assert!(mu.is_finite() && sigma.is_finite() && sigma > 0.0);
        let expected_sigma = (2.0 * 1e200_f64.ln()).sqrt();
        assert!((sigma - expected_sigma).abs() <= 1e-12 * expected_sigma);
    } else {
        panic!("expected Lognormal");
    }
}

#[test]
fn ac07_gamma_lev_handles_overflowing_mean_at_small_limit() {
    // Gamma(1e200, 1e200) has mass around 1e400 >> 1.0, so E[X ∧ 1.0] == 1.0.
    let dist = SeverityDistribution::gamma(1e200, 1e200);
    let lev = dist.limited_expected_value(1.0).unwrap();
    assert!((lev - 1.0).abs() < 1e-12, "lev={lev}");
}

// ===========================================================================
// AC08: ZeroModifiedFrequency variance cancellation & overflow
// ===========================================================================

#[test]
fn ac08_zero_truncated_poisson_variance_is_accurate_at_extremes() {
    // Tiny lambda: ZTP(1e-16) has P(N=1) ≈ 1 - 0.5e-16, P(N=2) ≈ 0.5e-16 => Var ≈ 0.5e-16.
    let ztp_small = ZeroModifiedFrequency::ZeroTruncatedPoisson { lambda: 1e-16 };
    let v_small = ztp_small.variance().unwrap();
    assert!(
        (v_small - 0.5e-16).abs() <= 1e-10 * 0.5e-16,
        "ZTP(1e-16) variance = {v_small:e}"
    );
    // Huge lambda: ZTP(1e160) has Var ≈ lambda = 1e160 without mu^2 overflow.
    let ztp_large = ZeroModifiedFrequency::ZeroTruncatedPoisson { lambda: 1e160 };
    let v_large = ztp_large.variance().unwrap();
    assert!(
        (v_large - 1e160).abs() <= 1e-12 * 1e160,
        "ZTP(1e160) variance = {v_large:e}"
    );
}

// ===========================================================================
// AC09: correlation_matrix signed cancellation & Spearman NaN propagation
// ===========================================================================

#[test]
fn ac09_correlation_matrix_matches_scaled_pearson_and_rejects_spearman_nan() {
    // Signed cancellation: x = [1e16, 1, -1e16, 3] has true mean 1.0.
    // Naive sum drops 1.0 and biases the correlation against y.
    let cols = vec![
        vec![1e12, 1e12 + 1.0, 1e12 + 3.0, 1e12 + 8.0],
        vec![0.0, 1.0, 3.0, 8.0],
    ];
    let cm = correlation_matrix(&cols, false);
    assert!(
        (cm[1] - 1.0).abs() < 1e-12,
        "large-offset Pearson correlation drifted: {}",
        cm[1]
    );

    // Spearman with NaN must return NaN off-diagonal, matching spearman_correlation.
    let nan_cols = vec![vec![1.0, f64::NAN, 3.0], vec![1.0, 2.0, 3.0]];
    let sm = correlation_matrix(&nan_cols, true);
    assert!(
        sm[1].is_nan() && sm[2].is_nan(),
        "Spearman correlation_matrix ignored NaN: {sm:?}"
    );
}

// ===========================================================================
// AC10: Higham nearest_correlation_matrix Frobenius norm scaling
// ===========================================================================

#[test]
fn ac10_nearest_correlation_matrix_handles_large_input_entries() {
    // Symmetric matrix with large diagonal (~1e200) converges to I_2, and its
    // Frobenius distance sqrt(2) * 1e200 must not overflow to +inf.
    let big = [1e200, 0.0, 0.0, 1e200];
    let res = nearest_correlation_matrix(&big, 2, &HighamOptions::default()).unwrap();
    let expected_dist = std::f64::consts::SQRT_2 * 1e200;
    assert!(
        res.frobenius_distance.is_finite()
            && (res.frobenius_distance - expected_dist).abs() <= 1e-12 * expected_dist,
        "frobenius_distance={:e}",
        res.frobenius_distance
    );
    assert!((res.matrix[0] - 1.0).abs() < 1e-12);
    assert!((res.matrix[3] - 1.0).abs() < 1e-12);
}

// ===========================================================================
// AC11: brent_minimize huge bracket & nelder_mead scale-relative convergence
// ===========================================================================

#[test]
fn ac11_brent_minimize_handles_huge_bracket_and_nelder_mead_converges_at_large_scale() {
    // Bracket [-1e308, 1e308] overflows naive `b - a`.
    let res = brent_minimize(|x| (x * 1e-308).powi(2), -1e308, 1e308, 1e-6, 500).unwrap();
    assert!(res.x.is_finite() && res.value.is_finite());
    assert!(res.x.abs() < 1e303, "x={:e}", res.x);

    // Nelder-Mead minimum at x = 1e16 where 1 ULP > tol.sqrt() = 1e-5.
    let opt = nelder_mead(
        |p| ((p[0] - 1e16) * 1e-16).powi(2),
        &[1.1e16],
        &[0.1e16],
        1e-10,
        500,
    )
    .unwrap();
    assert!(
        opt.converged,
        "nelder_mead failed to converge at 1e16 scale"
    );
    assert!(((opt.x[0] - 1e16) / 1e16).abs() < 1e-5);
}

// ===========================================================================
// AC13: LognormalLayerModel extreme sigma & LognormalLayerSampler cancellation/overflow
// ===========================================================================

#[test]
fn ac13_lognormal_layer_model_rejects_subnormal_sigma_overflow_and_sampler_avoids_cancellation() {
    // Subnormal sigma = 1e-315 overflows inv_sigma = 1/sigma to +inf.
    assert!(matches!(
        LognormalLayerModel::try_new(1000.0, 1e-315),
        Err(CoreError::NotFinite)
    ));

    // High thin layer on LognormalLayerSampler: simulated_lev(top) - simulated_lev(att)
    // cancels prefix_sums[k_att].
    let model = LognormalLayerModel::try_new(10_000.0, 1.0).unwrap();
    let sampler = LognormalLayerSampler::try_new(model, 10_000, 42).unwrap();
    let att = 200_000.0;
    let width = 1e-10;
    let layer = sampler.simulated_layer(att, att + width);
    assert!(
        layer > 0.0,
        "simulated_layer vanished due to LEV differencing cancellation: {layer:e}"
    );
    // Huge finite limit must not overflow ((n - k) * limit) before dividing by n.
    let lev_huge = sampler.simulated_lev(f64::MAX * 0.5);
    assert!(lev_huge.is_finite(), "simulated_lev overflowed: {lev_huge}");
}

// ===========================================================================
// AC14 & AC16: Public gamma samplers reject invalid shapes without NaN / hang
// ===========================================================================

#[test]
fn ac14_ac16_gamma_samplers_guard_invalid_shapes_and_tiny_shape_underflow() {
    let mut rng = DeterministicRng::from_seed(7);
    let g_small = rng.sample_gamma_ge1(0.3);
    assert!(g_small.is_finite() && g_small >= 0.0, "g_small={g_small}");
    assert_eq!(rng.sample_gamma_ge1(0.0), 0.0);
    assert_eq!(rng.sample_gamma_ge1(-1.0), 0.0);
    assert_eq!(rng.sample_gamma_ge1(f64::NAN), 0.0);
    assert_eq!(rng.sample_gamma_ge1(f64::INFINITY), 0.0);

    assert!(sample_ln_gamma(&mut rng, 0.0).is_nan());
    assert!(sample_ln_gamma(&mut rng, -1.0).is_nan());
    assert!(sample_ln_gamma(&mut rng, f64::NAN).is_nan());
    assert!(sample_ln_gamma(&mut rng, f64::INFINITY).is_nan());
}

// ===========================================================================
// AC15: severity_log_likelihood validates observations
// ===========================================================================

#[test]
fn ac15_severity_log_likelihood_validates_observations() {
    let dist = SeverityDistribution::exponential(100.0);
    assert!(matches!(
        severity_log_likelihood(&dist, &[SeverityObservation::uncensored(f64::NAN)]),
        Err(CoreError::NotFinite)
    ));
    assert!(matches!(
        severity_log_likelihood(&dist, &[SeverityObservation::uncensored(-10.0)]),
        Err(CoreError::NonPositive(_))
    ));
    assert!(matches!(
        severity_log_likelihood(&dist, &[SeverityObservation::truncated(50.0, 100.0, false)]),
        Err(CoreError::InvalidParameter(_))
    ));
}

// ===========================================================================
// AC18: Incomplete gamma convergence for huge shape a >= 1e7
// ===========================================================================

#[test]
fn ac18_incomplete_gamma_converges_for_huge_shape() {
    // At a = 1e10, x = 1e10, exact P(a, a) ≈ 0.5 + 1/(3*sqrt(2*pi*a)) ≈ 0.50000133.
    // The 50,000-iteration series cap previously truncated early and returned ~0.19!
    let a = 1e10_f64;
    let expected_p = 0.5 + 1.0 / (3.0 * (std::f64::consts::TAU * a).sqrt());
    let expected_q = 1.0 - expected_p;
    let p = gamma_p(a, a);
    let q = gamma_q(a, a);
    assert!(
        (p - expected_p).abs() < 1e-11,
        "gamma_p(1e10, 1e10) = {p} (expected {expected_p})"
    );
    assert!(
        (q - expected_q).abs() < 1e-11,
        "gamma_q(1e10, 1e10) = {q} (expected {expected_q})"
    );
    // Away from the mean: x = a + 2 * sqrt(a) => P ≈ Phi(2) ≈ 0.97725.
    let x_hi = a + 2.0 * a.sqrt();
    let q_hi = gamma_q(a, x_hi);
    assert!(
        (q_hi - 0.022_750_131_9).abs() < 1e-4,
        "gamma_q(1e10, a + 2*sqrt(a)) = {q_hi}"
    );
    // Deep upper tail: log_gamma_q must stay finite without underflow.
    let lq_deep = log_gamma_q(a, a + 50.0 * a.sqrt());
    assert!(
        lq_deep.is_finite() && lq_deep < -1000.0,
        "lq_deep={lq_deep}"
    );

    // Continuity across the a = 1e7 series/CF <-> Temme boundary.
    let p_below = gamma_p(9_999_999.0, 9_999_999.0);
    let p_at = gamma_p(10_000_000.0, 10_000_000.0);
    assert!(
        (p_below - p_at).abs() < 1e-10,
        "boundary jump: {p_below} vs {p_at}"
    );
}

// ===========================================================================
// AC19: Distortion validation, CCoC formula, and derivative boundary mutants
// ===========================================================================

#[test]
fn ac19_distortion_validation_ccoc_and_derivative_boundaries() {
    // Exact boundary accept/reject for every Distortion variant.
    assert!(Distortion::Ccoc { r: 0.0 }.validate().is_ok());
    assert!(Distortion::Ccoc { r: -1e-9 }.validate().is_err());
    assert!(Distortion::Ccoc { r: f64::NAN }.validate().is_err());

    assert!(
        Distortion::ProportionalHazard { alpha: 1.0 }
            .validate()
            .is_ok()
    );
    assert!(
        Distortion::ProportionalHazard { alpha: 0.0 }
            .validate()
            .is_err()
    );
    assert!(
        Distortion::ProportionalHazard { alpha: 1.0001 }
            .validate()
            .is_err()
    );

    assert!(Distortion::Wang { lambda: 0.0 }.validate().is_ok());
    assert!(Distortion::Wang { lambda: -1e-9 }.validate().is_err());

    assert!(
        Distortion::WangT {
            lambda: 0.0,
            df: 5.0
        }
        .validate()
        .is_ok()
    );
    assert!(
        Distortion::WangT {
            lambda: -1e-9,
            df: 5.0
        }
        .validate()
        .is_err()
    );
    assert!(
        Distortion::WangT {
            lambda: 0.0,
            df: 0.0
        }
        .validate()
        .is_err()
    );
    assert!(
        Distortion::WangT {
            lambda: f64::NAN,
            df: 5.0
        }
        .validate()
        .is_err()
    );
    assert!(
        Distortion::WangT {
            lambda: 0.0,
            df: f64::NAN
        }
        .validate()
        .is_err()
    );

    assert!(Distortion::DualMoment { beta: 1.0 }.validate().is_ok());
    assert!(Distortion::DualMoment { beta: 0.999 }.validate().is_err());

    assert!(Distortion::Tvar { p: 0.0 }.validate().is_ok());
    assert!(Distortion::Tvar { p: -1e-9 }.validate().is_err());
    assert!(Distortion::Tvar { p: 1.0 }.validate().is_err());

    // Exact CCoC value: r = 0.25, s = 0.4 => (0.4 + 0.25) / 1.25 = 0.52.
    let ccoc = Distortion::Ccoc { r: 0.25 };
    assert!((ccoc.eval(0.4) - 0.52).abs() < 1e-15);
    assert!((ccoc.derivative(0.4) - 0.8).abs() < 1e-15);

    // Derivative boundary contract: 0.0 at endpoints s = 0.0 and s = 1.0, NaN at NaN.
    for d in [
        ccoc,
        Distortion::ProportionalHazard { alpha: 0.5 },
        Distortion::DualMoment { beta: 2.0 },
        Distortion::Tvar { p: 0.5 },
    ] {
        assert_eq!(d.derivative(0.0), 0.0);
        assert_eq!(d.derivative(1.0), 0.0);
        assert!(d.derivative(f64::NAN).is_nan());
    }
    // Tvar derivative at exact kink s == 1 - p returns 0.0, below returns 1/(1-p).
    let tv = Distortion::Tvar { p: 0.25 };
    assert!((tv.derivative(0.5) - 4.0 / 3.0).abs() < 1e-15);
    assert_eq!(tv.derivative(0.75), 0.0);
    // eval_slice writes exact values and rejects shape mismatch.
    let mut out = [0.0; 2];
    ccoc.eval_slice(&[0.0, 0.4], &mut out).unwrap();
    assert_eq!(out[0], 0.0);
    assert!((out[1] - 0.52).abs() < 1e-15);
    assert!(ccoc.eval_slice(&[0.0], &mut out).is_err());
}
