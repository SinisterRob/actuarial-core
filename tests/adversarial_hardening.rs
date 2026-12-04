//! Adversarial hardening regression tests for `actuarial-core` v0.2.1.

use actuarial_core::distortions::{Distortion, esscher_weights};
use actuarial_core::error::CoreError;
use actuarial_core::fitting::{
    SeverityFamily, SeverityObservation, fit_severity_mle, rank_severity_candidates,
    severity_log_likelihood,
};
use actuarial_core::frequency::{
    FrequencyDistribution, ZeroModifiedFrequency, frequency_cdf, sample_frequency,
};
use actuarial_core::layers::LognormalLayerModel;
use actuarial_core::optimize::{brent_minimize, brent_root, nelder_mead};
use actuarial_core::rng::DeterministicRng;
use actuarial_core::severity::SeverityDistribution;
use actuarial_core::special::{gamma_q, log_gamma_q, student_t_pdf};

#[test]
fn frequency_cdf_is_o1_even_at_u64_max() {
    let pois = FrequencyDistribution::Poisson { lambda: 5.0 };
    assert!((frequency_cdf(pois, u64::MAX).unwrap() - 1.0).abs() < 1e-12);
    assert!((frequency_cdf(pois, 1_000_000_000).unwrap() - 1.0).abs() < 1e-12);

    let bin = FrequencyDistribution::Binomial {
        m: 1_000_000,
        q: 0.3,
    };
    assert!((frequency_cdf(bin, u64::MAX).unwrap() - 1.0).abs() < 1e-12);
    assert!((frequency_cdf(bin, 1_000_000).unwrap() - 1.0).abs() < 1e-12);

    let nb = FrequencyDistribution::NegativeBinomial { r: 2.0, beta: 3.0 };
    assert!((frequency_cdf(nb, u64::MAX).unwrap() - 1.0).abs() < 1e-12);
    assert!((frequency_cdf(nb, 0).unwrap() - 0.0625).abs() < 1e-12);
}

#[test]
fn sample_frequency_binomial_near_one_terminates_fast() {
    let mut rng = DeterministicRng::from_seed(42);
    let bin = FrequencyDistribution::Binomial {
        m: 1_000_000_000_000,
        q: 1.0 - 1e-11,
    };
    for _ in 0..32 {
        let k = sample_frequency(bin, &mut rng).unwrap();
        assert!(k <= 1_000_000_000_000);
        assert!(k > 999_999_999_000);
    }
}

#[test]
fn sample_frequency_rejects_u64_overflow() {
    let mut rng = DeterministicRng::from_seed(7);
    let huge = FrequencyDistribution::Poisson { lambda: 1e30 };
    assert!(matches!(
        sample_frequency(huge, &mut rng),
        Err(CoreError::NotFinite)
    ));
}

#[test]
fn zero_modified_tiny_lambda_has_no_cancellation() {
    let zm = ZeroModifiedFrequency::ZeroTruncatedPoisson { lambda: 1e-18 };
    let mean = zm.mean().unwrap();
    let var = zm.variance().unwrap();
    let pgf0 = zm.pgf_real(0.0).unwrap();
    let pgf1 = zm.pgf_real(1.0).unwrap();
    assert!(mean.is_finite() && (mean - 1.0).abs() < 1e-12);
    assert!(var.is_finite() && var < 1e-12);
    assert!(pgf0.is_finite() && pgf0.abs() < 1e-12);
    assert!(pgf1.is_finite() && (pgf1 - 1.0).abs() < 1e-12);
}

#[test]
fn zero_modified_heavy_tail_sample_does_not_truncate_to_one() {
    let mut rng = DeterministicRng::from_seed(123);
    // p0_base = (1 + 1e5)^(-0.005) ≈ 0.944 >= 0.9, with extreme tail > 10_000.
    let zt = ZeroModifiedFrequency::ZeroTruncatedNegativeBinomial {
        r: 0.005,
        beta: 1e5,
    };
    let mut max_draw = 0u64;
    for _ in 0..200 {
        let k = zt.sample(&mut rng).unwrap();
        assert!(k >= 1);
        max_draw = max_draw.max(k);
    }
    assert!(
        max_draw > 10_000,
        "expected tail draw > 10_000, got {max_draw}"
    );
}

#[test]
fn distortions_handle_nan_and_extreme_tails() {
    let tvar = Distortion::Tvar { p: 0.95 };
    assert!(tvar.eval(f64::NAN).is_nan());
    assert!(tvar.derivative(f64::NAN).is_nan());
    let mut out = [0.0; 2];
    assert!(matches!(
        tvar.eval_slice(&[0.5, f64::NAN], &mut out),
        Err(CoreError::NotFinite)
    ));

    let wang = Distortion::Wang { lambda: 0.5 };
    // At s = 1e-200, z ≈ -30.2, normal_pdf(z) underflows to 0.0 in linear space,
    // but exp(-lambda * z - 0.5 * lambda^2) is huge and finite (> 1e6).
    let d_wang = wang.derivative(1e-200);
    assert!(
        d_wang > 1e5,
        "expected positive tail derivative, got {d_wang}"
    );

    let wang_t = Distortion::WangT {
        lambda: 0.5,
        df: 10.0,
    };
    let d_wt = wang_t.derivative(1e-200);
    assert!(d_wt > 1.0, "expected WangT tail derivative > 1, got {d_wt}");

    // Huge df does not overflow df * PI.
    let pdf_huge_df = student_t_pdf(0.0, 1e308);
    assert!(pdf_huge_df.is_finite() && (pdf_huge_df - 0.3989422804014327).abs() < 1e-10);

    // Esscher overflow returns NotFinite rather than misleading probability error.
    let err = esscher_weights(&[1e308], &[1.0], 10.0).unwrap_err();
    assert!(matches!(err, CoreError::NotFinite));
}

#[test]
fn gamma_q_and_severity_handle_infinity_and_extreme_parameters() {
    assert_eq!(gamma_q(2.0, f64::INFINITY), 0.0);
    assert_eq!(log_gamma_q(2.0, f64::INFINITY), f64::NEG_INFINITY);

    let g = SeverityDistribution::Gamma {
        shape: 2.0,
        scale: 1.0,
    };
    assert_eq!(g.survival(f64::INFINITY), 0.0);
    let wide = g.layer_expected_loss(0.0, 1e20).unwrap();
    assert!((wide - 2.0).abs() < 1e-6, "expected ~2.0, got {wide}");

    let g_tiny = SeverityDistribution::Gamma {
        shape: 2.0,
        scale: 1e-15,
    };
    let q50 = g_tiny.quantile(0.5).unwrap();
    assert!((g_tiny.cdf(q50) - 0.5).abs() < 1e-9);

    let w = SeverityDistribution::Weibull {
        shape: 0.004,
        scale: 1.0,
    };
    assert!(w.pdf(1e100).is_finite());
    let w_lev = w.limited_expected_value(10.0).unwrap();
    assert!(w_lev.is_finite() && (0.0..=10.0).contains(&w_lev));

    let ll = SeverityDistribution::Loglogistic {
        alpha: 500.0,
        beta: 1.0,
    };
    assert!(ll.pdf(1e10).is_finite());
    let ll_lev = ll.limited_expected_value(1e10).unwrap();
    assert!(ll_lev.is_finite() && ll_lev > 0.0);
    let ll_xs = ll.excess_expected_value(1e10).unwrap();
    assert!(ll_xs.is_finite() && ll_xs >= 0.0);
}

#[test]
fn lognormal_layer_model_serde_enforces_invariants() {
    let bad =
        r#"{"mean": -100.0, "sigma": 0.5, "inv_sigma": 2.0, "log_mean": 0.0, "pdf_scale": 1.0}"#;
    assert!(serde_json::from_str::<LognormalLayerModel>(bad).is_err());

    let ok = LognormalLayerModel::try_new(1000.0, 0.8).unwrap();
    let json = serde_json::to_string(&ok).unwrap();
    let roundtrip: LognormalLayerModel = serde_json::from_str(&json).unwrap();
    assert_eq!(ok, roundtrip);
}

#[test]
fn optimize_and_fitting_reject_nan_and_handle_extreme_scales() {
    // nelder_mead ignores -NaN rather than sorting it as best.
    let res = nelder_mead(
        |p| {
            if p[0] < 0.0 {
                -f64::NAN
            } else {
                (p[0] - 2.0).powi(2)
            }
        },
        &[1.0],
        &[0.5],
        1e-8,
        500,
    )
    .unwrap();
    assert!(res.value.is_finite() && (res.x[0] - 2.0).abs() < 1e-3);

    // Invalid tol returns InvalidParameter, not ShapeMismatch.
    assert!(matches!(
        nelder_mead(|p| p[0] * p[0], &[1.0], &[0.5], -1.0, 100),
        Err(CoreError::InvalidParameter(_))
    ));

    // brent_minimize converges accurately on narrow intervals < 2e-10.
    let bm = brent_minimize(|x| (x - 3e-12).powi(2), 0.0, 1e-11, 1e-8, 200).unwrap();
    assert!(bm.converged && (bm.x - 3e-12).abs() < 1e-14);

    // brent_root handles huge bracket where b - a overflows f64::MAX.
    let br = brent_root(|x| x, -1e308, 1e308, 1e-12, 200).unwrap();
    assert!(br.converged && br.x.abs() < 1e-6);

    // severity_log_likelihood works in log space without underflow below -745.
    let dist = SeverityDistribution::Exponential { mean: 1.0 };
    let obs = [SeverityObservation::uncensored(1000.0)];
    let ll = severity_log_likelihood(&dist, &obs).unwrap();
    assert!((ll - (-1000.0)).abs() < 1e-9);

    // rank_severity_candidates propagates NotFinite rather than masking as NonConvergence.
    let bad_obs = [SeverityObservation::uncensored(f64::NAN)];
    assert!(matches!(
        rank_severity_candidates(&bad_obs, &[SeverityFamily::Gamma]),
        Err(CoreError::NotFinite)
    ));

    // Large-scale Gamma MLE does not overflow sample_mean^2.
    let big_obs = [
        SeverityObservation::uncensored(1e200),
        SeverityObservation::uncensored(2e200),
        SeverityObservation::uncensored(3e200),
    ];
    let fit = fit_severity_mle(&big_obs, SeverityFamily::Gamma).unwrap();
    assert!(fit.gof.log_likelihood.is_finite());
}
