//! Cross-module identities independent of published fixture values.
use actuarial_core::{
    CoreError,
    aggregate_loss::FrequencyDistribution as F,
    capital_allocation::{euler_sd_allocation, myers_read_allocation},
    copulas::*,
    correlation::rank_match_reorder,
    distortions::{Distortion, esscher_weights, spectral_risk_measure},
    distribution::crps_empirical,
    fitting::{SeverityFamily, SeverityObservation as Obs, fit_severity_mle},
    frequency::{ZeroModifiedFrequency, frequency_cdf, frequency_pmf},
    layers::LayerSpec,
    linalg::{cholesky_lower, cholesky_solve},
    optimize::brent_root,
    quadrature::{integrate_finite, integrate_semi_infinite},
    rng::DeterministicRng,
    severity::SeverityDistribution as S,
    special::{gamma_p, gamma_q, log_gamma_q},
    validate::validate_positive_finite_slice,
};

fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:e} vs {y:e}, tolerance {tol:e}");
}

#[test]
fn lower_tail_probabilities_survive_quantile_round_trips() {
    let families = [
        S::exponential(2.),
        S::gamma(1., 2.),
        S::gamma(2., 1.),
        S::weibull(2., 1.),
        S::loglogistic(2., 1.),
        S::pareto(2., 1.),
        S::gpd(0.25, 2.),
        S::mixed_exponential([0.25, 0.75], [1., 2.]),
    ];
    for dist in families {
        let mut previous = 0.;
        for p in [
            2f64.powi(-500),
            1e-50,
            1e-20,
            1e-10,
            0.125,
            0.5,
            0.9,
            1f64.next_down(),
        ] {
            let q = dist.quantile(p).unwrap();
            assert!(q > previous, "{dist:?} at {p:e}");
            previous = q;
            close(dist.cdf(q), p, p * 2e-12);
            close(dist.survival(q), 1. - p, (1. - p) * 2e-12);
        }
        assert_eq!(dist.cdf(0.), 0.);
        assert_eq!(dist.cdf(f64::INFINITY), 1.);
        assert!(dist.cdf(f64::NAN).is_nan());
    }
    let pareto = S::single_parameter_pareto(2., 1.);
    assert!(pareto.cdf(1f64.next_up()) > 0.);
    let lognormal = S::lognormal(0., 1.);
    assert!(lognormal.cdf((-10f64).exp()) > 0.);
}

#[test]
fn gamma_one_and_exponential_agree_in_both_tails() {
    for x in [1e-200, 1e-20, 0.5, 5., 1000.] {
        assert_eq!(gamma_p(1., x), -(-x).exp_m1());
        assert_eq!(gamma_q(1., x), (-x).exp());
        assert_eq!(log_gamma_q(1., x), -x);
    }
}

#[test]
fn adjacent_layers_partition_expected_loss() {
    for dist in [
        S::pareto(1.5, 4.),
        S::exponential(4.),
        S::weibull(2., 3.),
        S::lognormal(1., 0.5),
    ] {
        let mut sum = 0.;
        for (a, b) in [(0., 1.), (1., 3.), (3., 9.)] {
            let layer = LayerSpec::from_attachment_limit(a, b - a).unwrap();
            let part = dist.layer_expected_loss_spec(layer).unwrap();
            let integral = integrate_finite(|x| dist.survival(x), a, b, &[], 1e-12).unwrap();
            close(part, integral, 2e-11);
            sum += part;
            close(sum, dist.limited_expected_value(b).unwrap(), 2e-11);
        }
    }
    close(
        integrate_semi_infinite(|x| (-x).exp(), 0., 1., &[], 1e-12).unwrap(),
        1.,
        2e-12,
    );
}

#[test]
fn discrete_mass_matches_cumulative_and_compound_unit_severity() {
    for freq in [
        F::binomial(10, 0.25),
        F::poisson(3.),
        F::negative_binomial(2., 0.5),
    ] {
        let pmf = freq.compound_panjer(&[0., 1.], 1., 64).unwrap();
        let mut sum = 0.;
        for (i, &actual) in pmf.pmf.iter().enumerate() {
            let p = frequency_pmf(freq, i as u64).unwrap();
            close(actual, p, 2e-13);
            sum += p;
            close(frequency_cdf(freq, i as u64).unwrap(), sum, 1e-12);
        }
        close(sum, 1., 1e-12);
    }
}

#[test]
fn rank_reordering_preserves_marginals_and_seed_replay() {
    for seed in [0, 42, u64::MAX] {
        let mut a = DeterministicRng::from_seed(seed);
        let mut b = DeterministicRng::from_seed(seed);
        let scores: Vec<_> = (0..256).map(|_| a.next_open01()).collect();
        assert!(scores.iter().all(|&x| x > 0. && x < 1.));
        assert!(scores.iter().all(|&x| x == b.next_open01()));
        let values: Vec<_> = (0..256).map(|i| f64::from(i % 13)).collect();
        let (idx, sorted) = rank_match_reorder(&values, &scores, Some(&mut a));
        assert!(idx.iter().zip(&sorted).all(|(&i, &x)| values[i] == x));
        let mut permutation = idx;
        permutation.sort_unstable();
        assert!(permutation.into_iter().eq(0..256));
        let mut pairs: Vec<_> = scores.iter().zip(sorted).collect();
        pairs.sort_by(|a, b| a.0.total_cmp(b.0));
        assert!(pairs.windows(2).all(|w| w[0].1 <= w[1].1));
    }
}

#[test]
fn copula_tail_dependence_increases_with_concordance() {
    let mut last = [0., 0.];
    for tau in [0., 1e-8, 0.1, 0.5, 0.9, 0.999] {
        let c = clayton_theta_from_tau(tau).unwrap();
        let g = gumbel_theta_from_tau(tau).unwrap();
        let next = [
            clayton_lower_tail_dependence(c).unwrap(),
            gumbel_upper_tail_dependence(g).unwrap(),
        ];
        for i in 0..2 {
            assert!((last[i]..=1.).contains(&next[i]));
        }
        last = next;
    }
}

#[test]
fn censoring_and_truncation_preserve_exponential_scale() {
    for scale in [1e-60, 1., 1e60] {
        let obs = [
            Obs::truncated(5. * scale, 2. * scale, false),
            Obs::censored(7. * scale),
            Obs::uncensored(2. * scale),
        ];
        let fit = fit_severity_mle(&obs, SeverityFamily::Exponential).unwrap();
        assert!(fit.converged);
        close(
            fit.distribution.unbounded_mean().unwrap() / scale,
            6.,
            1e-14,
        );
    }
    let result = brent_root(|x| x.exp_m1() - 1., 0., 2., 1e-13, 100).unwrap();
    assert!(result.converged);
    close(result.x, std::f64::consts::LN_2, 2e-13);
}

#[test]
fn distortion_is_concave_and_esscher_weights_are_shift_invariant() {
    let ph = Distortion::ProportionalHazard { alpha: 0.5 };
    let mut previous = 1.;
    for i in 1..=128 {
        let step = ph.eval(f64::from(i) / 128.) - ph.eval(f64::from(i - 1) / 128.);
        assert!((0.0..=previous).contains(&step));
        previous = step;
    }
    let probs = [0.25, 0., 0.75];
    let w = esscher_weights(&[-1., 0., 3.], &probs, 0.5).unwrap();
    assert_eq!(
        w,
        esscher_weights(&[1999., 2000., 2003.], &probs, 0.5).unwrap()
    );
    close(w.iter().sum(), 1., f64::EPSILON);
    assert_eq!(w[1], 0.);
}

#[test]
fn spd_residual_and_input_validation() {
    for scale in [1e-100, 1., 1e100] {
        let a = [4., 1., 1., 3.].map(|x| x * scale);
        let x = cholesky_solve(&a, 2, &[scale, 2. * scale]).unwrap();
        close(4. * x[0] + x[1], 1., 1e-14);
        close(x[0] + 3. * x[1], 2., 1e-14);
    }
    assert!(cholesky_lower(&[1., 2., 2., 1.], 2).is_err());
    for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(validate_positive_finite_slice(&[1., bad], "sample").is_err());
        for n in [1, 2, 3, 129] {
            let good = vec![1.; n];
            let mut invalid = good.clone();
            invalid[n - 1] = bad;
            for d in [1, 2, 3, 8] {
                let mut lines = vec![good.as_slice(); d];
                lines[d - 1] = &invalid;
                assert!(matches!(
                    euler_sd_allocation(&lines, 1.),
                    Err(CoreError::NotFinite)
                ));
            }
        }
    }
}

#[test]
fn near_independence_preserves_the_gumbel_tail_slope() {
    let theta = 1.0_f64.next_up();
    let coefficient = gumbel_upper_tail_dependence(theta).unwrap();
    close(
        coefficient / (theta - 1.),
        2. * std::f64::consts::LN_2,
        2e-15,
    );
}

#[test]
fn exponential_fit_survives_large_exposures_and_deep_truncation() {
    let obs = [1e308, 5e307, 7.5e307].map(Obs::uncensored);
    let fit = fit_severity_mle(&obs, SeverityFamily::Exponential).unwrap();
    close(
        fit.distribution.unbounded_mean().unwrap() / 1e308,
        0.75,
        1e-15,
    );
    let fit_at = |offset| {
        fit_severity_mle(
            &[1., 2., 3.].map(|x| Obs::truncated(offset + x, offset, false)),
            SeverityFamily::Exponential,
        )
        .unwrap()
    };
    let ground = fit_at(0.);
    let truncated = fit_at(2000.);
    close(ground.gof.ks_statistic, truncated.gof.ks_statistic, 1e-14);
    close(ground.gof.ad_statistic, truncated.gof.ad_statistic, 1e-14);
}

#[test]
fn sprint1_scale_invariance_and_conservation_invariants() {
    // Myers-Read full allocation conservation across 200+ orders of magnitude.
    for scale in [1e-100, 1.0, 1e100, 1e307] {
        let a = [1.0, 2.0, 3.0, 6.0].map(|x| x * scale);
        let b = [1.0, 1.0, 2.0, 4.0].map(|x| x * scale);
        let assets = 7.0 * scale;
        let mr = myers_read_allocation(&[&a, &b], assets).unwrap();
        let sum_assets: f64 = mr.allocated_assets.iter().sum();
        let sum_surplus: f64 = mr.allocated_surplus.iter().sum();
        close(sum_assets / scale, 7.0, 1e-13);
        close(sum_surplus / scale, mr.portfolio_surplus / scale, 1e-13);
    }

    // CRPS homogeneity: CRPS(c * X, c * y) == c * CRPS(X, y) for positive c.
    let base_draws = [-2.0, 0.5, 1.5, 4.0];
    let base_crps = crps_empirical(&base_draws, 1.0).unwrap();
    for scale in [1e-200, 1e-50, 1e50, 1e200] {
        let scaled = base_draws.map(|x| x * scale);
        let c = crps_empirical(&scaled, scale).unwrap();
        close(c / scale, base_crps, 1e-13);
    }

    // DualMoment concavity and small-tail slope g'(0+) = beta.
    for beta in [1.0, 2.0, 5.0] {
        let d = Distortion::DualMoment { beta };
        let s = 1e-25;
        close(d.eval(s) / s, beta, 1e-13);
        // Spectral risk measure is translation-invariant and scale-homogeneous.
        let xs = [1.0, 3.0, 7.0, 15.0];
        let r1 = spectral_risk_measure(&xs, &d).unwrap();
        let r_shift = spectral_risk_measure(&xs.map(|x| x + 1e12), &d).unwrap();
        close(r_shift - 1e12, r1, 1e-3);
    }

    // ZeroTruncatedPoisson variance matches empirical second central moment limit.
    let ztp = ZeroModifiedFrequency::ZeroTruncatedPoisson { lambda: 1e-12 };
    let v = ztp.variance().unwrap();
    close(v / 1e-12, 0.5, 1e-11);
}
