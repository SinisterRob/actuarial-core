//! Verification tests for `actuarial-core::optimize` and `actuarial-core::fitting`.

use actuarial_core::prelude::*;

const SEED: u64 = 42069;

#[test]
fn brent_root_minimize_and_nelder_mead_accuracy() {
    // Root of x^3 - 2 = 0 is 2^(1/3)
    let root = brent_root(|x| x * x * x - 2.0, 0.0, 2.0, 1e-12, 100).unwrap();
    assert!(root.converged);
    assert!((root.x - 2.0_f64.cbrt()).abs() < 1e-11);

    // Minimum of (x - 3)^2 + 1 on [0, 10] is x = 3
    let min1d = brent_minimize(|x| (x - 3.0).powi(2) + 1.0, 0.0, 10.0, 1e-10, 100).unwrap();
    assert!(min1d.converged);
    assert!((min1d.x - 3.0).abs() < 1e-8);

    // Minimum of Rosenbrock-like bowl (x - 2)^2 + 4 (y + 1)^2 is (2, -1)
    let min2d = nelder_mead(
        |p| (p[0] - 2.0).powi(2) + 4.0 * (p[1] + 1.0).powi(2),
        &[0.0, 0.0],
        &[0.5, 0.5],
        1e-12,
        1_000,
    )
    .unwrap();
    assert!(min2d.converged);
    assert!((min2d.x[0] - 2.0).abs() < 1e-5);
    assert!((min2d.x[1] + 1.0).abs() < 1e-5);
}

#[test]
fn severity_mle_recovers_parameters_under_truncation_and_censoring() {
    let mut rng = DeterministicRng::from_seed(SEED);

    // 1. Exponential under deductible=2000 & policy limit=25000
    let true_exp = SeverityDistribution::exponential(10_000.0);
    let mut exp_obs = Vec::new();
    for _ in 0..1_500 {
        let x = true_exp.sample(&mut rng).unwrap();
        if x > 2_000.0 {
            if x >= 25_000.0 {
                exp_obs.push(SeverityObservation::truncated(25_000.0, 2_000.0, true));
            } else {
                exp_obs.push(SeverityObservation::truncated(x, 2_000.0, false));
            }
        }
    }
    let exp_fit = fit_severity_mle(&exp_obs, SeverityFamily::Exponential).unwrap();
    assert!(exp_fit.converged);
    let est_mean = exp_fit.distribution.unbounded_mean().unwrap();
    assert!(
        (est_mean - 10_000.0).abs() / 10_000.0 < 0.08,
        "estimated mean={est_mean}"
    );
    assert!(exp_fit.gof.ks_statistic.is_finite());
    assert!(exp_fit.gof.ad_statistic.is_finite());

    // 2. Lognormal ground-up & candidate ranking picks Lognormal over Exponential
    let true_ln = SeverityDistribution::lognormal(9.0, 0.9);
    let ln_obs: Vec<SeverityObservation> = (0..600)
        .map(|_| SeverityObservation::uncensored(true_ln.sample(&mut rng).unwrap()))
        .collect();
    let ranked = rank_severity_candidates(
        &ln_obs,
        &[
            SeverityFamily::Exponential,
            SeverityFamily::Lognormal,
            SeverityFamily::Gamma,
            SeverityFamily::Weibull,
            SeverityFamily::Loglogistic,
        ],
    )
    .unwrap();
    assert_eq!(ranked[0].family, SeverityFamily::Lognormal);
    assert!(ranked[0].gof.aic <= ranked[1].gof.aic);
    assert!(ranked[0].gof.ks_statistic < 0.06);
}
