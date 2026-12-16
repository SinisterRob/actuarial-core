//! Deterministic properties and portable reference checks for the release suite.
use actuarial_core::{
    aggregate_loss::FrequencyDistribution as Frequency,
    copulas::{clayton_copula_sample, gumbel_copula_sample, student_t_copula_sample},
    correlation::{CorrelationType, repair_correlation_matrix},
    frequency::frequency_cdf,
    linalg::cholesky_lower,
    rng::DeterministicRng,
    severity::SeverityDistribution as Severity,
};

#[test]
fn seeded_tail_round_trips_across_scales() {
    let mut rng = DeterministicRng::from_seed(23);
    for case in 0..1024 {
        let scale = 2f64.powi(case % 601 - 300);
        let p = 2f64.powi(-(case % 100 + 1)) * rng.next_open01();
        let shape = 1. + 3. * rng.next_open01();
        for dist in [
            Severity::exponential(scale),
            Severity::weibull(shape, scale),
            Severity::pareto(shape, scale),
            Severity::gpd(shape / 10., scale),
            Severity::loglogistic(shape, scale),
        ] {
            let x = dist.quantile(p).unwrap();
            let back = dist.cdf(x);
            assert!(
                (back - p).abs() <= p * 1e-12,
                "case {case} {dist:?} {p:e} -> {back:e}"
            );
            assert!(dist.cdf(x * 2.) >= back);
        }
    }
}

#[test]
fn high_dimensional_dependence_and_repair() {
    for n in [16, 64] {
        let lower = -1. / (n - 1) as f64;
        let matrix = |rho| {
            (0..n * n)
                .map(|i| if i % (n + 1) == 0 { 1. } else { rho })
                .collect::<Vec<_>>()
        };
        let draw =
            |m: &[f64]| student_t_copula_sample(m, n, 5., CorrelationType::LatentGaussian, 512, 23);
        let invalid = matrix(lower - 1e-4);
        assert!(draw(&invalid).is_err());
        let repaired = repair_correlation_matrix(&invalid, n).unwrap();
        cholesky_lower(&repaired, n).unwrap();
        for i in 0..n {
            assert!((repaired[i * (n + 1)] - 1.).abs() < 1e-12);
            for j in 0..i {
                assert!((repaired[i * n + j] - repaired[j * n + i]).abs() < 1e-12);
            }
        }
        let near = matrix(1. - 1e-12);
        let positive = draw(&near).unwrap();
        assert_eq!(positive.columns, draw(&near).unwrap().columns);
        for col in &positive.columns[1..] {
            let error = col
                .iter()
                .zip(&positive.columns[0])
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                / 512.;
            assert!(error < 1e-4);
        }
        for sample in [
            positive,
            draw(&matrix(lower + 1e-9)).unwrap(),
            draw(&repaired).unwrap(),
            clayton_copula_sample(n, 2., 512, 23).unwrap(),
            gumbel_copula_sample(n, 2., 512, 23).unwrap(),
        ] {
            assert_eq!(sample.columns.len(), n);
            for col in sample.columns {
                assert_eq!(col.len(), 512);
                assert!(col.iter().all(|&x| x > 0. && x < 1.));
                assert!((col.iter().sum::<f64>() / 512. - 0.5).abs() < 0.1);
            }
        }
    }
}

#[test]
fn compound_laws_preserve_mass_at_extreme_units() {
    for freq in [
        Frequency::poisson(40.),
        Frequency::binomial(100, 0.25),
        Frequency::negative_binomial(5., 2.),
    ] {
        for step in [1e-100, 1., 1e100] {
            let severity = [0.125, 0.25, 0.125, 0.5];
            let direct = freq.compound_panjer(&severity, step, 2048).unwrap();
            let fourier = freq.compound_fft(&severity, step, 2048, Some(0.)).unwrap();
            for dist in [&direct, &fourier] {
                assert!((dist.total_mass - 1.).abs() < 1e-11);
                assert!(dist.cdf.windows(2).all(|p| p[0] <= p[1]));
                assert!((dist.mean / dist.exact_theoretical_mean - 1.).abs() < 1e-10);
                assert!((dist.variance / dist.exact_theoretical_variance - 1.).abs() < 1e-8);
            }
            for (a, b) in direct.pmf.iter().zip(&fourier.pmf) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn portable_reference_values() {
    // Analytic constants and independently evaluated probabilities. These
    // guard every CI platform without linking the MPFR harness into the crate.
    let tiny = 2f64.powi(-60);
    assert_eq!(
        Severity::exponential(1.).cdf(tiny).to_bits(),
        tiny.to_bits()
    );
    assert_eq!(Severity::gamma(1., 1.).cdf(tiny).to_bits(), tiny.to_bits());
    for (actual, expected) in [
        (
            frequency_cdf(Frequency::poisson(4.), 3).unwrap(),
            0.43347012036670896_f64,
        ),
        (
            Severity::exponential(1.).quantile(0.5).unwrap(),
            std::f64::consts::LN_2,
        ),
        (Severity::pareto(2., 1.).cdf(1.), 0.75),
    ] {
        assert!(actual.to_bits().abs_diff(expected.to_bits()) <= 64);
    }
}

#[test]
fn pareto_type_one_respects_its_threshold_and_tail_law() {
    // With shape three, doubling the loss divides the surviving mass by eight.
    for threshold in [0.125, 3., 1e20] {
        let dist = Severity::single_parameter_pareto(3., threshold);
        assert_eq!(dist.cdf(threshold), 0.);
        for k in 1..=8 {
            let x = threshold * 2_f64.powi(k);
            let expected = 1. - 2_f64.powi(-3 * k);
            assert!(dist.cdf(x).to_bits().abs_diff(expected.to_bits()) <= 2);
        }
    }
}
