//! End-to-end verification tests for `actuarial-core` across linalg, special,
//! rng, correlation, copulas, empirical distribution, capital allocation,
//! severity/layers, and Panjer/FFT aggregate loss.

use actuarial_core::linalg::{cholesky_lower, weighted_least_squares_qr};
use actuarial_core::prelude::*;
use actuarial_core::special::{inv_normal_cdf, normal_cdf, student_t_cdf};

const SEED: u64 = 42069;

#[test]
fn linalg_special_and_rng_smoke() {
    let mut rng = DeterministicRng::from_seed(SEED);
    let mut z_sum = 0.0;
    for _ in 0..1_000 {
        z_sum += rng.next_standard_normal();
    }
    assert!(z_sum.is_finite());

    let p = normal_cdf(1.96);
    assert!((inv_normal_cdf(p) - 1.96).abs() < 1e-12);
    assert_eq!(student_t_cdf(1e200, 5.0), 1.0);
    assert_eq!(student_t_cdf(-1e200, 5.0), 0.0);

    let eye2 = [1.0, 0.0, 0.0, 1.0];
    assert!(cholesky_lower(&eye2, 2).is_ok());
    let x = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let y = [2.0, 5.0, 8.0];
    let w = [1.0, 1.0, 1.0];
    let qr = weighted_least_squares_qr(&x, &y, &w, 3, 2).unwrap();
    assert!((qr.beta[0] - 2.0).abs() < 1e-12);
    assert!((qr.beta[1] - 3.0).abs() < 1e-12);
}

#[test]
fn copula_distribution_and_euler_allocation_smoke() {
    let corr = [1.0, 0.5, 0.5, 1.0];
    let cop =
        student_t_copula_sample(&corr, 2, 5.0, CorrelationType::KendallTarget, 256, SEED).unwrap();
    assert_eq!(cop.columns.len(), 2);
    assert_eq!(cop.columns[0].len(), 256);

    let l1 = [100.0, 120.0, 150.0, 300.0];
    let l2 = [80.0, 110.0, 140.0, 260.0];
    let tot: Vec<f64> = l1.iter().zip(l2.iter()).map(|(a, b)| a + b).collect();
    let dist = EmpiricalDistribution::new(&tot);
    let euler = euler_tvar_allocation(&[&l1, &l2], 0.75).unwrap();
    assert!((euler.portfolio_risk_measure - dist.tvar(0.75).unwrap()).abs() < 1e-12);
    let alloc_sum: f64 = euler.allocated_total.iter().sum();
    assert!((alloc_sum - euler.portfolio_risk_measure).abs() < 1e-12);
}

#[test]
fn severity_layers_and_panjer_fft_agreement() {
    let sev = SeverityDistribution::lognormal_from_mean_cv(10_000.0, 1.2).unwrap();
    let layer = LayerSpec::xs(50_000.0, 10_000.0).unwrap();
    let el = sev.layer(layer).unwrap();
    assert!(el > 0.0 && el.is_finite());

    let pmf = sev.discretize_rounding(1_000.0, 128, true).unwrap();
    let freq = FrequencyDistribution::poisson(3.0);
    let panjer = freq.compound_panjer(&pmf, 1_000.0, 512).unwrap();
    let fft = freq.compound_fft(&pmf, 1_000.0, 512, None).unwrap();
    assert!((panjer.mean - fft.mean).abs() / panjer.mean < 1e-5);
}
