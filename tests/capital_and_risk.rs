//! Standalone verification tests for `actuarial-core`'s risk & capital
//! building blocks: `correlation`, `copulas`, `distribution`,
//! `capital_allocation`, `severity`, `layers`, and `aggregate_loss`.

use actuarial_core::prelude::*;

const SEED: u64 = 42069;

#[test]
fn higham_repair_and_copula_samplers_with_bounds() {
    #[rustfmt::skip]
    let non_psd = [
        1.0,  0.9,  0.9,
        0.9,  1.0, -0.9,
        0.9, -0.9,  1.0,
    ];
    let repaired = repair_correlation_matrix(&non_psd, 3).unwrap();
    let cop = student_t_copula_sample(
        &repaired,
        3,
        4.0,
        CorrelationType::LatentGaussian,
        128,
        SEED,
    )
    .unwrap();
    assert_eq!(cop.columns.len(), 3);
    assert_eq!(cop.columns[0].len(), 128);

    let clayton = clayton_copula_sample(3, 2.0, 64, SEED).unwrap();
    assert_eq!(clayton.columns.len(), 3);
    let gumbel = gumbel_copula_sample(3, 2.0, 64, SEED).unwrap();
    assert_eq!(gumbel.columns.len(), 3);

    // GumbelHac serde validation + sample cap enforcement
    let bad_hac = r#"{"root_theta": 2.0, "clusters": [{"theta": 1.2, "size": 2}], "total_dim": 2}"#;
    assert!(serde_json::from_str::<GumbelHac>(bad_hac).is_err());

    let hac = GumbelHac::try_new(
        1.5,
        vec![
            GumbelHacCluster {
                theta: 2.0,
                size: 2,
            },
            GumbelHacCluster {
                theta: 2.5,
                size: 2,
            },
        ],
    )
    .unwrap();
    assert_eq!(hac.total_dim(), 4);
    assert_eq!(
        hac.sample(MAX_COPULA_SAMPLES, SEED),
        Err(CoreError::InvalidIterations)
    );
}

#[test]
fn empirical_distribution_euler_and_myers_read_conservation() {
    let l1 = [100.0, 120.0, 150.0, 220.0, 400.0];
    let l2 = [80.0, 100.0, 130.0, 190.0, 350.0];
    let tot: Vec<f64> = l1.iter().zip(l2.iter()).map(|(a, b)| a + b).collect();

    let dist = EmpiricalDistribution::new(&tot);
    let summary = dist.summary().unwrap();
    assert!((summary.mean - mean(&tot).unwrap()).abs() < 1e-12);
    assert!(summary.p95 >= summary.p50);

    // Euler TVaR & RVaR exact full allocation
    let e_tvar = euler_tvar_allocation(&[&l1, &l2], 0.8).unwrap();
    let sum_tvar: f64 = e_tvar.allocated_total.iter().sum();
    assert!((sum_tvar - e_tvar.portfolio_risk_measure).abs() < 1e-12);

    let weights = tvar_scenario_weights(&tot, 0.8).unwrap();
    let w_sum: f64 = weights.iter().sum();
    assert!((w_sum - 1.0).abs() < 1e-12);

    let e_rvar = euler_rvar_allocation(&[&l1, &l2], 0.4, 0.8).unwrap();
    let sum_rvar: f64 = e_rvar.allocated_total.iter().sum();
    assert!((sum_rvar - e_rvar.portfolio_risk_measure).abs() < 1e-12);

    // Euler SD extreme-scale invariance (~1e160)
    let scale = 1e160;
    let s1: Vec<f64> = l1.iter().map(|v| v * scale).collect();
    let s2: Vec<f64> = l2.iter().map(|v| v * scale).collect();
    let e_sd = euler_sd_allocation(&[&s1, &s2], 1.5).unwrap();
    assert!(e_sd.portfolio_risk_measure.is_finite());
    let sum_sd: f64 = e_sd.allocated_total.iter().sum();
    assert!((sum_sd - e_sd.portfolio_risk_measure).abs() / e_sd.portfolio_risk_measure < 1e-12);

    // Myers & Read conservation
    let mr = myers_read_from_default_ratio(&[&l1, &l2], 0.02).unwrap();
    let sum_surplus: f64 = mr.allocated_surplus.iter().sum();
    assert!((sum_surplus - mr.portfolio_surplus).abs() < 1e-10);
}

#[test]
fn severity_layers_and_aggregate_loss_grid_caps() {
    let sev = SeverityDistribution::lognormal_from_mean_cv(25_000.0, 1.5).unwrap();
    let layer = LayerSpec::xs(100_000.0, 25_000.0).unwrap();
    let el = sev.layer(layer).unwrap();
    assert!(el > 0.0 && el < 25_000.0);

    let lm = LognormalLayerModel::try_new(25_000.0, 1.0).unwrap();
    let sampler = LognormalLayerSampler::try_new(lm, 20_000, SEED).unwrap();
    let exact = lm.exact_layer_spec(layer);
    let sim = sampler.simulated_layer(layer.attachment, layer.top());
    assert!((sim - exact).abs() / exact < 0.05);
    assert_eq!(
        LognormalLayerSampler::try_new(lm, MAX_SIMULATION_SAMPLES + 1, SEED).unwrap_err(),
        CoreError::InvalidIterations
    );

    // Panjer vs FFT + grid caps
    let pmf = sev.discretize_mean_preserving(2_500.0, 64).unwrap();
    let freq = FrequencyDistribution::negative_binomial_from_mean_variance(4.0, 8.0).unwrap();
    let panjer = freq.compound_panjer(&pmf, 2_500.0, 512).unwrap();
    let fft = freq.compound_fft(&pmf, 2_500.0, 512, None).unwrap();
    assert!((panjer.mean - fft.mean).abs() / panjer.mean < 1e-4);

    assert!(matches!(
        discretize_rounding(&sev, 1.0, usize::MAX, true),
        Err(CoreError::InvalidParameter(_))
    ));
    assert!(matches!(
        fft_aggregate_loss(freq, &pmf, 1.0, MAX_AGGREGATE_GRID_SIZE * 2, None),
        Err(CoreError::InvalidParameter(_))
    ));
}
