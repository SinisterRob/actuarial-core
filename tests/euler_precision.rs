//! Numerical contracts shared by empirical distributions and Euler allocations.
use actuarial_core::{
    CoreError,
    capital_allocation::{euler_rvar_allocation, euler_sd_allocation, euler_tvar_allocation},
    distribution::{mean, rvar, std_dev, summarize, tvar, tvar_coherent, variance},
};

#[test]
fn full_interval_agrees_with_the_signed_mean() {
    let x = [1e16, 1., -1e16, 0.];
    assert_eq!(mean(&x).unwrap(), 0.25);
    assert_eq!(summarize(&x).unwrap().mean, 0.25);
    assert_eq!(tvar_coherent(&x, 0.).unwrap(), 0.25);
    assert_eq!(rvar(&x, 0., 1.).unwrap(), 0.25);
    for result in [
        euler_tvar_allocation(&[&x], 0.),
        euler_rvar_allocation(&[&x], 0., 1.),
    ] {
        let r = result.unwrap();
        assert_eq!(r.portfolio_mean, 0.25);
        assert_eq!(r.portfolio_risk_measure, 0.25);
        assert_eq!(r.standalone_risk_measures, [0.25]);
        assert_eq!(r.portfolio_risk_capital, 0.);
        assert_eq!(r.allocated_capital, [0.]);
    }
}

#[test]
fn reordering_hedges_preserves_portfolio_and_line_identity() {
    let lines = [[1e16, 1e16], [1., 0.], [-1e16, -1e16]];
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let refs = order.map(|i| lines[i].as_slice());
        for r in [
            euler_tvar_allocation(&refs, 0.5),
            euler_rvar_allocation(&refs, 0.5, 1.),
        ] {
            let a = r.unwrap();
            assert_eq!(a.portfolio_mean, 0.5);
            assert_eq!(a.portfolio_risk_measure, 1.);
            assert_eq!(a.allocated_total, order.map(|i| lines[i][0]));
            assert_eq!(
                a.allocated_capital,
                order.map(|i| if i == 1 { 0.5 } else { 0. })
            );
            assert_eq!(
                a.allocated_capital.iter().sum::<f64>(),
                a.portfolio_risk_capital
            );
        }
        let sd = euler_sd_allocation(&refs, 1.).unwrap();
        assert!((sd.portfolio_risk_capital - 0.5_f64.sqrt()).abs() <= f64::EPSILON);
    }
}

#[test]
fn deterministic_samples_never_generate_capital() {
    for (v, n) in [
        (1e308, 2),
        (f64::MAX, 7),
        (0.1, 100_000),
        (100_000_000.1, 100_000),
    ] {
        let x = vec![v; n];
        assert_eq!(mean(&x).unwrap(), v);
        assert_eq!(std_dev(&x).unwrap(), 0.);
        assert_eq!(tvar(&x, 0.95).unwrap(), v);
        for r in [
            euler_tvar_allocation(&[&x], 0.95),
            euler_rvar_allocation(&[&x], 0.2, 0.9),
            euler_sd_allocation(&[&x], 2.),
        ] {
            let a = r.unwrap();
            assert_eq!(a.portfolio_mean, v);
            assert_eq!(a.portfolio_risk_measure, v);
            assert_eq!(a.standalone_risk_measures, [v]);
            assert_eq!(a.allocated_total, [v]);
            assert_eq!(a.allocated_capital, [0.]);
            assert_eq!(a.portfolio_risk_capital, 0.);
            assert_eq!(a.diversification_ratio, 1.);
        }
    }
}

#[test]
fn overflow_during_reduction_is_distinct_from_an_unrepresentable_result() {
    let x = [1e308, 1e308, -1e308, -1e308, 5.];
    assert_eq!(mean(&x).unwrap(), 1.);
    assert_eq!(
        tvar_coherent(&[0., 9e307, 1e308, 1e308], 0.5).unwrap(),
        1e308
    );
    let a = [1e308];
    let b = [-1e308];
    let r = euler_tvar_allocation(&[&a, &a, &b], 0.).unwrap();
    assert_eq!(r.portfolio_mean, 1e308);
    assert_eq!(r.diversification_ratio, 1.);
    assert!(matches!(
        euler_tvar_allocation(&[&a, &a], 0.),
        Err(CoreError::NotFinite)
    ));
    assert!(matches!(variance(&x), Err(CoreError::NotFinite)));
    assert!(std_dev(&x).unwrap().is_finite());
    assert!(matches!(mean(&[f64::NAN]), Err(CoreError::NotFinite)));
}

#[test]
fn scaled_and_translated_samples_preserve_dispersion_and_capital() {
    let base = [1., 2., 4., 8., 16.];
    let sd = std_dev(&base).unwrap();
    for (factor, shift) in [(1e-150, 0.), (1e150, 0.), (1., 1e8)] {
        let x = base.map(|x| factor * x + shift);
        assert!((std_dev(&x).unwrap() / factor - sd).abs() < 1e-13);
        let a = euler_tvar_allocation(&[&x], 0.8).unwrap();
        assert_eq!(a.portfolio_risk_measure, 16. * factor + shift);
    }
}

#[test]
fn adjacent_large_values_retain_dispersion_after_centering() {
    let x = [1e16, 1e16 + 2.0];
    let expected = 2.0_f64.sqrt();
    assert_eq!(std_dev(&x).unwrap(), expected);
    let result = euler_sd_allocation(&[&x], 1.).unwrap();
    assert_eq!(result.portfolio_risk_capital, expected);
    assert!(
        result.allocated_capital[0]
            .to_bits()
            .abs_diff(expected.to_bits())
            <= 2
    );
    assert!((actuarial_core::special::pearson_correlation(&x, &[1.0, 0.0]) + 1.0).abs() < 1e-15);
}

#[test]
fn signed_totals_survive_full_blocks_and_partial_tails() {
    let positive = [1e16; 259];
    let hedge = [-1e16; 259];
    let line: Vec<_> = (0..259).map(f64::from).collect();
    let r = euler_tvar_allocation(&[&positive, &line, &hedge], 1.0).unwrap();
    assert_eq!(r.portfolio_mean, 129.0);
    assert_eq!(r.portfolio_risk_measure, 258.0);
    assert_eq!(r.allocated_capital, [0.0, 129.0, 0.0]);
}

#[test]
fn variance_does_not_round_trip_through_the_square_root() {
    assert_eq!(variance(&[1., 2.]).unwrap(), 0.5);
    assert_eq!(summarize(&[1., 2.]).unwrap().variance, 0.5);
    let s = std_dev(&[1e308, 1e308, 1e308, -1e308]).unwrap();
    assert!(s.to_bits().abs_diff(1e308_f64.to_bits()) <= 2);
}

#[test]
fn aggregate_moments_preserve_truncated_mass_and_reject_overflow() {
    use actuarial_core::aggregate_loss::{FrequencyDistribution, panjer_recursion};
    let frequency = FrequencyDistribution::binomial(2, 0.5);
    let partial = panjer_recursion(frequency, &[0., 1.], 1., 2).unwrap();
    assert_eq!(partial.total_mass, 0.75);
    assert_eq!(partial.mean, 0.5);
    assert_eq!(partial.exact_theoretical_mean, 1.0);
    assert!(matches!(
        panjer_recursion(frequency, &[0., 1.], 1e308, 4),
        Err(CoreError::NotFinite)
    ));
}
