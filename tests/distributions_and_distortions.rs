//! Verification tests for `actuarial-core` v0.2 additions:
//! - `frequency`: `(a, b, 0)` PMF/CDF/sampling/fitting & `(a, b, 1)` zero-modified/truncated
//! - `distortions`: all 6 concave distortions, derivatives, Choquet spectral risk measure, Esscher tilting
//! - `severity`: Gamma, Weibull, Loglogistic closed forms + `quantile`/`sample` across all 9 families

use actuarial_core::prelude::*;

const SEED: u64 = 42069;

#[test]
fn frequency_pmf_cdf_fitting_and_zero_modified_identities() {
    let freqs = [
        FrequencyDistribution::poisson(3.5),
        FrequencyDistribution::binomial(12, 0.25),
        FrequencyDistribution::negative_binomial(4.0, 1.5),
    ];
    for freq in freqs {
        let mut sum_p = 0.0;
        let mut sum_mean = 0.0;
        for k in 0..200_u64 {
            let pk = frequency_pmf(freq, k).unwrap();
            sum_p += pk;
            sum_mean += k as f64 * pk;
        }
        assert!((sum_p - 1.0).abs() < 1e-9);
        assert!((sum_mean - freq.mean()).abs() < 1e-6);
        assert!((frequency_cdf(freq, 50).unwrap() - 1.0).abs() < 1e-6);
    }

    // Fitting
    let pois_fit = fit_poisson(&[2, 3, 4, 3, 3]).unwrap();
    assert!((pois_fit.mean() - 3.0).abs() < 1e-12);

    let nb_fit = fit_negative_binomial_mom(&[0, 1, 2, 5, 12, 20]).unwrap();
    assert!(nb_fit.variance() > nb_fit.mean());

    // Zero-modified & zero-truncated (a, b, 1)
    let zm = ZeroModifiedFrequency::ZeroModifiedPoisson {
        p0: 0.4,
        lambda: 2.5,
    };
    let mut sum_p = 0.0;
    let mut sum_m = 0.0;
    let mut sum_m2 = 0.0;
    for k in 0..80_u64 {
        let pk = zm.pmf(k).unwrap();
        sum_p += pk;
        sum_m += k as f64 * pk;
        sum_m2 += (k as f64).powi(2) * pk;
    }
    assert!((sum_p - 1.0).abs() < 1e-12);
    assert!((sum_m - zm.mean().unwrap()).abs() < 1e-10);
    assert!(((sum_m2 - sum_m * sum_m) - zm.variance().unwrap()).abs() < 1e-9);
    assert!((zm.pgf_real(1.0).unwrap() - 1.0).abs() < 1e-12);

    let mut rng = DeterministicRng::from_seed(SEED);
    let mut sample_sum = 0.0;
    let n_draws = 10_000;
    for _ in 0..n_draws {
        sample_sum += zm.sample(&mut rng).unwrap() as f64;
    }
    let sample_mean = sample_sum / f64::from(n_draws);
    assert!((sample_mean - zm.mean().unwrap()).abs() < 0.08);
}

#[test]
fn distortions_derivatives_spectral_risk_and_esscher() {
    let dists = [
        Distortion::Ccoc { r: 0.12 },
        Distortion::ProportionalHazard { alpha: 0.7 },
        Distortion::Wang { lambda: 0.4 },
        Distortion::WangT {
            lambda: 0.4,
            df: 5.0,
        },
        Distortion::DualMoment { beta: 1.8 },
        Distortion::Tvar { p: 0.75 },
    ];
    let eps = 1e-7;
    for d in dists {
        d.validate().unwrap();
        assert_eq!(d.eval(0.0), 0.0);
        assert_eq!(d.eval(1.0), 1.0);
        // Check derivative at interior point s = 0.15 (away from TVaR kink at 0.25)
        let s = 0.15;
        let fd = (d.eval(s + eps) - d.eval(s - eps)) / (2.0 * eps);
        assert!(
            (d.derivative(s) - fd).abs() < 1e-5,
            "derivative mismatch for {d:?}: analytical={} fd={fd}",
            d.derivative(s)
        );
    }

    // Spectral risk measure under TVaR distortion must match exact coherent TVaR!
    let samples = [100.0, 120.0, 150.0, 220.0, 400.0, 550.0, 800.0, 1200.0];
    let srm = spectral_risk_measure(&samples, &Distortion::Tvar { p: 0.75 }).unwrap();
    let tv = tvar_coherent(&samples, 0.75).unwrap();
    assert!((srm - tv).abs() < 1e-12);

    // Esscher weights sum to 1 and stay finite at large scales
    let probs = [0.25, 0.25, 0.25, 0.25];
    let w = esscher_weights(&[1e6, 2e6, 3e6, 4e6], &probs, 1e-6).unwrap();
    assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(w[3] > w[0]);
}

#[test]
fn expanded_severity_families_lev_excess_quantile_and_sampling() {
    let families = [
        SeverityDistribution::lognormal(8.0, 0.8),
        SeverityDistribution::pareto(3.0, 10_000.0),
        SeverityDistribution::single_parameter_pareto(3.0, 5_000.0),
        SeverityDistribution::exponential(10_000.0),
        SeverityDistribution::mixed_exponential([0.6, 0.4], [5_000.0, 25_000.0]),
        SeverityDistribution::gpd(0.25, 10_000.0),
        SeverityDistribution::gamma(2.5, 4_000.0),
        SeverityDistribution::weibull(1.5, 10_000.0),
        SeverityDistribution::loglogistic(3.0, 10_000.0),
    ];

    let mut rng = DeterministicRng::from_seed(SEED);
    for sev in families {
        sev.validate().unwrap();
        let mean = sev.unbounded_mean().unwrap();
        let limit = 15_000.0;
        let lev = sev.lev(limit).unwrap();
        let excess = sev.excess_expected_value(limit).unwrap();
        assert!(
            ((lev + excess) - mean).abs() / mean < 1e-9,
            "LEV + excess != mean for {sev:?}: lev={lev}, excess={excess}, mean={mean}"
        );

        let layer = sev.layer_expected_loss(5_000.0, 10_000.0).unwrap();
        let lev_diff = sev.lev(15_000.0).unwrap() - sev.lev(5_000.0).unwrap();
        assert!(
            (layer - lev_diff).abs() / mean < 1e-8,
            "layer != LEV diff for {sev:?}: layer={layer}, lev_diff={lev_diff}"
        );

        // Quantile round-trip
        for &p in &[0.1, 0.5, 0.9] {
            let q = sev.quantile(p).unwrap();
            assert!(
                (sev.cdf(q) - p).abs() < 1e-9,
                "quantile round-trip failed for {sev:?} at p={p}"
            );
        }

        // Sampling produces finite positive values
        let mut s_sum = 0.0;
        for _ in 0..200 {
            let x = sev.sample(&mut rng).unwrap();
            assert!(x.is_finite() && x > 0.0);
            s_sum += x;
        }
        assert!(s_sum > 0.0);
    }
}
