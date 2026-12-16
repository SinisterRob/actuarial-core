//! Deterministic differential checks. Only the final reference is rounded to f64.
use actuarial_core::{
    aggregate_loss::FrequencyDistribution as F,
    capital_allocation::myers_read_allocation,
    distortions::Distortion,
    distribution::{crps_empirical, mean, std_dev},
    frequency::{ZeroModifiedFrequency, frequency_cdf, frequency_pmf},
    linalg::{cholesky_solve, jacobi_eigen_symmetric, solve_general},
    severity::SeverityDistribution as S,
    special::{gamma_p, gamma_q, ln_gamma_ratio, normal_cdf},
};
use rug::{Float, ops::Pow};
use serde_json::json;

fn mp(x: f64) -> Float {
    Float::with_val(256, x)
}

fn main() {
    let mut rows = Vec::new();
    let mut failures = 0;
    let mut check = |method: &str, case: String, actual: f64, reference: Float, budget: u64| {
        let expected = reference.to_f64();
        let ulp = actual.to_bits().abs_diff(expected.to_bits());
        let pass =
            actual.is_finite() && expected.is_finite() && (actual == expected || ulp <= budget);
        failures += usize::from(!pass);
        rows.push(json!({"method":method,"case":case,"actual":actual,"reference":expected,"ulp":ulp,"budget":budget,"pass":pass}));
    };
    for i in [0, 1, 2, 5, 10, 20, 30, 40, 50, 52] {
        let h = 2f64.powi(-i);
        let theta = 1. + h;
        let expected = mp(2.) - (mp(2.).ln() / theta).exp();
        check(
            "gumbel_upper",
            i.to_string(),
            actuarial_core::copulas::gumbel_upper_tail_dependence(theta).unwrap(),
            expected,
            8,
        );
        let layer = S::exponential(1.).layer_expected_loss(1., h).unwrap();
        check(
            "layer",
            i.to_string(),
            layer,
            -mp(-1.).exp() * mp(-h).exp_m1(),
            8,
        );
        let integral =
            actuarial_core::quadrature::integrate_finite(|x| (-x).exp(), 0., h, &[], 1e-14)
                .unwrap();
        check("quadrature", i.to_string(), integral, -mp(-h).exp_m1(), 16);
        let weights =
            actuarial_core::distortions::esscher_weights(&[0., 1.], &[0.5, 0.5], h).unwrap();
        check(
            "esscher",
            i.to_string(),
            weights[1],
            mp(1.) / (mp(1.) + mp(-h).exp()),
            8,
        );
    }
    for scale in [1e-100, 1., 1e100, 1e308] {
        use actuarial_core::fitting::{SeverityFamily, SeverityObservation as O, fit_severity_mle};
        let x = [scale, scale * 0.5, scale * 0.75];
        let estimate = fit_severity_mle(&x.map(O::uncensored), SeverityFamily::Exponential)
            .ok()
            .and_then(|fit| fit.distribution.unbounded_mean())
            .unwrap_or(f64::NAN);
        check(
            "exponential_mle",
            format!("{scale:e}"),
            estimate,
            (mp(x[0]) + x[1] + x[2]) / 3.,
            8,
        );
    }
    for exponent in [-500, -200, -100, -60, -55, -40, -20, -10, -3, 0, 1, 3, 5] {
        let x = 2f64.powi(exponent);
        let c = exponent.to_string();
        let exp_cdf = -mp(-x).exp_m1();
        let lomax = -(-mp(x).ln_1p() * 2.0_f64).exp_m1();
        let odds = mp(x).square();
        for (name, dist, reference, budget) in [
            ("exponential", S::exponential(1.), exp_cdf.clone(), 8),
            (
                "mixture",
                S::mixed_exponential([0.25, 0.75], [1., 2.]),
                exp_cdf.clone() * 0.25 - mp(-x / 2.).exp_m1() * 0.75,
                8,
            ),
            ("pareto", S::pareto(2., 1.), lomax, 8),
            ("gpd", S::gpd(1., 1.), mp(x) / (mp(x) + 1.), 8),
            ("weibull", S::weibull(2., 1.), -(-odds.clone()).exp_m1(), 8),
            (
                "loglogistic",
                S::loglogistic(2., 1.),
                odds.clone() / (odds + 1.),
                8,
            ),
            ("gamma", S::gamma(1., 1.), exp_cdf.clone(), 8),
        ] {
            check(name, c.clone(), dist.cdf(x), reference, budget);
        }
        check(
            "exp_lev",
            c.clone(),
            S::exponential(1.).limited_expected_value(x).unwrap(),
            exp_cdf.clone(),
            8,
        );
        check("gamma_p_1", c, gamma_p(1., x), exp_cdf, 8);
    }
    for x in [-8., -4., -1., 0., 1., 4., 8.] {
        let tail = (mp(-x) / mp(2.).sqrt()).erfc() / 2.;
        check("normal", x.to_string(), normal_cdf(x), tail, 128);
    }
    // Poisson recurrence instead of the production special-function formulas.
    for lambda in [0.125, 1., 4., 16.] {
        let freq = F::poisson(lambda);
        let mut p = mp(-lambda).exp();
        let mut cumulative = mp(0.);
        for k in 0..=32 {
            cumulative += &p;
            check(
                "poisson_pmf",
                format!("{lambda}/{k}"),
                frequency_pmf(freq, k).unwrap(),
                p.clone(),
                512,
            );
            check(
                "poisson_cdf",
                format!("{lambda}/{k}"),
                frequency_cdf(freq, k).unwrap(),
                cumulative.clone(),
                512,
            );
            p *= lambda;
            p /= k + 1;
        }
    }
    for exponent in [-450, -40, 0, 40, 450] {
        let scale = 2f64.powi(exponent);
        let x = [1e16, 1., -1e16, 3., -2., 1.].map(|x| x * scale);
        let mu = x.iter().fold(mp(0.), |s, &v| s + v) / 6.0_f64;
        let var = x.iter().fold(mp(0.), |s, &v| s + (mp(v) - &mu).square()) / 5.0_f64;
        check("mean", exponent.to_string(), mean(&x).unwrap(), mu, 8);
        check(
            "sd",
            exponent.to_string(),
            std_dev(&x).unwrap(),
            var.sqrt(),
            8,
        );
        let a = [4., 1., 1., 3.].map(|v| v * scale);
        let b = [scale, 2. * scale];
        let solution = cholesky_solve(&a, 2, &b).unwrap();
        let det = mp(a[0]) * a[3] - mp(a[1]) * a[2];
        for (i, target) in [
            mp(b[0]) * a[3] - mp(b[1]) * a[1],
            mp(b[1]) * a[0] - mp(b[0]) * a[2],
        ]
        .into_iter()
        .enumerate()
        {
            check(
                "cholesky",
                format!("{exponent}/{i}"),
                solution[i],
                target / &det,
                8,
            );
        }
    }
    // Sprint 1 MPFR differential extensions: DualMoment, ZTP variance, CRPS, Myers-Read,
    // lognormal_from_mean_cv, and tiny-interval quadrature.
    for i in [0, 1, 5, 10, 20, 30, 50, 60, 100] {
        let s = 2f64.powi(-i);
        for beta in [2.0_f64, 3.5_f64] {
            let d = Distortion::DualMoment { beta };
            let expected = mp(1.0) - (mp(1.0) - s).pow(mp(beta));
            check("dual_moment", format!("{beta}/{i}"), d.eval(s), expected, 8);
        }
    }
    for exp in [-60, -40, -20, -10, -5, 0, 2, 5, 10, 500] {
        let lam = 2f64.powi(exp);
        let ztp = ZeroModifiedFrequency::ZeroTruncatedPoisson { lambda: lam };
        let l = mp(lam);
        let expected = if exp >= 10 {
            l.clone()
        } else {
            let om = -(-l.clone()).exp_m1();
            let c = Float::with_val(256, mp(1.0) / &om);
            let mu = Float::with_val(256, &c * &l);
            let e_n2 = Float::with_val(256, &c * (&l + l.clone().square()));
            e_n2 - mu.square()
        };
        check("ztp_variance", exp.to_string(), ztp.variance().unwrap(), expected, 16);
    }
    for exp in [-450, 0, 450] {
        let scale = 2f64.powi(exp);
        let draws = [-1.0, 0.25, 0.5, 2.0].map(|x| x * scale);
        let obs = 0.5 * scale;
        let n = 4.0_f64;
        let mut t1 = mp(0.0);
        for &x in &draws {
            t1 += (mp(x) - obs).abs();
        }
        t1 /= n;
        let mut pair = mp(0.0);
        for &a in &draws {
            for &b in &draws {
                pair += (mp(a) - b).abs();
            }
        }
        let expected = t1 - pair / (2.0 * n * n);
        check(
            "crps",
            exp.to_string(),
            crps_empirical(&draws, obs).unwrap(),
            expected,
            8,
        );

        let l1 = [1.0, 2.0, 3.0, 6.0].map(|x| x * scale);
        let l2 = [1.0, 1.0, 2.0, 4.0].map(|x| x * scale);
        let assets = 7.0 * scale;
        let mr = myers_read_allocation(&[&l1, &l2], assets).unwrap();
        let l_tot = (mp(2.0) + 3.0 + 5.0 + 10.0) * scale / 4.0;
        let q_tot = mp(assets) - &l_tot;
        let l1_mean = (mp(1.0) + 2.0 + 3.0 + 6.0) * scale / 4.0;
        let q_ratio = Float::with_val(256, &q_tot / &l_tot);
        let l1_share = Float::with_val(256, &l1_mean / &l_tot);
        let q1 = Float::with_val(256, &l1_mean * &q_ratio)
            + (mp(6.0) * scale - Float::with_val(256, &l1_share * (mp(10.0) * scale)));
        check("myers_read_liability", exp.to_string(), mr.portfolio_liability, l_tot, 8);
        check("myers_read_surplus_0", exp.to_string(), mr.allocated_surplus[0], q1, 8);
    }
    for cv in [1e-6, 0.5, 10.0, 1e100, 1e200] {
        let dist = S::lognormal_from_mean_cv(1000.0, cv).unwrap();
        if let S::Lognormal { mu, sigma } = dist {
            let ln1p = (mp(cv).square()).ln_1p();
            let ref_sigma = ln1p.clone().sqrt();
            let ref_mu = mp(1000.0).ln() - ln1p / 2.0;
            check("lognormal_sigma", format!("{cv:e}"), sigma, ref_sigma, 8);
            check("lognormal_mu", format!("{cv:e}"), mu, ref_mu, 8);
        }
    }
    for exp in [-60, -40, -20] {
        let h = 2f64.powi(exp);
        let val = actuarial_core::quadrature::integrate_finite(|x| (-x / h).exp(), 0.0, h, &[], 0.0)
            .unwrap();
        let expected = -mp(h) * mp(-1.0).exp_m1();
        check("quadrature_tiny", exp.to_string(), val, expected, 16);
    }
    // Sprint 2 MPFR checks: solve_general and 2x2 symmetric eigenvalues across scales.
    for exp in [-450, 0, 450] {
        let scale = 2f64.powi(exp);
        let a = [1.0, 2.0, 3.0, 4.0].map(|v| v * scale);
        let b = [5.0, 11.0].map(|v| v * scale);
        let sol = solve_general(&a, 2, &b).unwrap();
        let det = mp(a[0]) * a[3] - mp(a[1]) * a[2];
        let x0 = (mp(b[0]) * a[3] - mp(b[1]) * a[1]) / &det;
        let x1 = (mp(b[1]) * a[0] - mp(b[0]) * a[2]) / &det;
        check("solve_general_0", exp.to_string(), sol[0], x0, 8);
        check("solve_general_1", exp.to_string(), sol[1], x1, 8);

        let sym = [4.0, 1.0, 1.0, 2.0].map(|v| v * scale);
        let (mut eig, _) = jacobi_eigen_symmetric(&sym, 2).unwrap();
        eig.sort_by(f64::total_cmp);
        let disc = mp(2.0).sqrt();
        let lam_lo = (mp(3.0) - &disc) * scale;
        let lam_hi = (mp(3.0) + &disc) * scale;
        check("jacobi_eig_lo", exp.to_string(), eig[0], lam_lo, 16);
        check("jacobi_eig_hi", exp.to_string(), eig[1], lam_hi, 16);
    }
    // Sprint 3 MPFR checks: ln_gamma_ratio across the Stirling switch (a = 32) and large a.
    for a in [0.5_f64, 10.0, 31.999, 32.0, 100.0, 999.999, 1000.0, 1e6] {
        for b in [0.5_f64, 2.5] {
            let ref_val = mp(a + b).ln_gamma() - mp(a).ln_gamma();
            check(
                "ln_gamma_ratio",
                format!("{a}/{b}"),
                ln_gamma_ratio(a, b),
                ref_val,
                64,
            );
        }
    }
    // Sprint 4 MPFR checks: Temme uniform asymptotic for huge-shape gamma_p / gamma_q.
    // Exact asymptotic at x = a: P(a, a) = 1/2 + 1/(3*sqrt(2*pi*a)) + O(a^{-3/2}).
    for a in [1e7_f64, 1e10_f64, 1e12_f64] {
        let tau = mp(std::f64::consts::TAU);
        let lead = mp(1.0) / (mp(3.0) * (tau * a).sqrt());
        let ref_p = mp(0.5) + &lead;
        let ref_q = mp(0.5) - &lead;
        check("gamma_p_temme", format!("{a:e}"), gamma_p(a, a), ref_p, 2048);
        check("gamma_q_temme", format!("{a:e}"), gamma_q(a, a), ref_q, 2048);
    }
    println!("{}", json!(rows));
    if failures > 0 {
        eprintln!("{failures} checks exceeded their budgets");
        std::process::exit(1);
    }
}
