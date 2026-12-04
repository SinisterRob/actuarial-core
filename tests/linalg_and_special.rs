//! Standalone numerical verification tests for `actuarial-core`'s `linalg`,
//! `special`, `quadrature`, and `rng` modules.

use actuarial_core::linalg::{
    QrWorkspace, cholesky_lower, cholesky_solve, invert_spd, jacobi_eigen_symmetric, quad_form,
    solve_general, weighted_least_squares_qr, weighted_least_squares_qr_ridge_cm_beta_into,
    weighted_least_squares_qr_ridge_cm_cov,
};
use actuarial_core::quadrature::{QUAD_REL_TOL, integrate_finite, integrate_semi_infinite};
use actuarial_core::rng::{DeterministicRng, DeterministicRng4};
use actuarial_core::special::{
    digamma, erfc, gamma_p, gamma_q, inv_normal_cdf, ln_gamma, log_gamma_q, log_normal_survival,
    normal_cdf, normal_pdf, pearson_correlation, regularized_incomplete_beta, spearman_correlation,
    student_t_cdf, student_t_pdf,
};

const SEED: u64 = 42069;

#[test]
fn linalg_ridge_qr_and_cholesky_identities() {
    // 4x2 column-major design [1, t]
    let x_cm = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0];
    let y = [2.0, 4.0, 6.0, 8.0];
    let w = [1.0, 1.0, 1.0, 1.0];
    let mut ws = QrWorkspace::with_capacity(6, 2);
    let mut beta = [0.0; 2];

    // Zero ridge matches exact OLS y = 2 + 2t
    weighted_least_squares_qr_ridge_cm_beta_into(
        &x_cm, &y, &w, 4, 2, 0.0, false, &mut ws, &mut beta,
    )
    .unwrap();
    assert!((beta[0] - 2.0).abs() < 1e-12);
    assert!((beta[1] - 2.0).abs() < 1e-12);

    // Positive ridge shrinks slope (column 1) while leaving intercept unpenalized
    let mut beta_ridge = [0.0; 2];
    weighted_least_squares_qr_ridge_cm_beta_into(
        &x_cm,
        &y,
        &w,
        4,
        2,
        5.0,
        false,
        &mut ws,
        &mut beta_ridge,
    )
    .unwrap();
    assert!(beta_ridge[1] < beta[1] && beta_ridge[1] > 0.0);

    let cov = weighted_least_squares_qr_ridge_cm_cov(&x_cm, &w, 4, 2, 5.0, false, &mut ws).unwrap();
    assert_eq!(cov.len(), 4);
    assert!((cov[1] - cov[2]).abs() < 1e-12);

    // SPD Cholesky / inverse / solve_general / Jacobi round-trip
    let a = [4.0, 1.0, 1.0, 3.0];
    let b = [1.0, 2.0];
    let l = cholesky_lower(&a, 2).unwrap();
    assert!((l[0] * l[0] - 4.0).abs() < 1e-12);
    let x_chol = cholesky_solve(&a, 2, &b).unwrap();
    let x_gen = solve_general(&a, 2, &b).unwrap();
    assert!((x_chol[0] - x_gen[0]).abs() < 1e-12);
    assert!((x_chol[1] - x_gen[1]).abs() < 1e-12);

    let a_inv = invert_spd(&a, 2).unwrap();
    let qf = quad_form(&b, &a_inv, 2);
    assert!((qf - (b[0] * x_chol[0] + b[1] * x_chol[1])).abs() < 1e-12);

    let (eigvals, _) = jacobi_eigen_symmetric(&a, 2).unwrap();
    let trace: f64 = eigvals.iter().sum();
    assert!((trace - 7.0).abs() < 1e-12);

    // Column-norm rank scaling: independent column scaled by 1e-12 still solves cleanly
    let x_scaled = [1.0, 0.0, 1.0, 1e-12, 1.0, 2e-12, 1.0, 3e-12];
    let sol = weighted_least_squares_qr(&x_scaled, &y, &w, 4, 2).unwrap();
    assert!((sol.beta[0] - 2.0).abs() < 1e-9);
    assert!((sol.beta[1] - 2e12).abs() / 2e12 < 1e-9);
}

#[test]
fn special_functions_accuracy_and_extreme_tails() {
    // Normal CDF / PDF / inv_normal_cdf / erfc / log_normal_survival
    assert!((erfc(0.0) - 1.0).abs() < 1e-15);
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!((normal_pdf(0.0) - 1.0 / std::f64::consts::TAU.sqrt()).abs() < 1e-15);
    for &p in &[1e-12, 1e-6, 0.025, 0.5, 0.975, 1.0 - 1e-6, 1.0 - 1e-12] {
        let z = inv_normal_cdf(p);
        assert!((normal_cdf(z) - p).abs() < 1e-14);
    }
    assert!(log_normal_survival(40.0).is_finite() && log_normal_survival(40.0) < -800.0);

    // ln_gamma small-z accuracy: Γ(1e-6) ≈ 1e6
    let lg = ln_gamma(1e-6);
    assert!((lg - (1e6_f64).ln()).abs() < 1e-5);

    // Incomplete gamma P + Q == 1 and small-shape Q
    for &(a, x) in &[(0.05, 0.5), (0.5, 1.0), (2.5, 3.0), (20.0, 25.0)] {
        let p = gamma_p(a, x);
        let q = gamma_q(a, x);
        assert!((p + q - 1.0).abs() < 1e-12, "a={a}, x={x}: p={p}, q={q}");
        assert!((log_gamma_q(a, x).exp() - q).abs() < 1e-12);
    }

    // Digamma: ψ(1) = -γ, ψ(n+1) = ψ(n) + 1/n
    assert!((digamma(1.0) + std::f64::consts::EULER_GAMMA).abs() < 1e-13);
    assert!((digamma(2.0) - (1.0 - std::f64::consts::EULER_GAMMA)).abs() < 1e-13);

    // Student-t CDF/PDF and overflow-safe huge |x|
    assert!((student_t_cdf(0.0, 5.0) - 0.5).abs() < 1e-15);
    assert_eq!(student_t_cdf(1e200, 5.0), 1.0);
    assert_eq!(student_t_cdf(-1e200, 5.0), 0.0);
    assert!(student_t_pdf(0.0, 5.0) > 0.37 && student_t_pdf(0.0, 5.0) < 0.39);

    // Regularized incomplete beta: I_0.5(a, a) == 0.5
    assert!((regularized_incomplete_beta(0.5, 3.0, 3.0) - 0.5).abs() < 1e-14);

    // Scale-normalized Pearson and Spearman
    let s = 1e160;
    let x = [1.0 * s, 2.0 * s, 3.0 * s, 4.0 * s];
    let y = [2.0 * s, 4.0 * s, 6.0 * s, 8.0 * s];
    assert!((pearson_correlation(&x, &y) - 1.0).abs() < 1e-14);
    assert!((spearman_correlation(&x, &y) - 1.0).abs() < 1e-14);
}

#[test]
fn quadrature_finite_and_semi_infinite_integrals() {
    // ∫_0^1 x^2 dx = 1/3
    let i1 = integrate_finite(|x| x * x, 0.0, 1.0, &[], 0.0).unwrap();
    assert!((i1 - 1.0 / 3.0).abs() < 1e-11);

    // ∫_0^∞ e^{-x} dx = 1
    let i2 = integrate_semi_infinite(|x| (-x).exp(), 0.0, 1.0, &[1.0], QUAD_REL_TOL).unwrap();
    assert!((i2 - 1.0).abs() < 1e-10);
}

#[test]
fn deterministic_rng_scalar_and_4wide_reproducibility() {
    let mut r1 = DeterministicRng::from_seed(SEED);
    let mut r2 = DeterministicRng::from_seed(SEED);
    for _ in 0..100 {
        assert_eq!(r1.next_u64(), r2.next_u64());
    }
    let mut rng4 = DeterministicRng4::from_rng(&mut r1);
    let normals = rng4.next_standard_normal_x4(&mut r1);
    assert!(normals.iter().all(|v| v.is_finite()));
    let gammas = rng4.sample_gamma_ge1_x4([2.0, 3.5, 5.0, 10.0], &mut r1);
    assert!(gammas.iter().all(|v| v.is_finite() && *v > 0.0));
}
