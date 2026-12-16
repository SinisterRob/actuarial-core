//! Pure-Rust scalar root-finding (Brent 1973) and derivative-free optimization
//! (Brent 1D minimization, Nelder–Mead simplex) for actuarial MLE and calibration.

use crate::error::CoreError;

/// Result of a scalar or multivariate optimization / root-finding call.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OptimizationResult<T> {
    /// Optimal point or root.
    pub x: T,
    /// Objective value `f(x)` at the solution.
    pub value: f64,
    /// Number of iterations performed.
    pub iterations: usize,
    /// Whether the convergence tolerance was reached.
    pub converged: bool,
}

/// Brent's (1973) derivative-free bracketed root finder for `f(x) = 0` on `[a, b]`.
///
/// Requires `f(a)` and `f(b)` to be finite with opposite signs (or either endpoint
/// already a root). Guaranteed superlinear convergence with bisection fallback.
pub fn brent_root<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<OptimizationResult<f64>, CoreError>
where
    F: FnMut(f64) -> f64,
{
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || !(tol > 0.0) || max_iter == 0 {
        return Err(CoreError::InvalidParameter(
            "brent_root requires finite bracket [a, b], tol > 0, and max_iter >= 1",
        ));
    }
    let mut fa = f(a);
    let mut fb = f(b);
    if !fa.is_finite() || !fb.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if fa == 0.0 {
        return Ok(OptimizationResult {
            x: a,
            value: 0.0,
            iterations: 0,
            converged: true,
        });
    }
    if fb == 0.0 {
        return Ok(OptimizationResult {
            x: b,
            value: 0.0,
            iterations: 0,
            converged: true,
        });
    }
    if fa.signum() == fb.signum() {
        return Err(CoreError::InvalidParameter(
            "brent_root requires f(a) and f(b) to have opposite signs",
        ));
    }

    let mut c = a;
    let mut fc = fa;
    if !(2.0 * (0.5 * b - 0.5 * a)).is_finite() {
        // Bracket span exceeds f64::MAX; bisect once first via safe midpoint.
        let mid = f64::midpoint(a, b);
        let fmid = f(mid);
        if !fmid.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if fmid == 0.0 {
            return Ok(OptimizationResult {
                x: mid,
                value: 0.0,
                iterations: 1,
                converged: true,
            });
        }
        if fa.signum() == fmid.signum() {
            a = mid;
            fa = fmid;
        } else {
            b = mid;
            fb = fmid;
        }
        c = a;
        fc = fa;
    }
    let mut d = b - a;
    let mut e = d;

    for iter in 1..=max_iter {
        if fb.signum() == fc.signum() {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * c - 0.5 * b;
        if xm.abs() <= tol1 || fb == 0.0 {
            return Ok(OptimizationResult {
                x: b,
                value: fb,
                iterations: iter,
                converged: true,
            });
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (p, q) = if (a - c).abs() <= f64::EPSILON * a.abs().max(1.0) {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r) - (b - a) * (r - 1.0)),
                    (q0 - 1.0) * (r - 1.0) * (s - 1.0),
                )
            };
            let (p, q) = if p > 0.0 { (p, -q) } else { (-p, q) };
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += tol1.copysign(xm);
        }
        fb = f(b);
        if !fb.is_finite() {
            return Err(CoreError::NotFinite);
        }
    }

    Ok(OptimizationResult {
        x: b,
        value: fb,
        iterations: max_iter,
        converged: false,
    })
}

/// Brent's (1973) golden-section + parabolic 1D minimization on `[a, b]`.
pub fn brent_minimize<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> Result<OptimizationResult<f64>, CoreError>
where
    F: FnMut(f64) -> f64,
{
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    if !a.is_finite()
        || !b.is_finite()
        || !(a < b)
        || !tol.is_finite()
        || !(tol > 0.0)
        || max_iter == 0
    {
        return Err(CoreError::InvalidParameter(
            "brent_minimize requires finite a < b, tol > 0, and max_iter >= 1",
        ));
    }

    let init_half = 0.5 * b - 0.5 * a;
    let mut x = a + (2.0 * CGOLD) * init_half;
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    if !fx.is_finite() {
        return Err(CoreError::NotFinite);
    }
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for iter in 1..=max_iter {
        let xm = f64::midpoint(a, b);
        let half_span = (0.5 * b - 0.5 * a).abs();
        let tol1 = tol * x.abs() + (2e-3 * tol * half_span).max(f64::MIN_POSITIVE);
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= (tol2 - half_span) {
            return Ok(OptimizationResult {
                x,
                value: fx,
                iterations: iter,
                converged: true,
            });
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = tol1.copysign(xm - x);
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u);
        if !fu.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }

    Ok(OptimizationResult {
        x,
        value: fx,
        iterations: max_iter,
        converged: false,
    })
}

/// Nelder–Mead derivative-free simplex minimizer for `f: R^d -> R`.
pub fn nelder_mead<F>(
    mut f: F,
    initial: &[f64],
    step_scales: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<OptimizationResult<Vec<f64>>, CoreError>
where
    F: FnMut(&[f64]) -> f64,
{
    let d = initial.len();
    if d == 0 || step_scales.len() != d {
        return Err(CoreError::ShapeMismatch);
    }
    if !tol.is_finite() || !(tol > 0.0) || max_iter == 0 {
        return Err(CoreError::InvalidParameter(
            "nelder_mead requires finite tol > 0 and max_iter >= 1",
        ));
    }
    if initial.iter().any(|v| !v.is_finite()) || step_scales.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }

    let sanitize_obj = |v: f64| if v.is_nan() { f64::INFINITY } else { v };
    let mut eval_safe = |pt: &[f64]| -> f64 {
        if pt.iter().all(|v| v.is_finite()) {
            sanitize_obj(f(pt))
        } else {
            f64::INFINITY
        }
    };

    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(d + 1);
    simplex.push(initial.to_vec());
    for i in 0..d {
        let mut pt = initial.to_vec();
        let mut step = if step_scales[i].abs() > 0.0 {
            step_scales[i]
        } else {
            0.05 * pt[i].abs().max(1.0)
        };
        if !(pt[i] + step).is_finite() || (pt[i] + step) == pt[i] {
            step = 1e-6 * pt[i].abs().max(1.0);
        }
        pt[i] += step;
        if !pt[i].is_finite() {
            return Err(CoreError::NotFinite);
        }
        simplex.push(pt);
    }

    let mut vals: Vec<f64> = simplex.iter().map(|pt| eval_safe(pt)).collect();
    let mut order: Vec<usize> = (0..=d).collect();
    let mut centroid = vec![0.0; d];
    let mut trial = vec![0.0; d];

    for iter in 1..=max_iter {
        order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
        let best = order[0];
        let worst = order[d];
        let second_worst = order[d - 1];

        let f_best = vals[best];
        let f_worst = vals[worst];
        if f_best.is_finite() && f_worst.is_finite() && (f_worst - f_best).abs() <= tol {
            let max_rel_span = (1..=d)
                .map(|k| {
                    simplex[order[k]]
                        .iter()
                        .zip(&simplex[best])
                        .map(|(&a, &b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
                        .fold(0.0_f64, f64::max)
                })
                .fold(0.0_f64, f64::max);
            if max_rel_span <= tol.sqrt().max(tol) {
                return Ok(OptimizationResult {
                    x: simplex[best].clone(),
                    value: f_best,
                    iterations: iter,
                    converged: true,
                });
            }
        }

        centroid.fill(0.0);
        let inv_d = 1.0 / d as f64;
        for &idx in &order[..d] {
            for j in 0..d {
                centroid[j] += simplex[idx][j] * inv_d;
            }
        }

        // Reflection: x_r = c + (c - x_worst)
        for j in 0..d {
            trial[j] = centroid[j] + (centroid[j] - simplex[worst][j]);
        }
        let f_ref = eval_safe(&trial);

        if f_ref < f_best {
            // Expansion: x_e = c + 2 * (x_r - c)
            let mut expanded = vec![0.0; d];
            for j in 0..d {
                expanded[j] = centroid[j] + 2.0 * (trial[j] - centroid[j]);
            }
            let f_exp = eval_safe(&expanded);
            if f_exp < f_ref {
                simplex[worst] = expanded;
                vals[worst] = f_exp;
            } else {
                simplex[worst].clone_from(&trial);
                vals[worst] = f_ref;
            }
        } else if f_ref < vals[second_worst] {
            simplex[worst].clone_from(&trial);
            vals[worst] = f_ref;
        } else {
            // Contraction (outside or inside)
            let mut contracted = vec![0.0; d];
            if f_ref < f_worst {
                for j in 0..d {
                    contracted[j] = f64::midpoint(centroid[j], trial[j]);
                }
            } else {
                for j in 0..d {
                    contracted[j] = f64::midpoint(centroid[j], simplex[worst][j]);
                }
            }
            let f_con = eval_safe(&contracted);
            if f_con < f_worst.min(f_ref) {
                simplex[worst] = contracted;
                vals[worst] = f_con;
            } else {
                // Shrink toward best
                let best_pt = simplex[best].clone();
                for &idx in &order[1..=d] {
                    for j in 0..d {
                        simplex[idx][j] = f64::midpoint(best_pt[j], simplex[idx][j]);
                    }
                    vals[idx] = eval_safe(&simplex[idx]);
                }
            }
        }
    }

    order.sort_by(|&i, &j| vals[i].total_cmp(&vals[j]));
    let best = order[0];
    Ok(OptimizationResult {
        x: simplex[best].clone(),
        value: vals[best],
        iterations: max_iter,
        converged: false,
    })
}
