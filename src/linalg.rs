//! Pure-Rust dense linear algebra helpers shared across MLE, GLM/IRLS, and
//! regression reserving kernels.
//!
//! All routines operate on row-major `&[f64]` / `Vec<f64>` buffers with zero
//! unsafe code and zero external linear-algebra dependencies, keeping the crate
//! WASM-compatible. Results are deterministic run-to-run on a given platform
//! (fixed operation order, no threading); bit-for-bit reproducibility *across*
//! platforms is not guaranteed because transcendental helpers such as
//! `f64::hypot`, `sqrt`-adjacent libm calls and compiler FMA contraction may
//! differ in the last ulp between targets.

use crate::error::CoreError;

// ===========================================================================
// Symmetric positive-definite (Cholesky) solvers and inversion
// ===========================================================================

/// Compute the lower-triangular Cholesky factor `L` of symmetric positive-definite
/// `dim × dim` matrix `a` (`A = L L^T`).
///
/// Only the lower triangle (including the diagonal) of `a` is read; the caller
/// is responsible for `a` being symmetric.
pub fn cholesky_lower(a: &[f64], dim: usize) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || dim.checked_mul(dim) != Some(a.len()) {
        return Err(CoreError::ShapeMismatch);
    }
    for i in 0..dim {
        for j in 0..=i {
            if !a[i * dim + j].is_finite() {
                return Err(CoreError::NotFinite);
            }
        }
        let d = a[i * dim + i];
        if d <= 0.0 {
            return Err(CoreError::InvalidParameter(
                "matrix is not positive definite",
            ));
        }
    }
    let mut l = vec![0.0; dim * dim];
    for i in 0..dim {
        // Row-relative tolerance is invariant to diagonal unit rescaling D A D
        // (e.g. mixed-unit Fisher information matrices in Clark MLE).
        let row_tol = 1e-14 * a[i * dim + i];
        for j in 0..=i {
            let mut sum = a[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                // Check `<= row_tol` before `!is_finite()` so a finite non-SPD matrix
                // whose off-diagonal squares overflow to `-inf` reports non-SPD rather
                // than `NotFinite`.
                if sum <= row_tol {
                    return Err(CoreError::InvalidParameter(
                        "matrix is not positive definite",
                    ));
                }
                if !sum.is_finite() {
                    return Err(CoreError::NotFinite);
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    Ok(l)
}

/// Solve lower-triangular `L y = b` by forward substitution into `y` (zero allocation).
///
/// `l` must be a `dim × dim` factor returned by [`cholesky_lower`] (non-zero
/// diagonal), and `b` and `y` must have length `dim`. This sits on per-draw hot
/// paths, so the preconditions are only checked in debug builds.
pub fn solve_lower_into(l: &[f64], dim: usize, b: &[f64], y: &mut [f64]) {
    debug_assert!(l.len() == dim * dim && b.len() == dim && y.len() == dim);
    for i in 0..dim {
        let mut sum = b[i];
        let row = &l[i * dim..i * dim + i];
        for (lij, &yk) in row.iter().zip(y[..i].iter()) {
            sum -= lij * yk;
        }
        y[i] = sum / l[i * dim + i];
    }
}

/// Solve upper-triangular `L^T x = y` (where `L` is lower-triangular) by back
/// substitution into `x` (zero allocation).
///
/// Same preconditions as [`solve_lower_into`]. Together they solve `A x = b`
/// from the Cholesky factor of `A`.
pub fn solve_upper_transpose_into(l: &[f64], dim: usize, y: &[f64], x: &mut [f64]) {
    debug_assert!(l.len() == dim * dim && y.len() == dim && x.len() == dim);
    for i in (0..dim).rev() {
        let mut sum = y[i];
        for k in (i + 1)..dim {
            sum -= l[k * dim + i] * x[k];
        }
        x[i] = sum / l[i * dim + i];
    }
}

/// Solve `A x = b` for symmetric positive-definite row-major `dim × dim` matrix `A`
/// via its Cholesky factor (`L y = b`, then `L^T x = y`).
pub fn cholesky_solve(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, CoreError> {
    if b.len() != dim {
        return Err(CoreError::ShapeMismatch);
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    let l = cholesky_lower(a, dim)?;
    let mut y = vec![0.0; dim];
    let mut x = vec![0.0; dim];
    solve_lower_into(&l, dim, b, &mut y);
    solve_upper_transpose_into(&l, dim, &y, &mut x);
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    Ok(x)
}

/// Invert a symmetric positive-definite `dim × dim` matrix `A` via Cholesky factorization.
///
/// Computes lower-triangular `L^{-1}` directly (O(dim^3 / 6) flops) and forms
/// `A^{-1} = L^{-T} L^{-1}` with contiguous dot products. The result is exactly
/// symmetric.
pub fn invert_spd(a: &[f64], dim: usize) -> Result<Vec<f64>, CoreError> {
    let l = cholesky_lower(a, dim)?;
    // Store L^{-1} column-major (`l_inv_cm[col * dim + row]` for `row >= col`) so
    // the final A^{-1}_{i, j} = sum_{k >= max(i, j)} L^{-1}_{k, i} L^{-1}_{k, j}
    // is a contiguous slice dot product that auto-vectorizes cleanly.
    let mut l_inv_cm = vec![0.0; dim * dim];
    for col in 0..dim {
        let base = col * dim;
        l_inv_cm[base + col] = 1.0 / l[col * dim + col];
        for row in (col + 1)..dim {
            let l_row = &l[row * dim + col..row * dim + row];
            let inv_col = &l_inv_cm[base + col..base + row];
            let mut sum = 0.0;
            for (&lrk, &yk) in l_row.iter().zip(inv_col.iter()) {
                sum -= lrk * yk;
            }
            l_inv_cm[base + row] = sum / l[row * dim + row];
        }
    }

    let mut inv = vec![0.0; dim * dim];
    for i in 0..dim {
        let col_i = &l_inv_cm[i * dim..(i + 1) * dim];
        for j in i..dim {
            let col_j = &l_inv_cm[j * dim..(j + 1) * dim];
            let mut acc = 0.0;
            for (&a_ki, &a_kj) in col_i[j..].iter().zip(col_j[j..].iter()) {
                acc += a_ki * a_kj;
            }
            inv[i * dim + j] = acc;
            inv[j * dim + i] = acc;
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    Ok(inv)
}

// ===========================================================================
// General dense linear solver (scaled partial pivoting)
// ===========================================================================

/// Solve a general `dim × dim` linear system `A x = b` via Gaussian elimination
/// with scaled partial pivoting.
pub fn solve_general(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, CoreError> {
    if dim == 0 || dim.checked_mul(dim) != Some(a.len()) || b.len() != dim {
        return Err(CoreError::ShapeMismatch);
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    let mut row_scale = vec![0.0_f64; dim];
    for r in 0..dim {
        let mut r_max = 0.0_f64;
        for &v in &a[r * dim..(r + 1) * dim] {
            if !v.is_finite() {
                return Err(CoreError::NotFinite);
            }
            r_max = r_max.max(v.abs());
        }
        if r_max == 0.0 {
            return Err(CoreError::InvalidParameter(
                "linear system is singular or rank-deficient",
            ));
        }
        row_scale[r] = r_max;
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..dim {
        let mut pivot_row = col;
        let mut max_scaled = mat[col * dim + col].abs() / row_scale[col];
        for row in (col + 1)..dim {
            let candidate = mat[row * dim + col].abs() / row_scale[row];
            if candidate > max_scaled {
                max_scaled = candidate;
                pivot_row = row;
            }
        }
        if !max_scaled.is_finite() || max_scaled <= 1e-14 {
            return Err(CoreError::InvalidParameter(
                "linear system is singular or rank-deficient",
            ));
        }
        if pivot_row != col {
            for k in col..dim {
                mat.swap(col * dim + k, pivot_row * dim + k);
            }
            rhs.swap(col, pivot_row);
            row_scale.swap(col, pivot_row);
        }
        let pivot = mat[col * dim + col];
        for row in (col + 1)..dim {
            let factor = mat[row * dim + col] / pivot;
            if !factor.is_finite() {
                return Err(CoreError::NotFinite);
            }
            mat[row * dim + col] = 0.0;
            for k in (col + 1)..dim {
                mat[row * dim + k] -= factor * mat[col * dim + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0; dim];
    for row in (0..dim).rev() {
        let mut sum = rhs[row];
        for k in (row + 1)..dim {
            sum -= mat[row * dim + k] * x[k];
        }
        // Non-zero and finite: the pivot test above bounds |diag| / row_scale > 1e-14.
        let val = sum / mat[row * dim + row];
        if !val.is_finite() {
            return Err(CoreError::NotFinite);
        }
        x[row] = val;
    }
    Ok(x)
}

// ===========================================================================
// Householder QR weighted least squares
// ===========================================================================

/// Output of a Householder QR weighted least squares solve.
#[derive(Debug, Clone)]
pub struct WlsQrSolution {
    /// Regression coefficient vector `beta` (length `p`).
    pub beta: Vec<f64>,
    /// Unscaled covariance matrix `(X^T W X)^{-1}` (`p × p` row-major).
    pub xtwx_inv: Vec<f64>,
}

/// What a [`QrWorkspace`] currently holds, so the factor-reuse entry points can
/// refuse a workspace that was never factored, was factored for another shape,
/// or does not carry stored reflectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum QrState {
    /// No successful factorization (fresh workspace, or the last one failed).
    #[default]
    Empty,
    /// `ws.a_cm` holds `R` for an `n × p` design; the strict lower triangle holds
    /// unit-leading Householder reflectors iff `reflectors_stored`.
    Factored {
        n: usize,
        p: usize,
        reflectors_stored: bool,
    },
}

/// Reusable workspace for allocation-free column-major Householder QR WLS solves
/// inside iterative loops such as GLM IRLS.
#[derive(Debug, Default)]
pub struct QrWorkspace {
    /// Column-major `n × p` weighted matrix (`col j` at `j * n .. (j + 1) * n`).
    a_cm: Vec<f64>,
    b: Vec<f64>,
    sqrt_w: Vec<f64>,
    v: Vec<f64>,
    /// Stored Householder scaling factors `tau_k` for constant-weight QR reuse.
    tau: Vec<f64>,
    /// Euclidean norms of the `p` columns of `a_cm` before factorization (rank test scale).
    col_norm: Vec<f64>,
    /// Row-major `p × p` copy of upper-triangular `R` for contiguous back-sub / `R^{-1}`.
    r_rm: Vec<f64>,
    /// Column-major `p × p` inverse `R^{-1}`.
    r_inv_cm: Vec<f64>,
    state: QrState,
}

impl QrWorkspace {
    /// Allocate a reusable Householder QR workspace sized for an `n × p` design matrix.
    pub fn with_capacity(n: usize, p: usize) -> Self {
        let mut ws = Self::default();
        ws.ensure_dims(n, p);
        ws
    }

    /// Size every buffer for an `n × p` design. Callers validate `n * p` first.
    #[inline]
    fn ensure_dims(&mut self, n: usize, p: usize) {
        self.a_cm.resize(n * p, 0.0);
        self.b.resize(n, 0.0);
        self.sqrt_w.resize(n, 0.0);
        self.v.resize(n, 0.0);
        self.tau.resize(p, 0.0);
        self.col_norm.resize(p, 0.0);
        self.r_rm.resize(p * p, 0.0);
        self.r_inv_cm.resize(p * p, 0.0);
    }
}

/// Relative rank tolerance of the Householder QR: column `k` is declared linearly dependent on
/// columns `0..k` when `|R_kk| <= QR_RANK_RTOL * ||a_k||_2` (the sine of the angle between
/// `a_k` and the span of the preceding columns). Comparing each `R_kk` with its own original
/// column norm (as LINPACK `dqrdc2` used by R `lm`/`glm` does) makes the test invariant to
/// column scaling: a covariate rescaled by `1e-14` is not falsely rejected, and a collinear
/// covariate rescaled by `1e10` is not falsely accepted.
const QR_RANK_RTOL: f64 = 1e-12;

/// Largest absolute entry of `x` and the sum of squares of `x / max_abs`.
///
/// `max_abs * sum_sq.sqrt()` is the Euclidean norm without the overflow (entries
/// above ~1e154) or underflow (below ~1e-154) of squaring raw entries. A NaN entry
/// makes `max_abs` NaN; an infinite one makes it infinite. Callers check
/// `max_abs.is_finite()`. An all-zero slice returns `(0.0, 0.0)`.
#[inline]
fn scaled_sum_sq(x: &[f64]) -> (f64, f64) {
    let max_abs = x.iter().fold(0.0_f64, |m, &v| {
        if v.is_nan() || v.abs() > m {
            v.abs()
        } else {
            m
        }
    });
    if !max_abs.is_finite() || max_abs == 0.0 {
        return (max_abs, 0.0);
    }
    let sum_sq = x
        .iter()
        .map(|&v| {
            let s = v / max_abs;
            s * s
        })
        .sum();
    (max_abs, sum_sq)
}

/// Apply the Householder reflector `H = I - tau v v^T` to `x` in place.
#[inline]
fn apply_householder(v: &[f64], tau: f64, x: &mut [f64]) {
    let mut dot = 0.0;
    for (&vi, &xi) in v.iter().zip(x.iter()) {
        dot += vi * xi;
    }
    let scale = tau * dot;
    for (xi, &vi) in x.iter_mut().zip(v.iter()) {
        *xi -= scale * vi;
    }
}

/// Core in-place column-major Householder QR factorization of `ws.a_cm` (`n × p`),
/// optionally applying reflectors to `ws.b` (`apply_rhs = true`) and optionally
/// storing unit-leading reflectors in the strict lower triangle of `ws.a_cm` and
/// their scaling factors in `ws.tau` (`store_reflectors = true`).
///
/// On success `ws.state` records the factored shape; on any error it is `Empty`.
fn qr_factorize_a_cm_in_place(
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
    apply_rhs: bool,
    store_reflectors: bool,
) -> Result<(), CoreError> {
    ws.state = QrState::Empty;
    for k in 0..p {
        let (max_abs, sum_sq) = scaled_sum_sq(&ws.a_cm[k * n..(k + 1) * n]);
        if !max_abs.is_finite() {
            return Err(CoreError::NotFinite);
        }
        ws.col_norm[k] = max_abs * sum_sq.sqrt();
    }

    for k in 0..p {
        let len = n - k;
        let col_k_start = k * n + k;
        let tail = col_k_start + 1..col_k_start + len;

        // The reflector is built from the column scaled by its infinity norm, so
        // neither squaring nor `tau` can overflow or underflow; `H` itself is
        // invariant to that scaling.
        let (max_abs, sum_sq) = scaled_sum_sq(&ws.a_cm[col_k_start..col_k_start + len]);
        if !max_abs.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if max_abs == 0.0 {
            return Err(CoreError::InvalidParameter(
                "design matrix is rank-deficient or collinear",
            ));
        }
        let x0 = ws.a_cm[col_k_start];

        let mut sub_sq = 0.0;
        for (dst, &src) in ws.v[1..len].iter_mut().zip(ws.a_cm[tail.clone()].iter()) {
            let s = src / max_abs;
            *dst = s;
            sub_sq += s * s;
        }
        if sub_sq <= 1e-30 * sum_sq {
            // Already upper-triangular to working precision: H = I and R_kk = x0.
            ws.a_cm[tail].fill(0.0);
            if store_reflectors {
                ws.tau[k] = 0.0;
            }
            continue;
        }

        let norm = max_abs * sum_sq.sqrt();
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        ws.v[0] = (x0 - alpha) / max_abs;
        let tau = 2.0 / (ws.v[0] * ws.v[0] + sub_sq);

        ws.a_cm[col_k_start] = alpha;
        if store_reflectors {
            // LAPACK convention: rescale v so v_0 = 1 and tau' = tau v_0^2.
            let v0 = ws.v[0];
            ws.tau[k] = tau * v0 * v0;
            for (dst, &src) in ws.a_cm[tail].iter_mut().zip(ws.v[1..len].iter()) {
                *dst = src / v0;
            }
        } else {
            ws.a_cm[tail].fill(0.0);
        }

        let v = &ws.v[..len];
        for j in (k + 1)..p {
            let col_j_start = j * n + k;
            apply_householder(v, tau, &mut ws.a_cm[col_j_start..col_j_start + len]);
        }
        if apply_rhs {
            apply_householder(v, tau, &mut ws.b[k..n]);
        }
    }

    for k in 0..p {
        let d = ws.a_cm[k * n + k].abs();
        if !d.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if !(d > QR_RANK_RTOL * ws.col_norm[k]) {
            return Err(CoreError::InvalidParameter(
                "design matrix is rank-deficient or collinear",
            ));
        }
    }

    ws.state = QrState::Factored {
        n,
        p,
        reflectors_stored: store_reflectors,
    };
    Ok(())
}

/// Back-substitute `R beta = (Q^T b)[0..p]` from a factored workspace.
#[inline]
fn back_substitute_r(
    ws: &QrWorkspace,
    n: usize,
    p: usize,
    beta: &mut [f64],
) -> Result<(), CoreError> {
    for i in (0..p).rev() {
        let mut sum = ws.b[i];
        for j in (i + 1)..p {
            sum -= ws.a_cm[j * n + i] * beta[j];
        }
        let val = sum / ws.a_cm[i * n + i];
        if !val.is_finite() {
            return Err(CoreError::NotFinite);
        }
        beta[i] = val;
    }
    Ok(())
}

/// Form `(X^T W X)^{-1} = R^{-1} R^{-T}` (row-major `p × p`) from the `R` factor held in
/// `ws.a_cm` (column stride `n`), leaving column-major `R^{-1}` in `ws.r_inv_cm`.
fn xtwx_inv_from_r(ws: &mut QrWorkspace, n: usize, p: usize) -> Result<Vec<f64>, CoreError> {
    // Copy upper triangle of R into contiguous row-major `ws.r_rm` so `R^{-1}`
    // column back-substitutions use contiguous inner dot products.
    for row in 0..p {
        let r_dst = &mut ws.r_rm[row * p..row * p + p];
        for col in row..p {
            r_dst[col] = ws.a_cm[col * n + row];
        }
    }

    ws.r_inv_cm.fill(0.0);
    for col in 0..p {
        let inv_col_base = col * p;
        ws.r_inv_cm[inv_col_base + col] = 1.0 / ws.r_rm[col * p + col];
        for row in (0..col).rev() {
            let r_row = &ws.r_rm[(row * p + row + 1)..=(row * p + col)];
            let inv_col = &ws.r_inv_cm[(inv_col_base + row + 1)..=(inv_col_base + col)];
            let mut sum = 0.0;
            for (&rik, &yk) in r_row.iter().zip(inv_col.iter()) {
                sum -= rik * yk;
            }
            ws.r_inv_cm[inv_col_base + row] = sum / ws.r_rm[row * p + row];
        }
    }

    // sum_k c_k c_k^T over contiguous column slices `c_k` of R^{-1} (upper triangle, then mirror).
    let mut xtwx_inv = vec![0.0; p * p];
    for k in 0..p {
        let c_k = &ws.r_inv_cm[(k * p)..=(k * p + k)];
        for i in 0..=k {
            let ci = c_k[i];
            let dst = &mut xtwx_inv[(i * p + i)..=(i * p + k)];
            for (d, &cj) in dst.iter_mut().zip(c_k[i..].iter()) {
                *d += ci * cj;
            }
        }
    }
    for i in 0..p {
        for j in (i + 1)..p {
            xtwx_inv[j * p + i] = xtwx_inv[i * p + j];
        }
    }
    if xtwx_inv.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    Ok(xtwx_inv)
}

/// Shared shape check for an `n × p` design with `p <= n`.
#[inline]
fn check_design_shape(x_len: usize, n: usize, p: usize) -> Result<(), CoreError> {
    if n == 0 || p == 0 || p > n || n.checked_mul(p) != Some(x_len) {
        return Err(CoreError::ShapeMismatch);
    }
    Ok(())
}

/// Validate `weights` (and `y`, when given) and load `sqrt(w)` into `ws.sqrt_w` and
/// `sqrt(w) y` into `ws.b`. Resets `ws.state` and sizes `ws` for `n × p`.
fn load_weights_and_rhs(
    y: Option<&[f64]>,
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(), CoreError> {
    if weights.len() != n || y.is_some_and(|yv| yv.len() != n) {
        return Err(CoreError::ShapeMismatch);
    }
    ws.state = QrState::Empty;
    ws.ensure_dims(n, p);
    for i in 0..n {
        let w = weights[i];
        let yi = y.map_or(0.0, |yv| yv[i]);
        if !w.is_finite() || w < 0.0 || !yi.is_finite() {
            return Err(CoreError::InvalidParameter(if y.is_some() {
                "WLS requires finite non-negative weights and finite responses"
            } else {
                "WLS requires finite non-negative weights"
            }));
        }
        let sw = w.sqrt();
        ws.sqrt_w[i] = sw;
        ws.b[i] = sw * yi;
    }
    Ok(())
}

/// Factorize `W^{1/2} X` (row-major `x`) via in-place column-major Householder QR into `ws`.
///
/// Storing `A = W^{1/2} X` column-major makes every Householder dot-product and
/// AXPY update a contiguous slice loop that auto-vectorizes cleanly.
fn qr_factorize_weighted_into(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(), CoreError> {
    check_design_shape(x.len(), n, p)?;
    load_weights_and_rhs(Some(y), weights, n, p, ws)?;
    for (i, x_row) in x.chunks_exact(p).enumerate() {
        for (j, &xij) in x_row.iter().enumerate() {
            if !xij.is_finite() {
                return Err(CoreError::NotFinite);
            }
            ws.a_cm[j * n + i] = ws.sqrt_w[i] * xij;
        }
    }

    qr_factorize_a_cm_in_place(n, p, ws, true, false)
}

/// Factorize `W^{1/2} X` from a pre-validated column-major design matrix `x_cm`
/// (`col j` at `j * n .. (j + 1) * n`), making the scaling step a contiguous SIMD pass.
fn qr_factorize_weighted_cm_into(
    x_cm: &[f64],
    y: Option<&[f64]>,
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(), CoreError> {
    check_design_shape(x_cm.len(), n, p)?;
    load_weights_and_rhs(y, weights, n, p, ws)?;
    for (dst, src) in ws.a_cm.chunks_exact_mut(n).zip(x_cm.chunks_exact(n)) {
        for ((d, &s), &w) in dst.iter_mut().zip(src).zip(&ws.sqrt_w) {
            *d = w * s;
        }
    }

    qr_factorize_a_cm_in_place(n, p, ws, y.is_some(), false)
}

/// Factorize unweighted `X` (column-major `x_cm`, pre-validated finite) once and
/// retain its compact Householder reflectors in `ws` for repeated `O(n p)` solves
/// (ideal for constant-weight Gamma IRLS and LogNormal OLS).
pub fn qr_factorize_unit_cm_store_reflectors(
    x_cm: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(), CoreError> {
    check_design_shape(x_cm.len(), n, p)?;
    ws.state = QrState::Empty;
    ws.ensure_dims(n, p);
    ws.sqrt_w.fill(1.0);
    ws.a_cm.copy_from_slice(x_cm);
    qr_factorize_a_cm_in_place(n, p, ws, false, true)
}

/// Solve `min_beta || X beta - y ||_2^2` in `O(n p)` reusing reflectors stored by
/// [`qr_factorize_unit_cm_store_reflectors`].
///
/// Errors if `ws` does not hold stored reflectors for this `n × p` design (never
/// factored, factored by a weighted solve since, or factored for another shape).
pub fn qr_solve_stored_unit_into(
    y: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), CoreError> {
    if y.len() != n || beta_out.len() != p {
        return Err(CoreError::ShapeMismatch);
    }
    if ws.state
        != (QrState::Factored {
            n,
            p,
            reflectors_stored: true,
        })
    {
        return Err(CoreError::InvalidParameter(
            "QR workspace holds no stored reflectors for this design",
        ));
    }
    for (dst, &yi) in ws.b[..n].iter_mut().zip(y.iter()) {
        if !yi.is_finite() {
            return Err(CoreError::InvalidParameter("WLS requires finite responses"));
        }
        *dst = yi;
    }

    for k in 0..p {
        let tau = ws.tau[k];
        if tau == 0.0 {
            continue;
        }
        // Stored reflector is (1, a_cm[k+1..n, k]) with the unit leading entry implicit.
        let col_tail = &ws.a_cm[k * n + k + 1..(k + 1) * n];
        let b_slice = &mut ws.b[k..n];
        let mut dot = b_slice[0];
        for (&vi, &bi) in col_tail.iter().zip(b_slice[1..].iter()) {
            dot += vi * bi;
        }
        let scale = tau * dot;
        b_slice[0] -= scale;
        for (bi, &vi) in b_slice[1..].iter_mut().zip(col_tail.iter()) {
            *bi -= scale * vi;
        }
    }

    back_substitute_r(ws, n, p, beta_out)?;
    Ok(())
}

/// Extract `(X^T W X)^{-1} = R^{-1} R^{-T}` and hat-matrix leverages from the
/// upper-triangular `R` of an `n × p` design already factored into `ws`.
///
/// `x_row_major` is the unweighted design (`n × p` row-major). Errors if `ws`
/// was not successfully factored for this shape.
pub fn qr_cov_and_leverages_from_factored(
    x_row_major: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if n.checked_mul(p) != Some(x_row_major.len()) {
        return Err(CoreError::ShapeMismatch);
    }
    if !matches!(ws.state, QrState::Factored { n: sn, p: sp, .. } if (sn, sp) == (n, p)) {
        return Err(CoreError::InvalidParameter(
            "QR workspace was not factored for this design",
        ));
    }

    let xtwx_inv = xtwx_inv_from_r(ws, n, p)?;

    // Leverages h_i = || (W^{1/2} X R^{-1})_i ||^2; folding sqrt(w_i) in before squaring
    // keeps every term bounded by 1 and avoids spurious z^2 overflow under extreme weights.
    let mut leverages = vec![0.0; n];
    for i in 0..n {
        let sw = ws.sqrt_w[i];
        let x_row = &x_row_major[i * p..(i + 1) * p];
        let mut h_i = 0.0;
        for col in 0..p {
            let col_slice = &ws.r_inv_cm[(col * p)..=(col * p + col)];
            let mut z = 0.0;
            for (&xk, &rk) in x_row[..=col].iter().zip(col_slice.iter()) {
                z += xk * rk;
            }
            let q_ic = sw * z;
            h_i += q_ic * q_ic;
        }
        if !h_i.is_finite() {
            return Err(CoreError::NotFinite);
        }
        leverages[i] = h_i.clamp(0.0, 1.0);
    }

    Ok((xtwx_inv, leverages))
}

/// Weight, optionally L2 Ridge-augment, and factorize `[W^{1/2} X; sqrt(lambda) D]`
/// into `ws`, returning the augmented row count `m`.
#[allow(clippy::too_many_arguments)]
fn qr_factorize_weighted_ridge_cm_into(
    x_cm: &[f64],
    y: Option<&[f64]>,
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
) -> Result<usize, CoreError> {
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return Err(CoreError::InvalidParameter(
            "ridge_lambda must be finite and non-negative",
        ));
    }
    let start = usize::from(!penalize_intercept);
    let n_pen = if ridge_lambda > 0.0 && start < p {
        p - start
    } else {
        0
    };
    let m = n.checked_add(n_pen).ok_or(CoreError::ShapeMismatch)?;
    if n == 0 || p == 0 || p > m || n.checked_mul(p) != Some(x_cm.len()) || weights.len() != n {
        return Err(CoreError::ShapeMismatch);
    }
    if y.is_some_and(|yv| yv.len() != n) {
        return Err(CoreError::ShapeMismatch);
    }

    ws.state = QrState::Empty;
    ws.ensure_dims(m, p);

    for i in 0..n {
        let w = weights[i];
        let yi = y.map_or(0.0, |yv| yv[i]);
        if !w.is_finite() || w < 0.0 || !yi.is_finite() {
            return Err(CoreError::InvalidParameter(
                "WLS requires finite non-negative weights and finite responses",
            ));
        }
        let sw = w.sqrt();
        ws.sqrt_w[i] = sw;
        ws.b[i] = sw * yi;
    }
    ws.b[n..m].fill(0.0);

    let sqrt_lam = ridge_lambda.sqrt();
    for (j, (dst, src)) in ws
        .a_cm
        .chunks_exact_mut(m)
        .zip(x_cm.chunks_exact(n))
        .enumerate()
    {
        for ((d, &s), &w) in dst[..n].iter_mut().zip(src).zip(&ws.sqrt_w[..n]) {
            *d = w * s;
        }
        dst[n..].fill(0.0);
        if n_pen > 0 && j >= start {
            dst[n + (j - start)] = sqrt_lam;
        }
    }

    qr_factorize_a_cm_in_place(m, p, ws, y.is_some(), false)?;
    Ok(m)
}

/// Zero-allocation Householder QR weighted least squares (with optional L2 Ridge augmentation)
/// from pre-validated column-major `x_cm`, writing `beta` into `beta_out`.
#[allow(clippy::too_many_arguments)]
pub fn weighted_least_squares_qr_ridge_cm_beta_into(
    x_cm: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), CoreError> {
    if beta_out.len() != p {
        return Err(CoreError::ShapeMismatch);
    }
    let m = qr_factorize_weighted_ridge_cm_into(
        x_cm,
        Some(y),
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
    )?;
    back_substitute_r(ws, m, p, beta_out)
}

/// Factorize `[W^{1/2} X; sqrt(lambda) D]` and return `(X^T W X + Lambda)^{-1} = R^{-1} R^{-T}`
/// in row-major `p × p` layout.
#[allow(clippy::too_many_arguments)]
pub fn weighted_least_squares_qr_ridge_cm_cov(
    x_cm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ridge_lambda: f64,
    penalize_intercept: bool,
    ws: &mut QrWorkspace,
) -> Result<Vec<f64>, CoreError> {
    let m = qr_factorize_weighted_ridge_cm_into(
        x_cm,
        None,
        weights,
        n,
        p,
        ridge_lambda,
        penalize_intercept,
        ws,
    )?;
    xtwx_inv_from_r(ws, m, p)
}

/// Zero-allocation Householder QR weighted least squares from pre-validated
/// column-major `x_cm`, writing `beta` into `beta_out`.
pub fn weighted_least_squares_qr_cm_beta_into(
    x_cm: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), CoreError> {
    if beta_out.len() != p {
        return Err(CoreError::ShapeMismatch);
    }
    qr_factorize_weighted_cm_into(x_cm, Some(y), weights, n, p, ws)?;
    back_substitute_r(ws, n, p, beta_out)?;
    Ok(())
}

/// Factorize `W^{1/2} X` (from column-major `x_cm`) and return `(X^T W X)^{-1}`
/// and hat-matrix leverages without computing an unused `beta`.
pub fn weighted_least_squares_qr_cm_cov_and_leverages(
    x_row_major: &[f64],
    x_cm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    qr_factorize_weighted_cm_into(x_cm, None, weights, n, p, ws)?;
    qr_cov_and_leverages_from_factored(x_row_major, n, p, ws)
}

/// Fast Householder QR weighted least squares returning only `beta` (skipping
/// `R^{-1}`, `(X^T W X)^{-1}`, and hat leverages). Ideal for inner IRLS loops.
pub fn weighted_least_squares_qr_beta_only(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut ws = QrWorkspace::default();
    qr_factorize_weighted_into(x, y, weights, n, p, &mut ws)?;
    let mut beta = vec![0.0; p];
    back_substitute_r(&ws, n, p, &mut beta)?;
    Ok(beta)
}

/// Solve weighted least squares `min_beta sum_i w_i (y_i - x_i^T beta)^2` via
/// Householder QR factorization of `W^{1/2} X`, avoiding normal-equation
/// condition-number squaring.
///
/// * `x` — row-major `n × p` design matrix.
/// * `y` — response vector of length `n`.
/// * `weights` — finite non-negative weights of length `n` (zero-weight rows
///   contribute nothing and get leverage `0`).
pub fn weighted_least_squares_qr(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
) -> Result<WlsQrSolution, CoreError> {
    let mut ws = QrWorkspace::default();
    qr_factorize_weighted_into(x, y, weights, n, p, &mut ws)?;
    let mut beta = vec![0.0; p];
    back_substitute_r(&ws, n, p, &mut beta)?;
    let xtwx_inv = xtwx_inv_from_r(&mut ws, n, p)?;
    Ok(WlsQrSolution { beta, xtwx_inv })
}

// ===========================================================================
// Quadratic forms and symmetric eigendecomposition
// ===========================================================================

/// Evaluate quadratic form `v^T M v` for symmetric `dim × dim` matrix `M`.
///
/// Exploits symmetry (`sum_i v_i * (M_{i,i} v_i + 2 * sum_{j > i} M_{i,j} v_j)`)
/// to halve work while keeping the inner slice contiguous and auto-vectorizable.
/// Only the upper triangle of `M` is read.
#[inline]
pub fn quad_form(v: &[f64], m: &[f64], dim: usize) -> f64 {
    debug_assert!(v.len() == dim && m.len() == dim * dim);
    let mut total = 0.0;
    for i in 0..dim {
        let vi = v[i];
        if vi == 0.0 {
            continue;
        }
        let row = &m[i * dim..i * dim + dim];
        let mut upper = 0.0;
        for (&mij, &vj) in row[i + 1..].iter().zip(v[i + 1..].iter()) {
            upper += mij * vj;
        }
        total += vi * (row[i] * vi + 2.0 * upper);
    }
    total
}

/// Compute all eigenvalues and orthonormal eigenvectors of a real symmetric
/// `dim × dim` matrix `A` via cyclic Jacobi rotations (`A = Q diag(lambda) Q^T`).
///
/// Returns `(eigenvalues, q)` where `q` is row-major `dim × dim` with column `k`
/// (`q[row * dim + k]`) holding the unit eigenvector for `eigenvalues[k]`.
/// Eigenvalues are not sorted.
/// Returns [`CoreError::InvalidParameter`] if the off-diagonal mass does
/// not fall below `1e-13 * max|a_ij|` within `64 * dim` sweeps (never returns
/// an unconverged decomposition silently).
pub fn jacobi_eigen_symmetric(a: &[f64], dim: usize) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if dim == 0 || dim.checked_mul(dim) != Some(a.len()) {
        return Err(CoreError::ShapeMismatch);
    }
    let mut scale = 0.0_f64;
    for &v in a {
        if !v.is_finite() {
            return Err(CoreError::NotFinite);
        }
        scale = scale.max(v.abs());
    }
    let mut mat = vec![0.0; dim * dim];
    for i in 0..dim {
        mat[i * dim + i] = a[i * dim + i];
        for j in (i + 1)..dim {
            let sym = f64::midpoint(a[i * dim + j], a[j * dim + i]);
            mat[i * dim + j] = sym;
            mat[j * dim + i] = sym;
        }
    }
    let mut q = vec![0.0; dim * dim];
    for i in 0..dim {
        q[i * dim + i] = 1.0;
    }
    if scale == 0.0 {
        return Ok((vec![0.0; dim], q));
    }

    let off_tol = 1e-13 * scale;
    let pivot_tol = 1e-15 * scale;
    let max_sweeps = 64 * dim;
    let max_offdiag = |m: &[f64]| {
        let mut max_off = 0.0_f64;
        for p in 0..dim {
            for r in (p + 1)..dim {
                max_off = max_off.max(m[p * dim + r].abs());
            }
        }
        max_off
    };
    for _sweep in 0..max_sweeps {
        if max_offdiag(&mat) <= off_tol {
            break;
        }
        for p in 0..dim {
            for r in (p + 1)..dim {
                let apr = mat[p * dim + r];
                if apr.abs() <= pivot_tol {
                    continue;
                }
                let app = mat[p * dim + p];
                let arr = mat[r * dim + r];
                // Scaling by 0.5 is exact in binary64 and prevents `arr - app` or `2 * apr`
                // from overflowing when entries sit near `f64::MAX`.
                let tau = (0.5 * arr - 0.5 * app) / apr;
                // Smaller-magnitude root of t^2 + 2 tau t - 1 = 0 (|theta| <= pi/4).
                let t = if tau >= 0.0 { 1.0 } else { -1.0 } / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;

                mat[p * dim + p] = app - t * apr;
                mat[r * dim + r] = arr + t * apr;
                mat[p * dim + r] = 0.0;
                mat[r * dim + p] = 0.0;

                for k in 0..dim {
                    if k != p && k != r {
                        let akp = mat[k * dim + p];
                        let akr = mat[k * dim + r];
                        let new_kp = c * akp - s * akr;
                        let new_kr = s * akp + c * akr;
                        mat[k * dim + p] = new_kp;
                        mat[p * dim + k] = new_kp;
                        mat[k * dim + r] = new_kr;
                        mat[r * dim + k] = new_kr;
                    }
                    let qkp = q[k * dim + p];
                    let qkr = q[k * dim + r];
                    q[k * dim + p] = c * qkp - s * qkr;
                    q[k * dim + r] = s * qkp + c * qkr;
                }
            }
        }
    }

    let max_off = max_offdiag(&mat);
    if !max_off.is_finite() {
        return Err(CoreError::NotFinite);
    }
    if max_off > off_tol {
        return Err(CoreError::InvalidParameter(
            "Jacobi eigen-decomposition did not converge within max_sweeps",
        ));
    }

    let eigenvalues: Vec<f64> = (0..dim).map(|i| mat[i * dim + i]).collect();
    if eigenvalues.iter().any(|v| !v.is_finite()) || q.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::NotFinite);
    }
    Ok((eigenvalues, q))
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: usize = 8;
    const P: usize = 3;

    /// Row-major `[1, t, z]` design and a quadratic response. With `collinear`,
    /// `z = s (1 + 2t)` perturbed by one ulp (numerically dependent); otherwise
    /// `z = s ((t^2 mod 5) + 0.3 t)` (independent).
    fn design(s: f64, collinear: bool) -> (Vec<f64>, Vec<f64>) {
        let mut x = Vec::with_capacity(N * P);
        let mut y = Vec::with_capacity(N);
        for i in 0..N {
            let t = i as f64;
            let z = if collinear {
                (1.0 + 2.0 * t) * s * (1.0 + f64::EPSILON * ((i % 3) as f64 - 1.0))
            } else {
                ((t * t) % 5.0 + 0.3 * t) * s
            };
            x.extend([1.0, t, z]);
            y.push(1.0 + 0.5 * t + 0.1 * t * t);
        }
        (x, y)
    }

    fn to_cm(x: &[f64]) -> Vec<f64> {
        let mut cm = vec![0.0; N * P];
        for i in 0..N {
            for j in 0..P {
                cm[j * N + i] = x[i * P + j];
            }
        }
        cm
    }

    fn assert_rel(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol * b.abs().max(1e-300), "{a} vs {b}");
    }

    #[test]
    fn qr_wls_recovers_exact_ols_and_leverages() {
        // y = 2 + 3*x
        let x = vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0];
        let y = vec![2.0, 5.0, 8.0, 11.0];
        let w = vec![1.0, 1.0, 1.0, 1.0];
        let sol = weighted_least_squares_qr(&x, &y, &w, 4, 2).expect("wls");
        assert!((sol.beta[0] - 2.0).abs() < 1e-12);
        assert!((sol.beta[1] - 3.0).abs() < 1e-12);

        let mut ws = QrWorkspace::default();
        qr_factorize_weighted_into(&x, &y, &w, 4, 2, &mut ws).expect("factor");
        let (cov, leverages) = qr_cov_and_leverages_from_factored(&x, 4, 2, &mut ws).expect("cov");
        for (a, b) in cov.iter().zip(sol.xtwx_inv.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        let h_sum: f64 = leverages.iter().sum();
        assert!((h_sum - 2.0).abs() < 1e-12);
    }

    #[test]
    fn qr_rank_test_is_invariant_to_column_scaling() {
        let (x, y) = design(1.0, false);
        let base = weighted_least_squares_qr_beta_only(&x, &y, &[1.0; N], N, P).expect("base");
        // Old global min/max-diagonal test rejected 1e-12 and 1e-14; extreme
        // magnitudes overflow/underflow an unscaled sum of squares.
        for s in [1e-14, 1e-12, 1e12, 1e160, 1e-170] {
            let (xs, _) = design(s, false);
            let beta = weighted_least_squares_qr_beta_only(&xs, &y, &[1.0; N], N, P)
                .unwrap_or_else(|e| panic!("scale {s:e}: {e:?}"));
            assert_rel(beta[0], base[0], 1e-9);
            assert_rel(beta[1], base[1], 1e-9);
            assert_rel(beta[2] * s, base[2], 1e-9);
        }
    }

    #[test]
    fn qr_rank_test_rejects_collinear_column_at_any_scale() {
        // Old global test accepted these at s = 1e6, 1e10 and returned beta ~ 1e13.
        for s in [1.0, 1e6, 1e10, 1e-10] {
            let (x, y) = design(s, true);
            assert!(
                weighted_least_squares_qr_beta_only(&x, &y, &[1.0; N], N, P).is_err(),
                "scale {s:e}"
            );
            let mut ws = QrWorkspace::default();
            assert!(qr_factorize_unit_cm_store_reflectors(&to_cm(&x), N, P, &mut ws).is_err());
        }
    }

    #[test]
    fn stored_reflector_solve_matches_weighted_solve() {
        let (x, y) = design(1.0, false);
        let x_cm = to_cm(&x);
        let mut ws = QrWorkspace::default();
        qr_factorize_unit_cm_store_reflectors(&x_cm, N, P, &mut ws).expect("factor");
        let mut stored = vec![0.0; P];
        qr_solve_stored_unit_into(&y, N, P, &mut ws, &mut stored).expect("stored");
        let (cov_s, lev_s) = qr_cov_and_leverages_from_factored(&x, N, P, &mut ws).expect("cov");

        let sol = weighted_least_squares_qr(&x, &y, &[1.0; N], N, P).expect("wls");
        for j in 0..P {
            assert_rel(stored[j], sol.beta[j], 1e-12);
        }
        for (a, b) in cov_s.iter().zip(sol.xtwx_inv.iter()) {
            assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0));
        }
        let lev_sum: f64 = lev_s.iter().sum();
        assert!((lev_sum - P as f64).abs() <= 1e-12);
    }

    #[test]
    fn factor_reuse_rejects_stale_or_mismatched_workspace() {
        let (x, y) = design(1.0, false);
        let x_cm = to_cm(&x);
        let mut beta = vec![0.0; P];

        let mut fresh = QrWorkspace::default();
        assert!(qr_solve_stored_unit_into(&y, N, P, &mut fresh, &mut beta).is_err());
        assert!(qr_cov_and_leverages_from_factored(&x, N, P, &mut fresh).is_err());

        // A weighted solve overwrites the stored reflectors.
        let mut ws = QrWorkspace::default();
        qr_factorize_unit_cm_store_reflectors(&x_cm, N, P, &mut ws).expect("factor");
        weighted_least_squares_qr_cm_beta_into(&x_cm, &y, &[2.0; N], N, P, &mut ws, &mut beta)
            .expect("weighted");
        assert!(qr_solve_stored_unit_into(&y, N, P, &mut ws, &mut beta).is_err());

        // Wrong shape, and a failed factorization clears the state.
        let mut ws = QrWorkspace::default();
        qr_factorize_unit_cm_store_reflectors(&x_cm, N, P, &mut ws).expect("factor");
        let mut beta2 = vec![0.0; 2];
        assert!(qr_solve_stored_unit_into(&y, N, 2, &mut ws, &mut beta2).is_err());
        let (xc, _) = design(1.0, true);
        assert!(qr_factorize_unit_cm_store_reflectors(&to_cm(&xc), N, P, &mut ws).is_err());
        assert!(qr_solve_stored_unit_into(&y, N, P, &mut ws, &mut beta).is_err());
    }

    #[test]
    fn spd_invert_produces_identity_product() {
        let a = vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0];
        let inv = invert_spd(&a, 3).expect("inv");
        for i in 0..3 {
            for j in 0..3 {
                let mut prod = 0.0;
                for k in 0..3 {
                    prod += a[i * 3 + k] * inv[k * 3 + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((prod - target).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cholesky_solve_matches_hand_solution() {
        // [4 2; 2 3] x = [2; 1] -> x = [0.5, 0].
        let x = cholesky_solve(&[4.0, 2.0, 2.0, 3.0], 2, &[2.0, 1.0]).expect("solve");
        assert!((x[0] - 0.5).abs() < 1e-15 && x[1].abs() < 1e-15, "{x:?}");
        assert_eq!(
            cholesky_solve(&[4.0, 2.0, 2.0, 3.0], 2, &[1.0]).unwrap_err(),
            CoreError::ShapeMismatch
        );
    }

    #[test]
    fn cholesky_rejects_overflowing_dim() {
        assert_eq!(
            cholesky_lower(&[], usize::MAX).unwrap_err(),
            CoreError::ShapeMismatch
        );
    }

    #[test]
    fn cholesky_and_spd_invert_reject_non_finite_and_overflow() {
        // Non-finite diagonal and lower-triangle entries report NotFinite.
        assert_eq!(
            cholesky_lower(&[f64::NAN, 0.0, 0.0, 1.0], 2).unwrap_err(),
            CoreError::NotFinite
        );
        assert_eq!(
            cholesky_lower(&[4.0, 0.0, f64::INFINITY, 4.0], 2).unwrap_err(),
            CoreError::NotFinite
        );
        // Non-finite RHS is rejected by cholesky_solve.
        assert_eq!(
            cholesky_solve(&[4.0, 2.0, 2.0, 3.0], 2, &[1.0, f64::NAN]).unwrap_err(),
            CoreError::NotFinite
        );
        // Extreme diagonal scale whose inverse overflows to inf reports NotFinite.
        assert_eq!(
            invert_spd(&[1e-315, 0.0, 0.0, 1e-315], 2).unwrap_err(),
            CoreError::NotFinite
        );
        // Finite non-SPD matrix whose off-diagonal squares overflow to `-inf` reports non-SPD.
        assert_eq!(
            cholesky_lower(&[1e-300, 1e200, 1e200, 1e300], 2).unwrap_err(),
            CoreError::InvalidParameter("matrix is not positive definite")
        );
        // Extreme QR column scale whose (X^T W X)^{-1} overflows reports NotFinite.
        let (x_tiny, y) = design(1e-170, false);
        assert_eq!(
            weighted_least_squares_qr(&x_tiny, &y, &[1.0; N], N, P).unwrap_err(),
            CoreError::NotFinite
        );
        // Overflowing beta during QR back-substitution reports NotFinite.
        let y_huge = [1e200; N];
        assert_eq!(
            weighted_least_squares_qr_beta_only(&x_tiny, &y_huge, &[1.0; N], N, P).unwrap_err(),
            CoreError::NotFinite
        );
    }

    #[test]
    fn qr_wls_zero_weight_row_contributes_nothing_and_has_zero_leverage() {
        // y = 2 + 3*x on rows 0..4; row 4 has weight 0 and an outlier response.
        let x = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 100.0];
        let y = [2.0, 5.0, 8.0, 11.0, -999_999.0];
        let w = [1.0, 1.0, 1.0, 1.0, 0.0];
        let mut ws = QrWorkspace::default();
        qr_factorize_weighted_into(&x, &y, &w, 5, 2, &mut ws).expect("factor");
        let mut beta = [0.0; 2];
        back_substitute_r(&ws, 5, 2, &mut beta).expect("back_sub");
        assert!((beta[0] - 2.0).abs() < 1e-12);
        assert!((beta[1] - 3.0).abs() < 1e-12);

        let (_cov, leverages) = qr_cov_and_leverages_from_factored(&x, 5, 2, &mut ws).expect("cov");
        assert_eq!(leverages[4], 0.0);
        let h_sum: f64 = leverages.iter().sum();
        assert!((h_sum - 2.0).abs() < 1e-12);
    }

    #[test]
    fn solve_general_handles_pivoting_and_error_guards() {
        // Zero leading diagonal forces partial pivoting.
        let a = [0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 4.0, 5.0, 6.0];
        let b = [8.0, 10.0, 32.0]; // exact solution: x = [1, 2, 3]
        let x = solve_general(&a, 3, &b).expect("solve");
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
        assert!((x[2] - 3.0).abs() < 1e-12);

        // Singular and zero-row systems are rejected.
        assert!(matches!(
            solve_general(&[1.0, 2.0, 2.0, 4.0], 2, &[3.0, 6.0]),
            Err(CoreError::InvalidParameter(_))
        ));
        assert!(matches!(
            solve_general(&[0.0, 0.0, 1.0, 2.0], 2, &[0.0, 3.0]),
            Err(CoreError::InvalidParameter(_))
        ));
        assert_eq!(
            solve_general(&a, 3, &[1.0, 2.0]).unwrap_err(),
            CoreError::ShapeMismatch
        );
        assert_eq!(
            solve_general(&[1.0, f64::NAN, 0.0, 1.0], 2, &[1.0, 1.0]).unwrap_err(),
            CoreError::NotFinite
        );
        assert_eq!(
            solve_general(&[1.0, 0.0, 0.0, 1.0], 2, &[1.0, f64::INFINITY]).unwrap_err(),
            CoreError::NotFinite
        );
    }

    #[test]
    fn quad_form_matches_dense_product_and_skips_zero_entries() {
        let m = [4.0, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0];
        for v in [[2.0, -1.5, 3.0], [0.0, 2.5, 0.0], [0.0, 0.0, 0.0]] {
            let mut expected = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    expected += v[i] * m[i * 3 + j] * v[j];
                }
            }
            assert!((quad_form(&v, &m, 3) - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn jacobi_eigen_symmetric_reconstructs_matrix_and_orthonormality() {
        // Indefinite symmetric 3×3 matrix (has both positive and negative eigenvalues).
        let a = [2.0, -1.0, 0.5, -1.0, -3.0, 1.5, 0.5, 1.5, 4.0];
        let (vals, q) = jacobi_eigen_symmetric(&a, 3).expect("eigen");

        // Q^T Q == I
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for k in 0..3 {
                    dot += q[k * 3 + i] * q[k * 3 + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-12, "Q^T Q ({i},{j}) = {dot}");
            }
        }
        // Q diag(vals) Q^T == A
        for i in 0..3 {
            for j in 0..3 {
                let mut recon = 0.0;
                for k in 0..3 {
                    recon += q[i * 3 + k] * vals[k] * q[j * 3 + k];
                }
                assert!(
                    (recon - a[i * 3 + j]).abs() < 1e-12,
                    "recon ({i},{j}) = {recon} vs {}",
                    a[i * 3 + j]
                );
            }
        }

        // Zero matrix, near-f64::MAX scale (no `arr - app` overflow), and error guards.
        let (z_vals, z_q) = jacobi_eigen_symmetric(&[0.0; 4], 2).expect("zero");
        assert_eq!(z_vals, vec![0.0, 0.0]);
        assert_eq!(z_q, vec![1.0, 0.0, 0.0, 1.0]);
        let (big_vals, _) = jacobi_eigen_symmetric(&[1e307, 5e306, 5e306, -1e307], 2).expect("big");
        assert!(big_vals.iter().all(|v| v.is_finite()));
        assert_eq!(
            jacobi_eigen_symmetric(&[1.0, 0.0], 2).unwrap_err(),
            CoreError::ShapeMismatch
        );
        assert_eq!(
            jacobi_eigen_symmetric(&[1.0, f64::NAN, 0.0, 1.0], 2).unwrap_err(),
            CoreError::NotFinite
        );
    }

    #[test]
    fn qr_leverages_avoid_z_squared_overflow_under_extreme_weights() {
        // Row 4 has tiny weight 1e-320 (sw = 1e-160) and large x_1 = 1e120, so
        // sqrt(w_4) * x_4 = [1e-160, 1e-40] is well-scaled alongside rows 0..4
        // (weight 1e-100, sqrt(w) = 1e-50), whereas unscaled z = x_4 R^{-1} ~ 1e160
        // would overflow z^2 before multiplying by w_4.
        let x = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 1e120];
        let y = [2.0, 5.0, 8.0, 11.0, 1.0];
        let w = [1e-100, 1e-100, 1e-100, 1e-100, 1e-320];
        let mut ws = QrWorkspace::default();
        qr_factorize_weighted_into(&x, &y, &w, 5, 2, &mut ws).expect("factor");
        let (_cov, leverages) = qr_cov_and_leverages_from_factored(&x, 5, 2, &mut ws).expect("cov");
        assert!(
            leverages
                .iter()
                .all(|h| h.is_finite() && (0.0..=1.0).contains(h))
        );
        let h_sum: f64 = leverages.iter().sum();
        assert!((h_sum - 2.0).abs() < 1e-12, "sum(h) = {h_sum}");
    }
}
