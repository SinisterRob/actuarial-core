//! Shared ingress slice validators for `actuarial-core`.

use crate::error::CoreError;

/// Validate that every entry in `values` is finite.
pub fn validate_finite_slice(values: &[f64]) -> Result<(), CoreError> {
    for &v in values {
        if !v.is_finite() {
            return Err(CoreError::NotFinite);
        }
    }
    Ok(())
}

/// Validate that every entry in `values` is finite and non-negative.
pub fn validate_nonnegative_finite_slice(values: &[f64]) -> Result<(), CoreError> {
    for &v in values {
        if !v.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if v < 0.0 {
            return Err(CoreError::Negative);
        }
    }
    Ok(())
}

/// Validate that `values` has length `expected_len` and every entry is finite and non-negative.
pub fn validate_nonnegative_finite_vector(
    values: &[f64],
    expected_len: usize,
) -> Result<(), CoreError> {
    if values.len() != expected_len {
        return Err(CoreError::ShapeMismatch);
    }
    validate_nonnegative_finite_slice(values)
}

/// Validate that every entry in `values` is finite and strictly positive.
pub fn validate_positive_finite_slice(values: &[f64], ctx: &'static str) -> Result<(), CoreError> {
    for &v in values {
        if !v.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if v <= 0.0 {
            return Err(CoreError::NonPositive(ctx));
        }
    }
    Ok(())
}
