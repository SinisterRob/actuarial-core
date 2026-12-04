//! Error and result types for `actuarial-core`.

use std::fmt;

/// Convenience `Result` alias using [`CoreError`].
pub type Result<T> = std::result::Result<T, CoreError>;

/// Error modes for shared actuarial numerical primitives and risk kernels.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum CoreError {
    /// A required denominator was zero.
    DivideByZero(&'static str),
    /// Simulation or sample count is zero or exceeds the safety cap.
    InvalidIterations,
    /// Model or matrix specification is invalid or numerically singular.
    InvalidParameter(&'static str),
    /// Probability or confidence level is outside `[0, 1]`.
    InvalidProbability {
        /// Supplied probability value.
        value: f64,
    },
    /// An input held a negative value where a non-negative value is required.
    Negative,
    /// Iterative numerical solver failed to converge within tolerance.
    NonConvergence(&'static str),
    /// A required strictly positive input was zero or negative.
    NonPositive(&'static str),
    /// An input or intermediate numerical result was `NaN` or infinite.
    NotFinite,
    /// Input dimensions or vector lengths do not match the expected shape.
    ShapeMismatch,
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivideByZero(ctx) => write!(f, "division by zero in {ctx}"),
            Self::InvalidIterations => {
                write!(f, "iteration or sample count is zero or exceeds safety cap")
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidProbability { value } => {
                write!(f, "invalid probability {value} (must be in [0, 1])")
            }
            Self::Negative => write!(
                f,
                "input contains negative values where non-negative required"
            ),
            Self::NonConvergence(msg) => write!(f, "algorithm failed to converge: {msg}"),
            Self::NonPositive(ctx) => write!(f, "{ctx} must be strictly positive"),
            Self::NotFinite => write!(f, "input or result contains non-finite values"),
            Self::ShapeMismatch => write!(f, "input dimensions do not match"),
        }
    }
}

impl std::error::Error for CoreError {}
