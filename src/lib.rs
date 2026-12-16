#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)]
// Intentional NaN-rejecting numeric guards such as `!(x > 0.0)`.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod aggregate_loss;
pub mod capital_allocation;
pub mod copulas;
pub mod correlation;
pub mod distortions;
pub mod distribution;
pub mod error;
pub mod fitting;
pub mod frequency;
pub mod layers;
pub mod linalg;
mod numerics;
pub mod optimize;
pub mod prelude;
pub mod quadrature;
pub mod rng;
pub mod severity;
pub mod special;
pub mod validate;

pub use error::{CoreError, Result};
