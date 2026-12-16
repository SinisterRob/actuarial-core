//! Shared reductions for finite samples and nonnegative probability weights.
use crate::CoreError;

// Neumaier compensation preserves small terms when signed contributions cancel.
#[derive(Default)]
pub(crate) struct Compensated {
    sum: f64,
    correction: f64,
}

impl Compensated {
    pub(crate) const fn new() -> Self {
        Self {
            sum: 0.0,
            correction: 0.0,
        }
    }
    pub(crate) fn merge(lanes: [Self; 4]) -> Self {
        let mut merged = Self::default();
        for lane in lanes {
            merged.add(lane.sum);
            merged.add(lane.correction);
        }
        merged
    }

    pub(crate) fn add(&mut self, value: f64) {
        let next = self.sum + value;
        self.correction += if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }

    pub(crate) fn value(&self) -> f64 {
        self.sum + self.correction
    }
}

pub(crate) fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut acc = Compensated::default();
    for value in values {
        acc.add(value);
    }
    acc.value()
}

pub(crate) fn finite(x: f64) -> Result<f64, CoreError> {
    x.is_finite().then_some(x).ok_or(CoreError::NotFinite)
}

// An overflowing partial sum can still have a representable signed total.
// Retry with a power-of-two divisor so the scaling itself introduces no
// rounding for normal numbers.
pub(crate) fn checked_sum(xs: impl Iterator<Item = f64> + Clone) -> Result<f64, CoreError> {
    let sum = compensated_sum(xs.clone());
    if sum.is_finite() {
        return Ok(sum);
    }
    let divisor = xs.clone().count().next_power_of_two() as f64;
    finite(compensated_sum(xs.map(|x| x / divisor)) * divisor)
}

pub(crate) fn scaled_mean(xs: &[f64]) -> Result<f64, CoreError> {
    let Some(&first) = xs.first() else {
        return Err(CoreError::ShapeMismatch);
    };
    if xs.last() == Some(&first) && xs.iter().all(|&x| x == first) {
        return finite(first);
    }
    let n = xs.len() as f64;
    let mut lanes: [Compensated; 4] = Default::default();
    let (blocks, tail) = xs.as_chunks::<4>();
    for block in blocks {
        for i in 0..4 {
            lanes[i].add(block[i]);
        }
    }
    let mut sum = Compensated::merge(lanes);
    for &x in tail {
        sum.add(x);
    }
    if sum.value().is_finite() {
        return Ok(sum.value() / n);
    }
    let divisor = xs.len().next_power_of_two() as f64;
    finite(compensated_sum(xs.iter().map(|x| x / divisor)) / (n / divisor))
}

// Inputs are (observation, mass). Partial quantile cells need not sum to one.
pub(crate) fn checked_weighted_mean(
    pairs: impl Iterator<Item = (f64, f64)> + Clone,
) -> Result<f64, CoreError> {
    let mut mass = Compensated::default();
    let mut dot = Compensated::default();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for (x, w) in pairs.clone() {
        if w == 0.0 {
            continue;
        }
        if w < 0.0 || !x.is_finite() {
            return Err(CoreError::NotFinite);
        }
        mass.add(w);
        dot.add(x * w);
        lo = lo.min(x);
        hi = hi.max(x);
    }
    let m = finite(mass.value())?;
    if m <= 0.0 {
        return Err(CoreError::NotFinite);
    }
    if lo == hi {
        return Ok(lo);
    }
    let avg = dot.value() / m;
    if avg.is_finite() && dot.value().is_normal() {
        return Ok(avg.clamp(lo, hi));
    }
    // Normalize products that would overflow or underflow in the original units.
    let scale = lo.abs().max(hi.abs());
    let unit = compensated_sum(
        pairs
            .filter(|&(_, w)| w > 0.0)
            .map(|(x, w)| (x / scale) * w),
    ) / m;
    finite(unit.clamp(-1.0, 1.0) * scale).map(|x| x.clamp(lo, hi))
}

// Retain the residual of a rounded mean for tightly clustered values.
// For opposite signs near MAX, scale before subtracting to avoid overflow.
#[derive(Clone, Copy)]
pub(crate) struct Centered {
    mean: f64,
    residual: f64,
    pub(crate) scale: f64,
}

impl Centered {
    pub(crate) fn new(xs: &[f64], mean: f64) -> Self {
        let scale = xs.iter().map(|x| (x - mean).abs()).fold(0.0, f64::max);
        let residual = if scale > 0.0 && scale < mean.abs() * 0.5 {
            let delta = compensated_sum(xs.iter().map(|x| x - mean));
            if delta.is_finite() {
                delta / xs.len() as f64
            } else {
                scale * (compensated_sum(xs.iter().map(|x| (x - mean) / scale)) / xs.len() as f64)
            }
        } else {
            0.0
        };
        Self {
            mean,
            residual,
            scale: scale.min(f64::MAX),
        }
    }

    pub(crate) fn unit(self, x: f64) -> f64 {
        let d = x - self.mean;
        if self.scale < f64::MAX {
            (d - self.residual) / self.scale
        } else {
            x / self.scale - self.mean / self.scale
        }
    }
}

// Return unnormalized second moment and cross-product in scaled coordinates.
// The caller supplies the aligned, already centered portfolio column.
pub(crate) fn normalized_moments(
    values: &[f64],
    center: Centered,
    normalized: &[f64],
) -> (f64, f64) {
    // Share each normalized deviation across variance and covariance.
    // Scaling avoids overflow for losses around 1e160.
    // Independent lanes let the compiler vectorize the compensated sums.
    let mut variances: [Compensated; 4] = Default::default();
    let mut covariances: [Compensated; 4] = Default::default();
    let (blocks, tail) = values.as_chunks::<4>();
    let (totals, rest) = normalized.as_chunks::<4>();
    for (x, z) in blocks.iter().zip(totals) {
        for i in 0..4 {
            let y = center.unit(x[i]);
            variances[i].add(y * y);
            covariances[i].add(y * z[i]);
        }
    }
    let mut variance = Compensated::merge(variances);
    let mut covariance = Compensated::merge(covariances);
    for (&x, &z) in tail.iter().zip(rest) {
        let y = center.unit(x);
        variance.add(y * y);
        covariance.add(y * z);
    }

    (variance.value(), covariance.value())
}

// Keep the scale separate so variance does not round-trip through sqrt,
// and standard deviation remains usable when variance would overflow.
pub(crate) struct Dispersion {
    scale: f64,
    unit_variance: f64,
}

impl Dispersion {
    pub(crate) fn sample(xs: &[f64], mean: f64) -> Self {
        let center = Centered::new(xs, mean);
        let unit_variance = if center.scale == 0.0 || xs.len() < 2 {
            0.0
        } else {
            compensated_sum(xs.iter().map(|&x| center.unit(x).powi(2))) / (xs.len() - 1) as f64
        };
        Self {
            scale: center.scale,
            unit_variance,
        }
    }

    pub(crate) fn variance(&self) -> Result<f64, CoreError> {
        finite(self.scale * (self.scale * self.unit_variance))
    }

    pub(crate) fn sd(&self) -> Result<f64, CoreError> {
        finite(self.scale * self.unit_variance.sqrt())
    }
}

pub(crate) fn compensated_dot(pairs: impl Iterator<Item = (f64, f64)>) -> f64 {
    compensated_sum(pairs.map(|(x, y)| x * y))
}
