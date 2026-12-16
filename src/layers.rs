//! Parameterized lognormal severity layering and Limited Expected Values (LEV).
//!
//! Provides exact closed-form lognormal limited expected value $E[X \wedge L]$
//! and layer expectations via [`LognormalLayerModel`] (delegating to the single
//! shared lognormal implementation in [`crate::severity`]), alongside a
//! deterministic antithetic Monte Carlo engine ([`LognormalLayerSampler`],
//! driven by the crate-wide seeded `DeterministicRng`) with sorted prefix-sum
//! $O(\log N)$ layer queries.

use crate::error::CoreError;
use crate::numerics::Compensated;
use crate::rng::{DeterministicRng, MAX_SIMULATION_SAMPLES};
use crate::severity::{lognormal_layer, lognormal_lev};

const INV_SQRT_TAU: f64 = 0.398_942_280_401_432_7;

/// Strongly-typed excess-of-loss layer specification `(attachment, limit)`
/// that eliminates ambiguity between `(attachment, top)` and `(attachment, limit)`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LayerSpec {
    /// Attachment point `A >= 0`.
    pub attachment: f64,
    /// Layer width (limit) `L >= 0`.
    pub limit: f64,
}

impl LayerSpec {
    /// Construct a validated layer from `(attachment, limit)` where `top = attachment + limit`.
    pub fn from_attachment_limit(attachment: f64, limit: f64) -> Result<Self, CoreError> {
        if !attachment.is_finite() || !limit.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if attachment < 0.0 || limit < 0.0 {
            return Err(CoreError::Negative);
        }
        if !(attachment + limit).is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(Self { attachment, limit })
    }

    /// Construct a validated layer using standard reinsurance notation: `limit`
    /// excess of `attachment` (e.g. `LayerSpec::xs(1_000_000.0, 500_000.0)` for `$1M xs $500k`).
    ///
    /// **Argument order is `(limit, attachment)`**, the reverse of
    /// [`Self::from_attachment_limit`] and [`Self::from_attachment_top`], to
    /// read like "limit xs attachment". Prefer the named constructors when the
    /// order could be ambiguous.
    #[inline]
    pub fn xs(limit: f64, attachment: f64) -> Result<Self, CoreError> {
        Self::from_attachment_limit(attachment, limit)
    }

    /// Construct a ground-up layer `0` to `limit`.
    #[inline]
    pub fn ground_up(limit: f64) -> Result<Self, CoreError> {
        Self::from_attachment_limit(0.0, limit)
    }

    /// Construct a validated layer from `(attachment, top)` where `limit = top - attachment`.
    ///
    /// Returns `InvalidParameter` when `top < attachment` (an inverted layer is
    /// an input error, not a zero-width layer); `top == attachment` is a valid
    /// zero-width layer.
    pub fn from_attachment_top(attachment: f64, top: f64) -> Result<Self, CoreError> {
        if !attachment.is_finite() || !top.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if attachment < 0.0 || top < 0.0 {
            return Err(CoreError::Negative);
        }
        if top < attachment {
            return Err(CoreError::InvalidParameter(
                "layer top must be >= attachment",
            ));
        }
        Ok(Self {
            attachment,
            limit: top - attachment,
        })
    }

    /// Upper exhaustion point `attachment + limit`.
    #[inline]
    #[must_use]
    pub fn top(self) -> f64 {
        self.attachment + self.limit
    }
}

/// Closed-form lognormal severity model parameterized by ground-up `mean > 0`
/// and log-scale standard deviation `sigma > 0`.
///
/// The underlying lognormal parameters satisfy
/// $\mu = \ln(\text{mean}) - \tfrac{1}{2}\sigma^2$ so `E[X] = mean`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "LognormalLayerModelRaw")]
pub struct LognormalLayerModel {
    mean: f64,
    sigma: f64,
    inv_sigma: f64,
    log_mean: f64,
    pdf_scale: f64,
}

#[derive(serde::Deserialize)]
struct LognormalLayerModelRaw {
    mean: f64,
    sigma: f64,
}

impl TryFrom<LognormalLayerModelRaw> for LognormalLayerModel {
    type Error = CoreError;

    fn try_from(raw: LognormalLayerModelRaw) -> Result<Self, Self::Error> {
        Self::try_new(raw.mean, raw.sigma)
    }
}

impl LognormalLayerModel {
    /// Construct a validated lognormal layer model with ground-up `mean > 0`
    /// and log-scale standard deviation `sigma > 0`.
    pub fn try_new(mean: f64, sigma: f64) -> Result<Self, CoreError> {
        if !mean.is_finite() || !sigma.is_finite() {
            return Err(CoreError::NotFinite);
        }
        if mean <= 0.0 {
            return Err(CoreError::NonPositive("ground-up mean"));
        }
        if sigma <= 0.0 {
            return Err(CoreError::NonPositive("lognormal sigma"));
        }
        let log_mean = mean.ln() - 0.5 * sigma * sigma;
        let inv_sigma = 1.0 / sigma;
        let pdf_scale = INV_SQRT_TAU / sigma;
        if !log_mean.is_finite() || !inv_sigma.is_finite() || !pdf_scale.is_finite() {
            return Err(CoreError::NotFinite);
        }
        Ok(Self {
            mean,
            sigma,
            inv_sigma,
            log_mean,
            pdf_scale,
        })
    }

    /// Ground-up expected severity `E[X]`.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Log-scale standard deviation $\sigma$.
    #[inline]
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Closed-form Limited Expected Value $E[X \wedge L]$.
    ///
    /// Returns `0.0` for `limit <= 0.0`, `mean` for `+∞`, and `NaN` for `NaN`.
    #[inline]
    pub fn exact_lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return 0.0;
        }
        if !limit.is_finite() {
            return self.mean;
        }
        lognormal_lev(self.log_mean, self.sigma, limit)
    }

    /// Closed-form expected loss in the layer `(attachment, top]`:
    /// $E[\min(X, \text{top}) - \min(X, \text{attachment})]$.
    ///
    /// **Parameter convention:** `top` is the upper exhaustion point
    /// (`attachment + limit`), unlike [`crate::severity::SeverityDistribution::layer_expected_loss`]
    /// which takes `(attachment, limit)`.
    ///
    /// Returns `0.0` when `top <= attachment`. Evaluated as the direct
    /// survival integral `∫_attachment^top S(x) dx` (no `LEV` differencing), so
    /// high layers keep full relative precision.
    #[inline]
    pub fn exact_layer(&self, attachment: f64, top: f64) -> f64 {
        if attachment.is_nan() || top.is_nan() {
            return f64::NAN;
        }
        let att = attachment.max(0.0);
        if top <= att {
            return 0.0;
        }
        if !top.is_finite() {
            // Direct expected excess, avoiding `mean − LEV(att)` cancellation
            // for high attachments.
            // `log_mean` holds the lognormal μ (`ln mean − σ²/2`).
            return crate::severity::lognormal_excess(self.log_mean, self.sigma, att);
        }
        lognormal_layer(self.log_mean, self.sigma, att, top - att)
    }

    /// Closed-form expected loss in the typed [`LayerSpec`] layer.
    #[inline]
    pub fn exact_layer_spec(&self, layer: LayerSpec) -> f64 {
        self.exact_layer(layer.attachment, layer.top())
    }

    /// Exceedance probability $P(X > \text{threshold})$.
    #[inline]
    pub fn exceedance_prob(&self, threshold: f64) -> f64 {
        if threshold.is_nan() {
            return f64::NAN;
        }
        if threshold <= 0.0 {
            return 1.0;
        }
        if !threshold.is_finite() {
            return 0.0;
        }
        let z = (threshold.ln() - self.log_mean) * self.inv_sigma;
        crate::special::normal_cdf(-z)
    }

    /// Lognormal probability density function $f_X(x)$ at loss amount `x`.
    #[inline]
    pub fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 || !x.is_finite() {
            return 0.0;
        }
        let ln_x = x.ln();
        let z = (ln_x - self.log_mean) * self.inv_sigma;
        (self.pdf_scale.ln() - ln_x - 0.5 * z * z).exp()
    }
}

/// Deterministic antithetic Monte Carlo lognormal layer sampler with sorted
/// prefix sums for $O(\log N)$ repeated layer evaluations.
///
/// No process-global caches are used; callers own the sampler lifetime.
#[derive(Debug, Clone)]
pub struct LognormalLayerSampler {
    model: LognormalLayerModel,
    inv_n: f64,
    sorted_normals: Vec<f64>,
    prefix_sums: Vec<f64>,
}

impl LognormalLayerSampler {
    /// Generate `n_samples` (rounded up to an even count for exact antithetic
    /// pairing) deterministic standard-normal draws from the crate-wide seeded
    /// `DeterministicRng` and build the sorted prefix-sum table.
    pub fn try_new(
        model: LognormalLayerModel,
        n_samples: usize,
        seed: u64,
    ) -> Result<Self, CoreError> {
        if n_samples < 2 {
            return Err(CoreError::InvalidParameter(
                "LognormalLayerSampler requires at least 2 samples",
            ));
        }
        if n_samples > MAX_SIMULATION_SAMPLES {
            return Err(CoreError::InvalidIterations);
        }
        let half = n_samples.div_ceil(2);
        let total = half.checked_mul(2).ok_or(CoreError::ShapeMismatch)?;
        let mut rng = DeterministicRng::from_seed(seed);
        let mut pos: Vec<f64> = (0..half)
            .map(|_| rng.next_standard_normal().abs())
            .collect();
        pos.sort_unstable_by(f64::total_cmp);

        let mut sorted_normals = Vec::with_capacity(total);
        for &z in pos.iter().rev() {
            sorted_normals.push(-z);
        }
        sorted_normals.extend_from_slice(&pos);

        let mut prefix_sums = Vec::with_capacity(total + 1);
        let mut acc = 0.0;
        prefix_sums.push(0.0);
        for &z in &sorted_normals {
            acc += (model.log_mean + model.sigma * z).exp();
            prefix_sums.push(acc);
        }
        if !acc.is_finite() {
            return Err(CoreError::NotFinite);
        }

        Ok(Self {
            model,
            inv_n: 1.0 / (total as f64),
            sorted_normals,
            prefix_sums,
        })
    }

    /// Underlying analytical [`LognormalLayerModel`].
    #[inline]
    pub fn model(&self) -> LognormalLayerModel {
        self.model
    }

    /// Number of antithetic draws held by this sampler.
    #[inline]
    pub fn n_samples(&self) -> usize {
        self.sorted_normals.len()
    }

    /// Simulated Limited Expected Value $E[X \wedge L]$ in $O(\log N)$.
    #[inline]
    pub fn simulated_lev(&self, limit: f64) -> f64 {
        if limit.is_nan() {
            return f64::NAN;
        }
        if limit <= 0.0 {
            return 0.0;
        }
        let n = self.sorted_normals.len();
        if !limit.is_finite() {
            return self.prefix_sums[n] * self.inv_n;
        }
        let z_thresh = (limit.ln() - self.model.log_mean) * self.model.inv_sigma;
        let k = self.sorted_normals.partition_point(|&z| z < z_thresh);
        self.prefix_sums[k] * self.inv_n + ((n - k) as f64 * self.inv_n) * limit
    }

    /// Simulated expected loss in the layer `(attachment, top]` in $O(\log N)$
    /// without `LEV(top) - LEV(attachment)` prefix-sum cancellation.
    #[inline]
    pub fn simulated_layer(&self, attachment: f64, top: f64) -> f64 {
        if attachment.is_nan() || top.is_nan() {
            return f64::NAN;
        }
        let att = attachment.max(0.0);
        if top <= att {
            return 0.0;
        }
        let n = self.sorted_normals.len();
        let k_a = if att == 0.0 {
            0
        } else {
            let z_a = (att.ln() - self.model.log_mean) * self.model.inv_sigma;
            self.sorted_normals.partition_point(|&z| z < z_a)
        };
        if k_a >= n {
            return 0.0;
        }
        if !top.is_finite() {
            let mut sum = Compensated::new();
            if n - k_a <= 64 {
                for &z in &self.sorted_normals[k_a..] {
                    sum.add(((self.model.log_mean + self.model.sigma * z).exp() - att).max(0.0));
                }
            } else {
                sum.add(self.prefix_sums[n] - self.prefix_sums[k_a]);
                sum.add(-((n - k_a) as f64) * att);
            }
            return (sum.value() * self.inv_n).max(0.0);
        }
        let z_t = (top.ln() - self.model.log_mean) * self.model.inv_sigma;
        let k_t = self.sorted_normals.partition_point(|&z| z < z_t).max(k_a);
        let width = top - att;
        let capped = ((n - k_t) as f64 * self.inv_n) * width;
        if k_a == k_t {
            return capped.max(0.0);
        }
        let interior = if k_t - k_a <= 64 {
            let mut sum = Compensated::new();
            for &z in &self.sorted_normals[k_a..k_t] {
                sum.add(
                    ((self.model.log_mean + self.model.sigma * z).exp() - att).clamp(0.0, width),
                );
            }
            sum.value() * self.inv_n
        } else {
            ((self.prefix_sums[k_t] - self.prefix_sums[k_a]) - ((k_t - k_a) as f64) * att)
                * self.inv_n
        };
        (interior.max(0.0) + capped).min(width)
    }
}
