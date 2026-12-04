//! Convenient re-exports of the most commonly used `actuarial-core` types and functions.

pub use crate::aggregate_loss::{
    AggregateLossDistribution, FftOptions, FrequencyDistribution, MAX_AGGREGATE_GRID_SIZE,
    PanjerOptions, discretize_mean_preserving, discretize_rounding, fft_aggregate_loss,
    fft_aggregate_loss_with_options, panjer_recursion, panjer_recursion_with_options,
};
pub use crate::capital_allocation::{
    EulerAllocationResult, MyersReadAllocationResult, euler_rvar_allocation, euler_sd_allocation,
    euler_tvar_allocation, myers_read_allocation, myers_read_from_default_ratio,
    tvar_scenario_weights,
};
pub use crate::copulas::{
    CopulaSampleResult, GumbelHac, GumbelHacCluster, MAX_COPULA_SAMPLES, apply_copula_reordering,
    clayton_copula_sample, clayton_lower_tail_dependence, clayton_theta_from_tau,
    gumbel_copula_sample, gumbel_theta_from_tau, gumbel_upper_tail_dependence,
    student_t_copula_sample, student_t_copula_sample_with_repair, student_t_tail_dependence,
};
pub use crate::correlation::{
    CorrelationRepair, CorrelationType, HighamOptions, nearest_correlation_matrix,
    repair_correlation_matrix,
};
pub use crate::distortions::{Distortion, esscher_weights, spectral_risk_measure};
pub use crate::distribution::{EmpiricalDistribution, mean, rvar, tvar_coherent, var_least_index};
pub use crate::error::{CoreError, Result};
pub use crate::fitting::{
    GoodnessOfFit, SeverityFamily, SeverityFitResult, SeverityObservation, fit_severity_mle,
    rank_severity_candidates, severity_log_likelihood,
};
pub use crate::frequency::{
    ZeroModifiedFrequency, fit_negative_binomial_mom, fit_poisson, frequency_cdf, frequency_pmf,
    sample_frequency,
};
pub use crate::layers::{LayerSpec, LognormalLayerModel, LognormalLayerSampler};
pub use crate::optimize::{OptimizationResult, brent_minimize, brent_root, nelder_mead};
pub use crate::rng::{DeterministicRng, MAX_SIMULATION_SAMPLES};
pub use crate::severity::SeverityDistribution;
