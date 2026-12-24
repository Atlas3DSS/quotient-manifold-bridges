"""Pure-stdlib mathematical verifiers for Quotient-Manifold Bridges."""

from .bridges import (
    ATTACK_SURFACE,
    MAX_ACTIVE_INTERVENTION_PARAMS_B,
    cutting_plane_rank_deficit,
    enforce_active_intervention_policy,
    exact_rational_rank,
    meredith_wallclock_ratio,
    procrustes_orthogonal_2d,
    sliding_window_exposure_bias,
    stone_partition_horizon,
    simplex_superposition_norm_bound,
    unnormalized_orthogonal_norm_growth,
    von_neumann_acceptance_rate,
    von_neumann_expected_tokens,
    wald_critical_set_ratio,
    welch_coherence_floor,
)

__all__ = [
    "ATTACK_SURFACE",
    "MAX_ACTIVE_INTERVENTION_PARAMS_B",
    "cutting_plane_rank_deficit",
    "enforce_active_intervention_policy",
    "exact_rational_rank",
    "meredith_wallclock_ratio",
    "procrustes_orthogonal_2d",
    "sliding_window_exposure_bias",
    "stone_partition_horizon",
    "simplex_superposition_norm_bound",
    "unnormalized_orthogonal_norm_growth",
    "von_neumann_acceptance_rate",
    "von_neumann_expected_tokens",
    "wald_critical_set_ratio",
    "welch_coherence_floor",
]
