"""Exact classical mathematical inequalities for Quotient-Manifold Bridges.

Zero third-party dependencies (Python standard library only). Each function
implements a closed-form conservation law, failure-wall bound, or exact
rational verification check referenced in the sub-thesis.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Dict, List, Sequence, Tuple


MAX_ACTIVE_INTERVENTION_PARAMS_B: float = 4.0


def enforce_active_intervention_policy(
    params_b: float,
    toggle_off_max_abs_diff: float | None = None,
    max_active_params_b: float = MAX_ACTIVE_INTERVENTION_PARAMS_B,
) -> Dict[str, object]:
    """Fail closed on >4B active interventions or missing Toggle-OFF=0.0 parity."""
    if params_b <= 0.0:
        raise ValueError("params_b must be strictly positive.")
    if params_b > max_active_params_b:
        raise ValueError(
            f"Active intervention blocked: {params_b}B exceeds <= {max_active_params_b}B cap."
        )
    if toggle_off_max_abs_diff is None:
        raise ValueError(
            "Active intervention blocked: Toggle-OFF=0.0 parity verification is required."
        )
    if float(toggle_off_max_abs_diff) != 0.0:
        raise ValueError(
            f"Active intervention blocked: Toggle-OFF max_abs_diff={toggle_off_max_abs_diff} != 0.0."
        )
    return {
        "allowed": True,
        "params_b": float(params_b),
        "max_active_params_b": float(max_active_params_b),
        "toggle_off_max_abs_diff": 0.0,
        "certifies_zero_unknowns": False,
    }


ATTACK_SURFACE: List[Dict[str, str]] = [
    {
        "id": "A1",
        "bridge": "Bridge 1: Riemann Local Charts and O(k) Procrustes Gauge",
        "hidden_assumption": (
            "Cross-model representations share a locally low-curvature "
            "tangent chart T_p M of rank k <= 64 that generalizes to "
            "unseen out-of-sample points drawn from the same semantic neighborhood."
        ),
        "how_to_kill": (
            "Construct two networks trained on identical corpora whose "
            "representations have bounded global CKA yet exhibit nonzero "
            "holonomy or high sectional curvature inside a neighborhood of "
            "radius r, causing k=64 orthogonal Procrustes to collapse on "
            "unseen probes despite N_k >= 128 calibration anchors."
        ),
    },
    {
        "id": "A2",
        "bridge": "Bridge 1: Non-Commuting Multi-Model Gauge Holonomy",
        "hidden_assumption": (
            "Pairwise local transition maps Q_{A->B} in O(k) compose "
            "approximately transitively across a cycle A -> B -> C -> A."
        ),
        "how_to_kill": (
            "Measure ||Q_{C->A} Q_{B->C} Q_{A->B} - I_k||_F across three "
            "independent model families. If cycle holonomy grows O(1) "
            "independent of k and N_k, pairwise charts do not glue into a "
            "flat global bundle."
        ),
    },
    {
        "id": "A3",
        "bridge": "Bridge 2: Stone Minimax Partition Leaf Floor n_0",
        "hidden_assumption": (
            "The minimum leaf support n_0 separating signal from permutation "
            "noise in recursive PCA bisection depends only weakly on language "
            "family and shifts by ~1 bit between 0.75B-4.2B (n_0=12.5) and "
            "7.6B-8.2B (n_0=25.0) models."
        ),
        "how_to_kill": (
            "Derive n_0 analytically as a function of intrinsic dimension "
            "d_int, ambient width D, and spectral decay exponent alpha, "
            "and exhibit a family where n_0 diverges with D or violates "
            "d*(N) = floor(log2(N / n_0))."
        ),
    },
    {
        "id": "A4",
        "bridge": "Bridge 2: Sliding-Window Radon-Nikodym Exposure",
        "hidden_assumption": (
            "Query arrival across causal positions within a sliding window W "
            "is approximately uniform over valid positions, making min(W, L-j) "
            "the dominant exposure bias in cumulative attention score D_j."
        ),
        "how_to_kill": (
            "Show a realistic attention-decay kernel K(t - j) with rapid "
            "recency decay (half-life << W) where dividing by min(W, L-j) "
            "over-weights early keys and underperforms exact kernel-integrated "
            "exposure sum_{t=j}^{min(L-1, j+W-1)} K(t - j)."
        ),
    },
    {
        "id": "A5",
        "bridge": "Bridge 3: Radial Shell and Simplex Norm Conservation",
        "hidden_assumption": (
            "Convex simplex weighting (sum_{k=1}^K w_k <= 1, w_k >= 0) keeps "
            "superposed low-rank tangent perturbations inside the LayerNorm / "
            "RMSNorm linear stability tube."
        ),
        "how_to_kill": (
            "Construct K near-orthogonal rank-r perturbations whose convex "
            "combination sum_k w_k Delta_k crosses a non-convex SwiGLU / GeLU "
            "activation boundary and degrades held-out NLL worse than base "
            "even when sum_k w_k = 1."
        ),
    },
    {
        "id": "A6",
        "bridge": "Bridge 4: Gomory / Affine Cutting-Plane Rank Deficit",
        "hidden_assumption": (
            "Exact external invariants (Verified Ledger / disk n-grams) "
            "eliminate d_inv affine degrees of freedom independently of the "
            "R subsequent orthogonal nogood cuts."
        ),
        "how_to_kill": (
            "Exhibit a non-convex or combinatorial constraint system where "
            "external invariants sit in the same quotient subspace as the "
            "verifier cuts (rank overlap), or where nonlinear constraints "
            "cannot be represented by half-space cuts without exponential blowup."
        ),
    },
    {
        "id": "A7",
        "bridge": "Bridge 5: Von Neumann Rejection and Meredith Wall-Clock",
        "hidden_assumption": (
            "Zero-GPU empirical Markov drafting over the engine's emitted "
            "stream achieves low enough TV(p, q) and zero draft latency to "
            "beat naked KV decoding on real workloads."
        ),
        "how_to_kill": (
            "Evaluate on high-entropy streams (cryptographic hashes, random "
            "base64, novel math derivations) where empirical n-gram match "
            "rate alpha -> 0, proving that gamma > 0 strictly degrades "
            "wall-clock speed unless gated by an online entropy switch."
        ),
    },
    {
        "id": "A8",
        "bridge": "Bridge 5: Wald Critical-Set Mixed Precision",
        "hidden_assumption": (
            "Keeping only the sharp ends (boundary/frontend heads, norm "
            "shells, gauge frames, and external invariants) in high precision "
            "lets the ambiguous middle bulk layers be arbitrarily quantized "
            "down to low bitwidths before hitting the dense accuracy knee."
        ),
        "how_to_kill": (
            "Already partially falsified on live silicon: in Atlas Ears V3, "
            "FP32 boundary heads eliminated 80/80 CTC hallucinations (0/80) "
            "and raised abstain from 68/80 to 74/80, leaving 6/80 misses "
            "inside the BF16 trunk itself. Identify the exact trunk layers "
            "belonging to the Wald critical set."
        ),
    },
    {
        "id": "A9",
        "bridge": "Composite: Sparse-to-Dense, MoE/Attention, and Looping Knee",
        "hidden_assumption": (
            "Local-tangent O(k) transitions across heterogeneous frozen "
            "families (dense, MoE, Gated DeltaNet, sliding/full attention, "
            "and looped blocks) let a small lab compose existing open weights "
            "up to an effective dense knee before paying from-scratch pretraining cost."
        ),
        "how_to_kill": (
            "Show that crossing the sparse-to-dense knee across mixed "
            "attention/recurrence families (linear/DeltaNet vs sparse vs full "
            "attention, or looped-depth blocks) introduces irreducible "
            "interface distortion that no O(k) gauge transition + simplex "
            "router can bound, forcing true from-scratch training earlier."
        ),
    },
]


def procrustes_orthogonal_2d(
    src_pts: Sequence[Tuple[float, float]],
    dst_pts: Sequence[Tuple[float, float]],
) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], float]:
    """Solve exact 2D orthogonal Procrustes min_{Q in O(2)} ||X Q - Y||_F.

    Uses the closed-form polar decomposition of M = X^T Y (Schonemann 1966)
    without third-party linear algebra libraries, checking both det(Q) = +1
    (SO(2) rotation) and det(Q) = -1 (O(2) reflection) and returning the
    globally optimal Q in O(2) together with its Frobenius residual.
    """
    if len(src_pts) != len(dst_pts) or not src_pts:
        raise ValueError("src_pts and dst_pts must be non-empty equal length")
    m00 = sum(x[0] * y[0] for x, y in zip(src_pts, dst_pts))
    m01 = sum(x[0] * y[1] for x, y in zip(src_pts, dst_pts))
    m10 = sum(x[1] * y[0] for x, y in zip(src_pts, dst_pts))
    m11 = sum(x[1] * y[1] for x, y in zip(src_pts, dst_pts))

    # Best proper rotation in SO(2): maximize (m00 + m11) cos t + (m01 - m10) sin t
    theta_rot = math.atan2(m01 - m10, m00 + m11)
    c_r, s_r = math.cos(theta_rot), math.sin(theta_rot)
    q_rot = ((c_r, s_r), (-s_r, c_r))

    # Best improper reflection in O(2)\SO(2): maximize (m00 - m11) cos t + (m01 + m10) sin t
    theta_ref = math.atan2(m01 + m10, m00 - m11)
    c_f, s_f = math.cos(theta_ref), math.sin(theta_ref)
    q_ref = ((c_f, s_f), (s_f, -c_f))

    def _frob_sq(q: Tuple[Tuple[float, float], Tuple[float, float]]) -> float:
        err = 0.0
        for (x0, x1), (y0, y1) in zip(src_pts, dst_pts):
            p0 = x0 * q[0][0] + x1 * q[1][0]
            p1 = x0 * q[0][1] + x1 * q[1][1]
            err += (p0 - y0) ** 2 + (p1 - y1) ** 2
        return err

    e_rot = _frob_sq(q_rot)
    e_ref = _frob_sq(q_ref)
    if e_rot <= e_ref:
        return q_rot, math.sqrt(max(0.0, e_rot))
    return q_ref, math.sqrt(max(0.0, e_ref))


def stone_partition_horizon(n_samples: int, n_fuzz_floor: float) -> Dict[str, float]:
    """Compute Stone nonparametric binary partition depth d*(N) and gap ratio.

    For N samples partitioned into 2^d balanced leaves with minimum signal
    leaf floor n_0 = n_fuzz_floor:
        d*(N) = floor(log2(N / n_0)),  variance_proxy(d) = 2^d / N.
    """
    if n_samples <= 0 or n_fuzz_floor <= 0.0:
        raise ValueError("n_samples and n_fuzz_floor must be positive")
    ratio = n_samples / n_fuzz_floor
    d_cont = math.log2(ratio) if ratio >= 1.0 else 0.0
    d_star = max(0, int(math.floor(d_cont)))
    var_at_dstar = (2 ** d_star) / float(n_samples)
    var_at_dstar_plus2 = (2 ** (d_star + 2)) / float(n_samples)
    return {
        "n_samples": float(n_samples),
        "n_fuzz_floor": float(n_fuzz_floor),
        "d_continuous": round(d_cont, 6),
        "d_star": float(d_star),
        "variance_proxy_d_star": round(var_at_dstar, 6),
        "variance_proxy_d_star_plus2": round(var_at_dstar_plus2, 6),
    }


def sliding_window_exposure_bias(seq_len: int, window_w: int, pos_j: int) -> Dict[str, float]:
    """Compute exact vs naive sliding-window KV exposure denominator at key j.

    Under causal sliding-window attention of width W on a prefix of length L,
    key position j in [0, L-1] is observable by exactly min(W, L - j) future
    queries. Dividing cumulative attention D_j by naive (L - j) under-scores
    early keys (j < L - W) by the exact multiplicative factor min(W, L-j)/(L-j).
    """
    if seq_len <= 0 or window_w <= 0:
        raise ValueError("seq_len and window_w must be positive")
    if not (0 <= pos_j < seq_len):
        raise ValueError("pos_j must lie in [0, seq_len - 1]")
    naive_denom = float(seq_len - pos_j)
    exact_denom = float(min(window_w, seq_len - pos_j))
    return {
        "pos_j": float(pos_j),
        "naive_denom": naive_denom,
        "exact_denom": exact_denom,
        "naive_over_exact_distortion": round(naive_denom / exact_denom, 6),
        "early_suppression_factor": round(exact_denom / naive_denom, 6),
    }


def welch_coherence_floor(n_vectors: int, ambient_dim: int) -> float:
    """Return Welch (1974) lower bound on max coherence of K unit vectors in R^d."""
    if n_vectors <= 1 or ambient_dim <= 0:
        raise ValueError("n_vectors must be > 1 and ambient_dim > 0")
    if n_vectors <= ambient_dim:
        return 0.0
    num = float(n_vectors - ambient_dim)
    den = float(ambient_dim * (n_vectors - 1))
    return math.sqrt(num / den)


def unnormalized_orthogonal_norm_growth(k_adapters: int, single_norm: float) -> float:
    """Return Euclidean norm of K mutually orthogonal adapters summed without scaling."""
    if k_adapters < 0 or single_norm < 0.0:
        raise ValueError("k_adapters and single_norm must be non-negative")
    return math.sqrt(float(k_adapters)) * single_norm


def simplex_superposition_norm_bound(
    weights: Sequence[float],
    single_norms: Sequence[float],
) -> float:
    """Verify convex simplex weights (w_k >= 0, sum w_k <= 1) and bound ||sum w_k d_k||."""
    if len(weights) != len(single_norms) or not weights:
        raise ValueError("weights and single_norms must be non-empty equal length")
    if any(w < -1e-12 for w in weights):
        raise ValueError("simplex weights must be non-negative")
    w_sum = sum(weights)
    if w_sum > 1.0 + 1e-12:
        raise ValueError(f"simplex violation: sum(weights)={w_sum:.6f} > 1.0")
    if any(n < 0.0 for n in single_norms):
        raise ValueError("norms must be non-negative")
    # Triangle inequality upper bound; always <= max(single_norms).
    return sum(w * n for w, n in zip(weights, single_norms))


def cutting_plane_rank_deficit(
    d_ambient: int,
    d_invariant_stripped: int,
    n_orthogonal_cuts: int,
) -> Dict[str, object]:
    """Compute exact residual affine dimension after invariant strip and R cuts."""
    if min(d_ambient, d_invariant_stripped, n_orthogonal_cuts) < 0:
        raise ValueError("dimensions and cut counts must be non-negative")
    d_after_strip = max(0, d_ambient - d_invariant_stripped)
    d_residual = max(0, d_after_strip - n_orthogonal_cuts)
    return {
        "d_ambient": d_ambient,
        "d_invariant_stripped": d_invariant_stripped,
        "n_orthogonal_cuts": n_orthogonal_cuts,
        "d_after_strip": d_after_strip,
        "d_residual": d_residual,
        "exact_point_collapse": d_residual == 0,
        "belnap_state": "[10]" if d_residual == 0 else "[00]",
    }


def exact_rational_rank(rows: Sequence[Sequence[int]]) -> int:
    """Compute exact matrix rank over Q via Fraction Gaussian elimination."""
    if not rows:
        return 0
    n_cols = len(rows[0])
    mat = [[Fraction(x) for x in r] for r in rows]
    rank = 0
    for col in range(n_cols):
        pivot = None
        for r in range(rank, len(mat)):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        piv_val = mat[rank][col]
        mat[rank] = [v / piv_val for v in mat[rank]]
        for r in range(len(mat)):
            if r != rank and mat[r][col] != 0:
                factor = mat[r][col]
                mat[r] = [mat[r][c] - factor * mat[rank][c] for c in range(n_cols)]
        rank += 1
        if rank == len(mat):
            break
    return rank


def von_neumann_acceptance_rate(
    target_p: Sequence[float],
    draft_q: Sequence[float],
) -> Dict[str, float]:
    """Compute exact lossless rejection acceptance alpha = sum_x min(p_x, q_x)."""
    if len(target_p) != len(draft_q) or not target_p:
        raise ValueError("target_p and draft_q must be non-empty equal length")
    if abs(sum(target_p) - 1.0) > 1e-6 or abs(sum(draft_q) - 1.0) > 1e-6:
        raise ValueError("distributions must sum to 1.0")
    if any(p < -1e-12 for p in target_p) or any(q < -1e-12 for q in draft_q):
        raise ValueError("probabilities must be non-negative")
    alpha = sum(min(p, q) for p, q in zip(target_p, draft_q))
    tv = 0.5 * sum(abs(p - q) for p, q in zip(target_p, draft_q))
    kl = 0.0
    max_ratio = 0.0
    for p, q in zip(target_p, draft_q):
        if p > 0.0:
            if q <= 0.0:
                kl = float("inf")
                max_ratio = float("inf")
            else:
                if math.isfinite(kl):
                    kl += p * math.log(p / q)
                max_ratio = max(max_ratio, p / q)
    return {
        "acceptance_alpha": round(alpha, 8),
        "total_variation": round(tv, 8),
        "kl_nats": round(kl, 8) if math.isfinite(kl) else kl,
        "envelope_M": round(max_ratio, 8) if math.isfinite(max_ratio) else max_ratio,
    }


def von_neumann_expected_tokens(alpha: float, gamma: int) -> float:
    """Return expected accepted+bonus tokens per target forward for horizon gamma."""
    if not (0.0 <= alpha <= 1.0) or gamma < 0:
        raise ValueError("alpha must be in [0, 1] and gamma >= 0")
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


def meredith_wallclock_ratio(
    alpha: float,
    gamma: int,
    draft_to_target_cost_c: float,
    verify_overhead_factor: float = 1.0,
) -> Dict[str, float]:
    """Compute speculative decoding wall-clock speedup vs naked KV decoding.

    Speedup = E[tokens] / (verify_overhead_factor + gamma * c), where c is
    single-token draft latency divided by target decode latency. For a
    zero-GPU O(1) disk Markov diffuser, c ~ 0; for a small GPU draft model,
    gamma * c can exceed E[tokens] - 1 and cause net slowdown (< 1.0x).
    """
    if draft_to_target_cost_c < 0.0 or verify_overhead_factor <= 0.0:
        raise ValueError("cost ratio must be >= 0 and verify_overhead > 0")
    e_tok = von_neumann_expected_tokens(alpha, gamma)
    rel_time = verify_overhead_factor + float(gamma) * draft_to_target_cost_c
    speedup = e_tok / rel_time
    return {
        "expected_tokens_per_target": round(e_tok, 6),
        "relative_step_cost": round(rel_time, 6),
        "wallclock_speedup_x": round(speedup, 6),
        "beats_naked_target": speedup > 1.0,
    }


def wald_critical_set_ratio(
    fp32_boundary_params: int,
    low_prec_trunk_params: int,
) -> Dict[str, float]:
    """Compute Wald selective-armor parameter and byte budget fractions."""
    if fp32_boundary_params < 0 or low_prec_trunk_params < 0:
        raise ValueError("parameter counts must be non-negative")
    total = fp32_boundary_params + low_prec_trunk_params
    if total == 0:
        raise ValueError("total parameter count must be positive")
    fp32_bytes = fp32_boundary_params * 4 + low_prec_trunk_params * 2
    all_fp32_bytes = total * 4
    return {
        "total_params": float(total),
        "critical_set_param_frac": round(fp32_boundary_params / float(total), 8),
        "mixed_to_fp32_byte_ratio": round(fp32_bytes / float(all_fp32_bytes), 6),
    }
