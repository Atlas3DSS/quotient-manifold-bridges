"""Offline CLI for verifying Quotient-Manifold Bridges and evidence vaults."""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import List, Optional

from .audit import load_evidence_summary, verify_sha256sums
from .bridges import (
    ATTACK_SURFACE,
    cutting_plane_rank_deficit,
    meredith_wallclock_ratio,
    sliding_window_exposure_bias,
    stone_partition_horizon,
    welch_coherence_floor,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def main(argv: Optional[List[str]] = None) -> int:
    """Run offline mathematical bridge checks, evidence audits, or attack list."""
    parser = argparse.ArgumentParser(
        prog="quotient-manifold-bridges",
        description="Offline verifier for Quotient-Manifold Bridges sub-thesis.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-bridges", help="Evaluate all 5 closed-form bridges")
    sub.add_parser("audit-evidence", help="Audit bundled JSON vaults and SHA-256")
    sub.add_parser("attack-surface", help="Print the 8 explicit counterexample targets")
    args = parser.parse_args(argv)

    if args.cmd == "verify-bridges":
        out = {
            "bridge2_stone_52k_small": stone_partition_horizon(200, 12.5),
            "bridge2_stone_52k_large": stone_partition_horizon(200, 25.0),
            "bridge2_swkv_pos0": sliding_window_exposure_bias(1536, 512, 0),
            "bridge3_welch_12_in_4": round(welch_coherence_floor(12, 4), 6),
            "bridge4_r5_strip4_d9": cutting_plane_rank_deficit(9, 4, 5),
            "bridge4_r5_strip4_d10": cutting_plane_rank_deficit(10, 4, 5),
            "bridge5_meredith_zero_gpu": meredith_wallclock_ratio(0.6528, 4, 0.0, 1.333),
            "bridge5_gpu_draft_overhead": meredith_wallclock_ratio(0.452, 4, 0.45, 1.0),
            "certifies_zero_unknowns": False,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "audit-evidence":
        sums = verify_sha256sums(REPO_ROOT)
        ev = load_evidence_summary(REPO_ROOT / "evidence")
        print(json.dumps({"sha256_audit": sums, "evidence": ev}, indent=2))
        return 0 if sums["passed"] else 1

    if args.cmd == "attack-surface":
        print(json.dumps({"attack_surface": ATTACK_SURFACE}, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
