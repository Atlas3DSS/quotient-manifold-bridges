"""Deterministic offline unit tests for Quotient-Manifold Bridges."""

from __future__ import annotations

import ast
import contextlib
import io
import json
import math
import pathlib
import re
import unittest

from quotient_manifold_bridges import (
    ATTACK_SURFACE,
    cutting_plane_rank_deficit,
    enforce_active_intervention_policy,
    exact_rational_rank,
    meredith_wallclock_ratio,
    procrustes_orthogonal_2d,
    simplex_superposition_norm_bound,
    sliding_window_exposure_bias,
    stone_partition_horizon,
    unnormalized_orthogonal_norm_growth,
    von_neumann_acceptance_rate,
    von_neumann_expected_tokens,
    wald_critical_set_ratio,
    welch_coherence_floor,
)
from quotient_manifold_bridges.audit import load_evidence_summary
from quotient_manifold_bridges.cli import main as cli_main

ROOT = pathlib.Path(__file__).resolve().parent.parent
EVIDENCE = ROOT / "evidence"


class TestFiveClassicalBridges(unittest.TestCase):
    """Verify exact closed-form bounds and synthetic failure walls."""

    def test_bridge1_procrustes_exact_recovery_and_nonisometry_break(self) -> None:
        """Verify O(2) Procrustes recovers exact isometry and detects distortion."""
        theta = 0.73
        c, s = math.cos(theta), math.sin(theta)
        src = [(1.0, 0.0), (0.0, 1.0), (2.0, -1.0), (-1.5, 0.5)]
        dst_iso = [(x * c - y * s, x * s + y * c) for x, y in src]
        q_iso, err_iso = procrustes_orthogonal_2d(src, dst_iso)
        self.assertLess(err_iso, 1e-12)
        # Orthonormality Q^T Q = I_2
        g00 = q_iso[0][0] ** 2 + q_iso[1][0] ** 2
        g01 = q_iso[0][0] * q_iso[0][1] + q_iso[1][0] * q_iso[1][1]
        self.assertAlmostEqual(g00, 1.0, places=10)
        self.assertAlmostEqual(g01, 0.0, places=10)

        # Nonlinear shear breaks global isometry with strictly positive residual
        dst_warped = [(x * x, y) for x, y in src]
        _, err_warped = procrustes_orthogonal_2d(src, dst_warped)
        self.assertGreater(err_warped, 1.0)

    def test_bridge2_stone_partition_and_sliding_window_radon_nikodym(self) -> None:
        """Verify 1-bit scale shift in d*(N) and exact 3.0x early bias at j=0."""
        small = stone_partition_horizon(200, 12.5)
        large = stone_partition_horizon(200, 25.0)
        self.assertEqual(small["d_star"], 4.0)
        self.assertEqual(large["d_star"], 3.0)
        self.assertAlmostEqual(
            small["variance_proxy_d_star_plus2"],
            4.0 * small["variance_proxy_d_star"],
            places=6,
        )

        # Gemma-4-E4B regime: L=1536, W=512 -> j=0 has 3.0x naive suppression
        b0 = sliding_window_exposure_bias(1536, 512, 0)
        self.assertAlmostEqual(b0["naive_over_exact_distortion"], 3.0, places=6)
        self.assertAlmostEqual(b0["early_suppression_factor"], 1.0 / 3.0, places=6)
        # Inside final window (j >= L - W), naive and exact coincide
        b_late = sliding_window_exposure_bias(1536, 512, 1200)
        self.assertAlmostEqual(b_late["naive_over_exact_distortion"], 1.0, places=6)

    def test_bridge3_welch_floor_and_simplex_conservation(self) -> None:
        """Verify Welch bound, sqrt(K) growth, and simplex norm rejection."""
        w = welch_coherence_floor(12, 4)
        self.assertAlmostEqual(w, math.sqrt(8.0 / 44.0), places=10)
        self.assertEqual(welch_coherence_floor(4, 12), 0.0)

        # Unnormalized sum of 12 orthogonal unit vectors grows to sqrt(12)
        self.assertAlmostEqual(
            unnormalized_orthogonal_norm_growth(12, 1.0),
            math.sqrt(12.0),
            places=10,
        )
        # Simplex routing holds norm <= max single norm regardless of K
        bound = simplex_superposition_norm_bound([1.0 / 12.0] * 12, [1.0] * 12)
        self.assertAlmostEqual(bound, 1.0, places=10)
        with self.assertRaises(ValueError):
            simplex_superposition_norm_bound([0.6, 0.6], [1.0, 1.0])

    def test_bridge4_cutting_plane_rank_deficit_and_rational_rank(self) -> None:
        """Verify exact affine collapse boundary d_amb - d_inv <= R."""
        ok = cutting_plane_rank_deficit(9, 4, 5)
        self.assertTrue(ok["exact_point_collapse"])
        self.assertEqual(ok["belnap_state"], "[10]")

        under = cutting_plane_rank_deficit(10, 4, 5)
        self.assertFalse(under["exact_point_collapse"])
        self.assertEqual(under["d_residual"], 1)
        self.assertEqual(under["belnap_state"], "[00]")

        # Dependent row collapses rank over Q
        self.assertEqual(exact_rational_rank([[1, 2, 3], [2, 4, 6], [0, 1, 1]]), 2)
        self.assertEqual(exact_rational_rank([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), 3)

    def test_bridge5_von_neumann_meredith_and_wald_critical_set(self) -> None:
        """Verify exact alpha = 1 - TV(p,q), Meredith speedup, and Wald budget."""
        p = [0.7, 0.2, 0.1]
        q = [0.5, 0.3, 0.2]
        stats = von_neumann_acceptance_rate(p, q)
        self.assertAlmostEqual(stats["acceptance_alpha"], 0.8, places=8)
        self.assertAlmostEqual(
            stats["acceptance_alpha"] + stats["total_variation"], 1.0, places=8
        )
        e4 = von_neumann_expected_tokens(0.8, 4)
        self.assertAlmostEqual(e4, (1.0 - 0.8 ** 5) / 0.2, places=8)

        # Zero-GPU diffuser beats naked decoding; heavy GPU drafter slows down
        fast = meredith_wallclock_ratio(0.6528, 4, 0.0, 1.0)
        slow = meredith_wallclock_ratio(0.4517, 4, 0.50, 1.0)
        self.assertTrue(fast["beats_naked_target"])
        self.assertFalse(slow["beats_naked_target"])

        # Atlas Ears V3 Wald ratio: 124,641 FP32 boundary / 44,889,216 BF16 trunk
        wald = wald_critical_set_ratio(124641, 44889216)
        self.assertLess(wald["critical_set_param_frac"], 0.003)
        self.assertAlmostEqual(wald["mixed_to_fp32_byte_ratio"], 0.501384, places=5)


class TestBundledLiveSiliconVaultsAndHygiene(unittest.TestCase):
    """Verify bundled 19 live-silicon JSON vaults, CLI, attack surface, and hygiene."""

    def test_all_13_study_bundles_present_and_key_numbers_match(self) -> None:
        """Confirm all 13 preregistrations and 13 study bundles (23 arm runs) match."""
        prereg_files = sorted(EVIDENCE.glob("PREREG_*.json"))
        result_files = [
            p for p in sorted(EVIDENCE.glob("*.json")) if not p.name.startswith("PREREG_")
        ]
        self.assertEqual(len(prereg_files), 13)
        self.assertEqual(len(result_files), 13)
        summary = load_evidence_summary(EVIDENCE)
        self.assertFalse(summary["certifies_zero_unknowns"])

        lt = summary["vaults"]["local_tangent_teleport"]
        self.assertEqual(lt["k64_core_int4_kb"], 2.125)
        self.assertAlmostEqual(lt["k64_mean_12pair_acc"], 0.9792, places=4)
        self.assertEqual(lt["k64_max_int4_drop"], 0)

        cb = summary["vaults"]["global_collar_falsification"]
        self.assertEqual(cb["n_pass"], 0)
        self.assertEqual(cb["n_total"], 4)

        sw = summary["vaults"]["sliding_window_kv_minw"]
        self.assertEqual(sw["n_pass"], 3)
        self.assertEqual(sw["n_total"], 3)
        self.assertAlmostEqual(sw["skew_error_reduction_pct"], 72.37, places=2)
        self.assertAlmostEqual(sw["mean_nll_gain_over_naive"], 0.14471, places=5)

        w5 = summary["vaults"]["welch_simplex_cliff"]
        self.assertEqual(w5["qwen35_4b"]["raw_sum_cliff_K"], 2)
        self.assertEqual(w5["llama3_3b"]["raw_sum_cliff_K"], 3)

        ea = summary["vaults"]["wald_mixed_prec_ears_v3"]
        self.assertEqual(ea["nonempty_ctc"], 0)
        self.assertEqual(ea["nonspeech_abstain"], 74)

        # Verify 6-model universality bundle invariants
        ms_bundle = json.loads(
            (EVIDENCE / "pvft_multiscale_13lang_fuzz_universality_01_results.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(len(ms_bundle["arms"]), 6)
        small_nfuzz, large_nfuzz = set(), set()
        for d in ms_bundle["arms"].values():
            self.assertEqual(d["arm_gates"]["U1_single_cell_scaling_law"], "PASS")
            self.assertEqual(d["arm_gates"]["U2_language_13_invariance"], "PASS")
            rows = d["l4_global_52k"]["rows"]
            peak_d = max(rows[1:], key=lambda r: r["marginal_gain"])["depth"]
            self.assertEqual(peak_d, 4)
            if d["n_params"] < 5_000_000_000:
                small_nfuzz.add(d["l1_summary"]["median_n_fuzz_leaf"])
            else:
                large_nfuzz.add(d["l1_summary"]["median_n_fuzz_leaf"])
        self.assertEqual(small_nfuzz, {12.5})
        self.assertEqual(large_nfuzz, {25.0})

        # Verify 4 Attack-Surface Closure Wave study bundles
        self.assertEqual(summary["vaults"]["gauge_holonomy_a1_a2"]["verdicts"]["GH2_cycle_holonomy_flat_vs_curved"], "PASS")
        self.assertEqual(summary["vaults"]["meredith_paired_entropy_a7"]["verdicts"]["ME3_online_entropy_gate_prevents_high_entropy_slowdown"], "PASS")
        sa = summary["vaults"]["swkv_decay_a4_simplex_a5_a9"]
        self.assertLess(sa["tau_32_nll"], sa["uniform_minW_nll"])
        self.assertEqual(sa["g4_q4_k128_int4_wins"], 9)
        self.assertEqual(sa["q4_g4_k128_int4_wins"], 9)

    def test_attack_surface_and_cli(self) -> None:
        """Confirm 9 attack vectors exist and CLI subcommands exit cleanly."""
        self.assertEqual(len(ATTACK_SURFACE), 9)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["verify-bridges"]), 0)
            self.assertEqual(cli_main(["attack-surface"]), 0)

    def test_active_intervention_policy_and_quarantine(self) -> None:
        """Confirm <=4B Toggle-OFF=0.0 fail-closed guard and 7.6B archive tag."""
        ok = enforce_active_intervention_policy(
            params_b=4.0, toggle_off_max_abs_diff=0.0
        )
        self.assertTrue(ok["allowed"])
        self.assertFalse(ok["certifies_zero_unknowns"])
        with self.assertRaises(ValueError):
            enforce_active_intervention_policy(
                params_b=7.6, toggle_off_max_abs_diff=0.0
            )
        with self.assertRaises(ValueError):
            enforce_active_intervention_policy(
                params_b=3.0, toggle_off_max_abs_diff=None
            )
        with self.assertRaises(ValueError):
            enforce_active_intervention_policy(
                params_b=3.0, toggle_off_max_abs_diff=1e-5
            )
        av = json.loads(
            (EVIDENCE / "pvft_antivulcan_multiarch_01_results.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(
            av["arms"]["qwen25_7b"]["policy_status"],
            "archived_pre_4b_cap_historical_only",
        )
        self.assertFalse(av["arms"]["qwen25_7b"]["active_deployment_claim"])

    def test_strict_public_hygiene_and_pep257(self) -> None:
        """Confirm zero local paths, zero internal slugs, and full docstrings."""
        banned_path = "/home/" + "orwel"
        banned_mnt = "/mnt/" + "nvme"
        banned_re = re.compile(
            "Freak" + "azoid|\\bVi" + "k\\b|\\bMu" + "rp\\b|#8[0-9]{3}",
            re.I,
        )
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                continue
            if p.suffix in {".py", ".md", ".tex", ".json", ".toml", ".txt"}:
                txt = p.read_text(encoding="utf-8")
                self.assertNotIn(banned_path, txt, msg=str(p))
                self.assertNotIn(banned_mnt, txt, msg=str(p))
                self.assertIsNone(banned_re.search(txt), msg=str(p))
            if p.suffix == ".py":
                tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                self.assertIsNotNone(ast.get_docstring(tree), msg=str(p))
                for node in ast.walk(tree):
                    if isinstance(
                        node,
                        (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                    ):
                        if not node.name.startswith("_"):
                            self.assertIsNotNone(
                                ast.get_docstring(node),
                                msg=f"{p}:{node.lineno}:{node.name}",
                            )


if __name__ == "__main__":
    unittest.main()
