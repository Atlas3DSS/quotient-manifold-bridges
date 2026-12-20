"""Offline cryptographic and numerical audit for bundled live-silicon vaults."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict, List


def sha256_file(path: pathlib.Path) -> str:
    """Return hex SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256sums(repo_root: pathlib.Path) -> Dict[str, Any]:
    """Verify every line of SHA256SUMS.txt against files on disk."""
    sums_path = repo_root / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise FileNotFoundError(f"missing {sums_path}")
    checked = 0
    mismatches: List[str] = []
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        digest, rel_path = line.split("  ", 1)
        target = repo_root / rel_path
        if not target.exists():
            mismatches.append(f"missing:{rel_path}")
            continue
        actual = sha256_file(target)
        if actual != digest:
            mismatches.append(f"mismatch:{rel_path}")
        checked += 1
    return {
        "checked_files": checked,
        "mismatches": mismatches,
        "passed": checked > 0 and not mismatches,
        "certifies_zero_unknowns": False,
    }


def load_evidence_summary(evidence_dir: pathlib.Path) -> Dict[str, Any]:
    """Load and summarize key measured metrics across all bundled vaults."""
    summary: Dict[str, Any] = {"certifies_zero_unknowns": False, "vaults": {}}

    lt_path = evidence_dir / "pvft_local_tangent_bullion_teleport_01_results.json"
    if lt_path.exists():
        lt = json.loads(lt_path.read_text(encoding="utf-8"))
        k64 = lt["by_k"]["64"]
        summary["vaults"]["local_tangent_teleport"] = {
            "k64_core_int4_kb": k64["core_int4_kb"],
            "k64_mean_12pair_acc": k64["mean_12pair_int4_author_acc"],
            "k64_max_int4_drop": k64["max_int4_author_drop"],
            "n_pass": lt["n_pass"],
            "n_total": lt["n_total"],
        }

    collar_path = evidence_dir / "pvft_cross_family_collar_molt_bolt_01_results.json"
    if collar_path.exists():
        cb = json.loads(collar_path.read_text(encoding="utf-8"))
        summary["vaults"]["global_collar_falsification"] = {
            "n_pass": cb["n_pass"],
            "n_total": cb["n_total"],
            "verdicts": cb["verdicts"],
        }

    swkv_path = evidence_dir / "pvft_sliding_window_kv_minw_fix_01_results.json"
    if swkv_path.exists():
        sw = json.loads(swkv_path.read_text(encoding="utf-8"))
        summary["vaults"]["sliding_window_kv_minw"] = {
            "n_pass": sw["n_pass"],
            "n_total": sw["n_total"],
            "skew_error_reduction_pct": sw["summary"]["skew_error_reduction_pct"],
            "mean_nll_gain_over_naive": sw["summary"]["mean_nll_gain_over_naive"],
            "doc_wins": sw["summary"]["doc_wins_corr_over_naive"],
        }

    w5_path = evidence_dir / "pvft_five_classical_walls_knee_trace_01_results.json"
    if w5_path.exists():
        fw = json.loads(w5_path.read_text(encoding="utf-8"))
        w5 = fw["walls"]["wall5"]
        summary["vaults"]["welch_simplex_cliff"] = {
            mk: {
                "flea_erank": mv["flea_erank"],
                "max_coherence": mv["max_pairwise_coherence"],
                "raw_sum_cliff_K": mv["raw_sum_cliff_K_worse_than_base"],
            }
            for mk, mv in w5["models"].items()
        }

    meredith_path = evidence_dir / "pvft_meredith_kv_spec_draft_01_results.json"
    if meredith_path.exists():
        md = json.loads(meredith_path.read_text(encoding="utf-8"))
        best_mk = next(
            (r for r in md.get("rows", []) if r.get("mode") == "disk_markov_only" and r.get("gamma") == 4),
            {},
        )
        summary["vaults"]["meredith_kv_spec"] = {
            "naked_tok_per_s": md.get("naked_kv_4b_baseline", {}).get("tok_per_s"),
            "disk_markov_g4_tok_per_s": best_mk.get("tok_per_s"),
            "disk_markov_g4_speedup_x": best_mk.get("speedup_vs_naked_kv_4b_x"),
            "verdicts": md.get("verdicts", {}),
        }

    gut_path = evidence_dir / "pvft_gutenberg_v4_fused_b1_knee_01_results.json"
    if gut_path.exists():
        gv = json.loads(gut_path.read_text(encoding="utf-8"))
        summary["vaults"]["gutenberg_v4_blackwell"] = {
            "flat50k_fw_bpb": gv["arms"]["flat_50k"]["fineweb_bf16_bpb"],
            "flat50k_ood_bpb": gv["arms"]["flat_50k"]["ood_bf16_bpb"],
            "gut16k_fw_bpb": gv["arms"]["gutenberg_v4_16k"]["fineweb_bf16_bpb"],
            "gut16k_ood_bpb": gv["arms"]["gutenberg_v4_16k"]["ood_bf16_bpb"],
            "gut16k_cg_ms_per_tok": gv["arms"]["gutenberg_v4_16k"]["cg_b1_ms_per_tok"],
            "n_pass": gv["n_pass"],
            "n_total": gv["n_total"],
        }

    ears_path = evidence_dir / "pvft_atlas_ears_v3_mixed_prec_01_results.json"
    if ears_path.exists():
        ea = json.loads(ears_path.read_text(encoding="utf-8"))
        summary["vaults"]["wald_mixed_prec_ears_v3"] = {
            "vram_ratio": ea["vram_ratio_ears_over_whisper"],
            "speedup_x": ea["speedup_ears_over_whisper_x"],
            "nonspeech_abstain": ea["nonspeech_80_head_to_head"]["atlas_ears_abstain_count"],
            "nonempty_ctc": ea["nonspeech_80_head_to_head"]["atlas_ears_nonempty_ctc"],
        }

    gh_path = evidence_dir / "pvft_gauge_holonomy_4model_a1_a2_01_results.json"
    if gh_path.exists():
        gh = json.loads(gh_path.read_text(encoding="utf-8"))
        summary["vaults"]["gauge_holonomy_a1_a2"] = {
            "n_pass": gh["n_pass"],
            "n_total": gh["n_total"],
            "verdicts": gh["verdicts"],
        }

    fq_path = evidence_dir / "pvft_fpga_intra_layer_quant_a8_01_results.json"
    if fq_path.exists():
        fq = json.loads(fq_path.read_text(encoding="utf-8"))
        summary["vaults"]["fpga_intra_layer_quant_a8"] = {
            "n_pass": fq["n_pass"],
            "n_total": fq["n_total"],
            "verdicts": fq["verdicts"],
        }

    me_path = evidence_dir / "pvft_meredith_paired_entropy_a7_01_results.json"
    if me_path.exists():
        me = json.loads(me_path.read_text(encoding="utf-8"))
        summary["vaults"]["meredith_paired_entropy_a7"] = {
            "n_pass": me["n_pass"],
            "n_total": me["n_total"],
            "verdicts": me["verdicts"],
        }

    sa_path = evidence_dir / "pvft_swkv_decay_a4_simplex_rank_a5_01_results.json"
    if sa_path.exists():
        sa = json.loads(sa_path.read_text(encoding="utf-8"))
        summary["vaults"]["swkv_decay_a4_simplex_a5_a9"] = {
            "n_pass": sa["n_pass"],
            "n_total": sa["n_total"],
            "tau_32_nll": sa["part_a_swkv_exponential_decay_a4"]["mean_nll_by_arm"]["tau_32"],
            "uniform_minW_nll": sa["part_a_swkv_exponential_decay_a4"]["mean_nll_by_arm"]["uniform_minW_inf"],
            "g4_q4_k128_int4_wins": sa["part_c_gemma4_sliding_to_qwen35_bridge_a9"]["128"]["gemma4_to_qwen35"]["int4_wins"],
            "q4_g4_k128_int4_wins": sa["part_c_gemma4_sliding_to_qwen35_bridge_a9"]["128"]["qwen35_to_gemma4"]["int4_wins"],
            "verdicts": sa["verdicts"],
        }

    return summary
