# Quotient-Manifold Bridges: A Prose-Stripped Mathematical Sub-Thesis

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

**What this is.** Strip every piece of domain storytelling out of our empirical neural-representation experiments and one hidden structural conjecture remains: neural representation manifolds obey **five coupled finite-precision conservation inequalities** (local orthogonal gauge charts, measure-normalized partition floors, radial-shell simplex routing, affine cutting-plane rank collapse, and lossless measure transport with critical-set precision). This repository states that conjecture in bare notation alongside 13 SHA-256-sealed pre-registered live-silicon study bundles (`23` arm runs across 3 independent model labs: Alibaba, Meta, Google) so mathematicians can test whether it is true, partial under tighter hypotheses, or false by counterexample.

**Why it exists.** Finite GPU runs can measure empirical knees and kill broken heuristics, but finite data cannot prove whether a unifying mathematical axiom is a theorem, a disguised special case of classical geometry, or secretly inconsistent off-support. We publish the stripped equations and nine explicit attack vectors (`A1` to `A9`) specifically for hostile mathematical review.

**How you verify or break it.** Clone, run `python3 -B -W error -m unittest discover -s tests -v` and `sha256sum -c SHA256SUMS.txt` offline (zero third-party packages, `< 1 s`), inspect [`paper/MATH_QUOTIENT_MANIFOLD_BRIDGES_SUBTHESIS.tex`](paper/MATH_QUOTIENT_MANIFOLD_BRIDGES_SUBTHESIS.tex), and try to break any of `A1` to `A9`.

**Where our own naive assumptions already fell out on live silicon.**
- Global cross-family linear collars failed `0/4` gates (`cosine ~ 0.22-0.38`, `1.41 MB` Ridge at `83.3%`, blind `lm_head` residual injection `0/12` vs base).
- A constant `d <= 4` partition wall was falsified at `N = 99,493`; true depth follows `d*(N) = floor(log2(N / n_0))`.
- Unnormalized stacking of near-orthogonal rank-2 adapters (`erank = 11.93/12`, `mu = 0.0735`) exploded at `K = 2..3` (`+12.63` nats).
- Raw local SVD charts tore (`28%-63%` eigenvector swaps even at `N_k = 512`) without `O(k)` Procrustes gauge fixing.
- Naive `D_j / (L - j)` sliding-window KV scoring caused a `2.79x` reverse-recency distortion.
- Unilateral adapter specialization on a `0.8B` drafter lowered acceptance against frozen `4B` (`0.625 -> 0.473`, reversed `6/6` by paired Target+Draft Fleas), and Python `0.8B` draft overhead slowed KV decode (`0.42x-0.55x`) while zero-GPU `O(1)` Markov drafting hit `1.24x-1.82x` bit-exact.
- Single-chart `k=64` emotion-word maps dropped `91.0% -> 65.28%` on disjoint abstract words (`A1` curvature), naive `75%`-2-bit intra-layer LLM tiles lost to uniform 3-bit (`A8`), and high-rank `r>=8` unregularized adapters overfit even under `1/K` simplex averaging (`A5`).

**What this is not.** Not a proved theorem, not a worst-case complexity claim, and not certified free of hidden confounds (`certifies_zero_unknowns: false`). Companion to Track 07 of [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis) and tied to [`Atlas3DSS/frm-tools`](https://github.com/Atlas3DSS/frm-tools).

---

## Core Mathematical Conjecture and Five Coupled Bridges

<details open>
<summary><strong>Conjecture 0 (Finite-Precision Quotient Mechanics) and Notation</strong></summary>

Let a frozen neural network $f_m$ induce an empirical representation manifold $\mathcal{M}_m \subset \mathbb{R}^{D_m}$ equipped with a LayerNorm/RMSNorm radial shell $S_m$, a discrete observation measure (sample count $N$ or causal window $W$), and an exact external quotient fiber of discrete invariants of codimension $d_{\mathrm{inv}}$.

**Unifying Conjecture (Falsification Target).** *Low-bit (`1-4` bit) cross-model transport, multi-adapter composition, discrete search collapse, and lossless speculative acceleration are governed not by ambient dimension $D_m$, but by preserving five coupled invariants simultaneously:*

1. **Local Chart Gauge Invariance (Riemann / Schonemann 1966):** Global maps $\mathcal{M}_A \to \mathcal{M}_B$ fail non-isometrically, but inside a local tangent chart $T_p \mathcal{M}$ of rank $k$ calibrated above the sample-tearing knee $N_k^*$, transition maps factor through the orthogonal gauge group $Q^* = \arg\min_{Q \in O(k)} \|U_A Q - U_B\|_F$.
2. **Measure-Normalized Capacity (Stone 1982 / Radon-Nikodym):** Recursive binary partitions of depth $d$ over $N$ samples equilibrate at $d^*(N) = \lfloor \log_2(N / n_0) \rfloor$ with overfit gap $\propto 2^d / N$; sliding-window attention scores $D_j$ obey exact exposure normalization $\tilde{s}_j = D_j / \min(W, L - j)$ rather than unclipped $L - j$.
3. **Radial Shell & Simplex Conservation (Welch 1974 + Norm Tube):** Even when $K$ tangent updates approach the Welch near-orthogonality floor, unnormalized addition $\sum_{k=1}^K \Delta_k$ exits the radial shell at $K_{\mathrm{cliff}} \approx 2\text{-}3$ ($\|\sum \Delta_k\| \propto \sqrt{K}$); stability requires convex simplex routing $w \in \Delta^{K-1}$ ($\sum_{k=1}^K w_k \le 1, w_k \ge 0$).
4. **Quotient Cutting-Plane Rank Deficit (Gomory 1958 / Stallman-Sussman 1977 / Belnap 1977):** Exact external invariants strip $d_{\mathrm{inv}}$ affine degrees of freedom prior to search; $R$ linearly independent nogood cuts collapse the residual feasible set to a point iff $d_{\mathrm{res}} = \max(0, d_{\mathrm{amb}} - d_{\mathrm{inv}} - R) = 0$, emitting Belnap `[00]` (abstain) whenever $d_{\mathrm{res}} > 0$.
5. **Lossless Rejection Transport & Critical-Set Precision (Von Neumann 1951 / Wald 1943 / Meredith 1935):** A proposal $q$ verified against $p$ accepts at exact rate $\alpha = \sum_x \min(p_x, q_x) = 1 - \mathrm{TV}(p, q)$ with wall-clock speedup $\frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\eta + \gamma c)}$ ($c = \tau_{\mathrm{draft}}/\tau_{\mathrm{tgt}}$); precision bits (FP32 vs BF16/INT4) protect stability iff concentrated on the Wald critical set (boundaries, gauge frames, and denominators) rather than the bulk interior.

</details>

<details open>
<summary><strong>Measured Live-Silicon Evidence Across All Five Bridges (13 Pre-Registered Study Bundles / 23 Runs)</strong></summary>

### Bridge 1: Local-Tangent `O(k)` Procrustes vs Global Linear Collar & Chart Tearing

| Study / Measurement | Setup | Measured Result | Verdict |
|---|---|---|---|
| **Global Collar Kill** ([vault](evidence/pvft_cross_family_collar_molt_bolt_01_results.json), `att-cd293667`) | Wikipedia Ridge `Qwen2.5-7B / Qwen3.5-4B / Llama-3-3B / Qwen3.5-0.8B` | Global cosine capped `0.22-0.38`; `r=128` (`357 KB`) `66.7%`, `r=512` (`1.41 MB`) `83.3%`; blind `15%` residual `lm_head` add beat base `0/12` | `0/4` (`FLOP`) |
| **Wall 1 Non-Isometry Knee** ([vault](evidence/pvft_five_classical_walls_knee_trace_01_results.json), `att-9c11ce1f`) | `Qwen3.5-4B -> Llama-3-3B` local tangent vs global linear & MLP | Global linear `r=128` (`357 KB`): `cos=0.2244`, `top10=61.81%`; `k=32` local tangent (`0.562 KB` core): `cos=0.8049` (Ridge `0.8567`), `top10=80.77%`; `k=128` (`8.25 KB`): `top10=89.35%`; `365 KB` INT4 MLP global `cos=0.5085` (`+126%`) | Knee isolated |
| **Local-Tangent Zero-Shot Teleport** ([vault](evidence/pvft_local_tangent_bullion_teleport_01_results.json), `att-6ff712f3`) | Calibrated on 15 disjoint authors; zero-shot on 12 unseen global authors across all 12 directed pairs among 4 models (3 families) | `k=32` (`0.562 KB` INT4): `93.06%`; **`k=64` (`2.125 KB` INT4): `97.92%` (`141/144`, `12/12` both `q4<->l3`, `max_int4_drop=0`)** = `665x` smaller & `+14.6 pp` over `1.41 MB` global collar; `k=128` (`8.25 KB`): `97.92%`, `drop=0` | `2/3 PASS` (`LT3` drop=2 at `k=16`) |
| **Wall 2 Chart Tearing Knee** ([vault](evidence/pvft_five_classical_walls_knee_trace_01_results.json), `att-9c11ce1f`) | Bootstrap `N_k in {16..512}` rank-4 tangent bases on `Qwen3.5-4B` | Stability knee at **`N_k* = 128`** (`p_cos`: `0.2351 -> 0.5219 -> 0.7007 -> 0.8763` at `512`); raw eigenvector index swaps stay `0.6250` at `128` and `0.2812` at `512` (gauge fixing mandatory) | `PASS` |
| **A2 Cycle Holonomy & A1 OOD Curvature** ([vault](evidence/pvft_gauge_holonomy_4model_a1_a2_01_results.json), `att-6f531e65`) | 4 models / 3 families (`Qwen3.5-0.8B/4B`, `Llama-3-3B`, `Qwen2.5-7B`); `A->Hub->C` composition + emotion->abstract OOD | **`GH2` (`A2` `O(M)` Hub) PASS:** `A->Hub->C` retains **`97.1%`** at `k=64` (`2.125 KB`, `H3=0.480`, `all12=91.0%`) and **`100.0%`** at `k=128` (`8.25 KB`, `H3=0.591`, `all12=95.8%`) of direct `O(M^2)` accuracy. **`GH3` (`A1`) FLOP:** emotion->abstract OOD drops `91.0% -> 65.28%`, proving multi-chart atlases are required | `1/3 PASS` (`GH2` PASS) |
| **A9 Sliding-Window `<->` GatedDeltaNet** ([vault](evidence/pvft_swkv_decay_a4_simplex_rank_a5_01_results.json), `att-12640f87`) | Blackwell `Gemma-4-E4B` (5:1 sliding) `<->` `Qwen3.5-4B` (GatedDeltaNet), 12 unseen authors | `k=64` (`2.125 KB`): `9/12` (`g4->q4`) & `7/12` (`q4->g4`); **`k=128` (`8.25 KB`): symmetric `9/12` (`75%`, `0` INT4 drop) BOTH directions** | `SA3` `FLOP` at `k=64`, symmetric `9/12` at `k=128` |

### Bridge 2: 6-Model / 3-Lab Stone Partition Law & Sliding-Window Exposure Normalization

Exact SHA-256-pinned `51,962` Wikipedia sentences across 13 orthogonal languages (10 families, 8 scripts; `att-d13c0520`):

| Model (Lab) | Params | Hidden `D` | Cell `med d` | Leaf `n_0` | Min Lang `erank` | Peak Global Gain `d` | `gen_gap` (`d=4 -> d=6 -> d=9`) | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.5-0.8B` (Alibaba) | `0.75B` | `1024` | `4.0` | `12.5` | `68.4` | **`4`** (`+0.06666`) | `0.00312 -> 0.00542 -> 0.03086` | `U1/U2 PASS`, `U3 FLOP` |
| `Llama-3-3B` (Meta) | `3.21B` | `3072` | `4.0` | `12.5` | `155.5` | **`4`** (`+0.06939`) | `-0.00177 -> 0.00164 -> 0.03056` | `3/3 PASS` |
| `Qwen3.5-4B` (Alibaba) | `4.21B` | `2560` | `4.0` | `12.5` | `115.2` | **`4`** (`+0.03980`) | `0.00179 -> 0.00613 -> 0.03625` | `3/3 PASS` |
| `Qwen2.5-7B` (Alibaba) | `7.62B` | `3584` | `3.0` | `25.0` | `142.7` | **`4`** (`+0.05117`) | `-0.00089 -> 0.00282 -> 0.03470` | `3/3 PASS` |
| `Gemma-4-E4B` (Google) | `7.94B` | `2560` | `3.0` | `25.0` | `331.4` | **`4`** (`+0.02425`) | `0.00284 -> 0.00589 -> 0.03858` | `U1/U2 PASS`, `U3 FLOP` |
| `Qwen3-8B` (Alibaba) | `8.19B` | `4096` | `3.0` | `25.0` | `89.7` | **`4`** (`+0.04848`) | `-0.00346 -> 0.00048 -> 0.03046` | `3/3 PASS` |

**Sliding-Window Radon-Nikodym Fix (`Gemma-4-E4B-it`, Blackwell, `35` `W=512` sliding + `7` full layers, `12` FineWeb-Edu docs `L=1536+128`, `25%` KV retention, [vault](evidence/pvft_sliding_window_kv_minw_fix_01_results.json), `att-5937c7d4`, `3/3 PASS`):**
- `SW1` PASS: Replacing `D_j / (L - j)` with `D_j / min(W, L - j)` cut late-over-early retention skew from `2.7926x` to `1.4953x` (`-72.37%` skew error; early retained key share `18.72% -> 41.09%`).
- `SW2` PASS: Held-out NLL improved from `5.84501` (naive) to **`5.70031`** (`-0.14471` nats, `10/12` doc wins; random `25%` = `6.14502`).
- `SW3` PASS: `0.000000` max abs diff on all `7` `full_attention` layers.
- **`A4` Exponential Decay Sharpening ([vault](evidence/pvft_swkv_decay_a4_simplex_rank_a5_01_results.json), `att-12640f87`, Blackwell):** Replacing uniform `min(W, L - j)` (`5.74298`) with exact geometric decay `sum exp(-d/tau)` at **`tau=32` hit `5.69835` NLL** (`-0.04463` nats over uniform `min(W, L-j)`, `-0.16558` nats over naive `5.86393`), proving `A4` finite-`tau` sharpening is empirically real.

### Bridge 3: Welch Coherence vs Radial-Shell Simplex Conservation & `36/36` Multi-Arch Diagonal

- **Multi-Architecture Anti-Vulcan (`3` Model Families, [vault](evidence/pvft_antivulcan_multiarch_01_results.json), `att-7faaebf2` + `Qwen3.5-4B` `att-4dafad4d`):** `30/30` single-word subspaces hit `d <= 4` (`median = 3.0` on all 3 families), and regularized `r=2` INT4 slides achieved **`36/36` diagonal wins, `36/36` wins over base, and `36/36` wins over the averaged flat slide** (`Llama-3-3B` `96.03 KB`: `+0.06856` own vs `+0.03699` avg vs `+0.02155` off; `Qwen2.5-7B` `112.03 KB`: `+0.07909` vs `+0.04857` vs `+0.03816`).
- **Wall 5 Stacking Cliff ([vault](evidence/pvft_five_classical_walls_knee_trace_01_results.json), `att-9c11ce1f`) & `A5` High-Rank `r=1..16` Stress ([vault](evidence/pvft_swkv_decay_a4_simplex_rank_a5_01_results.json), `att-12640f87`, Blackwell):** Despite near-orthogonal 12-adapter frames (`Qwen3.5-4B`: `erank=11.807/12`, `max_coh=0.1042`; `Llama-3-3B`: `erank=11.927/12`, `max_coh=0.0735`), unnormalized sum blew up at **`K=2` (`+0.07489 -> +12.62598` nats on `Qwen3.5-4B`)** and **`K=3` (`+0.07265 -> +3.62951` nats on `Llama-3-3B`)**. Imposing simplex conservation (`w_k = 1/K`, `sum w_k = 1`) beat base `12/12` through `K=12` at `r=1,2` and stayed net-negative through `r=4` (`-0.0176` vs raw `+10.84`), crossing zero at `r=8` (`+0.1727`) and `r=16` (`+0.4696`, still beating `K=1 +1.0977` and raw `+13.1338`) due to single-slice high-rank overfit.

### Bridge 4: Gomory / Affine Cutting-Plane Rank Deficit (`R=5`)

- **Wall 3 ([vault](evidence/pvft_five_classical_walls_knee_trace_01_results.json), `att-9c11ce1f`):** Across 500 trials per cell, `R=5` orthogonal cuts produced `100%` exact point collapse and `0.0%` false commits for every `d_res <= 5`, and `100%` fail-closed Belnap `[00]` safe halts (vs `45.8%-87.6%` naive-guesser false commits) for `d_res >= 6`. External invariant pre-stripping (`d_inv in {0, 4, 8}`) lifted solvable ambient dimension linearly (`5 -> 8 -> 12`; literal gate `FLOP` solely because the discrete probe grid `{1,2,3,4,5,6,8,10,12}` skipped `9`, capping the `d_inv=4` row at `8` instead of `9`).

### Bridge 5: Von Neumann Rejection, Meredith Exhaust Diffusion, Wald Precision, & Blackwell Tokenizer Knee

- **Wall 4 Divergence & Rejection Audit ([vault](evidence/pvft_five_classical_walls_knee_trace_01_results.json), `att-9c11ce1f`, `PASS`):** `Qwen3.5-0.8B -> 4B`: `mean_KL = 0.488` nats, `p95_KL = 1.524`, `median p/q = 1.0566`, `p95 M = 13.49`, peak `3.349` tok/tgt-fwd (`gamma=12`, `6/6` bit-exact).
- **Meredith KV-Cached Speculative Drafting & `A7` Paired-Flea Entropy Gate ([vault 1](evidence/pvft_meredith_kv_spec_draft_01_results.json) `att-d28ac80c`, [vault 2](evidence/pvft_meredith_paired_entropy_a7_01_results.json) `att-1a160369`):** Zero-GPU `O(1)` disk Markov (`gamma=4`) beat naked KV `Qwen3.5-4B` `6/6` bit-exact across all streams: **`1.544x`** structured (`29.8 tok/s`), **`1.242x`** prose (`24.6 tok/s`), **`1.821x`** repeated loops (`36.1 tok/s`); online Shannon-entropy gating (`ME3`) **PASS** (`1.205x-1.637x`, `6/6` exact). Paired `4B+0.8B` Fleas reversed the unilateral `0.8B` drop (`0.625 -> 0.473`) on `6/6` authors (`augustine` through `gibran`).
- **Wald Critical-Set Audio & `A8` Intra-Layer LLM FPGA Quantization ([vault 1](evidence/pvft_atlas_ears_v3_mixed_prec_01_results.json) `att-1f3dfbfe`, [vault 2](evidence/pvft_fpga_intra_layer_quant_a8_01_results.json) `att-45ad48a3`):** On `Atlas Ears V3` (RTX 3090), `0.28%` FP32 heads (`181.0 MB = 0.324x` Whisper, `9.47x` speedup, `0/80` CTC hallucinations) matched **`100%` FP32 (`210.9 MB`) identically at `74/80` abstain across all 12 Conformer blocks (`0%` BF16 trunk loss!)**. On LLMs (V100), naive `75%`-2-bit intra-layer tile schedules LOST to uniform 3-bit on both `Qwen3.5-4B` (`3.7350` vs `3.5676`) and `Llama-3-3B` (`4.1289` vs `3.8033`) due to the 2-bit cliff; adding a `168 KB` `r=2` INT4 Flea repaired `53.2%` on `Llama-3-3B` and **beat uniform 3-bit (`3.7799 < 3.8033`, `3.6891` at `3.5 bpw`)**.
- **Blackwell Fused `H(Z|X)=0` Tokenizer & CUDA-Graph `B=1` Knee (`Gutenberg V4`, RTX PRO 6000 Blackwell, [vault](evidence/pvft_gutenberg_v4_fused_b1_knee_01_results.json), `att-5d27a318`, `2/4 PASS`):** `GUT-V4 16K` (`97.8M` params) beat `Flat 50K` (`123.6M`) on BOTH FineWeb (`1.31918` vs `1.34251 bpb`, `-0.0233`) AND OOD (`2.76847` vs `2.89883 bpb`, **`-0.1304 bpb`**) with `int4_drop = 0.00249 bpb` (`V4_K3`/`V4_K4` PASS) and faster CUDA-Graph `B=1` per-token latency (`1.58665` vs `1.66325 ms/tok` = `630` vs `601 tok/s`, `match=True`); `GUT-V4 50K` hit `1.30861 bpb` (`-0.0339` FineWeb win, `98.58%` Flat `B/tok`, `0` bijection mismatches). Honest `V4_K1/K2 FLOP`: `nor=2.804%` (vs `<1.5%`) and `0.29248` vs `0.27857 ms/B` (`+5.0%`).

</details>

<details open>
<summary><strong>Nine Explicit Counterexample Targets ("Where to Poke Holes")</strong></summary>

Finite silicon cannot prove universal quantification. Mathematicians auditing this sub-thesis are invited to attack any of the nine hidden assumptions below:

| ID | Bridge | Hidden Assumption to Attack | Concrete Falsification / Counterexample Target |
|---|---|---|---|
| **A1** | Bridge 1 | Local chart `T_p M` of rank `k <= 64` generalizes across models on unseen neighborhood probes | Construct two models with matched global CKA whose local sectional curvature breaks `k=64` `O(k)` Procrustes at `N_k >= 128` |
| **A2** | Bridge 1 | Pairwise transitions `Q_{A->B}` compose transitively around a 3-model cycle | Measure cycle holonomy `||Q_{C->A} Q_{B->C} Q_{A->B} - I_k||_F`; if `O(1)`, pairwise charts do not glue into a flat bundle |
| **A3** | Bridge 2 | Leaf floor `n_0` shifts only ~1 bit across `0.75B -> 8.19B` (`12.5 -> 25.0`) | Derive `n_0(d_int, D, alpha)` analytically and exhibit a regime where `n_0` diverges with width `D` |
| **A4** | Bridge 2 | Query arrival inside window `W` is roughly uniform, making `min(W, L-j)` dominant | Show a sharp recency decay kernel `K(t-j)` (half-life `<< W`) where `min(W, L-j)` over-weights early keys vs kernel-integrated exposure |
| **A5** | Bridge 3 | Simplex conservation `sum w_k <= 1` keeps superposed adapters inside the LayerNorm tube | Exhibit `K` near-orthogonal rank-`r` adapters whose convex average crosses a SwiGLU/GeLU fold and degrades NLL below base |
| **A6** | Bridge 4 | External invariants strip `d_inv` independent of the `R` verifier cuts | Construct rank-overlapping or non-convex constraints causing exponential blowup despite `d_amb - d_inv <= R` |
| **A7** | Bridge 5 | Zero-GPU Markov drafting sustains positive wall-clock gain across workloads | Demonstrate high-entropy streams (crypto/random/novel proofs) where `alpha -> 0` forces slowdown unless gated by online entropy |
| **A8** | Bridge 5 | Keeping sharp ends high-precision lets middle bulk layers (and intra-layer tiles, FPGA-style by sensitivity/init) be arbitrarily quantized alongside MoE routing as a finer capacity-per-bit dial before the dense knee | Already partially broken (`74/80` abstain in Atlas Ears V3): identify the exact intra-layer and per-layer critical-set boundary under mixed quantization + MoE routing |
| **A9** | Composite | Local-tangent `O(k)` composition across heterogeneous frozen families (MoE/dense, DeltaNet/linear/sparse attention, looped blocks) maps the sparse-to-dense knee cheaply before from-scratch training | Show an irreducible interface distortion across mixed attention/recurrence/looped families that no `O(k)` gauge + simplex router can bound, forcing true from-scratch training before the knee |

</details>

---

## Cryptographic Provenance, Reproduction, and Basement Archive

<details>
<summary><strong>Target System, Step-by-Step Verification, and 19 Vault Manifest</strong></summary>

### Target System & Prerequisites

- **Offline mathematical verifier, CLI, and 19-vault audit:** Any Linux, macOS, or Windows (WSL2/Git Bash) machine with `Python >= 3.10` (standard library only, zero `pip` installs) and `sha256sum`. Runs in `< 1 s` on CPU with zero GPU and zero network access.
- **Optional LaTeX sub-thesis compilation:** TeX Live `>= 2023` (`pdflatex` or `xelatex` on `paper/MATH_QUOTIENT_MANIFOLD_BRIDGES_SUBTHESIS.tex`).

### Step-by-Step Offline Reproduction

```bash
git clone https://github.com/Atlas3DSS/quotient-manifold-bridges.git
cd quotient-manifold-bridges
sha256sum --strict -c SHA256SUMS.txt
python3 -B -W error -m unittest discover -s tests -p 'test_*.py' -v
python3 -B -m quotient_manifold_bridges.cli verify-bridges
python3 -B -m quotient_manifold_bridges.cli audit-evidence
python3 -B -m quotient_manifold_bridges.cli attack-surface
```

### Opt-In Ecosystem Links (Tied to FRM Main Repo)

- **FRM Main Repository (core gates & review budget):** [`Atlas3DSS/frm-tools`](https://github.com/Atlas3DSS/frm-tools)
- **UNLV Interdisciplinary Thesis (Track 07 mirror):** [`Atlas3DSS/unlv-masters-thesis`](https://github.com/Atlas3DSS/unlv-masters-thesis)
- **Experiment 1-10 Localhost Navigator & Inverse-Nogood Polytope Synthesizer:** [`Atlas3DSS/frm-experiment-viewer`](https://github.com/Atlas3DSS/frm-experiment-viewer)
- **Atomic Spin-Out Primitives:** [`Atlas3DSS/meredith-entropy-spec-draft`](https://github.com/Atlas3DSS/meredith-entropy-spec-draft), [`Atlas3DSS/sliding-window-kv-radon-nikodym`](https://github.com/Atlas3DSS/sliding-window-kv-radon-nikodym), [`Atlas3DSS/local-tangent-procrustes-hub`](https://github.com/Atlas3DSS/local-tangent-procrustes-hub)
- **Multi-prior Bullion flat maps & 27-voice slide deck:** [`Atlas3DSS/gutenbergs-slide-deck`](https://github.com/Atlas3DSS/gutenbergs-slide-deck)
- **Plato family hub & upstream inspirations:** [`Atlas3DSS/platos-toolkit`](https://github.com/Atlas3DSS/platos-toolkit)
- **Optional native C++/CUDA serving:** [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (standalone and optional)

### Data Provenance & Limitations

- All 13 pre-registered study bundles (`23` live-silicon arm runs + `13` `PREREG_*.json` files in [`evidence/`](evidence/)) preserve exact numeric payloads and original SHA-256 digests with 1:1 pre-registration linkage.
- `certifies_zero_unknowns: false`. Passing `sha256sum -c` and unit tests certifies artifact integrity and formula consistency, not mathematical proof of Conjecture 0.

</details>
