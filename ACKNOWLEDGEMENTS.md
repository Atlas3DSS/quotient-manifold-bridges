# Acknowledgements and Mathematical Lineage

This sub-thesis builds directly on classical mathematics, statistical theory, aerodynamics, and open-weight neural models. All underlying mathematical theorems predate modern ML benchmarks and are in the public scientific domain.

## Classical Mathematical Foundations

1. **Bernhard Riemann (1854)**: *Ueber die Hypothesen, welche der Geometrie zu Grunde liegen* (local coordinate charts and curvature obstructions to global flatness).
2. **Carl Friedrich Gauss & Peter H. Schonemann (1966)**: *A generalized solution of the orthogonal Procrustes problem*, Psychometrika 31(1), 1-10 (exact orthogonal gauge transition $Q^* = \arg\min_{Q \in O(k)} \|U_A Q - U_B\|_F$).
3. **Carl Eckart & Gale Young (1936)**: Low-rank matrix approximation and singular value truncation.
4. **Charles J. Stone (1982)**: *Optimal global rates of convergence for nonparametric regression*, Annals of Statistics 10(4), 1040-1053 (nonparametric leaf-sample variance floor $2^d / N$).
5. **Claude E. Shannon (1948)**: *A Mathematical Theory of Communication*, Bell System Technical Journal 27, 379-423; **Olivier Roy & Martin Vetterli (2007)**: *The effective rank: A measure of effective dimensionality*, EUSIPCO.
6. **Johann Radon (1913) & Otton Nikodym (1930)**: Measure-normalized density ratios (applied here to exact sliding-window attention exposure $\min(W, L - j)$ vs unclipped support $L - j$).
7. **Lloyd R. Welch (1974)**: *Lower bounds on the maximum cross correlation of signals*, IEEE Trans. Information Theory 20(3), 397-399 (Grassmannian frame coherence floor).
8. **Ralph E. Gomory (1958)**: Cutting-plane elimination; **Richard M. Stallman & Gerald J. Sussman (1977)**: Dependency-directed backtracking and nogood constraints; **Nuel D. Belnap (1977)**: Four-valued epistemic logic (`[00]` unknown, `[01]` false, `[10]` true, `[11]` overconstrained).
9. **John von Neumann (1951)**: *Various techniques used in connection with random digits* (lossless rejection sampling); **Andrey A. Markov (1906)**: Discrete-state chains; **Yaniv Leviathan, Matan Kalman, & Yossi Matias (2023)**: *Fast Inference from Transformers via Speculative Decoding*, ICML.
10. **Abraham Wald (1943)**: *A Method of Estimating Plane Vulnerability Based on Damage of Survivors*, SRG Memo 404 (selective armor on lethal failure seams rather than surviving bulk).
11. **Frederick W. Meredith (1935/1940)**: *Note on the Cooling of Aircraft Engines with Special Reference to Ethylene Glycol Radiators Enclosed in Ducts*, R&M 1683 (diffuser heat-to-thrust exhaust recovery, applied by exact systems analogy to zero-GPU recycling of emitted token streams).

## Open Data and Open-Weight Models Used in Live-Silicon Audits

- **Project Gutenberg** (27 strictly pre-1925 US Public Domain works across 8 world regions).
- **Wikimedia Foundation / Wikipedia** (`CC-BY-SA-4.0`, 13 orthogonal languages spanning 10 families and 8 scripts).
- **Hugging Face FineWeb-Edu** (`ODC-BY-1.0`) and **LibriSpeech / FLEURS** (`CC-BY-4.0`) for sliding-window KV and mixed-precision audio boundary audits.
- **Open-weight models audited across three independent labs:** Alibaba (`Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen3-8B`), Meta (`meta-llama/Llama-3.2-3B` / `Llama-3-3B`), and Google (`google/gemma-4-E4B-it`), plus `openai/whisper-small.en` as external speech baseline.
