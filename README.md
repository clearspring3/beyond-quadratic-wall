# Beyond the Quadratic Wall: Scaling Laws and Phase Boundaries for Inference-Time Capability Accumulation

[![Paper (PDF)](https://img.shields.io/badge/Paper-PDF%20(15%20pages)-b31b1b.svg)](paper/main.pdf)
[![Markdown Draft](https://img.shields.io/badge/Paper-Markdown-blue.svg)](paper/draft.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **12 Independent Multi-World Replications • Qwen3-4B & Llama-3.1-8B-Instruct • World-Level Uncertainty • Exact Full-Lifecycle FLOP Accounting • Preregistered Falsifications & Phase Boundaries**

Can a frozen foundation model permanently accumulate reusable computational capabilities at inference time such that acquiring capability $A$ strictly lowers the marginal compute and data needed to acquire genuinely novel capability $B$—and **when do those returns remain self-accelerating versus self-limiting** as the operator library $|L|$ grows?

Across **12 preregistered multi-world replications** (`Qwen/Qwen3-4B` and `unsloth/Meta-Llama-3.1-8B-Instruct` $\times$ $W=3$ independently generated procedural worlds per model in both Phase 1 and Phase 2), this repository provides the complete codebase, frozen preregistrations, raw synced JSON logs, analytical regime model, figures, and paper establishing **four core findings**—reporting falsifications and disappearance boundaries with the same prominence as successes:

1. **Mechanistic Falsification (Phase 1):** A preregistered $2\times 2$ factorial disentanglement (`Step-Gating` $\times$ `QR-Orthogonality`) falsifies parameter-space orthogonality as the mechanism of non-commutative composition. Simultaneous additive merging collapses to **`0.0–0.1%`** overall (`0.0–2.1%` co-active retention at $K=2$), whereas unconstrained step-gated modular LoRA (`F10_Gate_LoRA`: **`96.2% ± 1.4%`** Qwen, **`85.7% ± 8.4%`** Llama, **`91.0% ± 7.9%`** pooled) outperforms QR-orthogonalized step-gating in **6/6 worlds (`+6.6 pp`)** and roughly **doubles** compositional depth half-life $D_{50}$ (**`44.0 vs. 20.1`** hops Qwen; **`12.6 vs. 6.9`** hops Llama).
2. **The Scale-Invariant Exhaustive Quadratic Wall (Phase 1):** Domain-agnostic leave-one-out in-context compression (`ΔNLL`, IC-MDL) recovers **18/18 (100%)** Top-1 exact scaffolds (`AUROC = 1.000`, `0%` FPR) and yields a positive world-level second-order specificity gap in **6/6 worlds** (`+39.6%` Qwen; `+41.7% ± 1.6%` Llama) at `21–23%` lower marginal TFLOPs than scratch TTT. However, exhaustive 2-hop search scales quadratically ($C_{\text{exh}}(|L|) = \alpha |L|^2$, $R^2 = 0.99987$), imposing a **model-size-invariant break-even ceiling at `|L|^* ≈ 10` operators** (`9.7` Qwen; `10.1` Llama) beyond which library reuse costs more than learning from scratch.
3. **Breaking the Quadratic Wall with $O(2|L|)$ Bidirectional Amortized Routing (Phase 2):** Compiling paired forward/inverse operators and matching forward rollouts $O_a(x)$ against backward inversions $O_b^{-1}(y)$ via a zero-leakage InfoNCE-amortized metric (`MITM_Learned`, `0.20 TF` overhead) scales strictly linearly ($R^2 \ge 0.999998$): **`25.5×–26.1×` faster** than exhaustive search at `|L| = 32` (`1,024` candidate pairs), extending `|L|^*` **`5.4×–5.7×`** vs. `Scratch 2×` (`35–39` ops) and **`10.5×–10.9×`** vs. `Scratch 4×` (`122–134` ops). At `|L| = 32`, `MITM_Learned` recovers **`88.9%`** unseen compositions (`100%` Qwen, `77.8%` Llama) and **`66.7%`** branching residuals (`75.0%` Qwen, `58.3%` Llama) with **`0.0%` FPR**, strictly beating both `Scratch 2×` and `Scratch 4×` (`0.0%`) on downstream acquisition (`46.9%` Qwen, `22.9–33.3%` Llama) at lower marginal TFLOPs.
4. **Five Sharp Disappearance Boundaries (Phase 2):** Positive returns vanish completely under:
   - *(i) Opaque Black-Box Obstruction:* `TaskVec_Opaque = 0.0%` at `|L| = 32` (and `BiEnc = 0%`, `Beam = 0%` in preserved `w101` diagnostic).
   - *(ii) Exact Linear Invertibility Cliff:* $\text{Recall}(p_{\text{inv}}) \approx p_{\text{inv}} \cdot R_{100}$ (`|L|=8`: `72.9% → 41.7% → 4.2%` Qwen; `64.6% → 39.6% → 4.2%` Llama).
   - *(iii) Perturbation-Radius Crowding Cliff (`L3A_Shift`):* 2-slot shifts collapse from `54.2% → 33.3% → 8.3%` (`|L| = 8 → 32`) despite `Oracle = 82.3%` (Qwen).
   - *(iv) Non-Equivariance & Residual Expressivity Wall (`L3A_Perm`):* `0.0%` routing at `|L| = 32` AND `5.2–6.2%` under Oracle routing.
   - *(v) Atomic Fidelity Coupling & Upfront Amortization Horizon ($M^*$):* Lower atomic fidelity on Llama (`89.5% / 80.8%` vs. Qwen `97.9% / 97.4%`) degrades all downstream metrics; upfront bidirectional build requires `M^* ≈ 60–68` novel tasks at full coverage (`M^*/R` generally).

---

## Key Figures & Verified World-Level Results

### 1. Phase 1 Mechanistic Falsification: Step-Gating vs. QR-Orthogonality

![Phase 1 Factorial and Co-Active Interference](figures/fig1_factorial_and_interference.png)

| Arm | Mechanism | `Qwen/Qwen3-4B` (`W=3`) | `Llama-3.1-8B-Instruct` (`W=3`) | Pooled (`N=6`) | Depth Half-Life $D_{50}$ |
|---|---|---:|---:|---:|---:|
| `F00_Add_LoRA` | Simultaneous, Unconstrained | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | — |
| `F01_Add_Ortho` | Simultaneous, QR-Orthogonal | `0.0% ± 0.0%` | `0.1% ± 0.2%` | `0.1% ± 0.1%` | — |
| `F11_Gate_Ortho` | Step-Gated, QR-Orthogonal | `89.5% ± 5.3%` | `79.4% ± 4.4%` | `84.4% ± 7.0%` | `20.1` / `6.9` hops |
| **`F10_Gate_LoRA`** | **Step-Gated, Unconstrained** | **`96.2% ± 1.4%`** | **`85.7% ± 8.4%`** | **`91.0% ± 7.9%`** | **`44.0` / `12.6` hops** |

---

### 2. Breaking the Scale-Invariant $O(|L|^2)$ Quadratic Discovery Wall

![Breaking the Quadratic Wall](figures/fig2_quadratic_wall_vs_mitm.png)

| Model | Exhaustive Fit $C_{\text{exh}}(|L|)$ | Linear MITM Fit $C_{\text{MITM}}(|L|)$ ($R^2$) | `|L|^*` vs. Scratch 2× | `|L|^*` vs. Scratch 4× | Speedup at `|L|=32` |
|---|---|---|---|---|---|
| `Qwen/Qwen3-4B` | `16.94 · |L|²` TF | `85.0 + 18.13 · |L|` TF (`0.999998`) | `6.5 → 35.1` (**`5.4×`**) | `11.6 → 122.0` (**`10.5×`**) | **`26.1×`** (`665 vs 17,345 TF`) |
| `Meta-Llama-3.1-8B` | `35.45 · |L|²` TF | `178.9 + 38.93 · |L|` TF (`1.000000`) | `6.9 → 39.2` (**`5.7×`**) | `12.3 → 134.3` (**`10.9×`**) | **`25.5×`** (`1,425 vs 36,303 TF`) |

---

### 3. Routing Recall Scaling to `|L| = 32` (`1,024` Candidate Chains)

![Routing Recall Scaling](figures/fig3_routing_recall_scaling.png)

| Library `|L|` (`|L|²` pairs) | `Random_TopK` | `TaskVec_Opaque` | `MITM_CKA` (Zero-Train) | **`MITM_Learned`** (Exact) | FPR | **`MITM_Learned` by Family** (`Comp / Cond / Shift / Perm`) |
|---|---:|---:|---:|---:|---:|---|
| `|L|=4` (`16`) | `31.0%` | `23.8%` | `61.9%` | **`76.2% ± 5.8%`** (`60.7%`) | `0.0%` | `100.0% / 95.8% / 54.2% / 33.3%` |
| `|L|=8` (`64`) | `10.4%` | `5.2%` | `50.0%` | **`68.8% ± 8.8%`** (`67.7%`) | `0.0%` | `94.4% / 79.2% / 54.2% / 0.0%` |
| `|L|=16` (`256`) | `4.2%` | `2.1%` | `39.6%` | **`61.5% ± 7.3%`** (`60.4%`) | `0.0%` | `91.7% / 70.8% / 33.3% / 8.3%` |
| `|L|=32` (`1,024`) | `0.0%` | `0.0%` | `34.4%` | **`52.1% ± 11.6%`** (`51.0%`) | `0.0%` | **`88.9% / 66.7% / 8.3% / 0.0%`** |

---

### 4. Matched-Accuracy Downstream Acquisition Frontier & Phase 1 Specificity

![Matched-Accuracy Acquisition Frontier](figures/fig4_matched_accuracy_frontier.png)

---

### 5. Exact Linear Invertibility Phase Transition & Unified Four-Regime Map

![Invertibility Phase Transition and Phase Diagram](figures/fig5_invertibility_phase_diagram.png)

---

## Repository Structure

```text
beyond-quadratic-wall/
├── paper/
│   ├── main.pdf                         # Compiled 15-page publication paper
│   ├── main.tex                         # LaTeX source (recompiles cleanly via pdflatex)
│   └── draft.md                         # Markdown mirror of the paper
├── figures/
│   ├── fig1_factorial_and_interference.png
│   ├── fig2_quadratic_wall_vs_mitm.png
│   ├── fig3_routing_recall_scaling.png
│   ├── fig4_matched_accuracy_frontier.png
│   └── fig5_invertibility_phase_diagram.png
├── scripts/
│   └── make_figures.py                  # Regenerates all 5 300-DPI figures from synced JSONs
├── experiments/
│   ├── common/                          # Shared FastLoRA adapter & memory/FLOP utilities
│   ├── pilot/                           # Immutable pilot preregistration & harness
│   ├── phase1_confirmatory/             # Phase 1 frozen suite + 6 replication JSONs + report
│   └── phase2_router/                   # Phase 2 frozen suite + 6 replication JSONs + opaque diagnostic + report
├── CITATION.bib
├── LICENSE                              # MIT License
└── pyproject.toml
```

---

## Quick Reproduction (CPU — Under 15 Seconds)

All tables, scaling fits, unit tests, and publication figures reproduce directly from the synced 12-replication JSON logs on CPU with zero GPU required:

```bash
# 1. Verify Phase 1 6-replication confirmatory statistics & quadratic wall fit
python experiments/phase1_confirmatory/analyze_confirmatory.py

# 2. Verify Phase 2 6-replication router scaling, downstream frontier, & invertibility sweep
python experiments/phase2_router/analyze_phase2.py

# 3. Verify closed-form Four-Regime analytical phase model
python experiments/phase2_router/regime_model.py

# 4. Run procedural 40-operator world & CPU router unit tests
python experiments/phase2_router/router_world.py
python experiments/phase2_router/test_router_cpu.py

# 5. Regenerate all 5 publication-grade 300-DPI figures
python scripts/make_figures.py
```

To re-run full GPU replications from scratch (requires a 24 GB L4 GPU for `Qwen/Qwen3-4B` or a 40 GB A100 GPU for `unsloth/Meta-Llama-3.1-8B-Instruct`):

```bash
# Phase 1 confirmatory replication (world_seed in {101, 202, 303})
python experiments/phase1_confirmatory/run_confirmatory.py --model Qwen/Qwen3-4B --world-seed 101

# Phase 2 bidirectional amortized router scaling replication (|L| in {4, 8, 16, 32} + p_inv sweep)
python experiments/phase2_router/run_phase2_router.py --model Qwen/Qwen3-4B --world-seed 101
```

---

## Citation

If you build upon this scaling theory, preregistered methodology, or experimental harness, please cite:

```bibtex
@misc{clearspring2026beyondquadraticwall,
  title  = {Beyond the Quadratic Wall: Scaling Laws and Phase Boundaries for Inference-Time Capability Accumulation},
  author = {ClearSpring},
  year   = {2026},
  month  = dec,
  url    = {https://github.com/clearspring3/beyond-quadratic-wall},
  note   = {12 multi-world replications across Qwen3-4B and Meta-Llama-3.1-8B-Instruct}
}
```

## License

Released under the [MIT License](LICENSE).
