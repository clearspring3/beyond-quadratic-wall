# Confirmatory Validation Report: Adversarial Falsification & Scaling Laws of Inference-Time Capability Accumulation

**Date:** 2026-12-11  
**Frozen Confirmatory Harness:** `experiments/phase1_confirmatory/` (git commit `d3858b8`, zero code changes across all 6 replications)  
**Immutable Pilot Record:** `experiments/pilot/` (frozen at commit `24d6252`, untouched)  
**Aggregated Data:** [confirmatory_summary_6reps.json](results/confirmatory_summary_6reps.json)  
**Replication Design:** `2` independent model families (`Qwen/Qwen3-4B` [4.02B, 36L] and `unsloth/Meta-Llama-3.1-8B-Instruct` [8.03B, 32L]) × `W = 3` independently generated procedural worlds (`world_seed ∈ {101, 202, 303}` = `6` full replications). All uncertainty bounds (`mean ± SD`, two-sided `95% CI` with `df = W - 1 = 2` per model or `df = 5` pooled) treat **independent procedural worlds** as the unit of analysis, never correlated test items.

---

## 1. Executive Verdict (Successes & Failures Given Equal Prominence)

| Preregistered Criterion (`PREREGISTRATION_CONFIRMATORY.md`) | Verdict | Decisive Cross-Model Evidence (World-Level) |
|---|---|---|
| **C1: 2×2 Factorial (`Step-Gating` × `QR-Orthogonality`)** | **CONFIRMED (Step-Gating) / FALSIFIED (QR-Orthogonality)** | Step-gating drives **100%** of non-commutative composition (`+92.9% ± 3.2%` Qwen; `+82.5% ± 6.0%` Llama; `F00 = 0.0%`, `F01 = 0.0–0.1%`). **QR-orthogonality fails under co-active merging (`K=2`: `0.0–2.1%`) AND actively hurts step-gated accuracy by `-6.6 pp`** (`F10_Gate_LoRA = 91.0%` vs `F11_Gate_Ortho = 84.4%` pooled across 6/6 worlds). |
| **C2: Domain-Agnostic IC-MDL Discovery (`ΔNLL`) & Second-Order Speedup** | **MIXED / REGIME-BOUNDED** | **Success:** **18/18 (100%) Top-1 exact scaffold recovery** & **AUROC = 1.000** on Track 1 (`0%` FPR on 12 orthogonal controls); world-level specificity gap `Δ_Q - Δ_R = +39.6%` (Qwen) and `+41.7% ± 1.6%` (Llama) in **6/6 worlds** at **21–23% lower total TFLOPs**. **Failures:** Original frozen `abs035` missed `≥80%` recall (`55.6%` pooled vs `88.9%` for `rel15`); high-complexity residual `Q_perm` failed acquisition (`5–7%`) despite 6/6 exact discovery; `Llama-3.1-8B` Track 2 `L3A_QS1` failed discovery on `2/3` worlds due to noisy intermediate operators (`AUROC = 0.750` pooled). |
| **C3: Neuro-Symbolic `B3b_ExecLib_Hybrid` Boundary** | **REGIME SPLIT** | When Python synthesis succeeded (`py=True`, `2/18` tasks, both `Qwen3-4B L1_S1`), `B3b_ExecLib_Hybrid` achieved **100.0%** (beating `F11`'s `86.5%`). However, synthesis failed on **`16/18` atomic tasks (`0/9` on Llama-3.1-8B)** and **`18/18` 2-hop compositions (`0.0%`)**, whereas neural operators succeeded broadly (`41–87%`). |
| **C4: Quantitative Scaling Laws & Self-Limiting Boundary** | **CONFIRMED (SELF-LIMITING AT `|L|^* ≈ 10`)** | Error propagation follows $A(D) \approx \prod a_j$ (`r = 0.68–0.83`; `F10` doubles half-life depth $D_{50}$ over `F11`). Exhaustive 2-hop routing scales as **$C_{\text{route}}(|L|) = \alpha |L|^2$ (`R² = 0.99987`)**, yielding a **model-size-invariant break-even crossover `|L|^* = 9.7` (Qwen3-4B) to `10.1` (Llama-3.1-8B) operators** where exhaustive routing wipes out second-order compute savings. |

---

## 2. Clean Mechanistic Falsification: Parameter-Space QR-Orthogonality vs. Step-Gated Modular Execution (Exp A & B)

### 2.1 Exact 2×2 Factorial Across All 10 Unseen Compositions (`D = 2, 3, 4`)

| Arm | Mechanism | `Qwen/Qwen3-4B` (`W=3`) | `Meta-Llama-3.1-8B-Instruct` (`W=3`) | Pooled (`N=6`) |
|---|---|---:|---:|---:|
| **`F00_Add_LoRA`** | Simultaneous `W + Σ ΔW`, Unconstrained | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` |
| **`F01_Add_Ortho`** | Simultaneous `W + Σ ΔW`, QR-Orthogonal | `0.0% ± 0.0%` | `0.1% ± 0.2%` | `0.1% ± 0.1%` |
| **`F10_Gate_LoRA`** | Step-Gated `O_1 → O_2`, Unconstrained | **`96.2% ± 1.4%`** (CI ±3.6%) | **`85.7% ± 8.4%`** (CI ±21.0%) | **`91.0% ± 7.9%`** (CI ±8.3%) |
| **`F11_Gate_Ortho`** | Step-Gated `O_1 → O_2`, QR-Orthogonal | `89.5% ± 5.3%` (CI ±13.2%) | `79.4% ± 4.4%` (CI ±10.9%) | `84.4% ± 7.0%` (CI ±7.4%) |
| **Main Effect (Step-Gating)** | `F1* − F0*` | **`+92.9% ± 3.2%`** | **`+82.5% ± 6.0%`** | **`+87.7%`** |
| **QR Effect (Given Gated)** | `F11 − F10` | **`−6.8% ± 4.3%`** | **`−6.4% ± 5.9%`** | **`−6.6%`** |

- **Information-Matched & Oracle Baselines (Exp A):** `B2a_FewShot_Raw` scored `0.0%` across all tasks/models. Information-matched `B2b_FewShot_Traces` (given verified reasoning traces) reached `56.2%` (`L1_P1`) and `37.5%` (`D2_P1_P2`) on `Qwen3-4B` (`15.6%` / `6.2%` on `Llama-3.1-8B`), and `B1_Oracle` reached `100.0%` (`Qwen L1_P1`) and `53.1%` (`Llama D2_P1_P2`), yet **every prompting baseline collapsed to `0.0%` across all 6 replications at `D = 3` and `D = 4`**.
- **Monolithic Continual Replay (`B4_Replay`, `P1..P6`):** Reached `89.6% ± 1.4%` (`Qwen3-4B`) and `77.4% ± 8.4%` (`Llama-3.1-8B`) on single primitives (below unconstrained modular LoRA `98.4%` / `94.7%`), and cannot compose unseen orderings zero-shot.
- **Causal Double Dissociation (`KO -O_P1`) & Norm-Matched Control (`RAND`):** Removing `O_P1` dropped all `P1`-dependent chains to **`0.0%`** in 6/6 replications while leaving all `P1`-independent chains **bit-for-bit unchanged** (`88.5% → 88.5%` on Qwen; `81.0% → 81.0%` on Llama); norm-matched `RAND` scored **`0.0%`** in 6/6 replications.

### 2.2 Simultaneous Co-Active Interference Stress Test (`K ∈ {1, 2, 4, 6, 8}` → `L1_P1` OOD Retention)

| Co-Active `K` | `Qwen3-4B` `Add_Ortho` | `Qwen3-4B` `Add_LoRA` | `Llama-3.1-8B` `Add_Ortho` | `Llama-3.1-8B` `Add_LoRA` |
|---|---:|---:|---:|---:|
| `K = 1` | `99.0% ± 1.8%` | `97.9% ± 3.6%` | `94.8% ± 6.5%` | `100.0% ± 0.0%` |
| **`K = 2`** | **`2.1% ± 3.6%`** | `24.0% ± 31.3%` | **`0.0% ± 0.0%`** | `12.5% ± 14.3%` |
| `K = 4, 6, 8` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` |

**Takeaway:** Enforcing linear column-space orthogonality ($B_i^\top B_j = 0$) at intermediate projection matrices does **not** prevent cross-operator interference once activations pass through subsequent nonlinear LayerNorm/attention/MLP layers. Conversely, freezing random orthogonal subspaces degrades atomic expressivity (`96.6% vs 98.4%` on Qwen; `90.5% vs 94.7%` on Llama). **Future work (Phase 2) should drop QR-orthogonality and use unconstrained step-gated modular adapters (`F10_Gate_LoRA`).**

---

## 3. Domain-Agnostic IC-MDL Discovery & Second-Order Acceleration (Exp C)

### 3.1 Discovery Accuracy, Dual Threshold Audit & Meta-Level Double Dissociation (Track 1)

| Task (Geometry) | Model | Top-1 Exact | Mean `ΔNLL` (`rel%`) | `abs035` | `rel15` | `F11 (N=24)` | `B5_TTT (N=24)` | `B4_Replay (N=24)` | Marginal TF (`F11` vs `TTT`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`L3A_Q_shift`** (`P1→P2`) | Qwen3-4B | **3/3** | `+0.415 (+32.1%)` | 1/3 | **3/3** | `32.3% ± 31.3%` `[0,62,34]` | `0.0%` | `0.0%` | `1,786 vs 2,254` |
| **`L3A_Q_shift`** (`P1→P2`) | Llama-8B | **3/3** | `+0.403 (+36.2%)` | 1/3 | **3/3** | **`63.5% ± 15.4%`** `[56,81,53]` | `0.0%` | `0.0%` | `3,987 vs 5,198` |
| **`L3A_Q_perm`** (non-add) | Qwen3-4B | **3/3** | `+0.343 (+28.0%)` | 2/3 | 2/3 | **`5.2% ± 4.8%`** `[0,6,9]` | `0.0%` | `0.0%` | `1,753 vs 2,254` |
| **`L3A_Q_perm`** (non-add) | Llama-8B | **3/3** | `+0.231 (+21.9%)` | 1/3 | 2/3 | **`7.3% ± 10.0%`** `[3,0,19]` | `0.0%` | `0.0%` | `3,911 vs 5,198` |
| **`L3A_Q_cond`** (branch) | Qwen3-4B | **3/3** | `+0.538 (+41.2%)` | **3/3** | **3/3** | **`74.0% ± 6.5%`** `[81,72,69]` | `2.1%` | `0.0%` | `1,787 vs 2,254` |
| **`L3A_Q_cond`** (branch) | Llama-8B | **3/3** | `+0.397 (+35.2%)` | 2/3 | **3/3** | **`49.0% ± 15.7%`** `[66,34,47]` | `1.0%` | `1.0%` | `3,990 vs 5,198` |
| `L3B_R_sort` (orth) | Qwen3-4B | N/A | `-0.033 (-3.9%)` | **0/3** | **0/3** | `0.0%` | `4.2%` | `5.2%` | `1,689 vs 2,254` |
| `L3B_R_sort` (orth) | Llama-8B | N/A | `+0.002 (+0.1%)` | **0/3** | **0/3** | `4.2%` | `8.3%` | `4.2%` | `3,764 vs 5,198` |
| `L3B_R_xor` (orth) | Qwen3-4B | N/A | `+0.101 (+7.9%)` | **0/3** | **0/3** | `3.1%` | `5.2%` | `0.0%` | `1,689 vs 2,254` |
| `L3B_R_xor` (orth) | Llama-8B | N/A | `+0.094 (+8.5%)` | **0/3** | **0/3** | `1.0%` | `1.0%` | `0.0%` | `3,763 vs 5,198` |

- **Pooled Track 1 Discovery (`18` dependent vs `12` orthogonal):** **18/18 (100.0%) Top-1 exact scaffold recovery**, **`AUROC = 1.0000`** (`ΔNLL` and `rel%`), **`0.0%` FPR (`0/12`)** under both `abs035` and `rel15`. Recall was **`55.6%`** under original `abs035` (diluted by deterministic bracket/comma syntax tokens) and **`88.9%`** under dimensionless `rel15` (only `w101 Q_perm` fell just below `15%`, at `+12.5%` Qwen / `+11.0%` Llama).
- **Meta-Level Causal Double Dissociation (`KO -O_P1`):** Knocking out `O_P1` collapsed `L3A_Q_shift` (`P1→P2`) from `+0.415 → +0.089` (Qwen) and `+0.403 → +0.055` (Llama), rejecting `6/6`, while leaving `L3A_Q_perm` (`P3→P4`) **100% invariant** (`+0.343 → +0.343` Qwen; `+0.231 → +0.231` Llama).
- **World-Level Second-Order Specificity Gap (`(F11 − TTT)_dep − (F11 − TTT)_orth` at `N=24`):**
  - `Qwen3-4B`: **`+39.6% ± 11.3%`** across all 3 `Q` tasks (`+55.2% ± 14.8%` on `Q_shift + Q_cond`), positive in `3/3` worlds.
  - `Llama-3.1-8B-Instruct`: **`+41.7% ± 1.6%` (95% CI ±3.9%)** across all 3 `Q` tasks (`+57.8% ± 6.8%` on `Q_shift + Q_cond`), positive in `3/3` worlds.

### 3.2 Prominent Failures in Exp C & D (Reported Without Omission)
1. **High-Complexity Residual Failure (`L3A_Q_perm`):** Even when IC-MDL recovered `['P3', 'P4']` **6/6 times**, compiling the non-additive coordinate permutation + sign-flip residual from `N=24` raw pairs scored only **`5.2%` (Qwen) / `7.3%` (Llama)**. Scaffold reuse accelerates learning *only when the residual mapping `z → y` lies within the few-shot inductive bias of the adapter*.
2. **Low-N Optimization Collapse (`Qwen3-4B w101 L3A_Q_shift`):** Reached `38%` at `N=8` before collapsing to `0%` at `N=24` (whereas `w202`/`w303` reached `62%`/`34%` and `Llama-3.1-8B` reached `56%/81%/53%`).
3. **Operator-Fidelity Threshold for Discovery (`Llama-3.1-8B` Track 2 `L3A_QS1`):** While `Qwen3-4B` passed `3/3` worlds (`ΔNLL = +0.366`, `F11 = 51.0%` vs `0.0%` TTT, repaired `RS1 = +0.036`, `0%` FPR), `Llama-3.1-8B` succeeded on `w101` (`+0.396`, `28.1%`) but **failed discovery on `w202` (`-0.082`) and `w303` (`-0.047`)**, dropping pooled Track 2 AUROC to **`0.750`**. Mechanism: `Llama-3.1-8B`'s Track 2 atomic accuracy was lower (`75.0%/55.2%/44.8%` vs Qwen's `86.5%/74.0%/36.5%`), so noisy intermediate rollouts $z = O_{S1}(O_{S2}(x))$ corrupted the `m=6` leave-one-out compression signal.

---

## 4. Track 2 `SemCompWorld`: Neural Operators vs. Strengthened Neuro-Symbolic `B3b_ExecLib_Hybrid` (Exp D)

| Task | `Qwen3-4B` `F11` | `Qwen3-4B` `B3b_Hybrid` | `Llama-8B` `F11` | `Llama-8B` `B3b_Hybrid` |
|---|---:|---:|---:|---:|
| `L1_S1` | `86.5% ± 3.6%` | **`66.7%` (`py=2/3`, `100%` when compiled!)** | `75.0% ± 5.4%` | `0.0%` (`py=0/3`) |
| `L1_S2` | `74.0% ± 14.8%` | `0.0%` (`py=0/3`) | `55.2% ± 4.8%` | `0.0%` (`py=0/3`) |
| `L1_S3` | `36.5% ± 3.6%` | `0.0%` (`py=0/3`) | `44.8% ± 15.4%` | `0.0%` (`py=0/3`) |
| `L2_S1_S2` (unseen) | `52.1% ± 10.0%` | `0.0%` | `47.9% ± 6.5%` | `0.0%` |
| `L2_S2_S1` (unseen) | `64.6% ± 19.1%` | `0.0%` | `43.8% ± 6.2%` | `0.0%` |
| `L2_S1_S3` (unseen) | `30.2% ± 10.0%` | `0.0%` | `30.2% ± 12.6%` | `0.0%` |
| `L3A_QS1` (`N=24`) | `51.0%` (`3/3 rel15`, TTT `0%`) | — | `9.4%` (`1/3 rel15`, TTT `0%`) | — |
| `L3B_RS1` (repaired orth) | `0.0%` (`0/3 rel15`, TTT `0%`) | — | `0.0%` (`0/3 rel15`, TTT `0%`) | — |

**Honest Boundary:** When Python synthesis succeeds (`Qwen3-4B L1_S1` `w202`/`w303`), neuro-symbolic `B3b_ExecLib_Hybrid` achieves **100.0%**, strictly outperforming compiled neural operators (`86.5%`). However, programmatic synthesis proved brittle (`2/18` overall; `0/9` on `Llama-3.1-8B`), leaving compiled neural operators with a much wider reliability envelope across messy semantic rules and zero-shot compositions.

---

## 5. Empirical Scaling Laws & The Self-Limiting Regime Boundary (C4)

### 5.1 Compositional Error Propagation Law ($D \in \{2, 3, 4\}$)

| Model | `D=2` (`F10` / pred) | `D=3` (`F10` / pred) | `D=4` (`F10` / pred) | Chain Correlation (`F10` / `F11`) | RMSE (`F10` / `F11`) | Implied $D_{50}$ (`F10` vs `F11`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` | `96.9% / 96.2%` | `97.4% / 94.4%` | `93.2% / 90.8%` | `r = 0.684 / 0.638` | `3.74 / 6.24 pp` | **`44.0` vs `20.1` hops** |
| `Meta-Llama-3.1-8B` | `86.8% / 86.3%` | `85.9% / 79.4%` | `82.3% / 79.4%` | `r = 0.830 / 0.812` | `13.43 / 12.82 pp` | **`12.6` vs `6.9` hops** |

Empirical multi-hop accuracy closely tracks $\hat{A}(D) = \prod_{j=1}^D a_j$ (slightly outperforming independence by `+1.5 to +4.8 pp` because input-difficulty errors are positively correlated across hops). Dropping QR-orthogonality (`F10`) roughly **doubles** the compositional depth horizon $D_{50} = \ln(0.5)/\ln(\bar{a})$.

### 5.2 Exhaustive Library-Size Routing Law & Scale-Invariant Crossover $|L|^*$

| Model | `|L|=2` | `|L|=4` | `|L|=6` | `|L|=8` | Quadratic Fit $C_{\text{route}}(|L|) = \alpha |L|^2$ | `R²` | `C_delta` | `C_TTT (N=24)` | **Break-Even `|L|^*`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3-4B` | `69.1 TF` | `252.9 TF` | `562.4 TF` | `994.9 TF` | `15.58 · |L|²` TF | `0.99987` | `792 TF` | `2,254 TF` | **`9.7` operators** |
| `Meta-Llama-3.1-8B` | `142.5 TF` | `523.7 TF` | `1,164.3 TF` | `2,059.3 TF` | `32.25 · |L|²` TF | `0.99987` | `1,930 TF` | `5,198 TF` | **`10.1` operators** |

**Central Scaling Insight:** Because exhaustive 2-hop probe routing grows quadratically with $|L|$ while both $C_{\text{route}}$ and $C_{\text{TTT}}$ scale linearly with model parameter count $N_{\text{params}}$, **the critical library size $|L|^* = \sqrt{(C_{\text{TTT}} - C_\delta)/\alpha} \approx 10$ operators is nearly invariant to model scale!** Beyond $|L| \approx 10$, exhaustive neural discovery becomes **strictly self-limiting**, consuming more compute than learning from scratch.

---

## 6. Direct Bridge to Phase 2 (Self-Accelerating vs. Self-Limiting Capability Accumulation)

These 6 confirmatory replications cleanly redirect Phase 2 away from parameter-space orthogonality and toward the **exact computational conditions for sustained positive returns**:
1. **Architecture:** Drop QR-orthogonality; standardize on **unconstrained step-gated modular LoRA (`F10_Gate_LoRA`)**, doubling $D_{50}$ and boosting atomic fidelity (which in turn improves IC-MDL discovery SNR on noisy domains like `Llama` Track 2!).
2. **Core Bottleneck to Solve:** Replace $O(|L|^2)$ exhaustive enumeration ($|L|^* \approx 10$) with an **Amortized Learned Sub-Quadratic Router** ($O(|L|)$ / $O(1)$ retrieval + top-$k$ IC-MDL verification) tested across growing libraries $|L| \in \{4, 8, 16, 32\}$, measuring routing recall, compositional error propagation, and full-lifecycle TFLOPs against exhaustive search and scratch learning at matched accuracy.
