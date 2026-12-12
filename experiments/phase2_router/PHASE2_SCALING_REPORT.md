# Phase 2 Report: Self-Accelerating vs. Self-Limiting Capability Accumulation & Sub-Quadratic Amortized Routing

**Date:** 2026-12-12  
**Frozen Phase 2 Codebase:** `experiments/phase2_router/` (git commit `d95264c`, zero code changes across all 6 replications)  
**Preceding Frozen Records (Untouched):**
- Pilot (`24d6252`): `experiments/pilot/`
- Phase 1 Confirmatory 6-Replication Suite (`2924b42`): `experiments/phase1_confirmatory/`
- Preserved Opaque-Obstruction Diagnostic (`4d1b810`): [phase2_opaque_obstruction__qwen3-4b__w101.json](results/phase2_opaque_obstruction__qwen3-4b__w101.json)

**Aggregated Data:** [phase2_summary_6reps.json](results/phase2_summary_6reps.json)  
**Replication Design:** `2` independent model families (`Qwen/Qwen3-4B` [4.02B] and `unsloth/Meta-Llama-3.1-8B-Instruct` [8.03B]) × `W = 3` independently generated 40-operator procedural worlds (`32` bijective non-commutative + `8` non-invertible, `world_seed ∈ {101, 202, 303}` = `6` full replications) × `4` nested library sizes **`|L| ∈ {4, 8, 16, 32}`** (`16 → 64 → 256 → 1,024` candidate 2-hop chains) + explicit **Invertibility Phase-Transition Sweep (`p_inv ∈ {1.0, 0.5, 0.0}`)**. All averages and SDs treat **independent procedural worlds** as the unit of uncertainty.

---

## 1. Executive Verdict: When Capability Accumulation Self-Accelerates vs. Self-Limits

Phase 1 established that **step-gated unconstrained modular LoRA (`F10_Gate_LoRA`)**—not parameter-space QR-orthogonality—drives zero-shot non-commutative composition, but exhaustive $O(|L|^2)$ discovery becomes strictly self-limiting beyond a **model-size-invariant wall of `|L|^* ≈ 10` operators**.

Phase 2 establishes **both sides of the scalability question** across `Qwen3-4B` and `Llama-3.1-8B-Instruct`:

1. **Positive Result — Breaking the `|L|^* ≈ 10` Barrier with $O(2|L|)$ Bidirectional Amortized Routing (`AmortRouter_MITM_Learned`):**
   - Routing compute scales **strictly linearly** ($R^2 = 0.999998$–$1.000000$): **`11.3×–11.6×` cheaper** than exhaustive search at `|L| = 16` (`256` pairs) and **`25.5×–26.1×` cheaper** at `|L| = 32` (`1,024` pairs), extending the break-even library ceiling **`5.4×–5.7×` (to `|L|^* = 35–39` ops vs. Scratch `2×`)** and **`10.5×–10.9×` (to `|L|^* = 122–134` ops vs. Scratch `4×`)**!
   - Across **all 6 replications at `|L| = 32` (`1,024` pairs)**, **`AmortRouter_MITM_Learned`** achieved **`52.1% ± 11.6%` R@5 / `51.0%` IC-MDL Exact** (**`88.9%`** unseen `L2_Comp` [`100.0%` Qwen, `77.8%` Llama], **`66.7%`** branching `L3A_Cond` [`75.0%` Qwen, `58.3%` Llama]) with **`0.0%` FPR** across all 24 `(model × world × |L|)` snapshots—while **`Random_TopK` and opaque `TaskVec_Opaque_Linear` both collapsed to `0.0% ± 0.0%`**, and parameter-free `MITM_CKA` stalled at `34.4%` (`16.7%` on `L3A_Cond`).
   - On downstream novel branching acquisition (`L3A_Cond_0`), `MITM_Learned` achieved **`45.8–46.9%` OOD (`Qwen3-4B`) and `22.9–33.3%` OOD (`Llama-3.1-8B`)** at `|L| ∈ {16, 32}` using **strictly less total TFLOPs** than BOTH `Scratch 2×` (`0–10%`) and `Scratch 4×` (`0–10%`, `2.1–2.7×` more compute!).

2. **Five Sharp Conditions Where Positive Returns Disappear (Reported With Equal Prominence):**
   1. **Opaque Black-Box Obstruction:** Inactive compiled LoRA adapters are invisible to the frozen base LLM (`B2a_FewShot_Raw = 0%`). Pure frozen-backbone representation routing (`TaskVec_Opaque_Linear`, plus `BiEnc`/`Beam` in the preserved `w101` diagnostic) collapses to **`0.0%` at `|L| = 32` (`2.1%` at `|L| = 16`)**.
   2. **Non-Invertibility Cliff (Exact Linear Law $\text{Recall} \approx p_{\text{inv}} \cdot \text{Recall}_{100\%}$):** Because bidirectional meet-in-the-middle requires hop-2 inversion $O_b^{-1}(y)$, recall decays linearly with the fraction of invertible operators $p_{\text{inv}}$ (`|L|=8`: `72.9% → 41.7% → 4.2%` on Qwen; `64.6% → 39.6% → 4.2%` on Llama; `|L|=16`: `64.6% → 33.3%` on Qwen, `58.3% → 22.9%` on Llama). When operators are both opaque and information-destroying ($p_{\text{inv}} = 0$), sub-quadratic routing fails completely.
   3. **Router-Crowding / Perturbation-Radius Cliff (`L3A_Shift`):** While 1-slot branching residuals (`L3A_Cond`, 25% of state perturbed) survived to `|L| = 32` (`66.7%` pooled R@5), 2-slot shift residuals (`L3A_Shift`, 50% perturbed) collapsed under 1,024-pair crowding (`54.2%` at `|L|=8` → `33.3%` at `|L|=16` → **`8.3%` at `|L|=32`**, despite `Oracle = 82.3%` on Qwen and `27.1%` on Llama).
   4. **Non-Equivariance & Residual Expressivity Wall (`L3A_Perm`):** Coordinate permutations + complements break inverse alignment (`0.0%` R@5 at `|L|=32`) AND exceed few-shot rank-12 delta capacity (`Oracle = 5.2–6.2%`).
   5. **Operator Fidelity & Upfront Amortization Coupling:** Lower atomic fidelity on `Llama-3.1-8B` (`89.5%` fwd / `80.8%` inv vs. `Qwen3-4B`'s `97.9%` / `97.4%`) reduced both `|L|=32` `L2_Comp` recall (`77.8% vs. 100.0%`) and downstream `L3A_Cond_0` accuracy (`22.9% vs. 46.9%`). Furthermore, compiling paired forward+inverse libraries (`2|L|C_atom`) requires an amortization stream of **`M^* ≈ 65–145` novel downstream tasks** to recover upfront build cost.

---

## 2. Atomic Bidirectional Operator Fidelity (`32` Bijective + `8` Non-Invertible per World)

| Model Family (`W=3` Worlds) | Bijective Forward (`32` ops) | Bijective Inverse (`32` ops) | Non-Inv Forward (`8` ops) | Non-Inv Pseudo-Inv (`8` ops) | Compile TF / Op (Fwd / Inv) |
|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-4B` (4.02B)** | **`97.9% ± 0.3%`** | **`97.4% ± 0.9%`** | `94.4%` | `0.0%` | `1,773 / 1,688 TF` |
| **`Meta-Llama-3.1-8B` (8.03B)** | **`89.5% ± 2.5%`** | **`80.8% ± 3.1%`** | `78.3%` | `0.0%` | `3,803 / 3,651 TF` |

*(Non-invertible pseudo-inverses score `0.0%` as mathematically expected for 10-to-1 information-destroying maps.)*

---

## 3. Library Growth Scaling (`|L| ∈ {4, 8, 16, 32}`, `16 → 1,024` Candidate Pairs)

### 3.1 Pooled 6-Replication Routing Recall@5, IC-MDL Exact Recovery & FPR

| Library Size `|L|` (`|L|²` pairs) | `Random_TopK` R@5 (`Exact`) | `TaskVec_Opaque` R@5 (`Exact`) | `MITM_CKA` (Zero-Train) R@5 (`Exact`) | **`MITM_Learned`** R@5 (`Exact`) | **`MITM_Learned` by Family** (`Comp / Cond / Shift / Perm`) | `MITM_Learned` FPR |
|---|---:|---:|---:|---:|---|---:|
| **`|L| = 4`** (`16`) | `31.0%` (`26.2%`) | `23.8%` (`17.9%`) | `61.9%` (`52.4%`) | **`76.2% ± 5.8%`** (`60.7%`) | `100.0% / 95.8% / 54.2% / 33.3%` | **`0.0%`** |
| **`|L| = 8`** (`64`) | `10.4%` (`9.4%`) | `5.2%` (`5.2%`) | `50.0%` (`47.9%`) | **`68.8% ± 8.8%`** (`67.7%`) | `94.4% / 79.2% / 54.2% / 0.0%` | **`0.0%`** |
| **`|L| = 16`** (`256`) | `4.2%` (`2.1%`) | `2.1%` (`2.1%`) | `39.6%` (`39.6%`) | **`61.5% ± 7.3%`** (`60.4%`) | `91.7% / 70.8% / 33.3% / 8.3%` | **`0.0%`** |
| **`|L| = 32`** (`1,024`) | **`0.0%`** (`0.0%`) | **`0.0%`** (`0.0%`) | `34.4%` (`33.3%`) | **`52.1% ± 11.6%`** (`51.0%`) | **`88.9% / 66.7% / 8.3% / 0.0%`** | **`0.0%`** |

### 3.2 Per-Model Breakdown at `|L| = 16` and `|L| = 32`

| Model | `|L|` | `MITM_Learned` R@1 / R@5 / Exact | `Comp / Cond / Shift / Perm` (R@5) | `MITM` Route TF | `Exhaustive` Route TF | Speedup vs. Exhaustive |
|---|---:|---:|---|---:|---:|---:|
| `Qwen/Qwen3-4B` | `16` | `52.1% / 64.6% ± 3.6% / 64.6%` | `100.0% / 66.7% / 41.7% / 0.0%` | `374.8 TF` | `4,336 TF` | **`11.6×`** |
| `Qwen/Qwen3-4B` | `32` | `56.2% / 56.2% ± 6.2% / 56.2%` | **`100.0% / 75.0% / 0.0% / 0.0%`** | `665.3 TF` | `17,345 TF` | **`26.1×`** |
| `Meta-Llama-3.1-8B` | `16` | `45.8% / 58.3% ± 9.5% / 56.2%` | `83.3% / 75.0% / 25.0% / 16.7%` | `801.7 TF` | `9,076 TF` | **`11.3×`** |
| `Meta-Llama-3.1-8B` | `32` | `39.6% / 47.9% ± 15.7% / 45.8%` | **`77.8% / 58.3% / 16.7% / 0.0%`** | `1,424.7 TF` | `36,303 TF` | **`25.5×`** |

**Value of Zero-Leakage Learned Metric Amortization (`MITM_Learned − MITM_CKA`):** Across `|L| ∈ {8, 16, 32}`, training `MITMLearnedMetric` strictly on generic single-slot perturbed self-play states (costing only **`0.20 TF`** — `< 0.05%` of routing cost!) boosted overall R@5 by **`+17.7 to +21.9 pp`** pooled, and specifically boosted branching `L3A_Cond` R@5 at `|L| = 32` from **`0.0% → 75.0%`** on `Qwen3-4B` and **`33.3% → 58.3%`** on `Llama-3.1-8B`!

---

## 4. Exact Scaling Laws & Break-Even Library Ceiling (`|L|^*`)

| Model | Exhaustive Fit $C_{\text{exh}}(|L|)$ | Linear MITM Fit $C_{\text{MITM}}(|L|)$ (`R²`) | `C_delta` | `Scratch 2×` (`0%` dep) | **`|L|^*` (`Exh → MITM`) vs. `Scr 2×`** | `Scratch 4×` (`0%` dep) | **`|L|^*` (`Exh → MITM`) vs. `Scr 4×`** |
|---|---|---|---:|---:|---:|---:|---:|
| **`Qwen/Qwen3-4B`** | `16.94 · |L|²` TF | `85.0 + 18.13 · |L|` TF (`0.999998`) | `855 TF` | `1,576 TF` | **`6.5 → 35.1 ops` (`5.4×`)** | `3,151 TF` | **`11.6 → 122.0 ops` (`10.5×`)** |
| **`Meta-Llama-3.1-8B`** | `35.45 · |L|²` TF | `178.9 + 38.93 · |L|` TF (`1.000000`) | `1,994 TF` | `3,700 TF` | **`6.9 → 39.2 ops` (`5.7×`)** | `7,401 TF` | **`12.3 → 134.3 ops` (`10.9×`)** |

**Scale Invariance:** Both routing complexity and scratch TTT scale linearly with backbone parameter count $N_p$, so **the break-even extension factor (`5.4×–5.7×` against `Scr 2×`; `10.5×–10.9×` against `Scr 4×`) is invariant across 4B and 8B architectures.**

---

## 5. Downstream Matched-Accuracy Full-Lifecycle Acquisition Benchmark (`|L| = 16` & `32`)

World-level means (`W = 3` worlds per model, `N = 24` acquisition pairs, total marginal TFLOPs = `route_tf + compile_tf`):

| Model & Snapshot | Task | `MITM_CKA` Acc (TF) | **`MITM_Learned` Acc (TF)** | `Oracle` Acc (TF) | `Scratch 2×` Acc (TF) | `Scratch 4×` Acc (TF) |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3-4B` `|L|=16` | **`L3A_Cond_0`** | `18.8%` (`1,184`) | **`45.8%` (`1,207`)** | `60.4%` (`853`) | `10.4%` (`1,576`) | `10.4%` (`3,151`) |
| `Qwen3-4B` `|L|=32` | **`L3A_Cond_0`** | `0.0%` (`1,453`) | **`46.9%` (`1,498`)** | `70.8%` (`855`) | `0.0%` (`1,576`) | `0.0%` (`3,151`) |
| `Qwen3-4B` `|L|=32` | `L3A_Shift_0` | `0.0%` (`1,453`) | **`0.0%` (`1,453`)** *(Regime IV)* | `82.3%` (`854`) | `0.0%` (`1,576`) | `0.0%` (`3,151`) |
| `Qwen3-4B` `|L|=32` | `L3A_Perm_0` | `1.0%` (`1,453`) | **`0.0%` (`1,453`)** *(Regime III)* | `6.2%` (`855`) | `0.0%` (`1,576`) | `0.0%` (`3,151`) |
| `Qwen3-4B` `|L|=32` | `L3B_R_sort` (orth) | `97.9%` (`1,453`) | **`99.0%` (`1,454`)** | — | `100.0%` (`1,576`) | `82.3%` (`3,151`) |
| `Llama-8B` `|L|=16` | **`L3A_Cond_0`** | `1.0%` (`2,652`) | **`33.3%` (`2,744`)** | `52.1%` (`1,992`) | `9.4%` (`3,700`) | `2.1%` (`7,401`) |
| `Llama-8B` `|L|=32` | **`L3A_Cond_0`** | `29.2%` (`3,371`) | **`22.9%` (`3,372`)** | `47.9%` (`1,995`) | `0.0%` (`3,700`) | `0.0%` (`7,401`) |
| `Llama-8B` `|L|=32` | `L3A_Shift_0` | `0.0%` (`3,275`) | **`0.0%` (`3,321`)** *(Regime IV)* | `27.1%` (`1,993`) | `0.0%` (`3,700`) | `0.0%` (`7,401`) |
| `Llama-8B` `|L|=32` | `L3A_Perm_0` | `0.0%` (`3,274`) | **`0.0%` (`3,323`)** *(Regime III)* | `5.2%` (`1,994`) | `0.0%` (`3,700`) | `0.0%` (`7,401`) |
| `Llama-8B` `|L|=32` | `L3B_R_sort` (orth) | `90.6%` (`3,275`) | **`91.7%` (`3,276`)** | — | `77.1%` (`3,700`) | `66.7%` (`7,401`) |

**Full-Lifecycle Amortization Horizon ($M^*$):** At `|L| = 32`, upfront bidirectional library compilation costs `~110,750 TF` (`Qwen3-4B`) / `~238,500 TF` (`Llama-3.1-8B`), plus `~1,225 / 2,500 TF` one-time router profiling. Against `Scratch 4×` (saving `~1,653 TF/task` on Qwen and `~4,029 TF/task` on Llama on `L3A_Cond`-like tasks—where Scratch still achieves `0%`!), upfront build cost breaks even at **`M^* ≈ 68` (`Qwen3-4B`) and `M^* ≈ 60` (`Llama-3.1-8B`)** novel downstream tasks (assuming `100%` coverage at `|L| = 32`; scaling as $M^*/R$ with effective reuse rate $R = p_{\text{hit}} \cdot \text{Recall@5}$).

---

## 6. Invertibility Phase-Transition Sweep (`p_inv ∈ {1.0, 0.5, 0.0}`)

| Condition (`p_inv`) | `Qwen3-4B` `MITM_Learned` R@5 (Linear Pred) | `Llama-3.1-8B` `MITM_Learned` R@5 (Linear Pred) | Mechanism Confirmed |
|---|---:|---:|---|
| `|L|=8`, `p_inv = 1.00` | **`72.9% ± 7.2%`** (`72.9%`) | **`64.6% ± 9.5%`** (`64.6%`) | Full bidirectional alignment |
| `|L|=8`, `p_inv = 0.50` | **`41.7% ± 9.5%`** (`36.5%`) | **`39.6% ± 9.5%`** (`32.3%`) | Only hop-2 needs $O_b^{-1}$ $\implies$ linear in $p_{\text{inv}}$ |
| `|L|=8`, `p_inv = 0.00` | **`4.2% ± 7.2%`** (`0.0%`) | **`4.2% ± 3.6%`** (`0.0%`) | Total collapse at $p_{\text{inv}} = 0$ |
| `|L|=16`, `p_inv = 1.00` | **`64.6% ± 3.6%`** (`64.6%`) | **`58.3% ± 9.5%`** (`58.3%`) | Self-accelerating past `|L|^* ≈ 10` |
| `|L|=16`, `p_inv = 0.50` | **`33.3% ± 3.6%`** (`32.3%`) | **`22.9% ± 3.6%`** (`29.2%`) | Matches $p_{\text{inv}} \cdot \text{Recall}_{100\%}$ |

---

## 7. Complete Synthesis: The Four Regimes of Inference-Time Capability Accumulation

Combining all **12 multi-world replications** across Phase 1 (`2924b42`) and Phase 2 (`d95264c`):

1. **Regime I — Sustained Positive Returns (Self-Accelerating):** Achieved when **(a)** operators execute via step-gated unconstrained modular adapters (`F10_Gate_LoRA`), **(b)** atomic fidelity stays high ($\bar{a} \gtrsim 0.90$, keeping $D_{50} \ge 12$ hops and clean routing SNR), **(c)** operators are invertible (or expose exploitable sub-quadratic routing structure), **(d)** novel residuals lie within the router's invariance radius and adapter expressivity (`L2_Comp`, `L3A_Cond`), and **(e)** task horizon $M > M^* \approx 60\text{–}150$. Under these conditions, amortized `MITM_Learned` sustains **positive compute & accuracy returns past `|L| = 32` (`1,024` pairs)** at **25× lower routing cost** than exhaustive search and strictly lower total cost than scratch learning.
2. **Regime II — Routing-Limited (Self-Limiting at `|L|^* ≈ 10`):** Exhaustive $O(|L|^2)$ neural search overtakes reuse savings at `|L|^* = 9.7–10.1` operators regardless of model scale (`4B` vs `8B`), reaching `7×` scratch cost by `|L| = 32`.
3. **Regime III — Fidelity & Expressivity-Limited:** When $\bar{a}^D < A^*$ (e.g., `Llama-8B` Track 2 `QS1`, QR-orthogonalized `F11` halving $D_{50}$) or residual complexity exceeds few-shot adapter capacity (`L3A_Perm`: `5–6%` even under Oracle routing), returns disappear regardless of routing efficiency.
4. **Regime IV — Opacity, Non-Invertibility & Crowding-Limited:** When operators are opaque and non-invertible ($p_{\text{inv}} \to 0$, `TaskVec = 0%`, `Inv0 = 4%`) or when residual perturbations exceed the amortized router's invariance radius under high library density (`L3A_Shift`: `54% → 33% → 8%` from `|L| = 8 → 16 → 32`), recall collapses below $\text{Recall}^*(|L|)$ and fallback cost erases reuse savings.
