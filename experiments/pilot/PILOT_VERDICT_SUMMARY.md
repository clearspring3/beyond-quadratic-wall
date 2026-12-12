# Pilot Verdict Summary: Second-Order Inference-Time Capability Accumulation (`Qwen/Qwen3-4B`)

**Backbone:** `Qwen/Qwen3-4B` (frozen base weights $\theta_0$, 4.02B params, 36 layers, target layers `[12..34]` step 2, `rank=12`, `alpha=24.0`, `float32` adapter master weights)  
**Total Pilot Spend (including G0 calibration catch + Track 1 + Track 2):** `~15.6 CU` (`1,012.32 → 996.74 CU`; `0` active sessions)  
**Overall Verdict:** **PROCEED TO INDEPENDENT REPLICATION (`Meta-Llama-3.1-8B-Instruct`) & PROBE GENERALIZATION** — All 6 preregistered gates (`G0`–`G5`) cleared on `Qwen/Qwen3-4B`, with two clearly documented engineering/methodological limitations to tighten before scaling.

---

## 1. Gate-by-Gate Audit Against Frozen `PREREGISTRATION.md`

### Gate G0 — Benchmark Validity (`SymCompWorld`, mod-10 parity-disjoint OOD `(a+b)%2 == 1`) → **PASS**
- `B0_ZeroShot`: **`0.0%`** across all 7 calibration families (`L1_P1`, `L1_P2`, `L2_P1_P2`, `L2_P2_P1`, `L2_P1_P3_P5`, `L3A_Q1`, `L3B_R1`).
- `B2_FewShot` (`k=6` `acq` examples): **`0.0%`** across all 7 families.
- `B1_OracleText`: **`100.0%`** on atomic ops (`L1_P1`, `L1_P2`, `L3B_R1`), **`25.0%` / `75.0%`** (mean **`50.0%`**) on 2-hop non-commutative compositions (`L2_P1_P2` / `L2_P2_P1`), and **`0.0%`** on 3-hop `L2_P1_P3_P5` and `L3A_Q1`.

### Gate G1 & Gate G4 — Zero-Shot Non-Commutative Composition + Causal Double Dissociation → **STRONG PASS (`p = 1.02e-56`)**
*(Source: `results/cap_accum_pilot__qwen3-4b__s42.json`, `n=32` unseen OOD states per family, `n=224` total)*

| Unseen OOD Composition | `M1_CompiledOp` | `B6_VanillaLoRA` (Add) | `B4_Replay` | `B3_ExecLib` | `KO(-O_P1)` | `RAND` (Norm-Matched) |
|---|---:|---:|---:|---:|---:|---:|
| **`L2_P1_P2`** | **100.0%** | 0.0% | 0.0% | 0.0% | **0.0%** | **0.0%** |
| **`L2_P2_P1`** *(reversed)* | **100.0%** | 0.0% | 0.0% | 0.0% | **0.0%** | — |
| **`L2_P3_P4`** | **78.1%** | 0.0% | 0.0% | 0.0% | **78.1%** *(0 drop)* | — |
| **`L2_P4_P3`** *(reversed)* | **90.6%** | 0.0% | 0.0% | 0.0% | **90.6%** *(0 drop)* | — |
| **`L2_P5_P6`** | **65.6%** | 0.0% | 0.0% | 0.0% | **65.6%** *(0 drop)* | — |
| **`L2_P6_P5`** *(reversed)* | **53.1%** | 0.0% | 0.0% | 0.0% | **53.1%** *(0 drop)* | — |
| **`L2_P1_P3_P5`** *(3-hop)* | **96.9%** | 0.0% | 0.0% | 0.0% | **0.0%** | — |
| **Overall (`n=224`)** | **83.5%** | **0.0%** | **0.0%** | **0.0%** | **Exact Double Dissociation** | **0.0%** |

- Paired McNemar (`M1` vs `B6_VanillaLoRA_Add`): **`+187 / -0`**, **`p = 1.02 × 10^-56`**.

### Gate G2 — Second-Order Compounding Acceleration (Dependent `Q1`, `Q4` vs. Orthogonal `R1`) → **PASS WITH HONEST ERROR-COMPOUNDING CAVEAT**
*(All arms receive strictly black-box `(x, y)` `acq` pairs — ZERO decomposition hints!)*

| Novel Hidden Task | Probe Discovery (`4` ex) | `KO(-O_P1)` Probe | `M1_Lk_Raw` *(format-matched!)* | `M1_Lk_Trace` | `B5_MatchedTTT` *(Scratch)* | `B4_Replay_Warm` *(knew P1–P6!)* | `B3_ExecLib` |
|---|---|---|---|---|---|---|---|
| **`L3A_Q1`** *(dep: `P1→P2+[+1,0,-1,0]`)* | **`['P1','P2']`** (`1.000`, `32.3s`) | **`None`** (`0.417`) | `N=4:16%` / `N=8:69%` / `N=16:72%` / **`N=32:75%`** (`1,515 TF`) | **`N=4:94%`** (`348 TF`) / `N=16:91%` (`1,245 TF`) | `0% / 0% / 0% / 0%` (`2,521 TF`) | `0% / 0% / 0% / 0%` (`2,521 TF`) | `0.0%` |
| **`L3A_Q4`** *(dep: `P2→P6+[0,0,0,y0%3]`)* | **`['P2','P6']`** (`0.917`, `73.3s`) | **`['P2','P6']`** (`0.917`) | **`N=4:34%`** (`274 TF`) / `N=32:28%` (`1,567 TF`) | `N=16:28%` (`1,295 TF`) | `0% / 0% / 0% / 0%` (`2,521 TF`) | `0% / 0% / 0% / 0%` (`2,521 TF`) | `0.0%` |
| **`L3B_R1`** *(orth: `sort_span`)* | **`None`** (`0.500`, `165s`) | **`None`** (`0.333`) | `0% / 0% / 0% / 3%` (`1,447 TF`) | *(fallback)* | `0% / 0% / 3% / 16%` (`2,521 TF`) | `3% / 3% / 3% / 6%` (`2,521 TF`) | — |

- **Key Scientific Insight:** Even though `B4_Replay` already achieved `100%` on `L1_P1` and `100%` on `L1_P2` inside its monolithic LoRA weights, warm-starting `B4_Replay` on `L3A_Q1` produced **`0.0%`** OOD accuracy (`2,521 TF`). By contrast, `M1_CompiledOp`—because its acquired capabilities are modular, QR-orthogonal, invocable operators—achieved **exact meta-level double dissociation** (`-O_P1` killed `Q1` discovery while leaving `Q4` discovery intact), **clean specificity crossover** (`+75 pts` on `Q1`, `+28–34 pts` on `Q4`, `-13 pts` on orthogonal `R1`), and **40–86% lower total marginal compute** (including routing FLOPs!).

### Gate G3 — Full-Lifecycle Amortized Cost Across 13 Track-1 Curriculum Tasks → **STRONG PASS**
*(Source: `results/ledger_*__qwen3-4b__s42.jsonl`, including ALL compile + route + infer FLOPs)*

- **`M1_CompiledOp`:** `84.9%` (`353/416`) total OOD solved; amortized cost dropped monotonically **`74.28 → 67.75 → 39.52 TF/solved`** (`-46.8%`, `43.65 MB` storage).
- **`B6_VanillaLoRA`:** `44.5%` (`185/416`) total OOD solved; amortized cost *rose* **`67.09 → 72.30 → 74.34 TF/solved`**.
- **`B4_Replay`:** `39.2%` (`163/416`) total OOD solved; amortized cost *rose* **`64.99 → 80.27 → 81.96 TF/solved`**.

### Gate G5 — Track 2 Sub-Symbolic `SemCompWorld` (Unseen Entities & Paraphrases vs. `B3_ExecLib`) → **STRONG PASS**

| Sub-Symbolic OOD Family | `M1_CompiledOp` | `B3_ExecLib` (Python) | `B1_OracleText` | `B0_ZeroShot` |
|---|---:|---:|---:|---:|
| **`L1_S1`** *(Entity Ontology)* | **90.6%** | 0.0% | 0.0% | 0.0% |
| **`L1_S2`** *(Implicit Sentiment)* | **84.4%** | 0.0% | 15.6% | 0.0% |
| **`L1_S3`** *(Causal Order)* | **53.1%** | 0.0% | 12.5% | 0.0% |
| **`L2_S1_S2`** *(Unseen 2-hop)* | **59.4%** | 0.0% | 3.1% | — |
| **`L2_S2_S1`** *(Reversed 2-hop)* | **71.9%** | 0.0% | 0.0% | — |
| **`L2_S1_S3`** *(Unseen 2-hop)* | **50.0%** | 0.0% | 0.0% | — |
| **`L3A_QS1`** *(Hidden Novel Dep)* | **Probe `1.000`**, `M1_Lk_Raw(N=16) = 21.9%` | — | — | `B5_TTT(N=16) = 0.0%` |

---

## 2. Honest Limitations & What Must Be Tightened Before Claiming Victory
1. **Multiplicative error compounding (`Q4`, `L3A_QS1`):** When base operators have imperfect OOD accuracy (`P6 = 56.2%`, `S1→S2 = 59.4%`), chaining 3 steps (`O_1 → O_2 → O_res`) multiplies errors (`28–34%` on `Q4`, `21.9%` on `QS1`), and raw residual learning of input-dependent twists (`y0 % 3`) lags constant shifts (`[+1,0,-1,0]`).
2. **Scope of the residual-compressibility probe:** Probing 1-hop/2-hop chains via modular coordinate residual entropy is clean and non-cheating for shift/affine residuals, but for a publication-grade claim we must also test a **domain-general probe** (e.g., neural/LLM residual predictability or learned router) and include **non-additive compositions** like `Q2` (conditional branching) and `Q3` (inverse).
3. **Cross-family replication & `L3B_RS1` / `L3B_R3` completion:** Must replicate independently on **`Meta-Llama-3.1-8B-Instruct`** (different architecture, no QK-Norm, 2× scale) and complete `L3B_R3` + `L3B_RS1` (after fixing the 1-card indexing bug in `s4`).
