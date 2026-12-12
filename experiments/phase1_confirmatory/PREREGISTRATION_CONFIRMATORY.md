# Confirmatory Preregistration: Adversarial Validation & Scaling Laws of Second-Order Inference-Time Capability Accumulation

**Status:** FROZEN PRIOR TO ANY CONFIRMATORY GPU EXECUTION  
**Immutable Pilot Record:** `experiments/pilot/` (frozen at git commit `24d6252`; never modified)  
**Confirmatory Codebase:** `experiments/phase1_confirmatory/`  
**Backbones (Two Independent Families):**
1. `Qwen/Qwen3-4B` (4.02B, 36L, QK-Norm, BF16)
2. `unsloth/Meta-Llama-3.1-8B-Instruct` (8.03B, 32L, No QK-Norm, BF16)

**Independent Replication Units:** `W = 3` independently generated procedural worlds (`world_seed ∈ {101, 202, 303}`), each synthesizing **distinct algebraic rules, distinct opaque glyphs, and distinct entity/paraphrase splits** (no hardcoded single world). All aggregate CIs and hypothesis tests treat **world/seed means** as the statistical unit rather than treating correlated test examples as i.i.d.

---

## 1. Core Confirmatory Objective & Active Falsification Commitment

The pilot (`24d6252`) established preliminary evidence on one model (`Qwen3-4B`) and one hardcoded world that step-gated orthogonal operators compose zero-shot and accelerate acquiring `L3A_Q1`. However, the pilot left **five critical alternative explanations** unresolved:
1. **Domain-specific discovery probe:** The pilot's coordinate-shift entropy score assumed modular additive shifts (`y - z mod 10`).
2. **Confounded mechanisms:** Step-gating and QR-orthogonality were bundled together (`F11`) against simultaneous additive LoRA (`F00`).
3. **Representational handicap on `ExecLib`:** Pure Python `B3_ExecLib` failed `SemCompWorld` (`0%`) because Python alone cannot parse unseen English paraphrases.
4. **Information asymmetry:** `B2_FewShot` saw raw `(x -> y)` pairs rather than verified reasoning traces.
5. **Single-model, single-world, unquantified scaling:** No replication across `Llama-3.1-8B`, no world-level uncertainty, incomplete orthogonal controls (`RS1` crash), and no scaling characterization across depth $D$, library size $|L|$, or error propagation $\bar{a}^D$.

This confirmatory study **actively attempts to falsify** our central hypothesis under all five strengthened controls and aims to identify the **exact quantitative scaling regime** governing when capability accumulation accelerates vs. fails.

---

## 2. Methodological Upgrades (Frozen Before GPU Execution)

### 2.1 Domain-Agnostic Discovery Probe (In-Context MDL Compression `ΔNLL`)
Zero arithmetic, zero modulus, zero coordinate subtraction. Given `m = 6` black-box acquisition pairs $\{(x_i, y_i)\}_{i=1}^m$ for an unknown capability $Q$ and candidate operator prefix $c$ producing neural intermediate outputs $z_i^{(c)} = \mathcal{O}_c(x_i)$:
- Compute leave-one-out teacher-forced negative log-likelihood (nats/token) of the **frozen base model $\theta_0$** predicting $y_i$ in-context from raw input $x_i$ vs. transformed input $z_i^{(c)}$:
  $$\text{NLL}_{\text{base}} = -\frac{1}{m}\sum_{i=1}^m \log P_{\theta_0}\big(y_i \mid x_i, \{(x_j, y_j)\}_{j \neq i}\big), \qquad \text{NLL}(c) = -\frac{1}{m}\sum_{i=1}^m \log P_{\theta_0}\big(y_i \mid z_i^{(c)}, \{(z_j^{(c)}, y_j)\}_{j \neq i}\big).$$
- **Compression Gain:** $G(c) = \text{NLL}_{\text{base}} - \text{NLL}(c)$.
- Select $c^* = \arg\max_c G(c)$ **if and only if** $G(c^*) \ge \theta_{\text{MDL}}$ (`0.35` nats/token, frozen a priori) AND $c^*$ improves leave-one-out NLL on $\ge 4/6$ probe items (sign consistency guard against single-outlier flukes!).
- *Every* forward token spent computing $z_i^{(c)}$ and evaluating $\text{NLL}(c)$ is strictly billed to `C_route`.

### 2.2 Exact 2×2 Factorial Ablation: Step-Gating × QR-Orthogonality
Evaluated identically on unseen non-commutative compositions (`D = 2, 3, 4`) AND on **simultaneous multi-operator interference** (`K ∈ {2, 4, 6, 8}` active operators):

| Cell | Execution Mode | Parameter Subspace | What It Tests |
|---|---|---|---|
| **`F00_Add_LoRA`** | Simultaneous `W + Σ ΔW` | Unconstrained LoRA | Conventional LoRA composition |
| **`F01_Add_Ortho`** | Simultaneous `W + Σ ΔW` | QR-Orthogonal (`B_i^T B_j = 0`) | Pure subspace isolation without step-gating |
| **`F10_Gate_LoRA`** | Step-Gated `O_1 → O_2` | Unconstrained LoRA | Pure sequential step-gating without QR-orthogonality |
| **`F11_Gate_Ortho`** | Step-Gated `O_1 → O_2` | QR-Orthogonal (`B_i^T B_j = 0`) | Combined operator architecture |

**Explicit Falsification Test:** We measure both main effects (Step-Gating effect `F1* - F0*`, QR-Orthogonality effect `F*1 - F*0`) AND the **multi-operator simultaneous retention / merged-weight stress test** (when $K \in \{2, 4, 6, 8\}$ operators are merged simultaneously into base weights vs. step-gated). If `F10_Gate_LoRA >= F11_Gate_Ortho` on step-gated composition, we will report cleanly that **step-gating (not QR-orthogonality)** drives sequential composition while characterizing precisely where QR-orthogonality helps vs. hurts (e.g., simultaneous merge capacity vs. single-op expressivity!).

### 2.3 Strengthened Lethal Baselines (Compute-Matched & Information-Matched)
1. **`B1_OracleText`**: Exact ground-truth rule specification with step-by-step scratchpad instruction.
2. **`B2a_FewShot_Raw`**: $k=6$ raw `(x -> y)` pairs in context.
3. **`B2b_FewShot_Traces` (Information-Matched!)**: $k=6$ **exact verified reasoning traces** (same information used to compile `M1`!) in context.
4. **`B3a_ExecLib_PurePy`**: Synthesized pure Python skill library (from I/O + verified traces).
5. **`B3b_ExecLib_Hybrid` (Semantically Grounded Neuro-Symbolic ExecLib!)**: Given an explicit `classify_card(card_text, schema)` neural tool backed by the **same frozen base LLM** (extracting entity/sentiment/causal class from unseen OOD paraphrases) composed with synthesized Python state-transition code! Full tokens of `classify_card` + synthesis are strictly billed.
6. **`B4_Replay`**: Monolithic rank-$2r$ continually trained adapter on cumulative verified traces (information-matched!).
7. **`B5_MatchedTTT`**: Per-task TTT from scratch with **strictly $\ge$ total marginal FLOPs** (`C_acq + C_route + C_compile`).

### 2.4 Non-Additive Novel Capabilities & Repaired Orthogonal Controls
Each procedurally generated world (`seed ∈ {101, 202, 303}`) contains:
- **8 Procedural Atomic Primitives ($P_1 \dots P_8$):** Randomly generated per world from distinct non-commutative mod-10 families (rotational affine, cross-difference, parity-conditional branch, prefix accumulation, bijective scale-reverse, pairwise fold, cyclic quadratic-mix, index-weighted shift) — verified $\ge 90\%$ pairwise non-commutative!
- **Depth Sweep Compositions ($D \in \{1, 2, 3, 4\}$):** Unseen 1-hop, 2-hop (forward + reversed), 3-hop, and 4-hop chains on strictly parity-disjoint OOD inputs (`(a+b)%2 == 1`).
- **3 Diverse Dependent Novel Capabilities (Testing Beyond Additive Shifts!):**
  - `Q_shift`: $P_1 \to P_2$ + world-specific constant shift $\delta_{\text{shift}}$
  - `Q_perm`: $P_3 \to P_4$ + **non-additive coordinate permutation + sign flip** (tests whether IC-MDL `ΔNLL` discovers scaffolds WITHOUT additive shift structure!)
  - `Q_cond`: $P_2 \to P_5$ + **input-dependent conditional twist** (`+k` if `z[0] >= 5` else `-k`)
- **2 Strictly Orthogonal Novel Controls (`R_sort`, `R_xor`):** Mathematically independent of $\{P_1 \dots P_8\}$ (plus repaired multi-card `L3B_RS1` in `SemCompWorld`!).

---

## 3. Scaling-Law Quantities Preregistered for Measurement

1. **Error Propagation Scaling Law ($D \in \{1, 2, 3, 4\}$):**
   Compare empirical OOD accuracy $A_{\text{emp}}(D)$ against independent multiplicative prediction $\hat{A}(D) = \prod_{j=1}^D a_j$, measuring exact calibration error $|A_{\text{emp}}(D) - \hat{A}(D)|$ and effective horizon $D_{50} = \frac{\ln 0.5}{\ln \bar{a}}$.
2. **Library Size Scaling Law ($|L| \in \{2, 4, 6, 8\}$):**
   Measure brute-force 2-hop probe routing cost $C_{\text{route}}(|L|)$, discovery precision/recall, and net marginal compute ratio $\rho(|L|) = \frac{C_{\text{route}}(|L|) + C_{\text{compile}}(\delta_Q)}{C_{\text{scratch}}(Q)}$, explicitly identifying the critical library size $|L|^*$ where quadratic routing cost overtakes compilation savings!
3. **Full-Lifecycle Break-Even Horizon ($N^*$):**
   Compare cumulative amortized TFLOPs/solved across all arms (`F11_Gate_Ortho`, `F10_Gate_LoRA`, `B1_OracleText`, `B2b_FewShot_Traces`, `B3b_ExecLib_Hybrid`, `B4_Replay`, `B5_MatchedTTT`) on both `SymCompWorld` and `SemCompWorld`.

---

## 4. Confirmatory Falsification Criteria (World-Level Unit of Analysis)

A claim is **confirmed** ONLY if it holds across **both model families** (`Qwen3-4B` and `Llama-3.1-8B-Instruct`) using world-level averages ($W = 3$ independent worlds per model):
- **C1 (Non-Commutative Composition & Factorial Disentanglement):** Step-gated (`F10`, `F11`) beats simultaneous additive (`F00`, `F01`) by $\ge +40$ pts across all 3 worlds in both models; report exact `F11 - F10` (QR-orthogonality effect) honestly regardless of sign!
- **C2 (Domain-Agnostic IC-MDL Discovery & Second-Order Acceleration):** `ΔNLL` achieves $\ge 80\%$ recall on dependent $\{Q_{\text{shift}}, Q_{\text{perm}}, Q_{\text{cond}}\}$ with $\le 10\%$ false-positive rate on orthogonal $\{R_{\text{sort}}, R_{\text{xor}}, RS_1\}$; and reduces marginal compute/experience to target accuracy specifically on dependent $Q$ over orthogonal $R$ (world-level specificity gap $\Delta_Q - \Delta_R > 0$ in all 3 worlds!).
- **C3 (Honest Neuro-Symbolic `ExecLib` Boundary):** Report exact accuracy AND amortized TFLOPs of `F11_Gate_Ortho` vs `B3b_ExecLib_Hybrid` on `SemCompWorld`. If `B3b_ExecLib_Hybrid` ties or beats compiled neural operators on accuracy or cost, **explicitly report that neuro-symbolic tool-augmented code libraries outperform pure neural operator compilation!**
- **C4 (Scaling Law Fit):** Quantify $R^2$ of $A(D) \approx \prod a_j$ and identify exact empirical $|L|^*$ crossover.

---

## Amendment 1 (Logged After `w101` Timeout Inspection)
During the first partial `Qwen3-4B` `w101` execution (before `w101` timed out at 50 min), `L3A_Q_shift` achieved `ΔNLL = +0.266 nats/tok` (`5/6` wins, `20.8%` relative NLL drop vs. `KO(-O_P1) = +0.024`) because `7/11` tokens in `[a, b, c, d]` are deterministic punctuation with `NLL ≈ 0`. Without discarding or hiding the original frozen `abs >= 0.35` threshold, we log **both** `accepted_abs035` AND dimensionless relative compression `accepted_rel15` (`ΔNLL / NLL_base >= 0.15`, `wins >= 4/6`) side-by-side, plus threshold-free Top-1 exact scaffold recovery & `Q` vs `R` AUROC, and split each world into `--part ab` / `--part cd` checkpoints (~20 min each) to avoid Colab's 50-min single-exec cap.
