# Preregistration: Second-Order Inference-Time Capability Accumulation via Persistent Composable Computational Operators

**Status:** FROZEN (CPU-only design & benchmark verification phase; ZERO GPU runs executed prior to freeze)  
**Target Models (Cheapest Decisive Pilot -> Replication):**  
- Pilot backbone: `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B` (frozen base weights $\theta_0$, BF16)  
- Independent family replication (ONLY if Pilot clears Gates 1–4): `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16)

---

## 1. Core Scientific Question (The Learning Curve of Learning)

Prior work on skill libraries, LoRA composition, and test-time training asks a **first-order** question: *does storing past solutions or adapters improve accuracy or speed on previously seen tasks?*

This study tests a strictly stronger **second-order** hypothesis:

> **Can verified reasoning trajectories be compiled into persistent, composable neural computational operators on a frozen backbone $\theta_0$ such that acquiring capability $A$ strictly reduces the marginal experience ($N_{\text{exp}}$) and total marginal compute ($C_{\text{acq}} + C_{\text{compile}}$) required to acquire a *genuinely novel* downstream capability $B$ — while enabling zero-shot non-commutative composition ($A \circ B \neq B \circ A$) and decreasing amortized total cost across a curriculum?**

If the answer is **no** (e.g., if neural operators cannot beat matched-compute TTT, conventional LoRA, few-shot prompting, or executable symbolic libraries under full-lifecycle cost accounting, or if apparent acceleration is merely generic formatting/regularization), **we commit to reporting that falsification cleanly rather than rescuing the hypothesis.**

---

## 2. Closest Prior Work & Exact Novelty Boundary

1. **Symbolic Wake-Sleep Library Learning (`DreamCoder`, Ellis et al. PLDI 2021; `Lilo`, Grand et al. ICLR 2024):** Demonstrates genuine second-order search acceleration via symbolic refactoring (`Stitch`) into a DSL/Python library. *Gap:* Relies on an external symbolic program space/interpreter; does not establish whether *latent neural operators* inside a frozen transformer can compound or outperform symbolic code libraries when primitives are sub-symbolic. We include `B3_ExecLib` explicitly as a first-class baseline.
2. **In-Weight & Compressed Latent Skills (`LatentSkill`, Jun 2026; `CompactSkills`, Dec 2026; `DisenLoRA`, 2025/2026; `LoraHub`, Huang et al. 2023):** Map textual skill descriptions or clusters into LoRA adapters / continuous vectors to save prompt tokens and reduce TTFT. *Gap:* Compile *human-written text instructions* rather than *verified reasoning trajectories*, evaluate first-order task transfer rather than second-order learning-curve acceleration $C(B \mid \mathcal{L}_k) < C(B \mid \mathcal{L}_0)$, and omit full-lifecycle amortization vs. executable skill libraries and matched-compute TTT.
3. **Compositional Interference Warning (`When Skills Fail to Compose`, Nov 2026):** Shows that independently trained latent skill modules on a frozen backbone suffer severe destructive interference when plugged together naively. *Direct design consequence:* Explains why conventional additive LoRA (`W + ΔW_A + ΔW_B`) is both *interfering* and *commutative* ($A + B = B + A$), motivating our **Step-Gated Orthogonal Computational Operator (SG-OCO)** design and our mandatory order-sensitivity ($A \circ B \neq B \circ A$) test.
4. **Non-Parametric Self-Evolving Skill Banks (`EvoLib`, `SkillTTA`, `SkillCache`, `SkillRT`, `Agentic-TTT`, 2025–2026):** Amortize repeated agent orchestration via cached execution capsules or meta-prompted textual insights. *Gap:* Focus on prompt/capsule reuse on repeated workflows rather than latent operator compilation and causal second-order acquisition acceleration on novel capabilities.
5. **Function Vectors & Orthogonal Parametric Adapters (`Function Vectors`, Todd et al. ICLR 2024; `OrthoCartridges`, 2026):** Establish single-skill activation steering and QR-orthogonal low-rank subspace isolation for non-interfering multi-module storage. *Gap:* Neither tests non-commutative sequential operator composition nor second-order forward transfer on the acquisition curve of novel capabilities.

---

## 3. Procedurally Generated Two-Track Benchmark (Zero Leakage, Exact Verification)

Every task family is generated procedurally with deterministic ground-truth verifiers, **fresh opaque operator symbols** (e.g., `OP_K7`, `OP_M3`, randomized per seed so pretraining priors on symbol names are strictly zero), and **strict train/eval distributional separation** (disjoint input value ranges / entity pools, 0% input overlap).

### Track 1: `SymComp-World` (Pure Symbolic Non-Commutative State Algebra)
- **State space:** 4-tuple integer register $x = (x_0, x_1, x_2, x_3) \in \mathbb{Z}_{M}^4$ (with strict domain split: acquisition inputs sampled from restricted low/odd domain $\mathcal{D}_{\text{acq}}$; held-out test inputs sampled from disjoint OOD domain $\mathcal{D}_{\text{ood}}$ with larger magnitudes & unseen combinations).
- **Level 1 — 6 Atomic Non-Commutative Primitives ($P_1 \dots P_6$):**
  - Each primitive is a distinct non-linear / modular / permutation-coupled state operator verified to satisfy $P_i(P_j(x)) \neq P_j(P_i(x))$ on $\ge 90\%$ of inputs for every ordered pair $i \neq j$.
- **Level 2 — Hidden Unseen Compositions (Zero-Shot Transfer & Non-Commutativity):**
  - **2-hop unseen pairs:** $P_i \circ P_j$ AND reversed $P_j \circ P_i$ (never seen during Level-1 acquisition!).
  - **3-hop unseen chains:** $P_i \circ P_j \circ P_k$ (depth generalization!).
- **Level 3A — Dependent Novel Capabilities ($Q_1 \dots Q_4$) [Second-Order Acceleration Target]:**
  - Each $Q_m$ is presented as a **brand-new opaque operator** with ONLY I/O verification feedback (its internal decomposition is **HIDDEN**!).
  - Internally, $Q_m$ builds structurally on Level-1 primitives plus a novel unseen operation $\delta_m$ (e.g., $Q_1(x) = \delta_1(P_1(P_2(x)))$, $Q_2(x) = \text{cond-branch}(P_3(x), P_1, P_4)$, $Q_3(x) = P_2(P_2(x)) + \delta_3$, $Q_4(x) = P_5^{-1}(P_1(x))$).
- **Level 3B — Strictly Orthogonal Novel Control Capabilities ($R_1 \dots R_3$) [Specificity Control]:**
  - Brand-new operators over disjoint algebraic structure (e.g., prime-residue hashing / bitwise XOR-folding / sorting-difference rules) mathematically independent of $\{P_1 \dots P_6\}$.
  - *Purpose:* If $\mathcal{L}_k$ accelerates $R_m$ as much as $Q_m$, any gain is generic formatting/meta-adaptation rather than compositional capability compounding!

### Track 2: `SemComp-World` (Sub-Symbolic Semantic-Compositional Reasoning)
- **Why Track 2 is mandatory:** On pure symbolic algebra (`SymComp-World`), an Executable Python Skill Library (`B3_ExecLib`) can write a 4-line Python function and solve compositions at ~100% accuracy and near-zero inference FLOPs. `SemComp-World` tests the regime where atomic primitives require **neural semantic extraction** over freshly generated natural-language descriptions (unseen lexical templates, paraphrases, and entity compositions where brittle regex/Python code fails) composed with exact verifiable discrete state transitions!
- **Structure:** Exact same 3-level hierarchy (Atomic Semantic Primitives $S_1 \dots S_4$ -> Unseen 2-hop Compositions $S_i \circ S_j$ -> Novel Dependent Capabilities $Q^{\text{sem}}$ vs Orthogonal Controls $R^{\text{sem}}$) with 100% deterministic programmatic verification via the underlying latent world generator.

---

## 4. Candidate Operator Architecture vs. All 7 Baselines

### Candidate: `M1_CompiledOp` (Step-Gated Orthogonal Computational Operators — SG-OCO)
To move genuinely beyond conventional LoRA:
1. **Verified Trajectory Compilation:** Given verified successful I/O trajectories for primitive $P_k$, compile a compact rank-$r$ ($r = 8$) operator $\mathcal{O}_k = (A_k, B_k)$ projected onto the **QR-orthogonal complement** of all previously compiled operators $\{\mathcal{O}_1, \dots, \mathcal{O}_{k-1}\}$ on target MLP/output projections, plus a lightweight operator embedding key $u_k \in \mathbb{R}^d$ (extracted from the frozen model's own mid-layer representation of $P_k$ — zero extra router training!).
2. **Non-Commutative Step-Gated Execution:** Unlike additive LoRA (`W + ΔW_A + ΔW_B`, which is commutative and interferes), during autoregressive generation an explicit operator-call step (`<CALL op_k> state </CALL>`) activates **strictly $\mathcal{O}_k$** for that step's forward pass, yielding intermediate state $y = \mathcal{O}_k(x)$ before switching cleanly to $\mathcal{O}_j$ for step 2!
3. **Second-Order Acquisition via Operator-Scaffolded Search + Residual Compilation:** When acquiring novel capability $Q$, the frozen model searches over programs/trajectories that can invoke existing compiled operators $\{\mathcal{O}_1, \dots, \mathcal{O}_k\}$ as latent subroutines; once verified trajectories are found, only the **novel residual** $\delta_Q$ (or a sparse composition graph + tiny orthogonal residual adapter $\mathcal{O}_{\delta_Q}$) is compiled!

### Mandatory Baselines (All 7 Evaluated Under Identical Cost Accounting)
1. **`B0_ZeroShot`**: Frozen base model with task prompt only (no rules, no examples).
2. **`B1_OracleText`**: Exact human-readable ground-truth rule specification injected into the prompt (upper bound for textual instruction following; pays full prompt-token cost on every query).
3. **`B2_FewShot`**: $k \in \{4, 8, 16\}$ verified trajectories in context (pays KV/prefill cost every query).
4. **`B3_ExecLib`**: `DreamCoder`/`Lilo`-style executable Python skill library — LLM synthesizes candidate Python functions from verified trajectories, unit-tests them against the verifier, persists passing functions, and imports them when solving novel compositions / $Q$. *Accounts for synthesis tokens + test executions + runtime.*
5. **`B4_Replay`**: Monolithic LoRA continual learning with experience replay over all verified trajectories seen so far (tests whether modular orthogonal operators beat standard continual SFT/replay).
6. **`B5_MatchedTTT`**: Per-task Test-Time Training from scratch on target capability $B$ with **strictly matched total FLOPs** (`C_acq + C_compile` equal to `M1_CompiledOp`!).
7. **`B6_VanillaLoRA`**: Independently trained unconstrained LoRA adapters composed additively (`W + ΔW_A + ΔW_B` or weighted average `LoraHub`-style) — directly tests whether orthogonal subspace isolation + non-commutative step gating actually outperforms conventional LoRA composition.

---

## 5. Full-Lifecycle Cost Accounting Protocol

No hidden costs allowed. Every arm logs six exact quantities per task $t$ in the curriculum stream:
- $N_{\text{exp}}(t; \tau)$: Number of verified trajectories / verifier queries needed to reach held-out OOD accuracy $\ge \tau$ ($\tau = 0.80$).
- $C_{\text{acq}}(t)$: Total forward+generation tokens & FLOPs spent searching/sampling trajectories.
- $C_{\text{compile}}(t)$: Total backward+forward FLOPs & GPU-seconds spent compiling/training operators (or synthesizing/testing code for `B3_ExecLib`).
- $C_{\text{route}}(t)$: Exact tokens/FLOPs spent selecting or gating operators.
- $C_{\text{infer}}(t)$: Exact tokens/FLOPs spent evaluating on held-out OOD test set.
- $\text{Storage}(t)$: Exact persistent bytes stored on disk/RAM for the accumulated library $\mathcal{L}_t$.

**Amortized Cost Metric:** For a stream of $M$ tasks with $n_{\text{eval}}$ held-out queries per task,
$$\text{AmortizedCost}(M) = \frac{\sum_{t=1}^{M} \big(C_{\text{acq}}(t) + C_{\text{compile}}(t) + C_{\text{route}}(t) + C_{\text{infer}}(t)\big)}{\sum_{t=1}^{M} \text{Solved}_{\text{ood}}(t)}.$$

---

## 6. Causal Ablations & Confound Elimination Checklist

1. **Double-Dissociation Knockout:** Remove $\mathcal{O}_{P_1}$ while keeping $\mathcal{O}_{P_2 \dots P_6}$ -> accuracy on $P_1$-dependent compositions and $Q_1$ must collapse ($\ge 30$ pts drop), while accuracy on $P_1$-independent tasks and orthogonal $R$ must remain within $\le 5$ pts.
2. **Norm-Matched Random / Shuffled Operator Control:** Replace $\mathcal{O}_k$ with a Frobenius-norm-matched random orthogonal matrix OR a mismatched compiled operator $\mathcal{O}_{j \neq k}$ -> must fail to accelerate $Q$ (rules out extra parameter capacity / compute / generic regularization).
3. **Order-Sensitivity Control ($A \circ B$ vs. $B \circ A$):** Evaluate both forward and reversed unseen pairs on inputs where $A(B(x)) \neq B(A(x))$ -> proves genuine non-commutative composition rather than commutative weight averaging.
4. **Memorization & Leakage Guard:** 0% input overlap between acquisition and OOD eval splits; disjoint numeric/entity domains; fresh opaque operator IDs; deterministic unit-test audit verifying zero ground-truth rule leakage into prompts (except `B1_OracleText`).

---

## 7. Preregistered Quantitative Go / Kill Gates (Cheapest Decisive Pilot First)

**Pilot Budget Cap (Tomorrow):** `<= 10 CU` (~1 hr on L4 or ~30 min on A100) on `Qwen/Qwen3-4B` (or `Qwen3-8B`), running `SymComp-World` first (cheapest decisive microscope!) followed by `SemComp-World` if Gate 1 passes.

| Gate | Requirement | Quantitative Pass Bar | Kill Action if Failed |
|---|---|---|---|
| **G0 (Benchmark Validity)** | `B0_ZeroShot` near chance; `B1_OracleText` nontrivial with headroom | `B0 <= 10%` on unseen ops; `B1` in `30%–85%` on 2-hop/3-hop | Fix benchmark difficulty *before* running `M1` |
| **G1 (Zero-Shot Non-Commutative Composition)** | `M1_CompiledOp` on unseen $P_i \circ P_j$ & $P_j \circ P_i$ | `M1 >= 55%` exact OOD accuracy AND `M1 - B6_VanillaLoRA >= +15 pts` (`p < 0.01`, McNemar) | **KILL** — operators do not compose non-commutatively |
| **G2 (Second-Order Compounding Acceleration — DECISIVE)** | Acquiring novel dependent $Q$ from $\mathcal{L}_k$ vs $\mathcal{L}_0$ & `B5_MatchedTTT`, contrasted with orthogonal $R$ | `>= 30%` reduction in $N_{\text{exp}}$ AND `>= 25%` reduction in $C_{\text{acq}} + C_{\text{compile}}$ to reach 80% OOD accuracy vs scratch & `B5_MatchedTTT`; AND specificity gap $(\Delta_Q - \Delta_R) \ge 15\%$ (`p < 0.05`) | **KILL** — no genuine second-order capability compounding |
| **G3 (Amortized Cost Crossover)** | Stream $t = 1 \dots 12$ at matched accuracy | Monotonically decreasing $\text{AmortizedCost}(t)$ crossing strictly below `B2_FewShot` and `B5_MatchedTTT` | Downgrade claim; report exact break-even horizon $N^*$ |
| **G4 (Causal Specificity)** | Knockout & norm-matched random operator controls | Knockout drops dependent tasks `>= 30 pts` & independent tasks `<= 5 pts`; random/shuffled op gain `<= 5 pts` | **KILL** — effect is spurious capacity/regularization |
| **G5 (Cross-Track Honesty vs. `B3_ExecLib`)** | Compare `M1` vs `B3_ExecLib` on BOTH `SymComp` and `SemComp` | Report exact numbers honestly on both tracks; claim advantage over symbolic code *only* if `M1` beats `B3_ExecLib` on `SemComp-World` (`p < 0.01`) at matched or lower amortized cost | Conclude symbolic compilation dominates; report cleanly |

---

## 8. Execution Schedule
- **Tonight (0% GPU):** Complete prior-work survey, freeze `PREREGISTRATION.md`, build & 100% CPU-verify `procedural_world.py` (`SymComp-World` + `SemComp-World` + verifiers + leakage/non-commutativity audits) and the full-lifecycle `cost_accounting.py` + operator engine skeleton (`operator_engine.py`, CPU unit-tested on tiny Llama & Qwen3).
- **Tomorrow (GPU Pilot, `<= 10 CU`):** Run G0 calibration + cheapest decisive Gate 1 & Gate 2 pilot on Colab L4/A100 (`-s capacc`), evaluate strictly against the frozen kill gates above before scaling to replication!
