# Phase 2 Preregistration: Computational Conditions for Self-Accelerating vs. Self-Limiting Capability Accumulation & Amortized Learned Routing

**Status:** FROZEN PRIOR TO ANY PHASE 2 GPU EXECUTION  
**Preceding Frozen Records (Untouched):**
- Pilot (`24d6252`): `experiments/pilot/`
- Confirmatory 6-Replication Suite (`2924b42`): `experiments/phase1_confirmatory/`
**Phase 2 Codebase:** `experiments/phase2_router/`

---

## 1. Scientific Motivation From Phase 1 Findings

Our frozen 6-replication confirmatory study (`Qwen/Qwen3-4B` & `Meta-Llama-3.1-8B-Instruct` × 3 independent worlds) established two sharp facts that redirect this investigation:
1. **Modular execution, not parameter-space orthogonality:** Step-gated unconstrained LoRA (`F10_Gate_LoRA`: `91.0% ± 7.9%` pooled) strictly outperformed QR-orthogonalized operators (`F11_Gate_Ortho`: `84.4% ± 7.0%`), doubling compositional depth horizon $D_{50}$, while simultaneous additive merging collapsed to `0.0–0.1%` regardless of orthogonality. **Phase 2 therefore drops QR-orthogonality completely and standardizes on unconstrained step-gated modular LoRA (`F10`).**
2. **Exhaustive discovery is strictly self-limiting at $|L|^* \approx 10$:** Domain-agnostic IC-MDL (`ΔNLL`) achieved `18/18` Top-1 exact scaffold recovery and `1.000` AUROC on Track 1, **but** exhaustive 2-hop enumeration scaled as $C_{\text{exh}}(|L|) = \alpha |L|^2$ (`R² = 0.99987`), causing a model-size-invariant break-even crossover at **`|L|^* = 9.7` (`Qwen3-4B`) and `10.1` (`Llama-3.1-8B`) operators**. Beyond $|L| \approx 10$, exhaustive capability accumulation costs *more* compute than learning from scratch.

**Central Question of Phase 2:**
> *Can an amortized learned router that exploits previously acquired operator structure break the $O(|L|^2)$ barrier and produce sustained positive returns as library size scales to $|L| \in \{4, 8, 16, 32\}$—and what are the exact quantitative conditions (routing recall, operator fidelity, compositional depth, residual complexity, amortization horizon) under which those returns appear vs. disappear?*

---

## 2. Explicit Mathematical Model of Self-Accelerating vs. Self-Limiting Regimes

For a frozen backbone with parameter count $N_p$, a growing library of $|L|$ unconstrained modular operators with mean atomic OOD accuracy $\bar{a}$ and rank $r$, and a stream of $M$ downstream novel capabilities $Q_1, \dots, Q_M$ (each requiring target accuracy $A^*$ and depending on an unseen $D$-hop composition from the library with probability $p_{\text{hit}}(|L|)$):

1. **Compositional Fidelity Ceiling:**
   $$A_{\text{comp}}(D) \approx \bar{a}^D \cdot a_\delta(N, \kappa_Q), \qquad D_{50} = \frac{\ln 0.5}{\ln \bar{a}}.$$
   If $\bar{a}^D < A^*$ or residual complexity $\kappa_Q$ exceeds few-shot adapter capacity (e.g., `Q_perm`), **no router (not even an Oracle)** can achieve positive returns at target accuracy $A^*$ (**Regime III: Fidelity/Expressivity-Limited**).

2. **Per-Task Marginal Acquisition Cost (Full-Lifecycle Accounting):**
   Let $C_{\text{scratch}}(A^*)$ be the total FLOPs for scratch TTT to reach accuracy $A^*$ (or fixed compute budget matched at $A^*$), $C_\delta(A^*)$ be residual adapter compilation FLOPs given a valid scaffold, and $C_{\text{route}}(|L|, K)$ be discovery + verification FLOPs:
   - **Exhaustive $D$-hop IC-MDL:** $C_{\text{exh}}(|L|, D) = \alpha_D(N_p) \cdot |L|^D$.
   - **Amortized Learned Router (`Top-K` verification):**
     $$C_{\text{amort}}(|L|, K; M) = \underbrace{C_{\text{enc}}(N_p)}_{O(1)} + \underbrace{c_{\text{mlp}} \cdot |L|}_{O(|L|)\text{ tiny}} + \underbrace{C_{\text{verify}}(N_p, K)}_{O(K)} + \underbrace{\frac{C_{\text{router\_train}}(|L|) + C_{\text{sig}}(|L|)}{M}}_{\text{strictly amortized router overhead}}.$$
   - **Expected Marginal Cost per Novel Task:**
     $$C_{\text{marg}}(|L|) = C_{\text{route}}(|L|) + R(|L|) \cdot C_\delta + \big(1 - R(|L|)\big) \cdot C_{\text{fallback}},$$
     where $R(|L|) = p_{\text{hit}}(|L|) \cdot \text{Recall@}K(|L|)$ is effective reuse rate and $C_{\text{fallback}} \ge C_{\text{scratch}}$ is the cost when routing misses.

3. **Exact Phase Boundary for Sustained Positive Returns:**
   Capability accumulation yields strictly positive net compute return ($C_{\text{marg}}(|L|) < C_{\text{scratch}}$) **if and only if**:
   $$\text{Recall@}K(|L|) \cdot p_{\text{hit}}(|L|) > \frac{C_{\text{route}}(|L|)}{C_{\text{scratch}} - C_\delta} \qquad \text{AND} \qquad \bar{a}^D \cdot a_\delta \ge A^*.$$
   - **Self-Accelerating Condition ($\partial C_{\text{marg}} / \partial |L| < 0$):** As $|L|$ grows, incremental coverage gain $\frac{\partial (p_{\text{hit}} \cdot \text{Recall@}K)}{\partial |L|} (C_{\text{scratch}} - C_\delta)$ must strictly exceed incremental routing overhead $\frac{\partial C_{\text{route}}}{\partial |L|}$.
   - **Four Distinct Regimes Mapped Quantitatively:**
     1. **Regime I (Self-Accelerating):** Sub-quadratic router maintains $\text{Recall@}K(|L|)$ above threshold while $p_{\text{hit}}(|L|)$ increases and $C_{\text{route}}(|L|) \ll C_{\text{scratch}} - C_\delta$.
     2. **Regime II (Routing-Limited):** Exhaustive $O(|L|^2)$ search overtakes $C_{\text{scratch}} - C_\delta$ at $|L|^* \approx 10$.
     3. **Regime III (Fidelity / Expressivity-Limited):** Compositional error $\bar{a}^D$ or high residual complexity $\kappa_Q$ prevents reaching $A^*$ even under an Oracle router.
     4. **Regime IV (Router-Collision / Crowding-Limited):** Amortized router Recall@K decays below $\text{Recall}^*(|L|)$ as library density $|L|$ increases, causing fallback cost to erase routing savings.

---

## 3. Experimental Design (`|L| ∈ {4, 8, 16, 32}`, `2` Models × `3` Independent Worlds)

### 3.1 Scalable 32-Operator Procedural World (`router_world.py`)
Per independent `world_seed ∈ {101, 202, 303}`:
- Generate **`32` distinct atomic primitives (`P1..P32`)** across 8 parameterized non-commutative algebraic/branching/permutational families (`4` parameterizations each), verified pairwise distinct (`≥95%` output disagreement across all $\binom{32}{2} = 496$ pairs) and non-commutative (`≥90%` order sensitivity).
- Evaluate nested growing libraries **`|L| ∈ {4, 8, 16, 32}`** (`P1..P4`, `P1..P8`, `P1..P16`, `P1..P32`).
- Held-out **novel evaluation benchmark suite** per library snapshot (strictly disjoint from router training trajectories!):
  1. **Unseen 2-hop pure compositions (`L2_Comp`, 8 tasks/snapshot):** $y = O_b(O_a(x))$ where $(a, b)$ is a **held-out pair never seen during router training**!
  2. **Low-complexity novel capabilities (`L3A_Shift`, 4 tasks; `L3A_Cond`, 4 tasks):** $y = \delta_Q(O_b(O_a(x)))$ with **unseen** shift vectors or conditional twists AND held-out pairs $(a, b)$!
  3. **High-complexity novel capabilities (`L3A_Perm`, 2 tasks):** Non-additive permutation + sign-flip residual (stress-testing expressivity limits!).
  4. **Strictly orthogonal controls (`L3B_Orth`, 2 tasks: `R_sort`, `R_xor`):** Testing false-positive rejection (`FPR ≤ 10%`) under amortized routing!

### 3.2 Amortized Learned Routers (Strictly Zero-Leakage, Pure Frozen-LLM Representations)
Every operator $O_i$ added to the library is profiled **once** (`O(1)` amortized) on a fixed unlabeled anchor probe set $\mathcal{A}$ (`|A| = 8` inputs) to obtain its cached frozen-LLM functional signature $s(O_i) \in \mathbb{R}^{d_{\text{sig}}}$ (mean last-layer hidden-state shift $h_{\theta_0}(O_i(x)) - h_{\theta_0}(x)$ + output summary).

To train the router **strictly from previously acquired structure (zero access to held-out novel task families `Q_shift`/`Q_cond`/`Q_perm` or held-out test pairs!)**:
- Generate self-supervised compositional trajectories $(x, z = O_b(O_a(x)))$ using **ONLY a held-in training subset of pairs** $(a, b) \in \mathcal{P}_{\text{train}}$ (`75%` of pairs, strictly disjoint from held-out test pairs $\mathcal{P}_{\text{test}}$!) plus **domain-agnostic hidden-state / token-level noise augmentation** (Gaussian perturbation on frozen hidden states $h(z)$ and random coordinate corruption on $z$, representing unknown downstream residuals without leaking any test rule!).
- **Two Amortized Router Architectures Benchmarked:**
  1. **`AmortRouter_BiEnc` ($O(|L|)$ single-pass):** Given `m = 6` raw pairs $\{(x_i, y_i)\}_{i=1}^6$, runs **1** frozen-LLM forward pass to compute task transition embedding $u_Q = \text{Pool}_i\big([h(x_i), h(y_i), h(y_i) - h(x_i)]\big)$, predicts factorized distributions $P_\psi(a \mid u_Q, s(O_a))$ and $P_\psi(b \mid u_Q, s(O_a), s(O_b))$ over all pairs in microseconds (tiny MLP, ~0.001 TF!), and sends ONLY the **Top-$K$ (`K ∈ {1, 3, 5, 10}`)** candidate chains to exact IC-MDL (`ΔNLL`) verification!
  2. **`AmortRouter_Beam` ($O(B \cdot |L|)$ 2-step Markov compositional beam):** Uses $P_\psi^{(1)}(a \mid x, y)$ to select Top-$B$ (`B = 3`) first-hop operators, executes ONLY those `B` neural operators to observe real intermediate states $z_i^{(1)} = O_a(x_i)$, then runs $P_\psi^{(2)}(b \mid z^{(1)}, y)$ using the **actual realized intermediate hidden states** $h(z_i^{(1)})$ to select Top-$K$ second-hop completions for IC-MDL verification!
- **All Baselines Benchmarked Side-by-Side (Matched Accuracy & Full-Lifecycle FLOPs):**
  - **`Exhaustive_ICMDL` ($O(|L|^2)$):** Exact enumeration baseline (evaluated directly at $|L| \in \{4, 8\}$ and exact-measured/projected at $|L| \in \{16, 32\}$ via verified $\alpha |L|^2$ scaling + subset audit).
  - **`Random_TopK` ($O(K)$):** Unlearned random Top-$K$ control.
  - **`Oracle_Router` ($O(1)$):** Ground-truth scaffold upper bound (isolates pure error-propagation & expressivity limits).
  - **`Scratch_TTT`:** Per-task scratch LoRA TTT evaluated across increasing compute budgets (`N ∈ {8, 24, 48}` / matched-accuracy search).

---

## 4. Preregistered Confirmatory & Falsification Criteria (Phase 2)

1. **R1 (Sub-Quadratic Routing Recall on Unseen Pairs & Novel Residuals):** Does `AmortRouter_Beam` or `AmortRouter_BiEnc` achieve **Top-5 Recall `≥ 70%`** at `|L| = 16` and `|L| = 32` on held-out pairs & novel tasks (`Q_shift`, `Q_cond`), significantly exceeding `Random_TopK` ($5 / |L|^2 = 1.95\%$ at `|L|=16`, $0.49\%$ at `|L|=32`) across both model families?
2. **R2 (Breaking the $|L|^* \approx 10$ Self-Limiting Barrier at Matched Accuracy):** Including **100% of router signature extraction, router training, routing inference, IC-MDL verification, and residual compilation FLOPs**, does amortized routing achieve **strictly lower full-lifecycle TFLOPs than BOTH Exhaustive IC-MDL AND Matched-Accuracy Scratch TTT** at `|L| = 16` and `|L| = 32`?
3. **R3 (Mapping Failure / Disappearance Boundaries):** Explicitly quantify where positive returns disappear:
   - At what library size $|L|_{\text{router}}^*$ does Recall@K collapse below the break-even curve $\text{Recall}^*(|L|)$?
   - How does recall degrade across residual complexity (`L2_Comp` → `L3A_Shift` → `L3A_Cond` → `L3A_Perm`)?
   - What is the exact amortization horizon $M^*$ (number of downstream novel tasks) required to pay back atomic compilation + router training cost?
4. **R4 (Zero-Leakage & FPR Safety):** Orthogonal controls (`R_sort`, `R_xor`) must maintain **FPR `≤ 10%`** under amortized Top-$K$ + IC-MDL verification (`rel15`).

---

## Amendment 1 (Logged After Preserving World 101 Opaque-Obstruction Run `phase2_opaque_obstruction__qwen3-4b__w101.json`)

On the first Phase 2 run (`Qwen/Qwen3-4B`, World `101`, `32` opaque mostly non-invertible primitives compiled to `87.9%` mean OOD accuracy; preserved immutably in `results/phase2_opaque_obstruction__qwen3-4b__w101.json`), frozen-backbone black-box `TaskVec` routers (`BiEnc = 0.0%`, `Beam = 0.0%`, `Linear1Hop = 25.0%`, `ZeroShot = 41.7%` vs. `Random = 33.3%` at `|L| = 4`) collapsed to chance. Mechanistic diagnosis: inactive compiled LoRA operators are invisible to the frozen base LLM (`B2a_FewShot_Raw = 0.0%`), creating a fundamental **Opaque Black-Box Routing Obstruction** when operators are simultaneously opaque and information-destroying (non-invertible).

To directly test **when** sub-quadratic routing succeeds vs. disappears without hiding this negative result, we expand the Phase 2 benchmark cleanly to include:
1. **32 Bijective Non-Commutative Primitives (`P1..P32`)** across 4 invertible algebraic/nonlinear families (`rot_affine`, `prefix_acc`, `scale_perm`, nonlinear conditional `feistel_branch`) with paired forward & inverse operators `(O_i, O_i^{-1})`, plus **8 Non-Invertible Primitives (`N1..N8`)** (`cross_diff`, `pair_fold`, `parity_branch`, `weighted_mix`).
2. **Bidirectional Amortized Meet-in-the-Middle Routers (`AmortRouter_MITM_CKA` and `AmortRouter_MITM_Learned`, strictly $O(2|L|)$ LLM rollouts + Top-5 IC-MDL verification)** benchmarked head-to-head against `TaskVec_Opaque_Linear`, `Random_TopK`, `Exhaustive_ICMDL` ($O(|L|^2)$), `Oracle_Router`, and `Scratch_TTT` across `|L| ∈ {4, 8, 16, 32}` (up to `1,024` candidate pairs).
3. **Explicit Invertibility Phase-Transition Sweep (`p_inv ∈ {1.0, 0.5, 0.0}` at `|L| = 16` / `8`)** and **Residual Equivariance Sweep (`L2_Comp`, `L3A_Cond`, `L3A_Shift`, `L3A_Perm`)** to map the exact computational boundaries where positive returns to capability accumulation appear and vanish.

