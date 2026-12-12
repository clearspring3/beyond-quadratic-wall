# Beyond the Quadratic Wall: Scaling Laws and Phase Boundaries for Inference-Time Capability Accumulation

**ClearSpring**  
`https://github.com/clearspring3/beyond-quadratic-wall` · December 2026

> **PDF Version:** See [main.pdf](main.pdf) (compiled from [main.tex](main.tex)).

---

## Abstract

Can a frozen foundation model accumulate reusable computational capabilities at inference time such that acquiring capability $A$ strictly lowers the marginal compute and data required to acquire novel capability $B$? Existing evidence is largely limited to small, fixed skill banks or oracle routing, leaving open whether growing operator libraries remain *self-accelerating* or inevitably become *self-limiting* as library size $|L|$ scales.

Across **12 independent multi-world replications** spanning two open-weight model families (`Qwen/Qwen3-4B` and `Meta-Llama-3.1-8B-Instruct`) and independently generated procedural worlds ($W=3$ per model in both Phase 1 and Phase 2), we derive and empirically test a closed-form four-regime scaling theory for modular inference-time capability accumulation, reporting falsifications and disappearance boundaries with the same prominence as positive results:

1. **Mechanism Falsification:** A preregistered $2\times 2$ factorial disentanglement (`Step-Gating` $\times$ `QR-Orthogonality`) falsifies parameter-space orthogonality as the driver of non-commutative composition: simultaneous additive merging collapses to $0.0\text{--}0.1\%$ overall ($0.0\text{--}2.1\%$ co-active retention at $K=2$), whereas unconstrained step-gated modular LoRA (`F10_Gate_LoRA`: $96.2\%\pm 1.4\%$ Qwen, $85.7\%\pm 8.4\%$ Llama) outperforms QR-orthogonalized step-gating in **6/6 worlds** ($+6.6\text{ pp}$ pooled) and roughly **doubles** compositional depth half-life $D_{50}$ ($44.0$ vs. $20.1$ hops on Qwen; $12.6$ vs. $6.9$ on Llama).
2. **The Scale-Invariant Quadratic Wall:** Domain-agnostic leave-one-out in-context compression ($\Delta\mathrm{NLL}$, IC-MDL) achieves **18/18 (100%)** Top-1 scaffold recovery ($\mathrm{AUROC}=1.000$, $0\%$ FPR) and a positive second-order specificity gap in **6/6 worlds** ($+39.6\%$ Qwen, $+41.7\%\pm 1.6\%$ Llama) at $21\text{--}23\%$ lower compute than scratch test-time training (TTT). However, exhaustive 2-hop probe routing scales quadratically ($C_{\text{exh}}(|L|)=\alpha|L|^2$, $R^2=0.99987$), imposing a **model-size-invariant break-even ceiling at $|L|^*\approx 10$ operators** ($9.7$ Qwen; $10.1$ Llama) beyond which library reuse costs more than learning from scratch.
3. **Breaking the Wall via $O(2|L|)$ Bidirectional Amortized Routing:** Compiling paired forward/inverse operators and matching forward rollouts $O_a(x)$ against backward target inversions $O_b^{-1}(y)$ through a zero-leakage InfoNCE-amortized metric (`MITM_Learned`, $0.20\text{ TF}$ training overhead) reduces routing complexity to exact linear scaling ($R^2\ge 0.999998$): **$25.5\times\text{--}26.1\times$ faster** than exhaustive search at $|L|=32$ ($1{,}024$ candidate pairs), extending the positive-return ceiling **$5.4\times\text{--}5.7\times$** against $2\times$ Scratch TTT ($|L|^*=35\text{--}39$) and **$10.5\times\text{--}10.9\times$** against $4\times$ Scratch TTT ($|L|^*=122\text{--}134$). At $|L|=32$, `MITM_Learned` recovers **88.9%** unseen compositions ($100\%$ Qwen, $77.8\%$ Llama) and **66.7%** branching residuals ($75.0\%$ Qwen, $58.3\%$ Llama) with **0.0% FPR**, outperforming both $2\times$ and $4\times$ Scratch TTT ($0.0\%$) on downstream acquisition ($46.9\%$ Qwen, $22.9\text{--}33.3\%$ Llama) at strictly lower marginal TFLOPs.
4. **Five Sharp Disappearance Boundaries:** Positive returns vanish completely under (i) *opaque black-box routing* (`TaskVec_Opaque` $=0.0\%$ at $|L|=32$), (ii) *non-invertible operators* following an exact linear phase transition $\mathrm{Recall}\approx p_{\mathrm{inv}}\cdot\mathrm{Recall}_{100\%}$ ($72.9\%\to 41.7\%\to 4.2\%$ Qwen; $64.6\%\to 39.6\%\to 4.2\%$ Llama), (iii) *perturbation-radius crowding* (`L3A_Shift`: $54.2\%\to 33.3\%\to 8.3\%$ from $|L|=8\to 32$), (iv) *non-equivariance and residual expressivity walls* (`L3A_Perm`: $0\%$ routing, $5\text{--}6\%$ Oracle), and (v) *atomic fidelity coupling and upfront build amortization* ($M^*\approx 60\text{--}68$ novel tasks at full coverage, scaling as $M^*/R$).

---

## 1. Analytical Framework: Four Regimes of Capability Accumulation

Given a frozen backbone ($N_p$ parameters) and a growing modular library $\mathcal{L}=\{O_1,\dots,O_{|L|}\}$ with geometric mean atomic fidelity $\bar{a}$, upfront compile cost $C_{\text{atom}}$, residual learning cost $C_\delta$, and scratch TTT cost $C_{\text{scratch}}$:

- **Proposition 1 (Multiplicative Depth Horizon):** $D_{50}(\bar{a}) = \ln(0.5)/\ln(\bar{a})$.
- **Proposition 2 (Scale-Invariant Exhaustive Quadratic Wall):** $C_{\text{exh}}(|L|) = \alpha |L|^2 \implies |L|^*_{\text{exh}} = \sqrt{(C_{\text{scratch}}-C_\delta)/\alpha}$. Because $N_p$ cancels identically across numerator and denominator, $|L|^*_{\text{exh}}\approx 10$ is invariant to model size.
- **Proposition 3 (Linear Break-Even Extension via Bidirectional MITM):** $C_{\text{MITM}}(|L|) = \beta_0 + \beta_1 |L| \implies |L|^*_{\text{MITM}} = (C_{\text{scratch}}-C_\delta-\beta_0)/\beta_1$, extending $|L|^*$ linearly by $5.4\times\text{--}10.9\times$ across scales.
- **Proposition 4 (Exact Linear Invertibility Law):** Because meet-in-the-middle evaluates hop 1 forward ($O_a(x)$) and requires inversion only on hop 2 ($O_b^{-1}(y)$), expected Top-$K$ recall scales linearly with the invertible fraction $p_{\text{inv}}$: $\mathrm{Recall}(p_{\text{inv}}) \approx p_{\text{inv}} \cdot R_{100}$.
- **Proposition 5 (Critical Recall & Amortization Horizon):** Marginal reuse beats scratch iff $\mathrm{Recall}(|L|) > \mathrm{Recall}^*(|L|) = C_{\text{route}}(|L|) / [p_{\text{hit}}(C_{\text{scratch}}-C_\delta)]$. Full-lifecycle savings (including upfront bidirectional build $C_{\text{build}} = 2|L|C_{\text{atom}} + C_{\text{prof}}$) emerge once task stream length exceeds $M^*(|L|) = C_{\text{build}} / [R(C_{\text{scratch}}-C_\delta) - C_{\text{route}}]$, where $R = p_{\text{hit}}\cdot \mathrm{Recall}(|L|)$.

These equations partition capability accumulation into **Four Regimes**: **Regime I** (Self-Accelerating), **Regime II** (Routing-Limited past $|L|^*\approx 10$), **Regime III** (Fidelity / Expressivity-Limited), and **Regime IV** (Opacity, Non-Invertibility & Crowding-Limited).

---

## 2. Phase 1: Falsifying QR-Orthogonality & Measuring the Quadratic Wall

![Phase 1 Factorial & Interference](../figures/fig1_factorial_and_interference.png)

| Arm | Mechanism | Qwen3-4B ($W=3$) | Llama-3.1-8B ($W=3$) | Pooled ($N=6$) | $D_{50}$ (Q / L) |
|---|---|---:|---:|---:|---:|
| `F00_Add_LoRA` | Simultaneous, Unconstrained | `0.0% ± 0.0%` | `0.0% ± 0.0%` | `0.0% ± 0.0%` | — |
| `F01_Add_Ortho` | Simultaneous, QR-Orthogonal | `0.0% ± 0.0%` | `0.1% ± 0.2%` | `0.1% ± 0.1%` | — |
| `F11_Gate_Ortho` | Step-Gated, QR-Orthogonal | `89.5% ± 5.3%` | `79.4% ± 4.4%` | `84.4% ± 7.0%` | `20.1 / 6.9` |
| **`F10_Gate_LoRA`** | **Step-Gated, Unconstrained** | **`96.2% ± 1.4%`** | **`85.7% ± 8.4%`** | **`91.0% ± 7.9%`** | **`44.0 / 12.6`** |

- **Causal Double Dissociation:** `KO(-O_P1)` collapses all `P1`-dependent chains to `0.0%` (6/6) while leaving `P1`-independent chains bit-for-bit invariant (`88.5% → 88.5%` Qwen; `81.0% → 81.0%` Llama); `RAND = 0.0%` (6/6). All prompting baselines (`B1_Oracle`, `B2a_Raw`, `B2b_Traces`) collapse to `0.0%` at $D\in\{3,4\}$.
- **IC-MDL Discovery & Failures:** 18/18 Top-1 scaffold recovery (`AUROC = 1.000`, `0%` FPR) and `+39.6%` / `+41.7%` world-level second-order specificity gaps in 6/6 worlds at 21–23% lower compute. Prominent failures: `Q_perm` (`5–7%` despite 6/6 discovery), `abs035` syntax dilution (`55.6%` vs `88.9%` for `rel15`), `Llama-8B` Track 2 `QS1` (`AUROC = 0.750` pooled due to noisy intermediate ops), and `ExecLib_Hybrid` (`100%` on `2/18` tasks where Python compiled, `0%` on `16/18` atomic & `18/18` 2-hop tasks).
- **Scale-Invariant Exhaustive Wall:** $C_{\text{exh}}(|L|) = 15.58|L|^2$ TF (Qwen) / $32.25|L|^2$ TF (Llama), $R^2=0.99987 \implies |L|^*_{\text{exh}} = 9.7$ (Qwen) and $10.1$ (Llama).

---

## 3. Phase 2: Breaking the Quadratic Wall & Mapping All Five Disappearance Boundaries

![Breaking the Quadratic Wall](../figures/fig2_quadratic_wall_vs_mitm.png)

| Model | Exhaustive Fit | Linear MITM Fit ($R^2$) | `|L|^*` vs. Scratch 2× | `|L|^*` vs. Scratch 4× | Speedup at `|L|=32` |
|---|---|---|---|---|---|
| `Qwen/Qwen3-4B` | `16.94 |L|²` TF | `85.0 + 18.13 |L|` (`0.999998`) | `6.5 → 35.1` (**`5.4×`**) | `11.6 → 122.0` (**`10.5×`**) | **`26.1×`** |
| `Meta-Llama-3.1-8B` | `35.45 |L|²` TF | `178.9 + 38.93 |L|` (`1.000000`) | `6.9 → 39.2` (**`5.7×`**) | `12.3 → 134.3` (**`10.9×`**) | **`25.5×`** |

![Routing Recall Scaling](../figures/fig3_routing_recall_scaling.png)

![Downstream Acquisition & Specificity](../figures/fig4_matched_accuracy_frontier.png)

- **At `|L| = 32` (`1,024` Candidate Pairs, Pooled $N=6$):** `MITM_Learned` achieves **`52.1% ± 11.6%` R@5** (**`88.9%`** `L2_Comp` [`100%` Qwen / `77.8%` Llama], **`66.7%`** `L3A_Cond` [`75.0%` Qwen / `58.3%` Llama], **`0.0%` FPR** across all 24 snapshots) while `TaskVec_Opaque` and `Random_TopK` collapse to **`0.0%`**. Zero-leakage InfoNCE training (`0.20 TF`) adds **`+17.7 to +21.9 pp`** over zero-train `MITM_CKA`.
- **Matched-Accuracy Downstream Frontier (`L3A_Cond_0`, $N=24$):** At `|L|=32`, `MITM_Learned` achieves **`46.9%` (`1,498 TF`)** on Qwen3-4B and **`22.9%` (`3,372 TF`; `MITM_CKA 29.2%`)** on Llama-8B, strictly dominating BOTH `Scratch 2×` (`0.0%`, `1,576 / 3,700 TF`) and `Scratch 4×` (`0.0%`, `3,151 / 7,401 TF`). Upfront bidirectional build breaks even at **`M^* ≈ 68` (Qwen) / `60` (Llama)** novel tasks at full coverage ($M^*/R$ generally).

![Invertibility Phase Transition & Empirical Phase Diagram](../figures/fig5_invertibility_phase_diagram.png)

### Five Sharp Disappearance Boundaries
1. **Opaque Black-Box Obstruction:** Preserved `w101` diagnostic (`BiEnc = 0.0%`, `Beam = 0.0%`) and 6-rep `TaskVec_Opaque` (`0.0%` at `|L|=32`).
2. **Exact Linear Invertibility Cliff:** `MITM_Learned` R@5 decays as $p_{\text{inv}}\cdot R_{100}$ (`|L|=8`: `72.9% → 41.7% → 4.2%` Qwen; `64.6% → 39.6% → 4.2%` Llama; `|L|=16`: `64.6% → 33.3%` Qwen, `58.3% → 22.9%` Llama).
3. **Perturbation-Radius Crowding Cliff (`L3A_Shift`):** 2-slot shifts (`50%` perturbed) collapse under 1,024-pair crowding (`54.2% → 33.3% → 8.3%`), dropping downstream accuracy to `0.0%` despite `Oracle = 82.3%` (Qwen).
4. **Non-Equivariance & Residual Expressivity Wall (`L3A_Perm`):** `0.0%` routing recall at `|L|=32` AND `5.2–6.2%` under Oracle routing.
5. **Fidelity Coupling & Upfront Amortization Horizon ($M^*$):** Lower atomic fidelity on Llama (`89.5%/80.8%` vs Qwen `97.9%/97.4%`) degrades multi-hop depth, discovery SNR, routing recall, and downstream acquisition; task streams shorter than $M^*/R$ fail to amortize bidirectional compilation.

---

## 4. Conclusion

Inference-time capability accumulation can indeed be **self-accelerating past `|L| = 32` (`1,024` candidate pairs)**—breaking the scale-invariant `|L|^* ≈ 10` quadratic wall by $5.4\times\text{--}10.9\times$—**strictly inside Regime I**, where modular adapters are step-gated without QR constraints, atomic fidelity is high, operators expose invertible/factorizable routing structure, residuals remain within the router's invariance radius, and the downstream task horizon exceeds $M^*$. Outside those exact analytical walls, positive returns vanish predictably.
