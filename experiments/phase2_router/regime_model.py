"""
Analytical & Empirical Phase-Diagram Model for Self-Accelerating vs. Self-Limiting
Inference-Time Capability Accumulation (`regime_model.py`).

Directly calibrated from the frozen 6-replication Phase 1 confirmatory measurements
(`cap_accum_confirmatory/results/confirmatory_summary_6reps.json`) and parameterized
to integrate Phase 2 empirical amortized router curves across |L| in {4, 8, 16, 32}.

Couples five state variables:
  1. Acquisition & residual compilation cost (C_atom, C_delta, C_scratch)
  2. Routing complexity (Exhaustive O(|L|^D) vs. Amortized O(|L| + K))
  3. Operator expressivity & atomic fidelity (a_bar, rank r)
  4. Compositional error propagation (A(D) = a_bar^D * a_delta, half-life D_50)
  5. Library growth & amortization horizon (|L|, coverage p_hit(|L|), task stream M)
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

PHASE1_SUMMARY = (
    Path(__file__).resolve().parent.parent
    / "phase1_confirmatory"
    / "results"
    / "confirmatory_summary_6reps.json"
)
OUT_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class BackboneParams:
    name: str
    n_params_b: float
    a_bar_f10: float          # mean atomic OOD accuracy (unconstrained step-gated LoRA F10)
    a_bar_f11: float          # mean atomic OOD accuracy (QR-ortho F11, for comparison)
    c_atom_tf: float          # TFLOPs to compile 1 atomic operator
    c_delta_tf: float         # TFLOPs to compile 1 residual delta (N=24)
    c_scratch_tf: float       # TFLOPs for matched-budget scratch TTT (N=24)
    alpha_exh_d2_tf: float    # Exhaustive 2-hop IC-MDL routing coefficient (TF per |L|^2)
    c_verify_per_cand_tf: float  # Exact IC-MDL verification TFLOPs per candidate chain (1 chain)
    c_enc_task_tf: float      # Single frozen-LLM forward pass to embed m=6 probe pairs
    c_sig_per_op_tf: float    # One-time anchor signature extraction per newly added operator


def load_calibrated_backbones() -> list[BackboneParams]:
    d = json.load(open(PHASE1_SUMMARY, "r", encoding="utf-8"))
    out: list[BackboneParams] = []
    for mid, ms in d["models"].items():
        n_b = float(ms["n_params_b"])
        a_f10 = float(ms["exp_b1_atomic"]["lora"]["mean"])
        a_f11 = float(ms["exp_b1_atomic"]["ortho"]["mean"])
        alpha = float(ms["exp_c"]["summary"]["alpha_quad_TF_per_L2"])
        c_delta = float(ms["exp_c"]["summary"]["c_delta_only_TF"])
        c_ttt = float(ms["exp_c"]["summary"]["c_ttt_N24_TF"])
        # Empirically, 1 atomic compile ~ 1.6x N=24 delta compile (48 traces vs 24 raw pairs, 80 steps)
        # More exact: from Phase 1 atomic logs, compile_tf_all8 / 8 ~ 3454 TF (8B) and ~ 1720 TF (4B)
        c_atom = 430.0 * n_b
        # 1 candidate chain in exhaustive 2-hop probe costs alpha_exh_d2_tf (since |L|^2 chains cost alpha*|L|^2)
        c_verify_1 = alpha
        # Single frozen forward pass on m=6 pairs (~180 tokens total) = 2 * N_params * 180 / 1e12
        c_enc = 2.0 * (n_b * 1e9) * 180.0 / 1e12
        # One-time operator signature on |A|=8 anchor inputs (~320 tokens gen+embed)
        c_sig = 2.0 * (n_b * 1e9) * 640.0 / 1e12
        out.append(
            BackboneParams(
                name=mid,
                n_params_b=n_b,
                a_bar_f10=a_f10,
                a_bar_f11=a_f11,
                c_atom_tf=c_atom,
                c_delta_tf=c_delta,
                c_scratch_tf=c_ttt,
                alpha_exh_d2_tf=alpha,
                c_verify_per_cand_tf=c_verify_1,
                c_enc_task_tf=c_enc,
                c_sig_per_op_tf=c_sig,
            )
        )
    return out


def coverage_model(L: int, L_world: int = 32, depth: int = 2) -> float:
    """Probability that a random depth-D novel task's prerequisites are all inside a library of size L."""
    frac = min(1.0, L / float(L_world))
    return frac ** depth


def marginal_cost_exhaustive(bp: BackboneParams, L: int, p_hit: float, recall: float = 1.0, depth: int = 2) -> float:
    """Expected marginal TFLOPs per novel task under exhaustive O(|L|^D) IC-MDL routing."""
    c_route = bp.alpha_exh_d2_tf * (L ** depth) if depth == 2 else bp.c_verify_per_cand_tf * (L ** depth)
    eff_reuse = p_hit * recall
    return c_route + eff_reuse * bp.c_delta_tf + (1.0 - eff_reuse) * bp.c_scratch_tf


def marginal_cost_amortized(
    bp: BackboneParams,
    L: int,
    K: int,
    p_hit: float,
    recall_at_k: float,
    beam_b: int = 0,
    router_train_tf_total: float = 2.0,
    horizon_M: int = 100,
) -> float:
    """
    Expected marginal TFLOPs per novel task under an Amortized Learned Router + Top-K IC-MDL verification,
    including strictly amortized signature extraction and router training overhead over horizon M tasks.
    """
    # Tiny MLP scoring overhead ~ 1e-4 TF per operator (explicitly included!)
    c_mlp = 1e-4 * L
    # Optional beam step-1 execution overhead (B operators x m=6 probe items)
    c_beam = beam_b * (0.25 * bp.c_verify_per_cand_tf)
    c_verify = K * bp.c_verify_per_cand_tf
    c_amort_overhead = (L * bp.c_sig_per_op_tf + router_train_tf_total) / max(1, horizon_M)
    c_route_total = bp.c_enc_task_tf + c_mlp + c_beam + c_verify + c_amort_overhead
    eff_reuse = p_hit * recall_at_k
    return c_route_total + eff_reuse * bp.c_delta_tf + (1.0 - eff_reuse) * bp.c_scratch_tf


def classify_regime(
    bp: BackboneParams,
    L: int,
    D: int,
    target_acc: float,
    a_delta: float,
    p_hit: float,
    recall: float,
    c_route: float,
) -> tuple[str, dict[str, float]]:
    """
    Exact four-regime phase classifier:
      - REGIME_III_FIDELITY_LIMITED: a_bar^D * a_delta < target_acc
      - REGIME_II_ROUTING_LIMITED:   c_route >= (C_scratch - C_delta)  (fails even at 100% recall & p_hit=1)
      - REGIME_IV_RECALL_OR_COV_LIMITED: c_route < (C_scratch - C_delta) but p_hit * recall <= recall_crit
      - REGIME_I_POSITIVE_RETURN:    net marginal cost strictly below scratch AND accuracy >= target_acc
    """
    comp_acc = (bp.a_bar_f10 ** D) * a_delta
    saving_if_hit = bp.c_scratch_tf - bp.c_delta_tf
    recall_crit = c_route / max(1e-9, p_hit * saving_if_hit) if p_hit > 0 else float("inf")
    c_marg = c_route + (p_hit * recall) * bp.c_delta_tf + (1.0 - p_hit * recall) * bp.c_scratch_tf
    net_saving_ratio = (bp.c_scratch_tf - c_marg) / bp.c_scratch_tf

    meta = {
        "comp_acc": comp_acc,
        "c_route_tf": c_route,
        "c_marg_tf": c_marg,
        "net_saving_ratio": net_saving_ratio,
        "recall_crit": recall_crit,
        "d50_f10": math.log(0.5) / math.log(min(0.9999, bp.a_bar_f10)),
    }
    if comp_acc < target_acc:
        return "REGIME_III_FIDELITY_OR_EXPRESSIVITY_LIMITED", meta
    if c_route >= saving_if_hit:
        return "REGIME_II_ROUTING_LIMITED", meta
    if recall <= recall_crit:
        return "REGIME_IV_RECALL_OR_COVERAGE_LIMITED", meta
    return "REGIME_I_POSITIVE_RETURN", meta


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    backbones = load_calibrated_backbones()
    report: dict[str, Any] = {"backbones": {}, "phase_grid": {}}

    print("=" * 94)
    print("ANALYTICAL PHASE-DIAGRAM MODEL (Calibrated from Frozen 6-Replication Phase 1 Data)")
    print("=" * 94)

    for bp in backbones:
        saving = bp.c_scratch_tf - bp.c_delta_tf
        L_star_exh = math.sqrt(saving / bp.alpha_exh_d2_tf)
        d50_f10 = math.log(0.5) / math.log(min(0.9999, bp.a_bar_f10))
        d50_f11 = math.log(0.5) / math.log(min(0.9999, bp.a_bar_f11))
        print(f"\nModel: {bp.name} ({bp.n_params_b:.2f}B)")
        print(
            f"  a_bar(F10)={bp.a_bar_f10*100:.1f}% (D_50={d50_f10:.1f} hops) | "
            f"a_bar(F11)={bp.a_bar_f11*100:.1f}% (D_50={d50_f11:.1f} hops)"
        )
        print(
            f"  C_atom={bp.c_atom_tf:.0f} TF | C_delta={bp.c_delta_tf:.0f} TF | "
            f"C_scratch(N=24)={bp.c_scratch_tf:.0f} TF | Net Reuse Gain={saving:.0f} TF"
        )
        print(
            f"  Exhaustive 2-hop break-even |L|^* = {L_star_exh:.2f} operators "
            f"(alpha={bp.alpha_exh_d2_tf:.2f} TF/|L|^2)"
        )

        # Amortization horizon M^* to pay back building a library of size L (assuming K=5 amortized router, 80% recall)
        rows = []
        print(
            "\n  Library Scaling Forecast (D=2, p_hit=(|L|/32)^2, K=5 Amortized Router @ 80% Recall, M=100 horizon):"
        )
        print(
            f"  {'|L|':>4s} | {'p_hit':>6s} | {'C_exh':>9s} | {'Exh/Scr':>8s} | "
            f"{'C_amort':>9s} | {'Amort/Scr':>9s} | {'Recall*':>8s} | {'BreakEven M*':>12s}"
        )
        for L in [4, 8, 16, 32, 64]:
            p_hit = coverage_model(L, L_world=32, depth=2)
            c_exh = marginal_cost_exhaustive(bp, L, p_hit=p_hit, recall=1.0, depth=2)
            c_am = marginal_cost_amortized(bp, L, K=5, p_hit=p_hit, recall_at_k=0.80, beam_b=3, horizon_M=100)
            # Critical recall required for amortized K=5 router to beat scratch at this |L|
            c_route_am = c_am - (p_hit * 0.80 * bp.c_delta_tf + (1.0 - p_hit * 0.80) * bp.c_scratch_tf)
            rec_crit = c_route_am / max(1e-9, p_hit * saving)
            net_per_task = bp.c_scratch_tf - c_am
            upfront = L * bp.c_atom_tf
            m_star = upfront / net_per_task if net_per_task > 0 else float("inf")
            rows.append(
                {
                    "L": L,
                    "p_hit": p_hit,
                    "c_exh_tf": c_exh,
                    "exh_ratio": c_exh / bp.c_scratch_tf,
                    "c_amort_tf": c_am,
                    "amort_ratio": c_am / bp.c_scratch_tf,
                    "recall_crit_K5": rec_crit,
                    "break_even_horizon_M_star": m_star if math.isfinite(m_star) else None,
                }
            )
            m_str = f"{m_star:10.1f}" if math.isfinite(m_star) else "       INF"
            print(
                f"  {L:4d} | {p_hit:6.3f} | {c_exh:8.0f}T | {c_exh/bp.c_scratch_tf:7.2f}x | "
                f"{c_am:8.0f}T | {c_am/bp.c_scratch_tf:8.2f}x | {rec_crit*100:7.1f}% | {m_str}"
            )

        # Predict when Amortized Router transitions from Self-Accelerating to Self-Limiting:
        # Compare d(C_marg)/dL for Exhaustive vs Amortized across L = 4 -> 8 -> 16 -> 32
        report["backbones"][bp.name] = {
            "params": asdict(bp),
            "L_star_exhaustive_d2": L_star_exh,
            "d50_f10": d50_f10,
            "d50_f11": d50_f11,
            "scaling_forecast": rows,
        }

    out_path = OUT_DIR / "phase2_analytical_forecast.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved calibrated analytical phase forecast -> {out_path}")


if __name__ == "__main__":
    main()
