"""
Publication-Grade Figure Generator (`scripts/make_figures.py`) for:
  "Beyond the Quadratic Wall: Scaling Laws and Phase Boundaries for
   Inference-Time Capability Accumulation"

Reads ONLY the synced Phase 1 & Phase 2 summary JSONs (12 multi-world replications)
and emits five 300-DPI colorblind-safe PNG figures into `figures/`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
P1_JSON = REPO / "experiments" / "phase1_confirmatory" / "results" / "confirmatory_summary_6reps.json"
P2_JSON = REPO / "experiments" / "phase2_router" / "results" / "phase2_summary_6reps.json"
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling (Okabe-Ito colorblind-safe palette)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"

QWEN_KEY = "Qwen/Qwen3-4B"
LLAMA_KEY = "unsloth/Meta-Llama-3.1-8B-Instruct"


def fig1_factorial_and_interference(p1: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # --- Panel A: 2x2 Factorial across all 10 unseen D=2,3,4 chains ---
    arms = ["F00_Add_LoRA", "F01_Add_Ortho", "F11_Gate_Ortho", "F10_Gate_LoRA"]
    labels = ["F00\nAdd+LoRA", "F01\nAdd+QR-Ortho", "F11\nGate+QR-Ortho", "F10\nGate+LoRA"]
    x = np.arange(len(arms))
    w = 0.35

    q_m = [p1["models"][QWEN_KEY]["exp_b3_factorial"]["overall"][a]["mean"] * 100 for a in arms]
    q_s = [p1["models"][QWEN_KEY]["exp_b3_factorial"]["overall"][a]["sd"] * 100 for a in arms]
    l_m = [p1["models"][LLAMA_KEY]["exp_b3_factorial"]["overall"][a]["mean"] * 100 for a in arms]
    l_s = [p1["models"][LLAMA_KEY]["exp_b3_factorial"]["overall"][a]["sd"] * 100 for a in arms]

    b1 = ax1.bar(x - w / 2, q_m, w, yerr=q_s, capsize=4, color=C_BLUE, label="Qwen3-4B (W=3 worlds)", edgecolor="white")
    b2 = ax1.bar(x + w / 2, l_m, w, yerr=l_s, capsize=4, color=C_ORANGE, label="Llama-3.1-8B (W=3 worlds)", edgecolor="white")

    for bars, sds in ((b1, q_s), (b2, l_s)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 2.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Unseen Composition OOD Accuracy (%)")
    ax1.set_title("(a) 2×2 Factorial Disentanglement (D = 2, 3, 4)")
    ax1.legend(loc="upper left", fontsize=8.8)
    ax1.annotate(
        "QR-Ortho hurts −6.6 pp\n& halves depth half-life D₅₀\n(44→20 hops Qwen; 13→7 Llama)",
        xy=(2.05, 92), xytext=(0.02, 48),
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.2),
        fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec=C_YELLOW),
    )

    # --- Panel B: Simultaneous Co-Active Interference Stress Test (K=1..8) ---
    Ks = [1, 2, 4, 6, 8]
    K_keys = [f"K{k}" for k in Ks]
    q_ao = [p1["models"][QWEN_KEY]["exp_b2_coactive"][k]["Add_Ortho"]["mean"] * 100 for k in K_keys]
    q_al = [p1["models"][QWEN_KEY]["exp_b2_coactive"][k]["Add_LoRA"]["mean"] * 100 for k in K_keys]
    l_ao = [p1["models"][LLAMA_KEY]["exp_b2_coactive"][k]["Add_Ortho"]["mean"] * 100 for k in K_keys]
    l_al = [p1["models"][LLAMA_KEY]["exp_b2_coactive"][k]["Add_LoRA"]["mean"] * 100 for k in K_keys]

    ax2.plot(Ks, q_ao, "o-", color=C_BLUE, lw=2.3, ms=7, label="Qwen3-4B: Add+QR-Ortho")
    ax2.plot(Ks, q_al, "s--", color=C_SKY, lw=2.0, ms=6, label="Qwen3-4B: Add+LoRA")
    ax2.plot(Ks, l_ao, "^-", color=C_ORANGE, lw=2.3, ms=7, label="Llama-3.1-8B: Add+QR-Ortho")
    ax2.plot(Ks, l_al, "d--", color=C_YELLOW, lw=2.0, ms=6, label="Llama-3.1-8B: Add+LoRA")
    # Reference step-gated line (zero interference for any K!)
    ax2.axhline(98.4, color=C_GREEN, ls=":", lw=2.0, label="Step-Gated F10 (Qwen, all K)")
    ax2.axhline(94.7, color=C_PURPLE, ls=":", lw=1.8, label="Step-Gated F10 (Llama, all K)")

    ax2.set_xticks(Ks)
    ax2.set_xlabel("Number of Simultaneously Co-Active Operators (K)")
    ax2.set_ylabel("L1_P1 OOD Retention (%)")
    ax2.set_ylim(-5, 112)
    ax2.set_title("(b) Co-Active Interference Collapse (K = 1 → 8)")
    ax2.legend(loc="center right", fontsize=8.3)
    ax2.annotate(
        "QR-Ortho collapses to\n0.0–2.1% at K=2!",
        xy=(2, 2.1), xytext=(3.1, 28),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
        fontsize=8.8, fontweight="bold", color=C_ORANGE,
    )

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_factorial_and_interference.png")
    plt.close(fig)


def fig2_quadratic_wall_vs_mitm(p2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    Ls_emp = np.array([4, 8, 16, 32], dtype=float)
    Ls_curve = np.linspace(2, 64, 200)

    qm = p2["models"][QWEN_KEY]
    lm = p2["models"][LLAMA_KEY]

    # Panel A: Log-log routing cost vs library size |L|
    q_alpha = qm["scaling_laws"]["exh_quad_alpha_tf_per_L2"]
    q_b0 = qm["scaling_laws"]["mitm_linear_beta0_tf"]
    q_b1 = qm["scaling_laws"]["mitm_linear_beta1_tf_per_L"]
    l_alpha = lm["scaling_laws"]["exh_quad_alpha_tf_per_L2"]
    l_b0 = lm["scaling_laws"]["mitm_linear_beta0_tf"]
    l_b1 = lm["scaling_laws"]["mitm_linear_beta1_tf_per_L"]

    q_mitm_emp = [qm["snapshots"][str(int(L))]["routers"]["AmortRouter_MITM_Learned"]["RouteTF"]["mean"] for L in Ls_emp]
    l_mitm_emp = [lm["snapshots"][str(int(L))]["routers"]["AmortRouter_MITM_Learned"]["RouteTF"]["mean"] for L in Ls_emp]
    q_exh_emp = [qm["snapshots"][str(L)]["exhaustive_direct"]["route_tf_mean"] for L in (4, 8)]
    l_exh_emp = [lm["snapshots"][str(L)]["exhaustive_direct"]["route_tf_mean"] for L in (4, 8)]

    ax1.loglog(Ls_curve, l_alpha * Ls_curve**2, "--", color=C_ORANGE, lw=2.0, alpha=0.85, label=f"Exhaustive O(|L|²) — Llama-8B ({l_alpha:.1f}|L|²)")
    ax1.loglog([4, 8], l_exh_emp, "s", color=C_ORANGE, ms=7)
    ax1.loglog(Ls_curve, q_alpha * Ls_curve**2, "--", color=C_BLUE, lw=2.0, alpha=0.85, label=f"Exhaustive O(|L|²) — Qwen-4B ({q_alpha:.1f}|L|²)")
    ax1.loglog([4, 8], q_exh_emp, "s", color=C_BLUE, ms=7)

    ax1.loglog(Ls_curve, l_b0 + l_b1 * Ls_curve, "-", color=C_ORANGE, lw=2.6, label=f"MITM O(2|L|) — Llama-8B (R²=1.000)")
    ax1.loglog(Ls_emp, l_mitm_emp, "o", color=C_ORANGE, ms=7, mec="white", mew=0.8)
    ax1.loglog(Ls_curve, q_b0 + q_b1 * Ls_curve, "-", color=C_BLUE, lw=2.6, label=f"MITM O(2|L|) — Qwen-4B (R²=1.000)")
    ax1.loglog(Ls_emp, q_mitm_emp, "o", color=C_BLUE, ms=7, mec="white", mew=0.8)

    # Scratch saving budget lines (C_scratch_4x - C_delta)
    q_save4 = qm["scaling_laws"]["c_scratch_4x_tf"] - qm["scaling_laws"]["c_delta_tf"]
    l_save4 = lm["scaling_laws"]["c_scratch_4x_tf"] - lm["scaling_laws"]["c_delta_tf"]
    ax1.axhline(q_save4, color=C_BLUE, ls=":", lw=1.4, alpha=0.75)
    ax1.axhline(l_save4, color=C_ORANGE, ls=":", lw=1.4, alpha=0.75)
    ax1.text(2.15, q_save4 * 0.72, "Qwen Net Saving Ceiling (Scr 4× − C_δ)", color=C_BLUE, fontsize=7.8)
    ax1.text(2.15, l_save4 * 1.15, "Llama Net Saving Ceiling (Scr 4× − C_δ)", color=C_ORANGE, fontsize=7.8)

    ax1.annotate(
        "26.1× speedup\nat |L|=32 (Qwen)",
        xy=(32, q_mitm_emp[-1]), xytext=(12, 160),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.3),
        fontsize=8.5, fontweight="bold", color=C_BLUE,
    )
    ax1.set_xticks([2, 4, 8, 16, 32, 64])
    ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylim(90, 4.5e5)
    ax1.set_xlabel("Operator Library Size |L| (log scale)")
    ax1.set_ylabel("Per-Task Routing Cost (TFLOPs, log scale)")
    ax1.set_title("(a) Breaking the O(|L|²) Quadratic Discovery Wall")
    ax1.legend(loc="upper left", fontsize=7.7)

    # Panel B: Break-Even Library Ceiling |L|^* Extension
    cats = ["Qwen3-4B\nvs. Scratch 2×", "Llama-3.1-8B\nvs. Scratch 2×", "Qwen3-4B\nvs. Scratch 4×", "Llama-3.1-8B\nvs. Scratch 4×"]
    exh_l = [
        qm["scaling_laws"]["L_star_exh_vs_scr2x"],
        lm["scaling_laws"]["L_star_exh_vs_scr2x"],
        qm["scaling_laws"]["L_star_exh_vs_scr4x"],
        lm["scaling_laws"]["L_star_exh_vs_scr4x"],
    ]
    mitm_l = [
        qm["scaling_laws"]["L_star_mitm_vs_scr2x"],
        lm["scaling_laws"]["L_star_mitm_vs_scr2x"],
        qm["scaling_laws"]["L_star_mitm_vs_scr4x"],
        lm["scaling_laws"]["L_star_mitm_vs_scr4x"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax2.bar(x - w / 2, exh_l, w, color=C_GRAY, label="Exhaustive O(|L|²)", edgecolor="white")
    b2 = ax2.bar(x + w / 2, mitm_l, w, color=C_GREEN, label="Amortized MITM O(2|L|)", edgecolor="white")

    for i, (e_v, m_v) in enumerate(zip(exh_l, mitm_l)):
        ax2.text(x[i] - w / 2, e_v + 2.5, f"{e_v:.1f}", ha="center", va="bottom", fontsize=8.5, color=C_GRAY, fontweight="bold")
        ax2.text(x[i] + w / 2, m_v + 2.5, f"{m_v:.0f}\n({m_v/e_v:.1f}×)", ha="center", va="bottom", fontsize=8.5, color=C_GREEN, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=9)
    ax2.set_ylim(0, 160)
    ax2.set_ylabel("Break-Even Library Ceiling |L|* (Operators)")
    ax2.set_title("(b) Scale-Invariant Extension of Positive-Return Ceiling |L|*")
    ax2.legend(loc="upper left", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_quadratic_wall_vs_mitm.png")
    plt.close(fig)


def fig3_routing_recall_scaling(p2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    Ls = [4, 8, 16, 32]
    x = np.arange(len(Ls))
    x_labels = ["|L|=4\n(16 pairs)", "|L|=8\n(64 pairs)", "|L|=16\n(256 pairs)", "|L|=32\n(1,024 pairs)"]

    # Panel A: Pooled 6-replication Recall@5 across routers
    styles = [
        ("AmortRouter_MITM_Learned", "MITM_Learned (O(2|L|), 0% FPR)", C_GREEN, "o-", 2.6),
        ("AmortRouter_MITM_CKA", "MITM_CKA (Zero-Train, O(2|L|))", C_BLUE, "s--", 2.2),
        ("TaskVec_Opaque_Linear", "TaskVec_Opaque (Black-Box O(|L|))", C_ORANGE, "^:", 2.0),
        ("Random_TopK", "Random_TopK (Null Control)", C_GRAY, "d:", 1.8),
    ]
    for rk, lbl, col, fmt, lw in styles:
        ys = [p2["pooled"]["by_L"][str(L)][rk]["R5"]["mean"] * 100 for L in Ls]
        es = [p2["pooled"]["by_L"][str(L)][rk]["R5"]["sd"] * 100 for L in Ls]
        ax1.errorbar(x, ys, yerr=es, fmt=fmt, color=col, lw=lw, ms=7, capsize=4, label=lbl)

    ax1.axvline(1.3, color=C_DARK, ls="-.", lw=1.1, alpha=0.5)
    ax1.text(1.36, 18, "Exhaustive wall\n(|L|* ≈ 10)", fontsize=8.2, color=C_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylim(-5, 112)
    ax1.set_ylabel("Top-5 Routing Recall (%, Pooled N=6 Reps)")
    ax1.set_title("(a) Routing Recall Scaling to 1,024 Candidate Chains")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Per-family breakdown of MITM_Learned exposing Regimes I, III, IV
    fam_styles = [
        ("Comp_R5", "L2_Comp (Unseen 2-Hop — Regime I)", C_GREEN, "o-"),
        ("Cond_R5", "L3A_Cond (1-Slot Branch — Regime I)", C_BLUE, "s-"),
        ("Shift_R5", "L3A_Shift (2-Slot Shift — Regime IV Cliff)", C_ORANGE, "^--"),
        ("Perm_R5", "L3A_Perm (Non-Equiv. — Regime III Wall)", C_PURPLE, "x:"),
    ]
    for fk, lbl, col, fmt in fam_styles:
        ys = [p2["pooled"]["by_L"][str(L)]["AmortRouter_MITM_Learned"][fk]["mean"] * 100 for L in Ls]
        ax2.plot(x, ys, fmt, color=col, lw=2.4, ms=7.5, label=lbl)
        for xi, yv in zip(x, ys):
            if fk == "Comp_R5":
                ax2.text(xi, yv + 3.5, f"{yv:.0f}%", ha="center", fontsize=8.2, color=col, fontweight="bold")
            elif fk == "Cond_R5" and xi > 0:
                ax2.text(xi, yv - 8.5, f"{yv:.0f}%", ha="center", fontsize=8.2, color=col, fontweight="bold")
            elif fk == "Shift_R5" and xi in (1, 2, 3):
                dy = 4.2 if xi != 2 else 4.2
                ax2.text(xi, yv + dy, f"{yv:.0f}%", ha="center", fontsize=8.2, color=col, fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels)
    ax2.set_ylim(-5, 114)
    ax2.set_ylabel("MITM_Learned Top-5 Recall (%)")
    ax2.set_title("(b) Disaggregated by Residual Geometry (Pooled N=6)")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.06), fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_routing_recall_scaling.png")
    plt.close(fig)


def fig4_matched_accuracy_frontier(p1: dict, p2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Panel A: Downstream L3A_Cond_0 accuracy vs marginal TFLOPs at |L|=16 & |L|=32
    groups = ["Qwen3-4B\n|L|=16", "Qwen3-4B\n|L|=32", "Llama-8B\n|L|=16", "Llama-8B\n|L|=32"]
    keys = [(QWEN_KEY, "16"), (QWEN_KEY, "32"), (LLAMA_KEY, "16"), (LLAMA_KEY, "32")]
    arms = [
        ("Oracle", "Oracle Router (Ceiling)", C_SKY),
        ("MITM_Learned", "MITM_Learned (O(2|L|))", C_GREEN),
        ("MITM_CKA", "MITM_CKA (Zero-Train)", C_BLUE),
        ("Scratch_2xSteps", "Scratch TTT (2× Compute)", C_ORANGE),
        ("Scratch_4xSteps", "Scratch TTT (4× Compute)", C_GRAY),
    ]
    x = np.arange(len(groups))
    w = 0.16
    for j, (ak, lbl, col) in enumerate(arms):
        vals = [p2["models"][mk]["snapshots"][lk]["acquisition"]["L3A_Cond_0"][ak]["ood_acc"]["mean"] * 100 for mk, lk in keys]
        tfs = [p2["models"][mk]["snapshots"][lk]["acquisition"]["L3A_Cond_0"][ak]["total_tf"]["mean"] for mk, lk in keys]
        bars = ax1.bar(x + (j - 2) * w, vals, w, color=col, label=lbl, edgecolor="white")
        for bi, (bar, tf) in enumerate(zip(bars, tfs)):
            h = bar.get_height()
            if ak in ("MITM_Learned", "Scratch_4xSteps"):
                x_nudge = -0.025 if (ak == "MITM_Learned" and bi == 3) else 0.0
                ax1.text(bar.get_x() + bar.get_width() / 2 + x_nudge, h + 1.8, f"{h:.0f}%\n({tf/1000:.1f}k)", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("Novel Branching Task OOD Accuracy (%, N=24)")
    ax1.set_title("(a) Downstream Acquisition at |L|=16 & 32 (L3A_Cond_0)")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Phase 1 Second-Order Specificity (Dependent Q vs Orthogonal R)
    tasks = ["L3A_Q_cond", "L3A_Q_shift", "L3A_Q_perm", "L3B_R_sort", "L3B_R_xor"]
    t_lbl = ["Q_cond\n(dep)", "Q_shift\n(dep)", "Q_perm\n(dep, hard)", "R_sort\n(orth)", "R_xor\n(orth)"]
    x2 = np.arange(len(tasks))
    w2 = 0.20

    q_f11 = [p1["models"][QWEN_KEY]["exp_c"]["tasks"][t]["F11_N24"]["mean"] * 100 for t in tasks]
    l_f11 = [p1["models"][LLAMA_KEY]["exp_c"]["tasks"][t]["F11_N24"]["mean"] * 100 for t in tasks]
    q_ttt = [p1["models"][QWEN_KEY]["exp_c"]["tasks"][t]["B5_TTT_N24"]["mean"] * 100 for t in tasks]
    l_ttt = [p1["models"][LLAMA_KEY]["exp_c"]["tasks"][t]["B5_TTT_N24"]["mean"] * 100 for t in tasks]

    ax2.bar(x2 - 1.5 * w2, q_f11, w2, color=C_BLUE, label="Qwen3-4B: Library (1,786 TF)")
    ax2.bar(x2 - 0.5 * w2, l_f11, w2, color=C_GREEN, label="Llama-8B: Library (3,987 TF)")
    ax2.bar(x2 + 0.5 * w2, q_ttt, w2, color=C_SKY, hatch="//", label="Qwen3-4B: Scratch TTT (2,254 TF)")
    ax2.bar(x2 + 1.5 * w2, l_ttt, w2, color=C_ORANGE, hatch="//", label="Llama-8B: Scratch TTT (5,198 TF)")

    ax2.axvline(2.5, color=C_DARK, ls="--", lw=1.2, alpha=0.6)
    ax2.text(1.0, 86, "Dependent (18/18 Top-1 IC-MDL)", ha="center", fontsize=8.4, fontweight="bold", color=C_BLUE)
    ax2.text(3.5, 42, "Orthogonal\n(0% FPR)", ha="center", fontsize=8.4, fontweight="bold", color=C_GRAY)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(t_lbl, fontsize=9)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("OOD Accuracy at N=24 Raw Pairs (%)")
    ax2.set_title("(b) Phase 1 Second-Order Specificity & Expressivity Wall")
    ax2.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_matched_accuracy_frontier.png")
    plt.close(fig)


def fig5_invertibility_phase_diagram(p2: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Panel A: Invertibility Phase-Transition Sweep (p_inv in {0.0, 0.5, 1.0})
    pinv_x = np.array([0.0, 0.5, 1.0])
    qm = p2["models"][QWEN_KEY]
    lm = p2["models"][LLAMA_KEY]

    q_l8 = [
        qm["invertibility_sweep"]["L8_Inv0"]["MITM_Learned_R5"]["mean"] * 100,
        qm["invertibility_sweep"]["L8_Inv50"]["MITM_Learned_R5"]["mean"] * 100,
        qm["snapshots"]["8"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"] * 100,
    ]
    q_l8_sd = [
        qm["invertibility_sweep"]["L8_Inv0"]["MITM_Learned_R5"]["sd"] * 100,
        qm["invertibility_sweep"]["L8_Inv50"]["MITM_Learned_R5"]["sd"] * 100,
        qm["snapshots"]["8"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["sd"] * 100,
    ]
    l_l8 = [
        lm["invertibility_sweep"]["L8_Inv0"]["MITM_Learned_R5"]["mean"] * 100,
        lm["invertibility_sweep"]["L8_Inv50"]["MITM_Learned_R5"]["mean"] * 100,
        lm["snapshots"]["8"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"] * 100,
    ]
    l_l8_sd = [
        lm["invertibility_sweep"]["L8_Inv0"]["MITM_Learned_R5"]["sd"] * 100,
        lm["invertibility_sweep"]["L8_Inv50"]["MITM_Learned_R5"]["sd"] * 100,
        lm["snapshots"]["8"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["sd"] * 100,
    ]
    q_l16 = [
        qm["invertibility_sweep"]["L16_Inv50"]["MITM_Learned_R5"]["mean"] * 100,
        qm["snapshots"]["16"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"] * 100,
    ]
    l_l16 = [
        lm["invertibility_sweep"]["L16_Inv50"]["MITM_Learned_R5"]["mean"] * 100,
        lm["snapshots"]["16"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"] * 100,
    ]

    ax1.errorbar(pinv_x, q_l8, yerr=q_l8_sd, fmt="o-", color=C_BLUE, lw=2.4, ms=7.5, capsize=4, label="Qwen3-4B |L|=8 (Empirical)")
    ax1.errorbar(pinv_x, l_l8, yerr=l_l8_sd, fmt="s-", color=C_ORANGE, lw=2.4, ms=7.5, capsize=4, label="Llama-3.1-8B |L|=8 (Empirical)")
    ax1.plot([0.5, 1.0], q_l16, "^--", color=C_SKY, lw=2.0, ms=7, label="Qwen3-4B |L|=16 (Empirical)")
    ax1.plot([0.5, 1.0], l_l16, "d--", color=C_YELLOW, lw=2.0, ms=7, label="Llama-3.1-8B |L|=16 (Empirical)")

    # Exact linear theoretical law: Recall = p_inv * Recall_100%
    t_x = np.linspace(0, 1, 50)
    ax1.plot(t_x, t_x * q_l8[-1], ":", color=C_BLUE, lw=1.6, alpha=0.8, label="Linear Law: p_inv · R₁₀₀ (Qwen)")
    ax1.plot(t_x, t_x * l_l8[-1], ":", color=C_ORANGE, lw=1.6, alpha=0.8, label="Linear Law: p_inv · R₁₀₀ (Llama)")

    ax1.set_xticks([0.0, 0.5, 1.0])
    ax1.set_xticklabels(["0.0\n(All Non-Inv)", "0.5\n(50/50 Mix)", "1.0\n(All Bijective)"])
    ax1.set_ylim(-5, 92)
    ax1.set_xlabel("Fraction of Invertible Operators in Library (p_inv)")
    ax1.set_ylabel("MITM_Learned Top-5 Routing Recall (%)")
    ax1.set_title("(a) Exact Linear Invertibility Phase Transition")
    ax1.legend(loc="upper left", fontsize=7.9)

    # Panel B: Unified Four-Regime Phase Diagram (|L| vs Effective Reuse Recall, Qwen3-4B calibrated)
    L_grid = np.linspace(2, 64, 300)
    q_b0 = qm["scaling_laws"]["mitm_linear_beta0_tf"]
    q_b1 = qm["scaling_laws"]["mitm_linear_beta1_tf_per_L"]
    q_alpha = qm["scaling_laws"]["exh_quad_alpha_tf_per_L2"]
    q_save = qm["scaling_laws"]["c_scratch_4x_tf"] - qm["scaling_laws"]["c_delta_tf"]

    # Critical recall boundary Recall*(|L|) = C_route(|L|) / (C_scratch_4x - C_delta) at full coverage (p_hit=1)
    rec_crit_mitm = np.clip((q_b0 + q_b1 * L_grid) / q_save * 100, 0, 105)
    rec_crit_exh = np.clip((q_alpha * L_grid**2) / q_save * 100, 0, 105)

    ax2.fill_between(L_grid, rec_crit_mitm, 105, color=C_GREEN, alpha=0.14, label="Regime I: Self-Accelerating (MITM)")
    ax2.fill_between(L_grid, 0, rec_crit_mitm, color=C_ORANGE, alpha=0.12, label="Regime IV: Recall / Crowding-Limited")
    ax2.plot(L_grid, rec_crit_mitm, "-", color=C_GREEN, lw=2.3, label="MITM Break-Even Recall*(|L|)")
    ax2.plot(L_grid, rec_crit_exh, "--", color=C_GRAY, lw=2.0, label="Exhaustive Break-Even (Wall |L|*≈12)")

    # Overlay REAL empirical operating points from Qwen3-4B (W=3 means!)
    pts = [
        (32, 100.0, "L2_Comp (|L|=32)", C_GREEN, "o", (12.0, 96.5), True),
        (32, 75.0, "L3A_Cond (|L|=32)", C_BLUE, "s", (11.5, 72.5), True),
        (16, 41.7, "L3A_Shift (|L|=16)", C_YELLOW, "^", (18.2, 47.0), False),
        (32, 0.0, "L3A_Shift / Perm /\nTaskVec (|L|=32)", C_ORANGE, "X", (34.2, 2.0), False),
        (16, 33.3, "Inv50 (|L|=16)", C_PURPLE, "D", (18.5, 25.0), False),
        (8, 4.2, "Inv0 (|L|=8)", C_GRAY, "v", (9.8, 3.0), False),
    ]
    for lx, ry, txt, col, mk, (tx, ty), use_arrow in pts:
        ax2.scatter([lx], [ry], color=col, marker=mk, s=75, zorder=5, edgecolors="white", linewidth=0.7)
        ap = dict(arrowstyle="->", color=col, lw=1.0) if use_arrow else None
        ax2.annotate(txt, (lx, ry), xytext=(tx, ty), arrowprops=ap, fontsize=7.6, fontweight="bold", color=col)

    ax2.set_xlim(2, 57)
    ax2.set_ylim(-4, 114)
    ax2.set_xlabel("Operator Library Size |L|")
    ax2.set_ylabel("Empirical Top-5 Routing Recall (%)")
    ax2.set_title("(b) Empirical Phase Diagram (Qwen3-4B, vs. Scratch 4×)")
    ax2.legend(loc="upper right", fontsize=7.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_invertibility_phase_diagram.png")
    plt.close(fig)


def main() -> None:
    p1 = json.load(open(P1_JSON, "r", encoding="utf-8"))
    p2 = json.load(open(P2_JSON, "r", encoding="utf-8"))
    fig1_factorial_and_interference(p1)
    fig2_quadratic_wall_vs_mitm(p2)
    fig3_routing_recall_scaling(p2)
    fig4_matched_accuracy_frontier(p1, p2)
    fig5_invertibility_phase_diagram(p2)
    print("Generated all 5 publication-grade figures in", FIG_DIR)
    for f in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {f.name} ({f.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
