"""
World-Level Statistical Analysis, Scaling-Law Fitting & Phase-Boundary Mapping (`analyze_phase2.py`)
for all 6 Phase 2 Replications (2 Model Families x 3 Independent 32-Operator Worlds).

Unit of statistical uncertainty: independent procedural world (`W = 3` per model, `df = 2`;
pooled `N = 6`, `df = 5`), never correlated tasks within a world.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
T_CRIT_DF2 = 4.302652729911275
T_CRIT_DF5 = 2.5705818366147395


def mean_sd_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci95": float("nan")}
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    tc = T_CRIT_DF2 if n == 3 else (T_CRIT_DF5 if n == 6 else 1.96)
    return {
        "n": n,
        "mean": m,
        "sd": sd,
        "ci95": float(tc * sd / math.sqrt(n)) if n > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def main() -> None:
    paths = sorted(glob.glob(str(RESULTS_DIR / "phase2_mitm__*__w*.json")))
    by_model: dict[str, list[dict[str, Any]]] = {}
    for p in paths:
        d = json.load(open(p, "r", encoding="utf-8"))
        by_model.setdefault(d["model_id"], []).append(d)
    for m in by_model:
        by_model[m].sort(key=lambda x: x["world_seed"])

    print(f"Loaded {sum(len(v) for v in by_model.values())} Phase 2 MITM replications across {len(by_model)} model families.")
    summary: dict[str, Any] = {"models": {}, "pooled": {}}

    routers = ("Random_TopK", "TaskVec_Opaque_Linear", "AmortRouter_MITM_CKA", "AmortRouter_MITM_Learned")
    fams = ("L2_Comp", "L3A_Cond", "L3A_Shift", "L3A_Perm")

    for mid, runs in by_model.items():
        print("\n" + "=" * 100)
        print(f"MODEL: {mid}  (W={len(runs)} worlds: {[r['world_seed'] for r in runs]}, params={runs[0]['n_params_b']:.2f}B)")
        print("=" * 100)
        msum: dict[str, Any] = {"n_params_b": runs[0]["n_params_b"], "worlds": [r["world_seed"] for r in runs]}

        # 1. Atomic bidirectional fidelity
        fwd_bij = mean_sd_ci([r["atomic_fwd_bij_mean_acc"] for r in runs])
        inv_bij = mean_sd_ci([r["atomic_inv_bij_mean_acc"] for r in runs])
        fwd_non = mean_sd_ci([r["atomic_fwd_noninv_mean_acc"] for r in runs])
        inv_non = mean_sd_ci([r["atomic_inv_noninv_mean_acc"] for r in runs])
        atom_fwd_tf = float(np.mean([r["atomic_fwd_compile_tf"] / (r["n_ops"] + r["n_noninv"]) for r in runs]))
        atom_inv_tf = float(np.mean([r["atomic_inv_compile_tf"] / (r["n_ops"] + r["n_noninv"]) for r in runs]))
        msum["atomic"] = {
            "fwd_bij": fwd_bij,
            "inv_bij": inv_bij,
            "fwd_noninv": fwd_non,
            "inv_noninv": inv_non,
            "compile_tf_per_fwd_op": atom_fwd_tf,
            "compile_tf_per_inv_op": atom_inv_tf,
        }
        print(
            f"[ATOMIC FIDELITY] Bijective Fwd={fwd_bij['mean']*100:.1f}%±{fwd_bij['sd']*100:.1f}% | "
            f"Bijective Inv={inv_bij['mean']*100:.1f}%±{inv_bij['sd']*100:.1f}% | "
            f"NonInv Fwd={fwd_non['mean']*100:.1f}% | NonInv PseudoInv={inv_non['mean']*100:.1f}% | "
            f"CompileTF/op: fwd={atom_fwd_tf:.0f}, inv={atom_inv_tf:.0f}"
        )

        # 2. Library Growth Scaling |L| in {4, 8, 16, 32}
        msum["snapshots"] = {}
        mitm_tf_by_L: list[float] = []
        exh_tf_by_L: dict[int, float] = {}
        Ls = [4, 8, 16, 32]
        for L in Ls:
            Ls_str = str(L)
            print(f"\n--- |L| = {L} ({L*L} candidate pairs, 100% bijective) ---")
            msum["snapshots"][Ls_str] = {"routers": {}, "acquisition": {}}
            for rn in routers:
                r1_w, r5_w, r10_w, ex_w, fpr_w, tf_w = [], [], [], [], [], []
                fam_r5_w: dict[str, list[float]] = {f: [] for f in fams}
                for r in runs:
                    tasks = r["snapshots"][Ls_str]["tasks"]
                    dep = [v for v in tasks.values() if v["kind"] != "L3B_Orth"]
                    orth = [v for v in tasks.values() if v["kind"] == "L3B_Orth"]
                    r1_w.append(float(np.mean([v["routers"][rn]["recall_1"] for v in dep])))
                    r5_w.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep])))
                    r10_w.append(float(np.mean([v["routers"][rn]["recall_10"] for v in dep])))
                    ex_w.append(float(np.mean([1.0 if v["routers"][rn]["verify"]["found_chain"] == v["true_chain"] else 0.0 for v in dep])))
                    fpr_w.append(float(np.mean([1.0 if v["routers"][rn]["verify"]["accepted_rel15"] else 0.0 for v in orth])))
                    tf_w.append(float(np.mean([v["routers"][rn]["route_total_tf"] for v in dep])))
                    for f in fams:
                        ft = [v for v in dep if v["kind"] == f]
                        fam_r5_w[f].append(float(np.mean([v["routers"][rn]["recall_5"] for v in ft])))

                st = {
                    "R1": mean_sd_ci(r1_w),
                    "R5": mean_sd_ci(r5_w),
                    "R10": mean_sd_ci(r10_w),
                    "ICMDL_Exact": mean_sd_ci(ex_w),
                    "FPR": mean_sd_ci(fpr_w),
                    "RouteTF": mean_sd_ci(tf_w),
                    "by_fam_R5": {f: mean_sd_ci(fam_r5_w[f]) for f in fams},
                }
                msum["snapshots"][Ls_str]["routers"][rn] = st
                if rn == "AmortRouter_MITM_Learned":
                    mitm_tf_by_L.append(st["RouteTF"]["mean"])
                print(
                    f"  {rn:24s} | R@1={st['R1']['mean']*100:5.1f}% | "
                    f"R@5={st['R5']['mean']*100:5.1f}%±{st['R5']['sd']*100:4.1f}% | "
                    f"Exact={st['ICMDL_Exact']['mean']*100:5.1f}% | FPR={st['FPR']['mean']*100:4.1f}% | "
                    f"TF={st['RouteTF']['mean']:6.1f} | "
                    f"Comp={st['by_fam_R5']['L2_Comp']['mean']*100:5.1f}% "
                    f"Cond={st['by_fam_R5']['L3A_Cond']['mean']*100:5.1f}% "
                    f"Shift={st['by_fam_R5']['L3A_Shift']['mean']*100:5.1f}% "
                    f"Perm={st['by_fam_R5']['L3A_Perm']['mean']*100:4.1f}%"
                )

            # Direct Exhaustive measurement at L=4, 8
            exh_tfs, exh_exact = [], []
            for r in runs:
                for v in r["snapshots"][Ls_str]["tasks"].values():
                    if "Exhaustive_ICMDL" in v["routers"]:
                        exh_tfs.append(v["routers"]["Exhaustive_ICMDL"]["route_total_tf"])
                        if v["true_chain"] is not None:
                            exh_exact.append(1.0 if v["routers"]["Exhaustive_ICMDL"]["exact_match"] else 0.0)
            if exh_tfs:
                exh_tf_by_L[L] = float(np.mean(exh_tfs))
                msum["snapshots"][Ls_str]["exhaustive_direct"] = {
                    "route_tf_mean": exh_tf_by_L[L],
                    "exact_match_rate": float(np.mean(exh_exact)) if exh_exact else float("nan"),
                }
                print(
                    f"  {'Exhaustive_ICMDL (direct)':24s} | Exact={np.mean(exh_exact)*100:5.1f}% | "
                    f"TF={exh_tf_by_L[L]:6.1f} (speedup of MITM = {exh_tf_by_L[L]/mitm_tf_by_L[-1]:.2f}x)"
                )

            # Downstream acquisition benchmark at L=16, 32
            if runs[0]["snapshots"][Ls_str].get("acquisition_benchmark"):
                print(f"  [Downstream Acquisition at |L|={L} (W=3 worlds, N=24 vs Scratch 2x & 4x)]:")
                for tname in ("L3A_Shift_0", "L3A_Cond_0", "L3A_Perm_0", "L3B_R_sort"):
                    arms = ("MITM_CKA", "MITM_Learned", "Oracle", "Scratch_2xSteps", "Scratch_4xSteps")
                    row_d = {}
                    parts = []
                    for arm in arms:
                        vals_a, vals_tf = [], []
                        for r in runs:
                            ab = r["snapshots"][Ls_str]["acquisition_benchmark"][tname].get(arm)
                            if ab is not None:
                                vals_a.append(ab["ood_acc"])
                                vals_tf.append(ab.get("total_marg_tf", ab["compile_tf"]))
                        if vals_a:
                            sa, stf = mean_sd_ci(vals_a), mean_sd_ci(vals_tf)
                            row_d[arm] = {"ood_acc": sa, "total_tf": stf, "per_world_acc": [round(x * 100, 1) for x in vals_a]}
                            parts.append(f"{arm}={sa['mean']*100:4.1f}%({stf['mean']:.0f}TF)")
                    msum["snapshots"][Ls_str]["acquisition"][tname] = row_d
                    print(f"    {tname:11s}: " + " | ".join(parts))

        # 3. Exact Linear vs Quadratic Routing Scaling Law & Break-Even Crossover |L|^*!
        L_arr = np.array(Ls, dtype=float)
        mitm_arr = np.array(mitm_tf_by_L, dtype=float)
        # Fit C_MITM(|L|) = beta0 + beta1 * |L|
        beta1, beta0 = np.polyfit(L_arr, mitm_arr, 1)
        r2_lin = r2_score(mitm_arr, beta0 + beta1 * L_arr)
        # Fit C_exh(|L|) = alpha * |L|^2 from direct measurements at L=4, 8
        exh_Ls = np.array(sorted(exh_tf_by_L.keys()), dtype=float)
        exh_ys = np.array([exh_tf_by_L[int(x)] for x in exh_Ls], dtype=float)
        alpha_exh = float(np.sum((exh_Ls ** 2) * exh_ys) / np.sum(exh_Ls ** 4))

        # Use empirical Scratch_2xSteps (and 4xSteps) + Delta compile_tf from L=16/32
        c_scr2 = float(np.mean([
            r["snapshots"]["32"]["acquisition_benchmark"]["L3A_Cond_0"]["Scratch_2xSteps"]["compile_tf"]
            for r in runs
        ]))
        c_scr4 = float(np.mean([
            r["snapshots"]["32"]["acquisition_benchmark"]["L3A_Cond_0"]["Scratch_4xSteps"]["compile_tf"]
            for r in runs
        ]))
        c_delta = float(np.mean([
            r["snapshots"]["32"]["acquisition_benchmark"]["L3A_Cond_0"]["Oracle"]["compile_tf"]
            for r in runs
        ]))
        # Break-even library size against Scratch_2xSteps (and Scratch_4xSteps, where Scratch STILL gets 0%!)
        L_star_exh_2x = math.sqrt(max(0.0, c_scr2 - c_delta) / alpha_exh)
        L_star_mitm_2x = max(0.0, (c_scr2 - c_delta - beta0) / beta1)
        L_star_exh_4x = math.sqrt(max(0.0, c_scr4 - c_delta) / alpha_exh)
        L_star_mitm_4x = max(0.0, (c_scr4 - c_delta - beta0) / beta1)

        msum["scaling_laws"] = {
            "mitm_linear_beta0_tf": float(beta0),
            "mitm_linear_beta1_tf_per_L": float(beta1),
            "mitm_linear_r2": float(r2_lin),
            "exh_quad_alpha_tf_per_L2": float(alpha_exh),
            "exh_projected_L16_tf": float(alpha_exh * 256.0),
            "exh_projected_L32_tf": float(alpha_exh * 1024.0),
            "speedup_MITM_vs_Exh_at_L16": float((alpha_exh * 256.0) / mitm_arr[2]),
            "speedup_MITM_vs_Exh_at_L32": float((alpha_exh * 1024.0) / mitm_arr[3]),
            "c_delta_tf": c_delta,
            "c_scratch_2x_tf": c_scr2,
            "c_scratch_4x_tf": c_scr4,
            "L_star_exh_vs_scr2x": L_star_exh_2x,
            "L_star_mitm_vs_scr2x": L_star_mitm_2x,
            "L_star_exh_vs_scr4x": L_star_exh_4x,
            "L_star_mitm_vs_scr4x": L_star_mitm_4x,
        }
        print("\n[ROUTING SCALING LAWS & BREAK-EVEN CROSSOVER]")
        print(
            f"  MITM Linear Fit     : C_MITM(|L|) = {beta0:.1f} + {beta1:.2f} * |L| TF (R²={r2_lin:.6f})"
        )
        print(
            f"  Exhaustive Quad Fit : C_Exh(|L|)  = {alpha_exh:.2f} * |L|^2 TF -> "
            f"|L|=16: {alpha_exh*256:.0f}TF ({alpha_exh*256/mitm_arr[2]:.1f}x slower) | "
            f"|L|=32: {alpha_exh*1024:.0f}TF ({alpha_exh*1024/mitm_arr[3]:.1f}x slower!)"
        )
        print(
            f"  Break-even |L|^* vs Scratch 2x ({c_scr2:.0f}TF, 0% acc): "
            f"Exhaustive={L_star_exh_2x:.1f} ops -> MITM={L_star_mitm_2x:.1f} ops ({L_star_mitm_2x/L_star_exh_2x:.1f}x extension!)"
        )
        print(
            f"  Break-even |L|^* vs Scratch 4x ({c_scr4:.0f}TF, 0% acc): "
            f"Exhaustive={L_star_exh_4x:.1f} ops -> MITM={L_star_mitm_4x:.1f} ops ({L_star_mitm_4x/L_star_exh_4x:.1f}x extension!)"
        )

        # 4. Invertibility Phase-Transition Sweep
        print("\n[INVERTIBILITY PHASE-TRANSITION SWEEP (W=3 worlds)]")
        msum["invertibility_sweep"] = {}
        l8_100 = msum["snapshots"]["8"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"]
        l16_100 = msum["snapshots"]["16"]["routers"]["AmortRouter_MITM_Learned"]["R5"]["mean"]
        print(f"  L8_Inv100 (p_inv=1.00): MITM_Learned R@5 = {l8_100*100:5.1f}%")
        for sk, pinv in (("L8_Inv50", 0.50), ("L8_Inv0", 0.00), ("L16_Inv50", 0.50)):
            r5_lrn, r5_cka, ex_lrn = [], [], []
            for r in runs:
                sw = r["invertibility_sweep"][sk]["tasks"]
                dep = [v for v in sw.values() if v["kind"] != "L3B_Orth"]
                r5_lrn.append(float(np.mean([v["routers"]["AmortRouter_MITM_Learned"]["recall_5"] for v in dep])))
                r5_cka.append(float(np.mean([v["routers"]["AmortRouter_MITM_CKA"]["recall_5"] for v in dep])))
                ex_lrn.append(float(np.mean([1.0 if v["routers"]["AmortRouter_MITM_Learned"]["verify"]["found_chain"] == v["true_chain"] else 0.0 for v in dep])))
            st_l, st_c, st_e = mean_sd_ci(r5_lrn), mean_sd_ci(r5_cka), mean_sd_ci(ex_lrn)
            ref = l8_100 if sk.startswith("L8") else l16_100
            pred = pinv * ref
            msum["invertibility_sweep"][sk] = {
                "p_inv": pinv,
                "MITM_Learned_R5": st_l,
                "MITM_Learned_Exact": st_e,
                "MITM_CKA_R5": st_c,
                "pred_linear_pinv_R5": pred,
            }
            print(
                f"  {sk:9s} (p_inv={pinv:.2f}): MITM_Learned R@5 = {st_l['mean']*100:5.1f}%±{st_l['sd']*100:4.1f}% "
                f"(Exact={st_e['mean']*100:5.1f}%, linear pred p_inv*R_100={pred*100:5.1f}%) | "
                f"MITM_CKA R@5={st_c['mean']*100:5.1f}%"
            )

        summary["models"][mid] = msum

    # Pooled summary across all 6 replications
    all_runs = [r for runs in by_model.values() for r in runs]
    print("\n" + "=" * 100)
    print(f"POOLED ACROSS ALL {len(all_runs)} PHASE 2 REPLICATIONS (2 Model Families x 3 Independent Worlds)")
    print("=" * 100)
    summary["pooled"]["by_L"] = {}
    for L in [4, 8, 16, 32]:
        Ls_str = str(L)
        summary["pooled"]["by_L"][Ls_str] = {}
        print(f"  |L|={L:2d} ({L*L:4d} pairs):")
        for rn in routers:
            r5s, exs, fprs, comp_s, cond_s, sh_s, pm_s = [], [], [], [], [], [], []
            for r in all_runs:
                dep = [v for v in r["snapshots"][Ls_str]["tasks"].values() if v["kind"] != "L3B_Orth"]
                orth = [v for v in r["snapshots"][Ls_str]["tasks"].values() if v["kind"] == "L3B_Orth"]
                r5s.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep])))
                exs.append(float(np.mean([1.0 if v["routers"][rn]["verify"]["found_chain"] == v["true_chain"] else 0.0 for v in dep])))
                fprs.append(float(np.mean([1.0 if v["routers"][rn]["verify"]["accepted_rel15"] else 0.0 for v in orth])))
                comp_s.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep if v["kind"] == "L2_Comp"])))
                cond_s.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep if v["kind"] == "L3A_Cond"])))
                sh_s.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep if v["kind"] == "L3A_Shift"])))
                pm_s.append(float(np.mean([v["routers"][rn]["recall_5"] for v in dep if v["kind"] == "L3A_Perm"])))
            st5, stx, stf = mean_sd_ci(r5s), mean_sd_ci(exs), mean_sd_ci(fprs)
            summary["pooled"]["by_L"][Ls_str][rn] = {
                "R5": st5,
                "ICMDL_Exact": stx,
                "FPR": stf,
                "Comp_R5": mean_sd_ci(comp_s),
                "Cond_R5": mean_sd_ci(cond_s),
                "Shift_R5": mean_sd_ci(sh_s),
                "Perm_R5": mean_sd_ci(pm_s),
            }
            print(
                f"    {rn:24s}: R@5={st5['mean']*100:5.1f}%±{st5['sd']*100:4.1f}% (Exact={stx['mean']*100:5.1f}%, FPR={stf['mean']*100:3.1f}%) | "
                f"Comp={np.mean(comp_s)*100:5.1f}% Cond={np.mean(cond_s)*100:5.1f}% Shift={np.mean(sh_s)*100:5.1f}% Perm={np.mean(pm_s)*100:4.1f}%"
            )

    out_path = RESULTS_DIR / "phase2_summary_6reps.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full Phase 2 aggregated JSON -> {out_path}")


if __name__ == "__main__":
    main()
