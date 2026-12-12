"""
World-level statistical aggregation, scaling-law fitting, and adversarial failure audit
for the frozen 6-replication Confirmatory Suite (2 model families x 3 independent worlds).

Unit of statistical uncertainty: independent procedural world (`W = 3` per model, `df = 2`),
never correlated items within a single world.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"
T_CRIT_DF2 = 4.302652729911275  # two-sided 95% t-critical for df = 2 (W = 3 worlds)
T_CRIT_DF5 = 2.5705818366147395  # two-sided 95% t-critical for df = 5 (N = 6 reps)


def mean_sd_ci(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci95": float("nan"), "min": float("nan"), "max": float("nan")}
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_crit = T_CRIT_DF2 if n == 3 else (T_CRIT_DF5 if n == 6 else 1.96)
    ci95 = float(t_crit * sd / math.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "mean": m, "sd": sd, "ci95": ci95, "min": float(np.min(arr)), "max": float(np.max(arr))}


def fmt_pct(s: dict[str, float]) -> str:
    if s["n"] == 0 or math.isnan(s["mean"]):
        return "N/A"
    return f"{s['mean']*100:5.1f}% ± {s['sd']*100:4.1f}% (95%CI ±{s['ci95']*100:4.1f}%)"


def auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    total = len(pos) * len(neg)
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / total


def load_runs() -> dict[str, list[dict[str, Any]]]:
    paths = sorted(glob.glob(str(RESULTS_DIR / "confirmatory__*__w*.json")))
    by_model: dict[str, list[dict[str, Any]]] = {}
    for p in paths:
        d = json.load(open(p, "r", encoding="utf-8"))
        d["_file"] = Path(p).name
        by_model.setdefault(d["model_id"], []).append(d)
    for m in by_model:
        by_model[m].sort(key=lambda x: x["world_seed"])
    return by_model


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def main() -> None:
    by_model = load_runs()
    all_runs = [r for runs in by_model.values() for r in runs]
    print(f"Loaded {len(all_runs)} confirmatory replications across {len(by_model)} model families.")
    for m, runs in by_model.items():
        print(f"  - {m}: worlds {[r['world_seed'] for r in runs]} (params={runs[0]['n_params_b']:.2f}B)")

    summary: dict[str, Any] = {"models": {}, "pooled": {}}

    for m, runs in by_model.items():
        print("\n" + "=" * 92)
        print(f"MODEL: {m}  (W = {len(runs)} independent worlds: {[r['world_seed'] for r in runs]})")
        print("=" * 92)
        msum: dict[str, Any] = {"n_params_b": runs[0]["n_params_b"], "worlds": [r["world_seed"] for r in runs]}

        # ------------------------------------------------------------------
        # EXP A: Information-Matched & Oracle Baselines
        # ------------------------------------------------------------------
        print("\n[EXP A] Baselines (world-level mean ± SD across W=3 worlds):")
        exp_a_tasks = ["L1_P1", "D2_P1_P2", "D2_P2_P1", "D3_P1_P3_P5", "D4_P1_P3_P5_P2"]
        msum["exp_a"] = {}
        for t in exp_a_tasks:
            msum["exp_a"][t] = {}
            parts = []
            for b in ["B1_Oracle", "B2a_FewShot_Raw", "B2b_FewShot_Traces"]:
                vals = [r["exp_a_baselines"][t][b]["acc"] for r in runs]
                st = mean_sd_ci(vals)
                msum["exp_a"][t][b] = st
                parts.append(f"{b}={st['mean']*100:5.1f}%±{st['sd']*100:4.1f}%")
            print(f"  {t:15s} | " + " | ".join(parts))

        # ------------------------------------------------------------------
        # EXP B1: Atomic Compilation (P1..P8)
        # ------------------------------------------------------------------
        print("\n[EXP B1] Atomic Primitives (mean across P1..P8 per world -> world-level mean ± SD):")
        atom_o = [np.mean([v["acc_ortho"] for v in r["exp_b_factorial_and_depth"]["atomic"].values()]) for r in runs]
        atom_l = [np.mean([v["acc_lora"] for v in r["exp_b_factorial_and_depth"]["atomic"].values()]) for r in runs]
        atom_r = [float(np.mean([v["acc_replay"] for k, v in r["exp_b_factorial_and_depth"]["atomic"].items() if isinstance(v.get("acc_replay"), (int, float)) and not math.isnan(v["acc_replay"])])) for r in runs]
        msum["exp_b1_atomic"] = {"ortho": mean_sd_ci(atom_o), "lora": mean_sd_ci(atom_l), "replay_p1_p6": mean_sd_ci(atom_r)}
        print(f"  Ortho (P1..P8) : {fmt_pct(msum['exp_b1_atomic']['ortho'])}")
        print(f"  LoRA  (P1..P8) : {fmt_pct(msum['exp_b1_atomic']['lora'])}")
        print(f"  Replay(P1..P6) : {fmt_pct(msum['exp_b1_atomic']['replay_p1_p6'])}")

        # ------------------------------------------------------------------
        # EXP B2: Simultaneous Co-Active Interference Stress Test
        # ------------------------------------------------------------------
        print("\n[EXP B2] Simultaneous Co-Active Interference (L1_P1 OOD retention vs K active operators):")
        msum["exp_b2_coactive"] = {}
        for k in ["K1", "K2", "K4", "K6", "K8"]:
            vo = [r["exp_b_simultaneous_interference"][k]["Add_Ortho"] for r in runs]
            vl = [r["exp_b_simultaneous_interference"][k]["Add_LoRA"] for r in runs]
            so, sl = mean_sd_ci(vo), mean_sd_ci(vl)
            msum["exp_b2_coactive"][k] = {"Add_Ortho": so, "Add_LoRA": sl}
            print(f"  {k}: Add_Ortho = {fmt_pct(so)} | Add_LoRA = {fmt_pct(sl)}")

        # ------------------------------------------------------------------
        # EXP B3: 2x2 Factorial + Depth Scaling + Double Dissociation
        # ------------------------------------------------------------------
        print("\n[EXP B3] 2x2 Factorial across ALL 10 unseen compositions (D=2,3,4):")
        fac_keys = ["F00_Add_LoRA", "F01_Add_Ortho", "F10_Gate_LoRA", "F11_Gate_Ortho"]
        msum["exp_b3_factorial"] = {"overall": {}, "by_depth": {}, "knockout": {}, "depth_law": {}}
        for fk in fac_keys:
            w_means = [float(np.mean([c[fk] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])) for r in runs]
            st = mean_sd_ci(w_means)
            msum["exp_b3_factorial"]["overall"][fk] = st
            print(f"  {fk:15s}: {fmt_pct(st)}  (worlds: {[round(x*100,1) for x in w_means]})")

        # Main effects & interaction (world-level)
        eff_gate = [
            0.5 * (
                np.mean([c["F10_Gate_LoRA"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
                + np.mean([c["F11_Gate_Ortho"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
            ) - 0.5 * (
                np.mean([c["F00_Add_LoRA"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
                + np.mean([c["F01_Add_Ortho"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
            )
            for r in runs
        ]
        eff_ortho_gated = [
            np.mean([c["F11_Gate_Ortho"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
            - np.mean([c["F10_Gate_LoRA"] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])
            for r in runs
        ]
        msum["exp_b3_factorial"]["main_effect_gating"] = mean_sd_ci(eff_gate)
        msum["exp_b3_factorial"]["ortho_minus_lora_given_gated"] = mean_sd_ci(eff_ortho_gated)
        print(f"  Main Effect (Step-Gating)       : {fmt_pct(msum['exp_b3_factorial']['main_effect_gating'])}")
        print(f"  Effect (Ortho - LoRA | Gated)   : {fmt_pct(msum['exp_b3_factorial']['ortho_minus_lora_given_gated'])}")

        print("\n  Depth Scaling (D=2, 3, 4) & Error-Propagation Law (emp vs prod a_j):")
        emp_all, pred_all, emp_l_all, pred_l_all = [], [], [], []
        for depth in [2, 3, 4]:
            f10_d, f11_d, pred_d, pred_ld = [], [], [], []
            for r in runs:
                cs = [c for c in r["exp_b_factorial_and_depth"]["compositions"].values() if c["depth"] == depth]
                f10_d.append(float(np.mean([c["F10_Gate_LoRA"] for c in cs])))
                f11_d.append(float(np.mean([c["F11_Gate_Ortho"] for c in cs])))
                pred_d.append(float(np.mean([c["pred_prod_ortho"] for c in cs])))
                pred_ld.append(float(np.mean([c["pred_prod_lora"] for c in cs])))
                for c in cs:
                    emp_all.append(c["F11_Gate_Ortho"])
                    pred_all.append(c["pred_prod_ortho"])
                    emp_l_all.append(c["F10_Gate_LoRA"])
                    pred_l_all.append(c["pred_prod_lora"])
            msum["exp_b3_factorial"]["by_depth"][f"D{depth}"] = {
                "F10_Gate_LoRA": mean_sd_ci(f10_d),
                "pred_prod_lora": mean_sd_ci(pred_ld),
                "F11_Gate_Ortho": mean_sd_ci(f11_d),
                "pred_prod_ortho": mean_sd_ci(pred_d),
            }
            print(
                f"    D={depth}: F10_GateLoRA={np.mean(f10_d)*100:5.1f}%±{np.std(f10_d,ddof=1)*100:4.1f}% (pred {np.mean(pred_ld)*100:5.1f}%) | "
                f"F11_GateOrtho={np.mean(f11_d)*100:5.1f}%±{np.std(f11_d,ddof=1)*100:4.1f}% (pred {np.mean(pred_d)*100:5.1f}%)"
            )

        emp_arr, pred_arr = np.array(emp_all), np.array(pred_all)
        emp_l_arr, pred_l_arr = np.array(emp_l_all), np.array(pred_l_all)
        rmse = float(np.sqrt(np.mean((emp_arr - pred_arr) ** 2)))
        bias = float(np.mean(emp_arr - pred_arr))
        r2 = r2_score(emp_arr, pred_arr)
        corr = float(np.corrcoef(emp_arr, pred_arr)[0, 1]) if np.std(pred_arr) > 0 else float("nan")
        rmse_l = float(np.sqrt(np.mean((emp_l_arr - pred_l_arr) ** 2)))
        bias_l = float(np.mean(emp_l_arr - pred_l_arr))
        corr_l = float(np.corrcoef(emp_l_arr, pred_l_arr)[0, 1]) if np.std(pred_l_arr) > 0 else float("nan")
        a_bar_lora = float(np.mean(atom_l))
        a_bar_ortho = float(np.mean(atom_o))
        d50_lora = math.log(0.5) / math.log(min(0.9999, a_bar_lora))
        d50_ortho = math.log(0.5) / math.log(min(0.9999, a_bar_ortho))
        msum["exp_b3_factorial"]["depth_law"] = {
            "n_chains": len(emp_all),
            "ortho_r2": r2,
            "ortho_pearson_r": corr,
            "ortho_rmse": rmse,
            "ortho_mean_signed_bias": bias,
            "lora_pearson_r": corr_l,
            "lora_rmse": rmse_l,
            "lora_mean_signed_bias": bias_l,
            "implied_d50_lora": d50_lora,
            "implied_d50_ortho": d50_ortho,
        }
        print(
            f"    Error-Prop Fit (N={len(emp_all)} chains): "
            f"F11 r={corr:.3f}, RMSE={rmse*100:.2f}pp, bias={bias*100:+.2f}pp | "
            f"F10 r={corr_l:.3f}, RMSE={rmse_l*100:.2f}pp, bias={bias_l*100:+.2f}pp | "
            f"Implied D_50: LoRA={d50_lora:.1f} hops, Ortho={d50_ortho:.1f} hops"
        )

        # Knockout double dissociation
        ko_dep, ko_indep, ko_indep_base, rand_vals = [], [], [], []
        for r in runs:
            comps = r["exp_b_factorial_and_depth"]["compositions"]
            dep_c = [v["KO_noP1"] for k, v in comps.items() if "P1" in k]
            ind_c = [v["KO_noP1"] for k, v in comps.items() if "P1" not in k]
            ind_b = [v["F11_Gate_Ortho"] for k, v in comps.items() if "P1" not in k]
            ko_dep.append(float(np.mean(dep_c)))
            ko_indep.append(float(np.mean(ind_c)))
            ko_indep_base.append(float(np.mean(ind_b)))
            for v in comps.values():
                rv = v.get("RAND")
                if isinstance(rv, (int, float)) and not math.isnan(rv):
                    rand_vals.append(rv)
        msum["exp_b3_factorial"]["knockout"] = {
            "P1_dep_after_KO": mean_sd_ci(ko_dep),
            "P1_indep_after_KO": mean_sd_ci(ko_indep),
            "P1_indep_before_KO": mean_sd_ci(ko_indep_base),
            "RAND_norm_matched_mean": float(np.mean(rand_vals)) if rand_vals else float("nan"),
        }
        print(
            f"  Causal Double Dissociation KO(-O_P1): P1-dep -> {np.mean(ko_dep)*100:4.1f}% | "
            f"P1-indep -> {np.mean(ko_indep)*100:5.1f}% (baseline {np.mean(ko_indep_base)*100:5.1f}%) | "
            f"RAND={np.mean(rand_vals)*100:4.1f}%"
        )

        # ------------------------------------------------------------------
        # EXP C: Domain-Agnostic IC-MDL Discovery, G2 Learning Curves, |L|^2 Scaling
        # ------------------------------------------------------------------
        print("\n[EXP C] Domain-Agnostic IC-MDL Discovery & Second-Order Acceleration (N=24):")
        c_tasks = ["L3A_Q_shift", "L3A_Q_perm", "L3A_Q_cond", "L3B_R_sort", "L3B_R_xor"]
        msum["exp_c"] = {"tasks": {}, "summary": {}}
        dep_gains, orth_gains = [], []
        dep_rel, orth_rel = [], []
        top1_hits, top1_total = 0, 0
        rec_abs, rec_rel, fpr_abs, fpr_rel = [], [], [], []
        route_by_L: dict[str, list[float]] = {"2": [], "4": [], "6": [], "8": []}

        for t in c_tasks:
            gains, rels, f11_8, f11_24, ttt_24, rep_24, f11_tf24, ttt_tf24 = [], [], [], [], [], [], [], []
            top1_t = 0
            abs_t, rel_t = 0, 0
            ko_gains, ko_found_none = [], 0
            kind = runs[0]["exp_c_ic_mdl_and_g2"][t]["kind"]
            for r in runs:
                entry = r["exp_c_ic_mdl_and_g2"][t]
                pf = entry["probe_full"]
                gains.append(pf["best_gain"])
                rels.append(pf["best_rel_gain"])
                if kind == "dep":
                    dep_gains.append(pf["best_gain"])
                    dep_rel.append(pf["best_rel_gain"])
                    top1_total += 1
                    if pf["best_candidate"] == entry["true_chain"]:
                        top1_hits += 1
                        top1_t += 1
                    rec_abs.append(1.0 if pf["accepted_abs035"] else 0.0)
                    rec_rel.append(1.0 if pf["accepted_rel15"] else 0.0)
                else:
                    orth_gains.append(pf["best_gain"])
                    orth_rel.append(pf["best_rel_gain"])
                    fpr_abs.append(1.0 if pf["accepted_abs035"] else 0.0)
                    fpr_rel.append(1.0 if pf["accepted_rel15"] else 0.0)
                if pf["accepted_abs035"]:
                    abs_t += 1
                if pf["accepted_rel15"]:
                    rel_t += 1

                for L_str, toks in pf["route_tokens_by_lib_size"].items():
                    tf_L = 2.0 * (r["n_params_b"] * 1e9) * toks / 1e12
                    route_by_L[L_str].append(tf_L)

                if entry.get("probe_ko_noP1") is not None:
                    ko_gains.append(entry["probe_ko_noP1"]["best_gain"])
                    if entry["probe_ko_noP1"]["found_chain"] is None:
                        ko_found_none += 1

                c = entry["curves"]
                f11_8.append(c["F11_Lk_Raw"][0]["ood_acc"])
                f11_24.append(c["F11_Lk_Raw"][1]["ood_acc"])
                f11_tf24.append(c["F11_Lk_Raw"][1]["marg_tflops"])
                ttt_24.append(c["B5_MatchedTTT_Scratch"][1]["ood_acc"])
                ttt_tf24.append(c["B5_MatchedTTT_Scratch"][1]["marg_tflops"])
                rep_24.append(c["B4_Replay_Warm"][1]["ood_acc"])

            msum["exp_c"]["tasks"][t] = {
                "kind": kind,
                "top1_exact": f"{top1_t}/{len(runs)}" if kind == "dep" else "N/A",
                "dNLL": mean_sd_ci(gains),
                "rel_dNLL": mean_sd_ci(rels),
                "acc_abs035": f"{abs_t}/{len(runs)}",
                "acc_rel15": f"{rel_t}/{len(runs)}",
                "F11_N8": mean_sd_ci(f11_8),
                "F11_N24": mean_sd_ci(f11_24),
                "B5_TTT_N24": mean_sd_ci(ttt_24),
                "B4_Replay_N24": mean_sd_ci(rep_24),
                "F11_TF_N24": float(np.mean(f11_tf24)),
                "TTT_TF_N24": float(np.mean(ttt_tf24)),
                "per_world_F11_N24": [round(x * 100, 1) for x in f11_24],
            }
            tag = f"top1={top1_t}/3" if kind == "dep" else "orth    "
            print(
                f"  {t:12s} ({tag}) | dNLL={np.mean(gains):+.3f} ({np.mean(rels)*100:+5.1f}%) | "
                f"abs035={abs_t}/3 rel15={rel_t}/3 | "
                f"F11(N24)={np.mean(f11_24)*100:5.1f}%±{np.std(f11_24,ddof=1)*100:4.1f}% {[round(x*100) for x in f11_24]} "
                f"vs TTT={np.mean(ttt_24)*100:4.1f}% vs Rep={np.mean(rep_24)*100:4.1f}% | "
                f"TF: {np.mean(f11_tf24):.0f} vs {np.mean(ttt_tf24):.0f}"
            )
            if ko_gains:
                print(f"    -> KO(-O_P1): dNLL={np.mean(ko_gains):+.3f} (worlds: {[round(x,3) for x in ko_gains]}), rejected={ko_found_none}/3")

        # World-level specificity gap: (F11 - TTT)_dep - (F11 - TTT)_orth
        spec_gaps_all, spec_gaps_nonperm = [], []
        for r in runs:
            dep_adv = np.mean([
                r["exp_c_ic_mdl_and_g2"][t]["curves"]["F11_Lk_Raw"][1]["ood_acc"]
                - r["exp_c_ic_mdl_and_g2"][t]["curves"]["B5_MatchedTTT_Scratch"][1]["ood_acc"]
                for t in ["L3A_Q_shift", "L3A_Q_perm", "L3A_Q_cond"]
            ])
            dep_adv_np = np.mean([
                r["exp_c_ic_mdl_and_g2"][t]["curves"]["F11_Lk_Raw"][1]["ood_acc"]
                - r["exp_c_ic_mdl_and_g2"][t]["curves"]["B5_MatchedTTT_Scratch"][1]["ood_acc"]
                for t in ["L3A_Q_shift", "L3A_Q_cond"]
            ])
            orth_adv = np.mean([
                r["exp_c_ic_mdl_and_g2"][t]["curves"]["F11_Lk_Raw"][1]["ood_acc"]
                - r["exp_c_ic_mdl_and_g2"][t]["curves"]["B5_MatchedTTT_Scratch"][1]["ood_acc"]
                for t in ["L3B_R_sort", "L3B_R_xor"]
            ])
            spec_gaps_all.append(float(dep_adv - orth_adv))
            spec_gaps_nonperm.append(float(dep_adv_np - orth_adv))

        # Fit C_route(|L|) = alpha * |L|^2 and critical crossover |L|^*
        Ls = np.array([2.0, 4.0, 6.0, 8.0])
        route_means = np.array([float(np.mean(route_by_L[str(int(L))])) for L in Ls])
        alpha_quad = float(np.sum((Ls ** 2) * route_means) / np.sum(Ls ** 4))
        r2_quad = r2_score(route_means, alpha_quad * (Ls ** 2))
        # Crossover where C_route(|L|) + C_delta = C_TTT (using mean N=24 delta compile TF and TTT TF)
        c_ttt_mean = float(np.mean([
            r["exp_c_ic_mdl_and_g2"]["L3A_Q_cond"]["curves"]["B5_MatchedTTT_Scratch"][1]["marg_tflops"]
            for r in runs
        ]))
        c_f11_mean = float(np.mean([
            r["exp_c_ic_mdl_and_g2"]["L3A_Q_cond"]["curves"]["F11_Lk_Raw"][1]["marg_tflops"]
            for r in runs
        ]))
        c_delta_only = c_f11_mean - route_means[-1]  # F11 marg_tflops = C_route(8) + C_delta
        L_star = math.sqrt(max(0.0, c_ttt_mean - c_delta_only) / alpha_quad)

        msum["exp_c"]["summary"] = {
            "top1_exact_hits": top1_hits,
            "top1_exact_total": top1_total,
            "auroc_dNLL": auroc(dep_gains, orth_gains),
            "auroc_rel_dNLL": auroc(dep_rel, orth_rel),
            "recall_abs035": float(np.mean(rec_abs)),
            "recall_rel15": float(np.mean(rec_rel)),
            "fpr_abs035": float(np.mean(fpr_abs)),
            "fpr_rel15": float(np.mean(fpr_rel)),
            "specificity_gap_all3Q": mean_sd_ci(spec_gaps_all),
            "specificity_gap_shift_cond": mean_sd_ci(spec_gaps_nonperm),
            "route_TF_by_L": {str(int(L)): float(v) for L, v in zip(Ls, route_means)},
            "alpha_quad_TF_per_L2": alpha_quad,
            "r2_quad": r2_quad,
            "c_delta_only_TF": c_delta_only,
            "c_ttt_N24_TF": c_ttt_mean,
            "L_star_break_even": L_star,
        }
        print(
            f"\n  IC-MDL Summary (Track 1): Top-1={top1_hits}/{top1_total} | "
            f"AUROC(dNLL)={msum['exp_c']['summary']['auroc_dNLL']:.3f} | "
            f"AUROC(rel)={msum['exp_c']['summary']['auroc_rel_dNLL']:.3f} | "
            f"Recall(abs035/rel15)={np.mean(rec_abs)*100:.0f}%/{np.mean(rec_rel)*100:.0f}% | "
            f"FPR={np.mean(fpr_abs)*100:.0f}%/{np.mean(fpr_rel)*100:.0f}%"
        )
        print(f"  Specificity Gap (all 3 Q - orth)   : {fmt_pct(msum['exp_c']['summary']['specificity_gap_all3Q'])}")
        print(f"  Specificity Gap (shift+cond - orth): {fmt_pct(msum['exp_c']['summary']['specificity_gap_shift_cond'])}")
        print(
            f"  Routing Scaling Law: C_route(|L|) = {alpha_quad:.2f} * |L|^2 TF (R²={r2_quad:.5f}) | "
            f"C_delta={c_delta_only:.0f}TF, C_TTT={c_ttt_mean:.0f}TF -> Break-even |L|^* = {L_star:.1f} operators!"
        )

        # ------------------------------------------------------------------
        # EXP D: Track 2 SemCompWorld vs Neuro-Symbolic B3b_ExecLib_Hybrid
        # ------------------------------------------------------------------
        print("\n[EXP D] Track 2 SemCompWorld: F11_Gate_Ortho vs B3b_ExecLib_Hybrid:")
        msum["exp_d"] = {}
        for t in ["L1_S1", "L1_S2", "L1_S3"]:
            f11_v = [r["exp_d_semcomp_hybrid"][t]["F11_Gate_Ortho"]["acc"] for r in runs]
            hyb_v = [r["exp_d_semcomp_hybrid"][t]["B3b_ExecLib_Hybrid"]["acc"] for r in runs]
            py_v = [1 if r["exp_d_semcomp_hybrid"][t]["B3b_ExecLib_Hybrid"]["py_compiled"] else 0 for r in runs]
            ora_v = [r["exp_d_semcomp_hybrid"][t]["B1_OracleText"]["acc"] for r in runs]
            msum["exp_d"][t] = {
                "F11": mean_sd_ci(f11_v),
                "Hybrid": mean_sd_ci(hyb_v),
                "py_compiled_count": sum(py_v),
                "Oracle": mean_sd_ci(ora_v),
            }
            print(
                f"  {t:10s}: F11={np.mean(f11_v)*100:5.1f}%±{np.std(f11_v,ddof=1)*100:4.1f}% | "
                f"Hybrid={np.mean(hyb_v)*100:5.1f}% (py={sum(py_v)}/3) | "
                f"Oracle={np.mean(ora_v)*100:5.1f}%"
            )
        for t in ["L2_S1_S2", "L2_S2_S1", "L2_S1_S3"]:
            f11_v = [r["exp_d_semcomp_hybrid"][t]["F11_Gate_Ortho"]["acc"] for r in runs]
            hyb_v = [r["exp_d_semcomp_hybrid"][t]["B3b_ExecLib_Hybrid"]["acc"] for r in runs]
            msum["exp_d"][t] = {"F11": mean_sd_ci(f11_v), "Hybrid": mean_sd_ci(hyb_v)}
            print(
                f"  {t:10s}: F11={np.mean(f11_v)*100:5.1f}%±{np.std(f11_v,ddof=1)*100:4.1f}% {[round(x*100,1) for x in f11_v]} | "
                f"Hybrid={np.mean(hyb_v)*100:5.1f}%"
            )
        for t in ["L3A_QS1", "L3B_RS1"]:
            present = [r for r in runs if t in r["exp_d_semcomp_hybrid"]]
            gains = [r["exp_d_semcomp_hybrid"][t]["ic_mdl_gain"] for r in present]
            rels = [r["exp_d_semcomp_hybrid"][t]["ic_mdl_rel_gain"] for r in present]
            f11_v = [r["exp_d_semcomp_hybrid"][t]["F11_Lk_Raw_n24"] for r in present]
            ttt_v = [r["exp_d_semcomp_hybrid"][t]["B5_TTT_n24"] for r in present]
            rel15_c = sum(1 for r in present if r["exp_d_semcomp_hybrid"][t]["accepted_rel15"])
            msum["exp_d"][t] = {
                "n_worlds": len(present),
                "dNLL": mean_sd_ci(gains),
                "rel_dNLL": mean_sd_ci(rels),
                "accepted_rel15": f"{rel15_c}/{len(present)}",
                "F11_N24": mean_sd_ci(f11_v),
                "TTT_N24": mean_sd_ci(ttt_v),
                "per_world_dNLL": [round(x, 3) for x in gains],
                "per_world_F11": [round(x * 100, 1) for x in f11_v],
            }
            print(
                f"  {t:10s} (n={len(present)}): dNLL={np.mean(gains):+.3f} {[round(x,3) for x in gains]} "
                f"(rel15={rel15_c}/{len(present)}) | F11(N24)={np.mean(f11_v)*100:5.1f}% {[round(x*100,1) for x in f11_v]} "
                f"vs TTT={np.mean(ttt_v)*100:4.1f}%"
            )

        summary["models"][m] = msum

    # ------------------------------------------------------------------
    # POOLED 6-REPLICATION SUMMARY
    # ------------------------------------------------------------------
    print("\n" + "=" * 92)
    print("POOLED ACROSS ALL 6 CONFIRMATORY REPLICATIONS (2 Model Families x 3 Independent Worlds)")
    print("=" * 92)
    for fk in ["F00_Add_LoRA", "F01_Add_Ortho", "F10_Gate_LoRA", "F11_Gate_Ortho"]:
        vals = [float(np.mean([c[fk] for c in r["exp_b_factorial_and_depth"]["compositions"].values()])) for r in all_runs]
        st = mean_sd_ci(vals)
        summary["pooled"][fk] = st
        print(f"  2x2 {fk:15s}: {fmt_pct(st)}")

    all_dep_g, all_orth_g, all_dep_r, all_orth_r = [], [], [], []
    all_top1_h, all_top1_t = 0, 0
    all_rel_rec, all_rel_fpr, all_abs_rec, all_abs_fpr = [], [], [], []
    for r in all_runs:
        for t, e in r["exp_c_ic_mdl_and_g2"].items():
            pf = e["probe_full"]
            if e["kind"] == "dep":
                all_dep_g.append(pf["best_gain"])
                all_dep_r.append(pf["best_rel_gain"])
                all_top1_t += 1
                if pf["best_candidate"] == e["true_chain"]:
                    all_top1_h += 1
                all_abs_rec.append(1.0 if pf["accepted_abs035"] else 0.0)
                all_rel_rec.append(1.0 if pf["accepted_rel15"] else 0.0)
            else:
                all_orth_g.append(pf["best_gain"])
                all_orth_r.append(pf["best_rel_gain"])
                all_abs_fpr.append(1.0 if pf["accepted_abs035"] else 0.0)
                all_rel_fpr.append(1.0 if pf["accepted_rel15"] else 0.0)
    summary["pooled"]["ic_mdl_track1"] = {
        "top1_exact": f"{all_top1_h}/{all_top1_t}",
        "auroc_dNLL": auroc(all_dep_g, all_orth_g),
        "auroc_rel": auroc(all_dep_r, all_orth_r),
        "recall_abs035": float(np.mean(all_abs_rec)),
        "recall_rel15": float(np.mean(all_rel_rec)),
        "fpr_abs035": float(np.mean(all_abs_fpr)),
        "fpr_rel15": float(np.mean(all_rel_fpr)),
    }
    print(
        f"  Track 1 IC-MDL (6 reps, 18 dep vs 12 orth): Top-1={all_top1_h}/{all_top1_t} "
        f"({all_top1_h/all_top1_t*100:.1f}%) | AUROC(dNLL)={summary['pooled']['ic_mdl_track1']['auroc_dNLL']:.4f} | "
        f"AUROC(rel)={summary['pooled']['ic_mdl_track1']['auroc_rel']:.4f} | "
        f"Recall(abs035/rel15)={np.mean(all_abs_rec)*100:.1f}%/{np.mean(all_rel_rec)*100:.1f}% | "
        f"FPR={np.mean(all_abs_fpr)*100:.1f}%/{np.mean(all_rel_fpr)*100:.1f}%"
    )

    # Track 2 pooled IC-MDL
    t2_dep = [r["exp_d_semcomp_hybrid"]["L3A_QS1"]["ic_mdl_gain"] for r in all_runs if "L3A_QS1" in r["exp_d_semcomp_hybrid"]]
    t2_orth = [r["exp_d_semcomp_hybrid"]["L3B_RS1"]["ic_mdl_gain"] for r in all_runs if "L3B_RS1" in r["exp_d_semcomp_hybrid"]]
    summary["pooled"]["ic_mdl_track2"] = {
        "n_dep": len(t2_dep),
        "n_orth": len(t2_orth),
        "auroc_dNLL": auroc(t2_dep, t2_orth),
    }
    print(f"  Track 2 IC-MDL (6 dep vs {len(t2_orth)} orth): AUROC(dNLL)={auroc(t2_dep, t2_orth):.4f}")

    out_path = RESULTS_DIR / "confirmatory_summary_6reps.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full aggregated JSON -> {out_path}")


if __name__ == "__main__":
    main()
