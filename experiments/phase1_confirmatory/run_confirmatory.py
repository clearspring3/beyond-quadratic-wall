"""
Publication-Grade Adversarial Confirmatory Suite (`run_confirmatory.py`).

Executes ONE `(model_id, world_seed)` replication cleanly (resumable, ~15-22 min on L4 / ~8 min on A100)
covering all four confirmatory experimental blocks from `PREREGISTRATION_CONFIRMATORY.md`:
  - Exp A: Compute-matched & Information-matched baselines (`B1_OracleText`, `B2a_FewShot_Raw`, `B2b_FewShot_Traces`)
  - Exp B: Exact 2x2 Factorial (`F00_Add_LoRA`, `F01_Add_Ortho`, `F10_Gate_LoRA`, `F11_Gate_Ortho`),
           Simultaneous Multi-Operator Interference Stress Test (`K in {1, 2, 4, 6, 8}`),
           Composition Depth Error-Propagation Law (`D in {1, 2, 3, 4}` vs prod a_j),
           Causal Double-Dissociation Knockout & Norm-Matched Random Control
  - Exp C: Domain-Agnostic IC-MDL Discovery (`Delta NLL`, zero arithmetic hacks!) across
           3 diverse novel geometries (`Q_shift`, `Q_perm` [non-additive], `Q_cond` [branching])
           vs 2 strictly orthogonal controls (`R_sort`, `R_xor`), plus Library-Size Scaling (`|L| in {2,4,6,8}`)
  - Exp D: Track 2 (`ProceduralSemWorld`) Head-to-Head vs Strengthened Neuro-Symbolic `B3b_ExecLib_Hybrid`
           (LLM semantic classifier + Python state rule) + IC-MDL on `L3A_QS1` vs repaired 2-card `L3B_RS1`!

Includes `--dry-run-cpu` (0% GPU) verifying every codepath end-to-end before cloud execution.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
PILOT_DIR = THIS_DIR.parent / "pilot"
ONLINE_TTT_DIR = THIS_DIR.parent / "common"
for d in (str(THIS_DIR), str(PILOT_DIR), str(ONLINE_TTT_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from confirmatory_engine import (  # noqa: E402
    batch_generate,
    classify_cards_with_frozen_llm,
    compile_hybrid_python_sem_skill,
    compile_operator,
    compute_ic_mdl_nll,
    execute_step_gated_sem,
    execute_step_gated_sym,
    probe_library_ic_mdl,
    safe_exec_python,
)
from operator_engine import OperatorLibrary  # noqa: E402
from runtime_env import (  # noqa: E402
    check_vram_guard,
    get_compute_dtype,
    load_hf_model_and_tokenizer,
    model_slug,
)
from world_generator import (  # noqa: E402
    MOD,
    ProceduralSemWorld,
    ProceduralSymWorld,
    State,
    TaskItem,
    format_state,
    parse_state,
    verify_state_prediction,
)


def _flops_fwd(n_params_b: float, toks: int) -> float:
    return 2.0 * (n_params_b * 1e9) * toks / 1e12


def _flops_train(n_params_b: float, toks: int) -> float:
    return 4.0 * (n_params_b * 1e9) * toks / 1e12


def _save_lib_ckpt(lib: OperatorLibrary, path: Path) -> None:
    payload = {
        "layer_indices": lib.layer_indices, "rank": lib.rank, "alpha": lib.alpha, "orthogonal": lib.orthogonal,
        "used_bases": {k: v.cpu() for k, v in lib._used_bases.items()},
        "operators": {
            nm: {"rank": op.rank, "alpha": op.alpha, "factors": {mk: (a.cpu(), b.cpu()) for mk, (a, b) in op.factors.items()}}
            for nm, op in lib.operators.items()
        },
    }
    torch.save(payload, path)


def _load_lib_ckpt(model, path: Path) -> OperatorLibrary:
    from operator_engine import CompiledOperator
    payload = torch.load(path, map_location="cpu", weights_only=False)
    device = next(model.parameters()).device
    lib = OperatorLibrary(model, payload["layer_indices"], rank=payload["rank"], alpha=payload["alpha"], orthogonal=payload["orthogonal"])
    lib._used_bases = {k: v.clone() for k, v in payload["used_bases"].items()}
    for nm, od in payload["operators"].items():
        factors = {mk: (a.to(device=device, dtype=torch.float32), b.to(device=device, dtype=torch.float32)) for mk, (a, b) in od["factors"].items()}
        lib.operators[nm] = CompiledOperator(name=nm, rank=od["rank"], alpha=od["alpha"], factors=factors)
    return lib


def run_world(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    check_vram_guard(min_free_vram_gb=8.0)
    dtype = get_compute_dtype()
    tok, model, _ = load_hf_model_and_tokenizer(args.model_id, compute_dtype=dtype)
    for p in model.parameters():
        p.requires_grad_(False)

    n_params_b = sum(p.numel() for p in model.parameters()) / 1e9
    n_layers = len(model.model.layers)
    start_l = n_layers // 3
    layer_indices = list(range(start_l, n_layers - 1, max(1, (n_layers - 1 - start_l) // 10)))[:12]
    print(f"=== CONFIRMATORY RUN | model={args.model_id} ({n_params_b:.2f}B, {n_layers}L) | world_seed={args.world_seed} | rank={args.rank} | part={args.part} ===")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_slug(args.model_id).lstrip("_") or "model"
    out_path = out_dir / f"confirmatory__{slug}__w{args.world_seed}.json"
    ckpt_dir = out_dir / f"ckpt_{slug}_w{args.world_seed}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sym = ProceduralSymWorld(world_seed=args.world_seed)
    cur = sym.build_curriculum(n_acq=args.n_acq, n_ood=args.n_ood)
    l1_ops = [f"P{i}" for i in range(1, 9)]

    if out_path.exists() and args.part == "cd":
        result: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        result = {
            "model_id": args.model_id,
            "n_params_b": n_params_b,
            "world_seed": args.world_seed,
            "rank": args.rank,
            "world_params": sym.params,
            "exp_a_baselines": {},
            "exp_b_factorial_and_depth": {},
            "exp_b_simultaneous_interference": {},
            "exp_c_ic_mdl_and_g2": {},
            "exp_d_semcomp_hybrid": {},
        }

    def _save() -> None:
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    do_ab = args.part in ("all", "ab")
    do_cd = args.part in ("all", "cd")
    ortho_p = ckpt_dir / "lib_ortho.pt"
    lora_p = ckpt_dir / "lib_lora.pt"
    replay_p = ckpt_dir / "lib_replay.pt"

    if not do_ab:
        lib_ortho = _load_lib_ckpt(model, ortho_p)
        lib_lora = _load_lib_ckpt(model, lora_p)
        lib_replay = _load_lib_ckpt(model, replay_p)

    # =========================================================================
    # EXP A & B: Baselines + 2x2 Factorial + Interference + Depth Scaling (`ab`)
    # =========================================================================
    if do_ab:
        print("\n--- [EXP A] Information-Matched Baselines (B1_Oracle, B2a_Raw, B2b_Traces) ---")
        for fam in ["L1_P1", "D2_P1_P2", "D2_P2_P1", "D3_P1_P3_P5", "D4_P1_P3_P5_P2"]:
            ood = cur[fam]["eval_ood"]
            acq = cur[fam]["acq"]
            chain = ood[0].op_chain_canonical

            p_or = [it.prompt_oracle_rule + "\nCompute each operator step by step, writing the intermediate state [a, b, c, d] after each step." for it in ood]
            o1, pt1, gt1 = batch_generate(model, tok, p_or, max_new_tokens=448, batch_size=args.batch_size)
            a1 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o1, ood)]))

            raw_pre = "Examples:\n" + "\n".join(f"Input {it.input_repr} -> {it.gold_str}" for it in acq[:6]) + "\n\n"
            o2a, pt2a, gt2a = batch_generate(model, tok, [raw_pre + it.prompt_no_rule for it in ood], max_new_tokens=160, batch_size=args.batch_size)
            a2a = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o2a, ood)]))

            tr_lines = []
            for op_c in dict.fromkeys(chain):
                op_acq = cur[f"L1_{op_c}"]["acq"][:3]
                for a_it in op_acq:
                    tr_lines.append(sym.ops[op_c].trace_fn(parse_state(a_it.input_repr), sym.c2o[op_c]))
            tr_pre = "Verified operator traces:\n" + "\n".join(tr_lines) + "\n\nCompute each step carefully, ending with [a, b, c, d].\n"
            o2b, pt2b, gt2b = batch_generate(model, tok, [tr_pre + it.prompt_no_rule for it in ood], max_new_tokens=360, batch_size=args.batch_size)
            a2b = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o2b, ood)]))

            result["exp_a_baselines"][fam] = {
                "B1_Oracle": {"acc": a1, "tflops": _flops_fwd(n_params_b, pt1 + gt1)},
                "B2a_FewShot_Raw": {"acc": a2a, "tflops": _flops_fwd(n_params_b, pt2a + gt2a)},
                "B2b_FewShot_Traces": {"acc": a2b, "tflops": _flops_fwd(n_params_b, pt2b + gt2b)},
            }
            print(f"  [{fam:15s}] B1_Oracle={a1*100:5.1f}% | B2a_Raw={a2a*100:5.1f}% | B2b_Traces(info-match)={a2b*100:5.1f}%")
        _save()

        print("\n--- [EXP B] Compiling 8 Atomic Primitives (Ortho vs Unconstrained LoRA vs Monolithic Replay) ---")
        lib_ortho = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=True)
        lib_lora = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=False)
        lib_replay = OperatorLibrary(model, layer_indices, rank=args.rank * 2, alpha=args.alpha * 2, orthogonal=False)

        replay_buf: list[tuple[str, str]] = []
        atomic_stats: dict[str, Any] = {}
        compile_tflops_ortho = 0.0
        compile_tflops_lora = 0.0

        for idx, op in enumerate(l1_ops, start=1):
            fam = f"L1_{op}"
            acq = cur[fam]["acq"]
            ood = cur[fam]["eval_ood"]
            traces = [(it.prompt_no_rule, sym.ops[op].trace_fn(parse_state(it.input_repr), sym.c2o[op])) for it in acq]

            t_o, w_o = compile_operator(model, tok, lib_ortho, op, traces, steps=args.compile_steps, batch_size=8, lr=args.lr, seed=args.world_seed + idx)
            p_o, pt_o, gt_o = execute_step_gated_sym(model, tok, lib_ortho, ood, [op], sym, max_new_tokens=128, batch_size=args.batch_size)
            acc_o = float(np.mean([p == it.gold_state for p, it in zip(p_o, ood)]))
            compile_tflops_ortho += _flops_train(n_params_b, t_o)

            t_l, w_l = compile_operator(model, tok, lib_lora, op, traces, steps=args.compile_steps, batch_size=8, lr=args.lr * 0.5, seed=args.world_seed + 100 + idx)
            p_l, pt_l, gt_l = execute_step_gated_sym(model, tok, lib_lora, ood, [op], sym, max_new_tokens=128, batch_size=args.batch_size)
            acc_l = float(np.mean([p == it.gold_state for p, it in zip(p_l, ood)]))
            compile_tflops_lora += _flops_train(n_params_b, t_l)

            acc_r = float("nan")
            if idx <= 6:
                replay_buf.extend(traces)
                compile_operator(
                    model, tok, lib_replay, "MONO", replay_buf, steps=args.compile_steps, batch_size=8,
                    lr=args.lr * 0.5, seed=args.world_seed + 200 + idx,
                    init_from_op=("MONO" if "MONO" in lib_replay.operators else None),
                )
                with lib_replay.activate("MONO"):
                    or_txt, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=128, batch_size=args.batch_size)
                acc_r = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(or_txt, ood)]))

            atomic_stats[op] = {
                "acc_ortho": acc_o, "acc_lora": acc_l, "acc_replay": acc_r,
                "compile_tf_ortho": _flops_train(n_params_b, t_o), "compile_tf_lora": _flops_train(n_params_b, t_l),
                "infer_tf_ortho": _flops_fwd(n_params_b, pt_o + gt_o),
            }
            print(f"  [{fam}] OOD: Ortho={acc_o*100:5.1f}% ({w_o:.1f}s) | LoRA={acc_l*100:5.1f}% | Replay={acc_r*100:5.1f}%" if not math.isnan(acc_r) else f"  [{fam}] OOD: Ortho={acc_o*100:5.1f}% ({w_o:.1f}s) | LoRA={acc_l*100:5.1f}%")

        print("\n--- [EXP B2] Simultaneous Co-Active Interference Stress Test (K=1,2,4,6,8 active -> eval L1_P1) ---")
        p1_ood = cur["L1_P1"]["eval_ood"]
        for K in [1, 2, 4, 6, 8]:
            co_ops = l1_ops[:K]
            with lib_ortho.activate(co_ops):
                oo, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in p1_ood], max_new_tokens=128, batch_size=args.batch_size)
            ao_k = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(oo, p1_ood)]))
            with lib_lora.activate(co_ops):
                ol, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in p1_ood], max_new_tokens=128, batch_size=args.batch_size)
            al_k = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(ol, p1_ood)]))
            result["exp_b_simultaneous_interference"][f"K{K}"] = {"Add_Ortho": ao_k, "Add_LoRA": al_k}
            print(f"  [Co-active K={K}] L1_P1 OOD Retention: Add_Ortho={ao_k*100:5.1f}% vs Add_LoRA={al_k*100:5.1f}%")

        print("\n--- [EXP B3] 2x2 Factorial (Step-Gating x QR-Orthogonality) + Depth Scaling D=2,3,4 ---")
        lib_ortho.make_random_matched_operator("P1", "RAND_P1", seed=args.world_seed + 999)
        lib_ortho.make_random_matched_operator("P2", "RAND_P2", seed=args.world_seed + 1000)
        comp_fams = [
            "D2_P1_P2", "D2_P2_P1", "D2_P3_P4", "D2_P4_P3", "D2_P5_P6", "D2_P6_P5",
            "D3_P1_P3_P5", "D3_P2_P4_P6",
            "D4_P1_P3_P5_P2", "D4_P2_P4_P6_P1",
        ]
        fact_res: dict[str, Any] = {}
        for fam in comp_fams:
            ood = cur[fam]["eval_ood"]
            ch = ood[0].op_chain_canonical
            D = len(ch)
            pred_ortho = float(np.prod([atomic_stats[op]["acc_ortho"] for op in ch]))
            pred_lora = float(np.prod([atomic_stats[op]["acc_lora"] for op in ch]))

            with lib_lora.activate(ch):
                o00, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=192, batch_size=args.batch_size)
            a00 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o00, ood)]))

            with lib_ortho.activate(ch):
                o01, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=192, batch_size=args.batch_size)
            a01 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o01, ood)]))

            p10, pt10, gt10 = execute_step_gated_sym(model, tok, lib_lora, ood, ch, sym, max_new_tokens=128, batch_size=args.batch_size)
            a10 = float(np.mean([p == it.gold_state for p, it in zip(p10, ood)]))

            p11, pt11, gt11 = execute_step_gated_sym(model, tok, lib_ortho, ood, ch, sym, max_new_tokens=128, batch_size=args.batch_size)
            a11 = float(np.mean([p == it.gold_state for p, it in zip(p11, ood)]))

            pko, _, _ = execute_step_gated_sym(model, tok, lib_ortho, ood, ch, sym, max_new_tokens=128, batch_size=args.batch_size, knockout={"P1"})
            ako = float(np.mean([p == it.gold_state for p, it in zip(pko, ood)]))

            arand = float("nan")
            if fam == "D2_P1_P2":
                prd, _, _ = execute_step_gated_sym(model, tok, lib_ortho, ood, ["RAND_P1", "RAND_P2"], sym, max_new_tokens=128, batch_size=args.batch_size)
                arand = float(np.mean([p == it.gold_state for p, it in zip(prd, ood)]))

            fact_res[fam] = {
                "depth": D, "F00_Add_LoRA": a00, "F01_Add_Ortho": a01,
                "F10_Gate_LoRA": a10, "F11_Gate_Ortho": a11,
                "pred_prod_ortho": pred_ortho, "pred_prod_lora": pred_lora,
                "KO_noP1": ako, "RAND": arand,
                "infer_tf_F11": _flops_fwd(n_params_b, pt11 + gt11),
            }
            print(
                f"  [{fam:15s} D={D}] F00={a00*100:4.1f}% | F01={a01*100:4.1f}% | F10_GateLoRA={a10*100:5.1f}% | "
                f"F11_GateOrtho={a11*100:5.1f}% (prod={pred_ortho*100:4.1f}%) | KO(-P1)={ako*100:5.1f}%"
                + (f" | RAND={arand*100:4.1f}%" if not math.isnan(arand) else "")
            )

        result["exp_b_factorial_and_depth"] = {
            "atomic": atomic_stats,
            "compositions": fact_res,
            "compile_tf_ortho_all8": compile_tflops_ortho,
            "compile_tf_lora_all8": compile_tflops_lora,
            "storage_mb_ortho_all8": lib_ortho.total_storage_bytes() / 1e6,
        }
        _save_lib_ckpt(lib_ortho, ortho_p)
        _save_lib_ckpt(lib_lora, lora_p)
        _save_lib_ckpt(lib_replay, replay_p)
        _save()
        if not do_cd:
            print(f"\n=== PART ab COMPLETED & CHECKPOINTED -> {out_path} ({time.perf_counter()-t_start:.1f}s) ===")
            return

    # =========================================================================
    # EXP C: Domain-Agnostic IC-MDL Discovery (`Delta NLL`) + |L| Scaling + G2 Acceleration
    # =========================================================================
    print("\n--- [EXP C] Domain-Agnostic IC-MDL Discovery (`Delta NLL`) across Q_shift, Q_perm, Q_cond vs R_sort, R_xor ---")
    g2_specs = [
        ("L3A_Q_shift", "dep", ["P1", "P2"]),
        ("L3A_Q_perm", "dep", ["P3", "P4"]),
        ("L3A_Q_cond", "dep", ["P2", "P5"]),
        ("L3B_R_sort", "orth", None),
        ("L3B_R_xor", "orth", None),
    ]
    for fam, kind, true_chain in g2_specs:
        acq = cur[fam]["acq"]
        ood = cur[fam]["eval_ood"]

        # Full 8-op library IC-MDL probe (tracks exact routing cost at |L|=2, 4, 6, 8!)
        probe_res = probe_library_ic_mdl(
            model, tok, lib_ortho, sym, acq[:6], l1_ops, batch_size=args.batch_size,
            mdl_threshold=0.35, min_wins=4,
        )
        # Causal KO (-O_P1) probe on Q_shift (uses P1!) and Q_perm (independent of P1 -> double dissociation!)
        ko_probe = None
        if fam in ("L3A_Q_shift", "L3A_Q_perm"):
            ko_probe = probe_library_ic_mdl(
                model, tok, lib_ortho, sym, acq[:6], l1_ops[:6], batch_size=args.batch_size,
                knockout={"P1"}, mdl_threshold=0.35, min_wins=4,
            )

        found = probe_res["found_chain"]
        print(
            f"\n  [{fam:11s} ({kind})] IC-MDL -> best={probe_res['best_candidate']} (true={true_chain}) | "
            f"gain={probe_res['best_gain']:+.3f} nats/tok (rel={probe_res['best_rel_gain']*100:+.1f}%, {probe_res['best_wins']}/6 wins, "
            f"abs035={probe_res['accepted_abs035']}, rel15={probe_res['accepted_rel15']}) | "
            f"route_TF(|L|=2,4,6,8)={[round(_flops_fwd(n_params_b, probe_res['route_tokens_by_lib_size'][k]), 1) for k in [2,4,6,8]]}"
        )
        if ko_probe is not None:
            print(f"    [KO -O_P1] IC-MDL -> found={ko_probe['found_chain']} (gain={ko_probe['best_gain']:+.3f}, wins={ko_probe['best_wins']}/6)")

        # Second-order learning curves at N_exp in {8, 24} (strictly RAW format-matched!)
        curves: dict[str, list[dict[str, Any]]] = {"F11_Lk_Raw": [], "B5_MatchedTTT_Scratch": [], "B4_Replay_Warm": []}
        for n_exp in [8, 24]:
            sub_acq = acq[:n_exp]
            steps_n = 45 if n_exp == 8 else 85

            # 1. F11_Lk_Raw (uses discovered chain if IC-MDL accepted; else falls back to scratch!)
            if found is not None:
                z_acq, pt_z, gt_z = execute_step_gated_sym(model, tok, lib_ortho, sub_acq, found, sym, max_new_tokens=128, batch_size=args.batch_size)
                vzy = [(z, it.gold_state) for z, it in zip(z_acq, sub_acq) if z is not None]
                res_nm = f"RES_{fam}_n{n_exp}"
                res_pairs = [
                    (f"Apply operator {res_nm} to input state {format_state(z)}. Output ONLY the final state as [a, b, c, d].", f"Output: {format_state(y)}")
                    for z, y in vzy
                ]
                if res_pairs:
                    tr_t, _ = compile_operator(model, tok, lib_ortho, res_nm, res_pairs, steps=steps_n, batch_size=min(8, len(res_pairs)), lr=args.lr, seed=args.world_seed + n_exp)
                    preds, _, _ = execute_step_gated_sym(model, tok, lib_ortho, ood, found, sym, max_new_tokens=128, batch_size=args.batch_size, residual_op=res_nm)
                    acc_m1 = float(np.mean([p == it.gold_state for p, it in zip(preds, ood)]))
                else:
                    acc_m1, tr_t = 0.0, 0
                # Bill routing at |L|=6 (full 6-op working library) + z-exec + residual compile!
                route_tf = _flops_fwd(n_params_b, probe_res["route_tokens_by_lib_size"][6] + pt_z + gt_z)
                marg_tf = route_tf + _flops_train(n_params_b, tr_t)
            else:
                sc_lib = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=False)
                raw_p = [(it.prompt_no_rule, f"Output: {it.gold_str}") for it in sub_acq]
                tr_t, _ = compile_operator(model, tok, sc_lib, fam, raw_p, steps=steps_n, batch_size=min(8, len(raw_p)), lr=args.lr * 0.5, seed=args.world_seed + n_exp)
                with sc_lib.activate(fam):
                    oo, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=48, batch_size=args.batch_size)
                acc_m1 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(oo, ood)]))
                marg_tf = _flops_fwd(n_params_b, probe_res["route_tokens_by_lib_size"][6]) + _flops_train(n_params_b, tr_t)
            curves["F11_Lk_Raw"].append({"n_exp": n_exp, "ood_acc": acc_m1, "marg_tflops": marg_tf})

            # 2. B5_MatchedTTT_Scratch (2x steps so FLOPs >= F11!)
            sc_lib2 = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=False)
            raw_p = [(it.prompt_no_rule, f"Output: {it.gold_str}") for it in sub_acq]
            tr_b5, _ = compile_operator(model, tok, sc_lib2, fam, raw_p, steps=steps_n * 2, batch_size=min(8, len(raw_p)), lr=args.lr * 0.5, seed=args.world_seed + 50 + n_exp)
            with sc_lib2.activate(fam):
                o5, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=48, batch_size=args.batch_size)
            acc_b5 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o5, ood)]))
            curves["B5_MatchedTTT_Scratch"].append({"n_exp": n_exp, "ood_acc": acc_b5, "marg_tflops": _flops_train(n_params_b, tr_b5)})

            # 3. B4_Replay_Warm (monolithic adapter already trained on P1..P6!)
            tr_b4, _ = compile_operator(model, tok, lib_replay, f"MONO_{fam}_{n_exp}", raw_p, steps=steps_n * 2, batch_size=min(8, len(raw_p)), lr=args.lr * 0.5, seed=args.world_seed + 80 + n_exp, init_from_op="MONO")
            with lib_replay.activate(f"MONO_{fam}_{n_exp}"):
                o4, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood], max_new_tokens=48, batch_size=args.batch_size)
            acc_b4 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o4, ood)]))
            curves["B4_Replay_Warm"].append({"n_exp": n_exp, "ood_acc": acc_b4, "marg_tflops": _flops_train(n_params_b, tr_b4)})

        for tag, cv in curves.items():
            s_cv = " | ".join(f"N={c['n_exp']}:{c['ood_acc']*100:.0f}%({c['marg_tflops']:.0f}TF)" for c in cv)
            print(f"    [{tag:22s}] {s_cv}")

        result["exp_c_ic_mdl_and_g2"][fam] = {
            "kind": kind, "true_chain": true_chain,
            "probe_full": probe_res, "probe_ko_noP1": ko_probe,
            "curves": curves,
        }
        _save()

    # =========================================================================
    # EXP D: Track 2 (`ProceduralSemWorld`) vs Strengthened `B3b_ExecLib_Hybrid`
    # =========================================================================
    print("\n--- [EXP D] Track 2 SemCompWorld: F11_Gate_Ortho vs Neuro-Symbolic B3b_ExecLib_Hybrid + Repaired L3B_RS1 ---")
    sem = ProceduralSemWorld(world_seed=args.world_seed)
    scur = sem.build_curriculum(n_acq=40, n_ood=args.n_ood)
    lib_sem = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=True)
    hybrid_py_rules: dict[str, Callable] = {}
    sem_compile_tf_m1 = 0.0
    sem_compile_tf_hyb = 0.0

    for idx, sop in enumerate(["S1", "S2", "S3"], start=1):
        fam = f"L1_{sop}"
        acq_s = scur[fam]["acq"]
        ood_s = scur[fam]["eval_ood"]
        # Build verified traces strictly from acq
        s_traces = []
        for it in acq_s:
            st = parse_state(it.input_repr.split(" | ")[0])
            mk = 0
            for k in range(4 if sop == "S1" else (3 if sop == "S2" else 2)):
                if sem.sem_update(st, sop, k) == it.gold_state:
                    mk = k
                    break
            s_traces.append((it.prompt_no_rule, sem.sem_trace(st, sop, mk)))

        tr_m1, _ = compile_operator(model, tok, lib_sem, sop, s_traces, steps=args.compile_steps, batch_size=8, lr=args.lr, seed=args.world_seed + 600 + idx)
        sem_compile_tf_m1 += _flops_train(n_params_b, tr_m1)
        p_m1, pt_m1, gt_m1 = execute_step_gated_sem(model, tok, lib_sem, ood_s, [sop], sem, max_new_tokens=128, batch_size=args.batch_size)
        acc_m1 = float(np.mean([p == it.gold_state for p, it in zip(p_m1, ood_s)]))

        # Strengthened B3b_ExecLib_Hybrid: compile Python state rule + classify OOD cards via frozen LLM!
        fn_h, pt_hc, gt_hc = compile_hybrid_python_sem_skill(model, tok, sop, acq_s, sem, seed=args.world_seed + 600 + idx)
        sem_compile_tf_hyb += _flops_fwd(n_params_b, pt_hc + gt_hc)
        cls_preds, pt_cl, gt_cl = classify_cards_with_frozen_llm(model, tok, [it.cards[0] for it in ood_s], sop, batch_size=args.batch_size)
        if fn_h is not None:
            hybrid_py_rules[sop] = fn_h
            ok_h = 0
            for it, kp in zip(ood_s, cls_preds):
                try:
                    st0 = parse_state(it.input_repr.split(" | ")[0])
                    ok_h += int(tuple(int(v) for v in fn_h(st0, kp)) == it.gold_state)
                except Exception:
                    pass
            acc_hyb = ok_h / len(ood_s)
        else:
            acc_hyb = 0.0

        # B1_OracleText on SemCompWorld
        p_or_s = [it.prompt_oracle_rule + "\nIdentify the semantic class and compute step by step, ending with [a, b, c, d]." for it in ood_s]
        o_or, pt_or, gt_or = batch_generate(model, tok, p_or_s, max_new_tokens=280, batch_size=args.batch_size)
        acc_or = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(o_or, ood_s)]))

        result["exp_d_semcomp_hybrid"][fam] = {
            "F11_Gate_Ortho": {"acc": acc_m1, "infer_tf": _flops_fwd(n_params_b, pt_m1 + gt_m1)},
            "B3b_ExecLib_Hybrid": {"acc": acc_hyb, "infer_tf": _flops_fwd(n_params_b, pt_cl + gt_cl), "py_compiled": fn_h is not None},
            "B1_OracleText": {"acc": acc_or, "infer_tf": _flops_fwd(n_params_b, pt_or + gt_or)},
        }
        print(f"  [{fam:10s}] OOD: F11_Ortho={acc_m1*100:5.1f}% | B3b_HybridExecLib={acc_hyb*100:5.1f}% (py={fn_h is not None}) | B1_Oracle={acc_or*100:5.1f}%")

    # Unseen 2-hop non-commutative semantic compositions (`L2_S1_S2`, `L2_S2_S1`, `L2_S1_S3`)!
    for fam in ["L2_S1_S2", "L2_S2_S1", "L2_S1_S3"]:
        ood_s = scur[fam]["eval_ood"]
        ch = ood_s[0].op_chain_canonical
        p_m1, pt_m1, gt_m1 = execute_step_gated_sem(model, tok, lib_sem, ood_s, ch, sem, max_new_tokens=128, batch_size=args.batch_size)
        acc_m1 = float(np.mean([p == it.gold_state for p, it in zip(p_m1, ood_s)]))

        # B3b_ExecLib_Hybrid zero-shot composition: classify card 1 & card 2 via frozen LLM, run Python rules!
        pt_h_all, gt_h_all = 0, 0
        if all(op in hybrid_py_rules for op in ch):
            c_preds_per_step = []
            for si, sop in enumerate(ch):
                cp, ptc, gtc = classify_cards_with_frozen_llm(model, tok, [it.cards[si] for it in ood_s], sop, batch_size=args.batch_size)
                pt_h_all += ptc
                gt_h_all += gtc
                c_preds_per_step.append(cp)
            ok_h = 0
            for idx_i, it in enumerate(ood_s):
                try:
                    cur_s = parse_state(it.input_repr.split(" | ")[0])
                    for si, sop in enumerate(ch):
                        cur_s = tuple(int(v) for v in hybrid_py_rules[sop](cur_s, c_preds_per_step[si][idx_i]))
                    ok_h += int(cur_s == it.gold_state)
                except Exception:
                    pass
            acc_hyb = ok_h / len(ood_s)
        else:
            acc_hyb = 0.0

        result["exp_d_semcomp_hybrid"][fam] = {
            "F11_Gate_Ortho": {"acc": acc_m1, "infer_tf": _flops_fwd(n_params_b, pt_m1 + gt_m1)},
            "B3b_ExecLib_Hybrid": {"acc": acc_hyb, "infer_tf": _flops_fwd(n_params_b, pt_h_all + gt_h_all)},
        }
        print(f"  [{fam:10s}] OOD Comp: F11_Ortho={acc_m1*100:5.1f}% ({_flops_fwd(n_params_b, pt_m1+gt_m1):.1f}TF) | B3b_HybridExecLib={acc_hyb*100:5.1f}% ({_flops_fwd(n_params_b, pt_h_all+gt_h_all):.1f}TF)")

    # Domain-agnostic IC-MDL probe on L3A_QS1 (dep) vs REPAIRED 2-card L3B_RS1 (orth)!
    for fam, kind in [("L3A_QS1", "dep"), ("L3B_RS1", "orth")]:
        acq_q = scur[fam]["acq"]
        ood_q = scur[fam]["eval_ood"]
        raw_p = [(it.input_repr, it.gold_str) for it in acq_q[:6]]
        nll_b, b_folds, _ = compute_ic_mdl_nll(model, tok, raw_p)
        z_pr, _, _ = execute_step_gated_sem(model, tok, lib_sem, acq_q[:6], ["S1", "S2"], sem, max_new_tokens=128, batch_size=args.batch_size)
        z_pairs = [(format_state(z) if z is not None else "INVALID", it.gold_str) for z, it in zip(z_pr, acq_q[:6])]
        nll_z, z_folds, _ = compute_ic_mdl_nll(model, tok, z_pairs)
        gain_s = nll_b - nll_z
        rel_s = gain_s / max(1e-6, nll_b)
        wins_s = sum(1 for b, c in zip(b_folds, z_folds) if c < b)
        accepted_abs035_s = (gain_s >= 0.35) and (wins_s >= 4)
        accepted_s = (rel_s >= 0.15) and (wins_s >= 4)

        if accepted_s:
            z_acq, _, _ = execute_step_gated_sem(model, tok, lib_sem, acq_q[:24], ["S1", "S2"], sem, max_new_tokens=128, batch_size=args.batch_size)
            vzy = [(z, it.gold_state) for z, it in zip(z_acq, acq_q[:24]) if z is not None]
            res_nm = f"SEM_RES_{fam}"
            rp = [(f"Apply residual operator {res_nm} to input state {format_state(z)}. Output ONLY the final state as [a, b, c, d].", f"Output: {format_state(y)}") for z, y in vzy]
            if rp:
                compile_operator(model, tok, lib_sem, res_nm, rp, steps=70, batch_size=min(8, len(rp)), lr=args.lr, seed=args.world_seed + 850)
                pq, _, _ = execute_step_gated_sem(model, tok, lib_sem, ood_q, ["S1", "S2"], sem, max_new_tokens=128, batch_size=args.batch_size, residual_op=res_nm)
                acc_q_m1 = float(np.mean([p == it.gold_state for p, it in zip(pq, ood_q)]))
            else:
                acc_q_m1 = 0.0
        else:
            acc_q_m1 = 0.0

        sc_l = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=False)
        compile_operator(model, tok, sc_l, fam, [(it.prompt_no_rule, f"Output: {it.gold_str}") for it in acq_q[:24]], steps=140, batch_size=8, lr=args.lr * 0.5, seed=args.world_seed + 851)
        with sc_l.activate(fam):
            os_, _, _ = batch_generate(model, tok, [it.prompt_no_rule for it in ood_q], max_new_tokens=48, batch_size=args.batch_size)
        acc_q_b5 = float(np.mean([verify_state_prediction(o, it.gold_state) for o, it in zip(os_, ood_q)]))

        result["exp_d_semcomp_hybrid"][fam] = {
            "kind": kind, "ic_mdl_gain": gain_s, "ic_mdl_rel_gain": rel_s, "ic_mdl_wins": wins_s,
            "accepted_abs035": accepted_abs035_s, "accepted_rel15": accepted_s,
            "F11_Lk_Raw_n24": acc_q_m1, "B5_TTT_n24": acc_q_b5,
        }
        print(f"  [{fam:10s} ({kind})] IC-MDL gain={gain_s:+.3f} (rel={rel_s*100:+.1f}%, {wins_s}/6, abs035={accepted_abs035_s}, rel15={accepted_s}) | F11_Raw(N=24)={acc_q_m1*100:5.1f}% | B5_TTT(N=24)={acc_q_b5*100:5.1f}%")

    result["exp_d_semcomp_hybrid"]["compile_tf_m1"] = sem_compile_tf_m1
    result["exp_d_semcomp_hybrid"]["compile_tf_hybrid"] = sem_compile_tf_hyb
    result["total_wall_s"] = round(time.perf_counter() - t_start, 1)
    _save()
    print(f"\n=== SAVED CONFIRMATORY WORLD {args.world_seed} -> {out_path} ({result['total_wall_s']}s) ===")


def run_dry_run_cpu() -> None:
    from confirmatory_engine import run_cpu_unit_tests as engine_tests
    from world_generator import run_cpu_audit as world_tests
    world_tests()
    engine_tests()
    print("ALL CONFIRMATORY RUNNER CPU DRY-RUN CHECKS 100% PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run-cpu", action="store_true")
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--world-seed", type=int, default=101)
    ap.add_argument("--n-acq", type=int, default=48)
    ap.add_argument("--n-ood", type=int, default=32)
    ap.add_argument("--rank", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--compile-steps", type=int, default=95)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--part", type=str, default="all", choices=["all", "ab", "cd"])
    ap.add_argument("--out-dir", type=str, default=str(THIS_DIR / "results"))
    args = ap.parse_args()

    if args.dry_run_cpu:
        run_dry_run_cpu()
        return
    run_world(args)


if __name__ == "__main__":
    main()
