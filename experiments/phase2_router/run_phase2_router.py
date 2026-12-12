"""
Phase 2 Main Runner (`run_phase2_router.py`):
Self-Accelerating vs. Self-Limiting Capability Accumulation, Bidirectional Amortized
Meet-in-the-Middle Routing, and Invertibility / Equivariance Phase Boundaries.

Executes ONE `(model_id, world_seed)` replication cleanly across:
  1. Nested growing libraries `|L| in {4, 8, 16, 32}` (16 -> 64 -> 256 -> 1,024 candidate pairs!)
  2. Explicit Invertibility Phase-Transition Sweep (`p_inv in {1.0, 0.5, 0.0}`)
  3. Downstream Matched-Accuracy Acquisition Benchmark (`MITM_CKA`, `MITM_Learned`, `Oracle`, `Scratch`)

Supports resumable checkpointing via `--part {compile_fwd, compile_inv, eval, all}`
and `--dry-run-cpu` (0% GPU).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
CONF_DIR = THIS_DIR.parent / "phase1_confirmatory"
PILOT_DIR = THIS_DIR.parent / "pilot"
ONLINE_TTT_DIR = THIS_DIR.parent / "common"
for d in (str(THIS_DIR), str(CONF_DIR), str(PILOT_DIR), str(ONLINE_TTT_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from amortized_router import (  # noqa: E402
    build_and_train_routers,
    evaluate_all_routers_on_suite,
    flops_llm_fwd,
    flops_llm_train,
    run_single_operator_batch,
)
from confirmatory_engine import compile_operator  # noqa: E402
from operator_engine import CompiledOperator, OperatorLibrary  # noqa: E402
from router_world import ScalableRouterWorld  # noqa: E402
from runtime_env import (  # noqa: E402
    check_vram_guard,
    get_compute_dtype,
    load_hf_model_and_tokenizer,
    model_slug,
)
from world_generator import verify_state_prediction  # noqa: E402


def save_lib(lib: OperatorLibrary, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "layer_indices": lib.layer_indices,
        "rank": lib.rank,
        "alpha": lib.alpha,
        "orthogonal": lib.orthogonal,
        "operators": {
            nm: {
                "rank": op.rank,
                "alpha": op.alpha,
                "factors": {mk: (a.cpu(), b.cpu()) for mk, (a, b) in op.factors.items()},
            }
            for nm, op in lib.operators.items()
        },
    }
    torch.save(payload, path)


def load_lib(model, path: Path) -> OperatorLibrary:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    device = next(model.parameters()).device
    lib = OperatorLibrary(
        model,
        payload["layer_indices"],
        rank=payload["rank"],
        alpha=payload["alpha"],
        orthogonal=payload["orthogonal"],
    )
    for nm, od in payload["operators"].items():
        factors = {
            mk: (a.to(device=device, dtype=torch.float32), b.to(device=device, dtype=torch.float32))
            for mk, (a, b) in od["factors"].items()
        }
        lib.operators[nm] = CompiledOperator(name=nm, rank=od["rank"], alpha=od["alpha"], factors=factors)
    return lib


def eval_atomic_op(model, tok, lib: OperatorLibrary, op_tag: str, ood_items: list[Any], bs: int) -> tuple[float, int]:
    in_strs = [it.input_repr for it in ood_items]
    outs, toks = run_single_operator_batch(model, tok, lib, op_tag, in_strs, batch_size=bs, max_new_tokens=128)
    acc = sum(1 for o, it in zip(outs, ood_items) if verify_state_prediction(o, it.gold_state)) / max(1, len(ood_items))
    return acc, toks


def compile_and_eval_residual_or_scratch(
    model,
    tok,
    lib_base: OperatorLibrary,
    task: dict[str, Any],
    scaffold: list[str] | None,
    n_acq: int,
    steps: int,
    lr: float,
    rank: int,
    alpha: float,
    layer_indices: list[int],
    n_params_b: float,
    bs: int,
    seed: int,
) -> dict[str, Any]:
    acq = task["acq_items"][:n_acq]
    ood = task["ood_items"]
    tmp_lib = OperatorLibrary(model, layer_indices, rank=rank, alpha=alpha, orthogonal=False)
    for nm, op in lib_base.operators.items():
        tmp_lib.operators[nm] = op

    extra_gen_toks = 0
    if scaffold:
        cur = [it.input_repr for it in acq]
        for op_nm in scaffold:
            cur, tk = run_single_operator_batch(model, tok, lib_base, op_nm, cur, batch_size=bs, max_new_tokens=128)
            extra_gen_toks += tk
        pairs = [
            (
                f"Rule: Apply operator DELTA to {z}.\nOutput ONLY the resulting 4-integer list [a, b, c, d].\nAnswer:",
                it.gold_str,
            )
            for z, it in zip(cur, acq)
        ]
    else:
        pairs = [
            (
                f"Rule: Apply operator SCRATCH to {it.input_repr}.\nOutput ONLY the resulting 4-integer list [a, b, c, d].\nAnswer:",
                it.gold_str,
            )
            for it in acq
        ]

    op_name = "DELTA" if scaffold else "SCRATCH"
    train_toks, _ = compile_operator(
        model,
        tok,
        tmp_lib,
        op_name,
        pairs,
        steps=steps,
        batch_size=min(8, len(pairs)),
        lr=lr,
        seed=seed,
    )

    cur_ood = [it.input_repr for it in ood]
    eval_toks = 0
    chain = (list(scaffold) + [op_name]) if scaffold else [op_name]
    for nm in chain:
        mnt = 32 if nm in ("DELTA", "SCRATCH") else 128
        cur_ood, tk = run_single_operator_batch(model, tok, tmp_lib, nm, cur_ood, batch_size=bs, max_new_tokens=mnt)
        eval_toks += tk

    acc = sum(1 for o, it in zip(cur_ood, ood) if verify_state_prediction(o, it.gold_state)) / max(1, len(ood))
    compile_tf = flops_llm_fwd(n_params_b, extra_gen_toks) + flops_llm_train(n_params_b, train_toks)
    return {
        "ood_acc": acc,
        "compile_tf": compile_tf,
        "eval_tf": flops_llm_fwd(n_params_b, eval_toks),
        "n_acq": n_acq,
        "steps": steps,
    }


def summarize_snapshot(snap: dict[str, Any], label: str) -> None:
    dep_tasks = [v for v in snap["tasks"].values() if v["kind"] != "L3B_Orth"]
    orth_tasks = [v for v in snap["tasks"].values() if v["kind"] == "L3B_Orth"]
    for rname in ("Random_TopK", "TaskVec_Opaque_Linear", "AmortRouter_MITM_CKA", "AmortRouter_MITM_Learned"):
        r1 = float(np.mean([v["routers"][rname]["recall_1"] for v in dep_tasks]))
        r5 = float(np.mean([v["routers"][rname]["recall_5"] for v in dep_tasks]))
        r10 = float(np.mean([v["routers"][rname]["recall_10"] for v in dep_tasks]))
        ver_acc = float(np.mean([
            1.0 if v["routers"][rname]["verify"]["found_chain"] == v["true_chain"] else 0.0
            for v in dep_tasks
        ]))
        fpr = float(np.mean([
            1.0 if v["routers"][rname]["verify"]["accepted_rel15"] else 0.0
            for v in orth_tasks
        ]))
        mean_tf = float(np.mean([v["routers"][rname]["route_total_tf"] for v in dep_tasks]))
        by_fam = {}
        for fam in ("L2_Comp", "L3A_Shift", "L3A_Cond", "L3A_Perm"):
            ft = [v for v in dep_tasks if v["kind"] == fam]
            if ft:
                by_fam[fam] = round(float(np.mean([v["routers"][rname]["recall_5"] for v in ft])) * 100, 1)
        print(
            f"  [{label} | {rname:24s}] R@1={r1*100:5.1f}% | R@5={r5*100:5.1f}% | R@10={r10*100:5.1f}% | "
            f"ICMDL_Exact={ver_acc*100:5.1f}% | FPR={fpr*100:4.1f}% | RouteTF={mean_tf:6.1f} | R@5={by_fam}",
            flush=True,
        )


def run_phase2(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    if not args.dry_run_cpu:
        check_vram_guard(min_free_vram_gb=8.0)
        dtype = get_compute_dtype()
        tok, model, _ = load_hf_model_and_tokenizer(args.model_id, compute_dtype=dtype)
        device = next(model.parameters()).device
    else:
        from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

        tok = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-LlamaForCausalLM")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        cfg = LlamaConfig(
            vocab_size=len(tok),
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=6,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model = LlamaForCausalLM(cfg)
        device = torch.device("cpu")

    for p in model.parameters():
        p.requires_grad_(False)

    n_params_b = sum(p.numel() for p in model.parameters()) / 1e9
    n_layers = len(model.model.layers)
    start_l = n_layers // 3
    layer_indices = list(range(start_l, n_layers - 1, max(1, (n_layers - 1 - start_l) // 10)))[:12]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_slug(args.model_id).lstrip("_") if not args.dry_run_cpu else "tiny_cpu"
    out_path = out_dir / f"phase2_mitm__{slug}__w{args.world_seed}.json"
    ckpt_path = out_dir / f"ckpt_p2m_{slug}_w{args.world_seed}" / "lib_f10_bidir.pt"

    n_ops = args.n_ops
    n_noninv = args.n_noninv
    lib_sizes = [int(x) for x in args.lib_sizes.split(",") if int(x) <= n_ops]
    world = ScalableRouterWorld(args.world_seed, n_ops=n_ops, n_noninv=n_noninv)

    if out_path.exists() and args.part in ("compile_inv", "eval"):
        results = json.load(open(out_path, "r", encoding="utf-8"))
    else:
        results = {
            "model_id": args.model_id if not args.dry_run_cpu else "tiny_cpu",
            "n_params_b": n_params_b,
            "world_seed": args.world_seed,
            "rank": args.rank,
            "n_ops": n_ops,
            "n_noninv": n_noninv,
            "lib_sizes": lib_sizes,
            "atomic_fwd": {},
            "atomic_inv": {},
            "snapshots": {},
            "invertibility_sweep": {},
        }

    print(
        f"=== PHASE 2 BIDIRECTIONAL ROUTER | model={results['model_id']} ({n_params_b:.3f}B, {n_layers}L) | "
        f"world={args.world_seed} | n_ops={n_ops}+{n_noninv} | lib_sizes={lib_sizes} | part={args.part} ===",
        flush=True,
    )

    all_base_names = world.op_names + world.noninv_names

    # ------------------------------------------------------------------
    # PART 1: Compile Forward Operators (P1..P32 + N1..N8)
    # ------------------------------------------------------------------
    if args.part in ("all", "compile_fwd"):
        lib = OperatorLibrary(model, layer_indices, rank=args.rank, alpha=args.alpha, orthogonal=False)
        accs_bij, accs_non = [], []
        tot_tf = 0.0
        print(f"\n--- [COMPILE FWD] Compiling {len(all_base_names)} Forward F10_Gate_LoRA Operators ---", flush=True)
        for idx, nm in enumerate(all_base_names):
            t_op = time.perf_counter()
            tr_items = world.make_atomic_items(nm, args.n_acq_atom, "train", inverse=False)
            ood_items = world.make_atomic_items(nm, args.n_ood, "ood", inverse=False)
            pairs = [(it.prompt_no_rule, it.verified_trace) for it in tr_items]
            train_toks, _ = compile_operator(
                model, tok, lib, nm, pairs, steps=args.compile_steps, batch_size=min(8, len(pairs)),
                lr=args.lr, seed=args.world_seed * 100 + idx,
            )
            acc, ev_toks = eval_atomic_op(model, tok, lib, nm, ood_items, bs=args.batch_size)
            c_tf = flops_llm_train(n_params_b, train_toks)
            tot_tf += c_tf
            (accs_bij if world.ops[nm].invertible else accs_non).append(acc)
            results["atomic_fwd"][nm] = {
                "family": world.ops[nm].family,
                "invertible": world.ops[nm].invertible,
                "ood_acc": acc,
                "compile_tf": c_tf,
                "infer_tf": flops_llm_fwd(n_params_b, ev_toks),
                "wall_s": time.perf_counter() - t_op,
            }
            if (idx + 1) % 4 == 0 or idx == len(all_base_names) - 1:
                print(
                    f"  Fwd {idx+1:2d}/{len(all_base_names)} ({nm:3s}, {world.ops[nm].family:17s}): "
                    f"OOD={acc*100:5.1f}% | bij_mean={np.mean(accs_bij)*100:5.1f}% ({time.perf_counter()-t_op:.1f}s)",
                    flush=True,
                )
        results["atomic_fwd_bij_mean_acc"] = float(np.mean(accs_bij)) if accs_bij else 0.0
        results["atomic_fwd_noninv_mean_acc"] = float(np.mean(accs_non)) if accs_non else 0.0
        results["atomic_fwd_compile_tf"] = tot_tf
        save_lib(lib, ckpt_path)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"=== COMPILE FWD SAVED -> {ckpt_path} (bij={results['atomic_fwd_bij_mean_acc']*100:.1f}%, {time.perf_counter()-t0:.1f}s) ===", flush=True)
        if args.part == "compile_fwd":
            return
    else:
        lib = load_lib(model, ckpt_path)

    # ------------------------------------------------------------------
    # PART 2: Compile Inverse Operators (P1_inv..P32_inv + N1_inv..N8_inv pseudo-inverses)
    # ------------------------------------------------------------------
    if args.part in ("all", "compile_inv"):
        accs_inv_bij, accs_inv_non = [], []
        tot_tf = 0.0
        print(f"\n--- [COMPILE INV] Compiling {len(all_base_names)} Inverse F10_Gate_LoRA Operators ---", flush=True)
        for idx, nm in enumerate(all_base_names):
            t_op = time.perf_counter()
            inv_tag = f"{nm}_inv"
            tr_items = world.make_atomic_items(nm, args.n_acq_atom, "train", inverse=True)
            ood_items = world.make_atomic_items(nm, args.n_ood, "ood", inverse=True)
            pairs = [(it.prompt_no_rule, it.verified_trace) for it in tr_items]
            train_toks, _ = compile_operator(
                model, tok, lib, inv_tag, pairs, steps=args.compile_steps, batch_size=min(8, len(pairs)),
                lr=args.lr, seed=args.world_seed * 100 + 500 + idx,
            )
            acc, ev_toks = eval_atomic_op(model, tok, lib, inv_tag, ood_items, bs=args.batch_size)
            c_tf = flops_llm_train(n_params_b, train_toks)
            tot_tf += c_tf
            (accs_inv_bij if world.ops[nm].invertible else accs_inv_non).append(acc)
            results["atomic_inv"][inv_tag] = {
                "family": world.ops[nm].family,
                "invertible": world.ops[nm].invertible,
                "ood_acc": acc,
                "compile_tf": c_tf,
                "infer_tf": flops_llm_fwd(n_params_b, ev_toks),
                "wall_s": time.perf_counter() - t_op,
            }
            if (idx + 1) % 4 == 0 or idx == len(all_base_names) - 1:
                print(
                    f"  Inv {idx+1:2d}/{len(all_base_names)} ({inv_tag:7s}, {world.ops[nm].family:17s}): "
                    f"OOD={acc*100:5.1f}% | bij_inv_mean={np.mean(accs_inv_bij)*100:5.1f}% ({time.perf_counter()-t_op:.1f}s)",
                    flush=True,
                )
        results["atomic_inv_bij_mean_acc"] = float(np.mean(accs_inv_bij)) if accs_inv_bij else 0.0
        results["atomic_inv_noninv_mean_acc"] = float(np.mean(accs_inv_non)) if accs_inv_non else 0.0
        results["atomic_inv_compile_tf"] = tot_tf
        save_lib(lib, ckpt_path)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"=== COMPILE INV SAVED -> {ckpt_path} (bij_inv={results['atomic_inv_bij_mean_acc']*100:.1f}%, {time.perf_counter()-t0:.1f}s) ===", flush=True)
        if args.part == "compile_inv":
            return

    # ------------------------------------------------------------------
    # PART 3: Evaluate Library Scaling |L| in {4, 8, 16, 32} + Invertibility Sweep + Acquisition!
    # ------------------------------------------------------------------
    if args.part == "eval" and results.get("atomic_inv_bij_mean_acc", 1.0) < 0.85:
        print("\n--- [RE-EVAL INV] Refreshing inverse OOD accuracy with max_new_tokens=128 ---", flush=True)
        accs_inv_bij = []
        for nm in world.op_names:
            inv_tag = f"{nm}_inv"
            ood_items = world.make_atomic_items(nm, args.n_ood, "ood", inverse=True)
            acc, ev_toks = eval_atomic_op(model, tok, lib, inv_tag, ood_items, bs=args.batch_size)
            accs_inv_bij.append(acc)
            if inv_tag in results["atomic_inv"]:
                results["atomic_inv"][inv_tag]["ood_acc"] = acc
        results["atomic_inv_bij_mean_acc"] = float(np.mean(accs_inv_bij))
        print(f"  Refreshed bijective inverse mean OOD = {results['atomic_inv_bij_mean_acc']*100:.1f}%", flush=True)

    selfplay_states = world.sample_states(args.n_selfplay, "train", seed_offset=202602)
    op_rollout_cache: dict[tuple[str, str], str] = {}
    op_tv_cache: dict[str, torch.Tensor] = {}
    state_vec_cache: dict[str, torch.Tensor] = {}

    def eval_library_group(
        lib_names: list[str],
        label: str,
        split_salt: int = 0,
        do_exhaustive: bool = False,
        do_acquisition: bool = False,
    ) -> dict[str, Any]:
        L = len(lib_names)
        print(f"\n==================== {label} (|L|={L}, {L*L} pairs) ====================", flush=True)
        bundle = build_and_train_routers(
            model=model,
            tok=tok,
            lib=lib,
            lib_names=lib_names,
            selfplay_states=selfplay_states,
            n_params_b=n_params_b,
            op_rollout_cache=op_rollout_cache,
            op_tv_cache=op_tv_cache,
            state_vec_cache=state_vec_cache,
            device=device,
            seed=args.world_seed * 10 + L + split_salt,
            m_probe=6,
            n_tv_eps_per_op=4 if args.dry_run_cpu else 6,
            train_steps=args.router_steps,
            gen_batch_size=args.batch_size,
        )
        print(
            f"  Prepared Routers ({label}): sig_TF={bundle.sig_extract_tf:.1f}TF, "
            f"train_TF={bundle.router_train_tf:.4f}TF ({bundle.wall_s:.1f}s)",
            flush=True,
        )

        suite = world.make_eval_suite(lib_names, split_salt=split_salt, n_probe=6, n_acq=24, n_ood=args.n_ood)
        snap: dict[str, Any] = {
            "label": label,
            "L": L,
            "lib_names": lib_names,
            "frac_invertible": float(np.mean([1.0 if world.ops[nm].invertible else 0.0 for nm in lib_names])),
            "sig_extract_tf": bundle.sig_extract_tf,
            "router_train_tf": bundle.router_train_tf,
            "tasks": {},
            "acquisition_benchmark": {},
        }

        suite_eval = evaluate_all_routers_on_suite(
            model=model,
            tok=tok,
            lib=lib,
            bundle=bundle,
            suite=suite,
            n_params_b=n_params_b,
            device=device,
            k_verify=5,
            batch_size=args.batch_size,
            rng_seed_base=args.world_seed * 1000 + L * 50 + split_salt * 10,
            do_exhaustive=do_exhaustive,
        )
        for task in suite:
            snap["tasks"][task["name"]] = {
                "kind": task["kind"],
                "true_chain": task["true_chain"],
                "routers": suite_eval[task["name"]],
            }

        summarize_snapshot(snap, label)

        if do_acquisition:
            print(f"  --- Downstream Acquisition Benchmark ({label}, N=24 vs Scratch 2x & 4x) ---", flush=True)
            for tname in ("L3A_Shift_0", "L3A_Cond_0", "L3A_Perm_0", "L3B_R_sort"):
                task = next(t for t in suite if t["name"] == tname)
                r_cka = snap["tasks"][tname]["routers"]["AmortRouter_MITM_CKA"]
                r_lrn = snap["tasks"][tname]["routers"]["AmortRouter_MITM_Learned"]
                sc_cka = r_cka["verify"]["found_chain"]
                sc_lrn = r_lrn["verify"]["found_chain"]

                res_cka = compile_and_eval_residual_or_scratch(
                    model, tok, lib, task, sc_cka, n_acq=24, steps=args.delta_steps,
                    lr=args.lr, rank=args.rank, alpha=args.alpha, layer_indices=layer_indices,
                    n_params_b=n_params_b, bs=args.batch_size, seed=args.world_seed * 1000 + L + 1,
                )
                res_cka["route_tf"] = r_cka["route_total_tf"]
                res_cka["total_marg_tf"] = res_cka["route_tf"] + res_cka["compile_tf"]
                res_cka["used_scaffold"] = sc_cka

                res_lrn = compile_and_eval_residual_or_scratch(
                    model, tok, lib, task, sc_lrn, n_acq=24, steps=args.delta_steps,
                    lr=args.lr, rank=args.rank, alpha=args.alpha, layer_indices=layer_indices,
                    n_params_b=n_params_b, bs=args.batch_size, seed=args.world_seed * 1000 + L + 2,
                )
                res_lrn["route_tf"] = r_lrn["route_total_tf"]
                res_lrn["total_marg_tf"] = res_lrn["route_tf"] + res_lrn["compile_tf"]
                res_lrn["used_scaffold"] = sc_lrn

                res_oracle = None
                if task["true_chain"] is not None:
                    res_oracle = compile_and_eval_residual_or_scratch(
                        model, tok, lib, task, task["true_chain"], n_acq=24, steps=args.delta_steps,
                        lr=args.lr, rank=args.rank, alpha=args.alpha, layer_indices=layer_indices,
                        n_params_b=n_params_b, bs=args.batch_size, seed=args.world_seed * 1000 + L + 3,
                    )
                    res_oracle["total_marg_tf"] = res_oracle["compile_tf"]

                res_scr2 = compile_and_eval_residual_or_scratch(
                    model, tok, lib, task, None, n_acq=24, steps=args.delta_steps * 2,
                    lr=args.lr, rank=args.rank, alpha=args.alpha, layer_indices=layer_indices,
                    n_params_b=n_params_b, bs=args.batch_size, seed=args.world_seed * 1000 + L + 4,
                )
                res_scr4 = compile_and_eval_residual_or_scratch(
                    model, tok, lib, task, None, n_acq=24, steps=args.delta_steps * 4,
                    lr=args.lr, rank=args.rank, alpha=args.alpha, layer_indices=layer_indices,
                    n_params_b=n_params_b, bs=args.batch_size, seed=args.world_seed * 1000 + L + 5,
                )

                snap["acquisition_benchmark"][tname] = {
                    "MITM_CKA": res_cka,
                    "MITM_Learned": res_lrn,
                    "Oracle": res_oracle,
                    "Scratch_2xSteps": res_scr2,
                    "Scratch_4xSteps": res_scr4,
                }
                ora_s = f"{res_oracle['ood_acc']*100:4.0f}%" if res_oracle else "  N/A"
                print(
                    f"    [{tname:11s}] CKA={res_cka['ood_acc']*100:4.0f}%({res_cka['total_marg_tf']:.0f}TF, sc={sc_cka}) | "
                    f"Lrn={res_lrn['ood_acc']*100:4.0f}%({res_lrn['total_marg_tf']:.0f}TF, sc={sc_lrn}) | "
                    f"Oracle={ora_s} | Scr2x={res_scr2['ood_acc']*100:4.0f}%({res_scr2['compile_tf']:.0f}TF) | "
                    f"Scr4x={res_scr4['ood_acc']*100:4.0f}%({res_scr4['compile_tf']:.0f}TF)",
                    flush=True,
                )
        return snap

    # 3A. Main Library-Size Scaling Sweep on Bijective Library: |L| in {4, 8, 16, 32}
    for L in lib_sizes:
        if str(L) in results.get("snapshots", {}):
            print(f"\n[RESUME] Skipping already-completed snapshot |L|={L}", flush=True)
            continue
        snap = eval_library_group(
            lib_names=world.op_names[:L],
            label=f"L{L}_Inv100",
            split_salt=0,
            do_exhaustive=(L <= 8),
            do_acquisition=(L in (16, 32) or L == lib_sizes[-1]),
        )
        results["snapshots"][str(L)] = snap
        results["total_wall_s"] = time.perf_counter() - t0
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    # 3B. Explicit Invertibility Phase-Transition Sweep (p_inv in {0.5, 0.0} at |L|=8, plus 0.5 at |L|=16 if n_noninv>=8!)
    if len(world.noninv_names) >= 4 and len(world.op_names) >= 4:
        k_half = min(4, len(world.noninv_names), len(world.op_names))
        if "L8_Inv50" not in results.get("invertibility_sweep", {}):
            results["invertibility_sweep"]["L8_Inv50"] = eval_library_group(
                lib_names=world.op_names[:k_half] + world.noninv_names[:k_half],
                label=f"L{2*k_half}_Inv50",
                split_salt=1,
                do_exhaustive=False,
                do_acquisition=False,
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        if "L8_Inv0" not in results.get("invertibility_sweep", {}):
            results["invertibility_sweep"]["L8_Inv0"] = eval_library_group(
                lib_names=world.noninv_names[: min(8, len(world.noninv_names))],
                label=f"L{min(8, len(world.noninv_names))}_Inv0",
                split_salt=2,
                do_exhaustive=False,
                do_acquisition=False,
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        if len(world.noninv_names) >= 8 and len(world.op_names) >= 8 and "L16_Inv50" not in results.get("invertibility_sweep", {}):
            results["invertibility_sweep"]["L16_Inv50"] = eval_library_group(
                lib_names=world.op_names[:8] + world.noninv_names[:8],
                label="L16_Inv50",
                split_salt=3,
                do_exhaustive=False,
                do_acquisition=False,
            )
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print(f"\n=== PHASE 2 BIDIRECTIONAL COMPLETED -> {out_path} ({time.perf_counter()-t0:.1f}s) ===", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--world-seed", type=int, default=101)
    ap.add_argument("--n-ops", type=int, default=32)
    ap.add_argument("--n-noninv", type=int, default=8)
    ap.add_argument("--lib-sizes", type=str, default="4,8,16,32")
    ap.add_argument("--n-acq-atom", type=int, default=48)
    ap.add_argument("--n-ood", type=int, default=32)
    ap.add_argument("--n-selfplay", type=int, default=32)
    ap.add_argument("--rank", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--compile-steps", type=int, default=80)
    ap.add_argument("--delta-steps", type=int, default=60)
    ap.add_argument("--router-steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--part", type=str, choices=["all", "compile_fwd", "compile_inv", "eval"], default="all")
    ap.add_argument("--out-dir", type=str, default=str(THIS_DIR / "results"))
    ap.add_argument("--dry-run-cpu", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    run_phase2(parse_args())
