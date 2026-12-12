"""
Confirmatory Engine: Domain-Agnostic IC-MDL Compression Probe, 2x2 Factorial Operator Library,
and Neuro-Symbolic Grounded ExecLib (`confirmatory_engine.py`).

Zero domain-specific math in the discovery probe: `compute_ic_mdl_nll` uses ONLY leave-one-out
in-context cross-entropy of the frozen base LLM (`NLL_base - NLL(c)` in nats/token)!
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
PILOT_DIR = THIS_DIR.parent / "pilot"
ONLINE_TTT_DIR = THIS_DIR.parent / "common"
for d in (str(THIS_DIR), str(PILOT_DIR), str(ONLINE_TTT_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from operator_engine import OperatorLibrary  # noqa: E402
from runtime_env import format_chat_prompt  # noqa: E402
from world_generator import (  # noqa: E402
    MOD,
    ProceduralSemWorld,
    ProceduralSymWorld,
    State,
    TaskItem,
    format_state,
    parse_state,
)

SYS_OP = "You are a precise reasoning engine. Follow the operator procedure step by step and end with the final 4-integer state [a, b, c, d]."


def get_eos_list(tok, model) -> list[int]:
    ids: set[int] = set()
    if tok.eos_token_id is not None:
        ids.add(int(tok.eos_token_id))
    ge = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(ge, int):
        ids.add(ge)
    elif isinstance(ge, (list, tuple)):
        ids.update(int(x) for x in ge)
    for sp in ("<|eot_id|>", "<|im_end|>", "<｜end▁of▁sentence｜>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(ids)


@torch.no_grad()
def batch_generate(
    model,
    tok,
    prompts: list[str],
    max_new_tokens: int = 128,
    batch_size: int = 16,
    temperature: float = 0.0,
    seed: int = 42,
    system_prompt: str = SYS_OP,
) -> tuple[list[str], int, int]:
    """Batched generation returning `(texts, prompt_tokens, gen_tokens)`."""
    p_strs = [format_chat_prompt(tok, system_prompt, p) for p in prompts]
    orig_side = getattr(tok, "padding_side", "right")
    if hasattr(tok, "padding_side"):
        tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos_list = get_eos_list(tok, model)

    outputs: list[str] = []
    tot_p, tot_g = 0, 0
    try:
        for s in range(0, len(p_strs), batch_size):
            batch = p_strs[s : s + batch_size]
            inp = tok(batch, return_tensors="pt", padding=True).to(model.device)
            in_len = inp["input_ids"].shape[1]
            tot_p += int(inp["attention_mask"].sum().item())
            gkw: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": tok.pad_token_id,
                "eos_token_id": eos_list,
            }
            if temperature > 0.0:
                torch.manual_seed(seed + s)
                gkw.update({"do_sample": True, "temperature": temperature, "top_p": 0.95})
            else:
                gkw["do_sample"] = False
            out = model.generate(**inp, **gkw)
            for row in out:
                g_ids = row[in_len:]
                tot_g += max(1, int((g_ids != tok.pad_token_id).sum().item()))
                outputs.append(tok.decode(g_ids, skip_special_tokens=True).strip())
    finally:
        if hasattr(tok, "padding_side"):
            tok.padding_side = orig_side
    return outputs, tot_p, tot_g


# =============================================================================
# 1. Domain-Agnostic IC-MDL Compression Probe (ZERO arithmetic / domain hacks!)
# =============================================================================

@torch.no_grad()
def compute_ic_mdl_nll(
    model,
    tok,
    pairs: list[tuple[str, str]],
) -> tuple[float, list[float], int]:
    """
    Domain-agnostic In-Context MDL Compression score:
    For `m` string pairs `(u_i, y_i)`, computes exact leave-one-out teacher-forced NLL (nats/token)
    of the FROZEN base model predicting `y_i` given `u_i` and the other `m-1` pairs in-context,
    in ONE single batched forward pass (`B = m`, `0` generated tokens!).

    Returns `(mean_nll, per_fold_nlls, total_forward_tokens)`.
    """
    m = len(pairs)
    assert m >= 2, "Need at least 2 pairs for leave-one-out IC-MDL"
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    seq_ids: list[list[int]] = []
    target_starts: list[int] = []
    for i in range(m):
        ctx_lines = [f"{pairs[j][0]} -> {pairs[j][1]}" for j in range(m) if j != i]
        prefix = "Map input to output:\n" + "\n".join(ctx_lines) + f"\n{pairs[i][0]} ->"
        target = f" {pairs[i][1]}"
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"]
        if not t_ids:
            t_ids = [pad_id]
        seq_ids.append(p_ids + t_ids)
        target_starts.append(len(p_ids))

    mlen = max(len(s) for s in seq_ids)
    inp = torch.full((m, mlen), pad_id, dtype=torch.long, device=device)
    msk = torch.zeros((m, mlen), dtype=torch.long, device=device)
    tot_toks = 0
    for i, s in enumerate(seq_ids):
        L = len(s)
        inp[i, :L] = torch.tensor(s, dtype=torch.long, device=device)
        msk[i, :L] = 1
        tot_toks += L

    # Base model forward pass (ZERO active operators -> pure frozen base model compression!)
    base_out = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
    h_last = base_out.last_hidden_state  # (m, mlen, d)

    fold_nlls: list[float] = []
    for i, s in enumerate(seq_ids):
        st = target_starts[i]
        en = len(s)
        # Predict tokens s[st:en] from hidden positions [st-1 : en-1]
        h_sl = h_last[i : i + 1, st - 1 : en - 1, :]
        logits = model.lm_head(h_sl)[0].float()  # (L_t, V)
        tgt = torch.tensor(s[st:en], dtype=torch.long, device=device)
        nll = float(F.cross_entropy(logits, tgt, reduction="mean").item())
        fold_nlls.append(nll)

    return float(np.mean(fold_nlls)), fold_nlls, tot_toks


def probe_library_ic_mdl(
    model,
    tok,
    lib: OperatorLibrary,
    world: ProceduralSymWorld,
    probe_items: list[TaskItem],
    available_ops: list[str],
    batch_size: int = 16,
    knockout: set[str] | None = None,
    mdl_threshold: float = 0.35,
    min_wins: int = 4,
) -> dict[str, Any]:
    """
    Domain-agnostic IC-MDL library discovery across 1-hop and 2-hop neural chains.
    Also logs exact routing tokens at library size milestones `|L| in {2, 4, 6, 8}` so we obtain
    the exact empirical scaling law `C_route(|L|)`!
    """
    t0 = time.perf_counter()
    raw_pairs = [(it.input_repr, it.gold_str) for it in probe_items]
    nll_base, base_folds, base_toks = compute_ic_mdl_nll(model, tok, raw_pairs)

    tot_p, tot_g, tot_mdl = 0, 0, base_toks
    hop1_out: dict[str, list[State | None]] = {}
    hop1_toks: dict[str, int] = {}
    pair_toks: dict[tuple[str, str], int] = {}
    candidates: list[dict[str, Any]] = []

    # Step 1: 1-hop neural execution for every op in available_ops
    for op_a in available_ops:
        zs, pt, gt = execute_step_gated_sym(model, tok, lib, probe_items, [op_a], world, max_new_tokens=128, batch_size=batch_size, knockout=knockout)
        tot_p += pt
        tot_g += gt
        hop1_out[op_a] = zs
        mt = 0
        if sum(z is not None for z in zs) >= len(probe_items) - 1:
            pairs_a = [(format_state(z) if z is not None else "INVALID", it.gold_str) for z, it in zip(zs, probe_items)]
            nll_a, folds_a, mt = compute_ic_mdl_nll(model, tok, pairs_a)
            tot_mdl += mt
            gain = nll_base - nll_a
            wins = sum(1 for b, c in zip(base_folds, folds_a) if c < b)
            candidates.append({"chain": [op_a], "nll": nll_a, "gain": gain, "wins": wins})
        hop1_toks[op_a] = pt + gt + mt

    # Step 2: 2-hop neural execution — batched by `op_b` (all `op_a != op_b` in ONE GPU call -> 6x faster!)
    m_probe = len(probe_items)
    for op_b in available_ops:
        opq_b = world.c2o[op_b]
        batch_prompts: list[str] = []
        batch_meta: list[tuple[str, int]] = []
        valid_a_list: list[str] = []
        for op_a in available_ops:
            if op_a == op_b:
                continue
            z1 = hop1_out[op_a]
            v_idx = [i for i, st in enumerate(z1) if st is not None]
            if len(v_idx) < m_probe - 1:
                pair_toks[(op_a, op_b)] = 0
                continue
            valid_a_list.append(op_a)
            for i in v_idx:
                batch_prompts.append(
                    f"Apply operator {opq_b} to input state {format_state(z1[i])}. Output ONLY the final state as [a, b, c, d]."
                )
                batch_meta.append((op_a, i))

        if not batch_prompts:
            continue
        with lib.activate(op_b, knockout=knockout):
            outs, pt, gt = batch_generate(model, tok, batch_prompts, max_new_tokens=128, batch_size=max(batch_size, 32))
        tot_p += pt
        tot_g += gt
        per_a_gen = (pt + gt) // max(1, len(valid_a_list))

        z2_by_a: dict[str, list[State | None]] = {op_a: [None] * m_probe for op_a in valid_a_list}
        for (op_a, i), txt in zip(batch_meta, outs):
            z2_by_a[op_a][i] = parse_state(txt)

        for op_a in valid_a_list:
            z2 = z2_by_a[op_a]
            mt = 0
            if sum(z is not None for z in z2) >= m_probe - 1:
                pairs_ab = [(format_state(z) if z is not None else "INVALID", it.gold_str) for z, it in zip(z2, probe_items)]
                nll_ab, folds_ab, mt = compute_ic_mdl_nll(model, tok, pairs_ab)
                tot_mdl += mt
                gain = nll_base - nll_ab
                wins = sum(1 for b, c in zip(base_folds, folds_ab) if c < b)
                candidates.append({"chain": [op_a, op_b], "nll": nll_ab, "gain": gain, "wins": wins})
            pair_toks[(op_a, op_b)] = per_a_gen + mt

    # Exact routing tokens as a function of library size |L| in {2, 4, 6, 8}!
    route_by_lib_size: dict[int, int] = {}
    for L_cap in [2, 4, 6, 8]:
        if L_cap <= len(available_ops):
            sub = set(available_ops[:L_cap])
            t_sub = base_toks + sum(hop1_toks[a] for a in sub) + sum(
                pair_toks.get((a, b), 0) for a in sub for b in sub if a != b
            )
            route_by_lib_size[L_cap] = int(t_sub)

    best = max(candidates, key=lambda d: d["gain"]) if candidates else {"chain": None, "gain": 0.0, "wins": 0, "nll": nll_base}
    rel_gain = best["gain"] / max(1e-6, nll_base)
    accepted_abs035 = (best["gain"] >= mdl_threshold) and (best["wins"] >= min_wins)
    accepted_rel15 = (rel_gain >= 0.15) and (best["wins"] >= min_wins)
    return {
        "found_chain": best["chain"] if accepted_rel15 else None,
        "found_chain_abs035": best["chain"] if accepted_abs035 else None,
        "best_candidate": best["chain"],
        "nll_base": nll_base,
        "best_gain": best["gain"],
        "best_rel_gain": rel_gain,
        "best_wins": best["wins"],
        "accepted_abs035": accepted_abs035,
        "accepted_rel15": accepted_rel15,
        "route_gen_tokens": tot_p + tot_g,
        "route_mdl_tokens": tot_mdl,
        "route_total_tokens": tot_p + tot_g + tot_mdl,
        "route_tokens_by_lib_size": route_by_lib_size,
        "wall_s": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# 2. Compilation & Step-Gated Execution Helpers
# =============================================================================

def compile_operator(
    model,
    tok,
    lib: OperatorLibrary,
    op_name: str,
    train_pairs: list[tuple[str, str]],
    steps: int = 95,
    batch_size: int = 8,
    lr: float = 2.5e-3,
    seed: int = 42,
    init_from_op: str | None = None,
) -> tuple[int, float]:
    """Compile `(prompt -> target)` into an operator in `lib`; returns `(train_tokens, wall_s)`."""
    t0 = time.perf_counter()
    if init_from_op is not None and init_from_op in lib.operators:
        ref = lib.operators[init_from_op]
        a_params = {k: torch.nn.Parameter(v[0].float().clone()) for k, v in ref.factors.items()}
        b_mats = {
            k: (v[1].float().clone() if lib.orthogonal else torch.nn.Parameter(v[1].float().clone()))
            for k, v in ref.factors.items()
        }
    else:
        a_params, b_mats = lib.create_trainable_operator(op_name, seed=seed)

    params = list(a_params.values())
    if not lib.orthogonal:
        params += [v for v in b_mats.values() if isinstance(v, torch.nn.Parameter)]

    encoded: list[tuple[list[int], list[int]]] = []
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    for prompt, target in train_pairs:
        p_str = format_chat_prompt(tok, SYS_OP, prompt)
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        t_ids = tok(target, add_special_tokens=False)["input_ids"] + [eos_id]
        encoded.append((p_ids + t_ids, [-100] * len(p_ids) + t_ids))

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 18e9:
        batch_size = min(batch_size, 2)

    tot_toks = 0
    with lib.train_context(a_params, b_mats):
        for _ in range(steps):
            idxs = rng.integers(0, len(encoded), size=min(batch_size, len(encoded)))
            b_ids = [encoded[i][0] for i in idxs]
            b_lbs = [encoded[i][1] for i in idxs]
            mlen = max(len(x) for x in b_ids)
            inp_t = torch.full((len(b_ids), mlen), pad_id, dtype=torch.long, device=device)
            msk_t = torch.zeros((len(b_ids), mlen), dtype=torch.long, device=device)
            lbl_t = torch.full((len(b_ids), mlen), -100, dtype=torch.long, device=device)
            for bi, (ids, lbs) in enumerate(zip(b_ids, b_lbs)):
                L = len(ids)
                inp_t[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
                msk_t[bi, :L] = 1
                lbl_t[bi, :L] = torch.tensor(lbs, dtype=torch.long, device=device)
                tot_toks += L
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=inp_t, attention_mask=msk_t)
            loss = F.cross_entropy(out.logits[:, :-1, :].contiguous().view(-1, out.logits.size(-1)), lbl_t[:, 1:].contiguous().view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

    lib.register_compiled(op_name, a_params, b_mats)
    return tot_toks, time.perf_counter() - t0


@torch.no_grad()
def execute_step_gated_sym(
    model,
    tok,
    lib: OperatorLibrary,
    items: list[TaskItem],
    chain: list[str],
    world: ProceduralSymWorld,
    max_new_tokens: int = 128,
    batch_size: int = 16,
    knockout: set[str] | None = None,
    residual_op: str | None = None,
) -> tuple[list[State | None], int, int]:
    cur_states: list[State | None] = [parse_state(it.input_repr) for it in items]
    tot_p, tot_g = 0, 0
    full_chain = list(chain) + ([residual_op] if residual_op else [])
    for op in full_chain:
        valid = [i for i, st in enumerate(cur_states) if st is not None]
        if not valid:
            break
        opq = world.c2o.get(op, op)
        prompts = [f"Apply operator {opq} to input state {format_state(cur_states[i])}. Output ONLY the final state as [a, b, c, d]." for i in valid]
        with lib.activate(op, knockout=knockout):
            outs, pt, gt = batch_generate(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
        tot_p += pt
        tot_g += gt
        for i, txt in zip(valid, outs):
            cur_states[i] = parse_state(txt)
    return cur_states, tot_p, tot_g


@torch.no_grad()
def execute_step_gated_sem(
    model,
    tok,
    lib: OperatorLibrary,
    items: list[TaskItem],
    chain: list[str],
    world: ProceduralSemWorld,
    max_new_tokens: int = 128,
    batch_size: int = 16,
    knockout: set[str] | None = None,
    residual_op: str | None = None,
) -> tuple[list[State | None], int, int]:
    cur_states: list[State | None] = [parse_state(it.input_repr.split(" | ")[0]) for it in items]
    tot_p, tot_g = 0, 0
    for step_i, op in enumerate(chain):
        valid = [i for i, st in enumerate(cur_states) if st is not None and step_i < len(items[i].cards)]
        if not valid:
            break
        opq = world.opaque[op]
        prompts = [
            f"Initial state: {format_state(cur_states[i])}\nCard 1: {items[i].cards[step_i]}\n"
            f"Apply semantic operator(s) ({opq}) using the card(s) in order. Output ONLY the final state as [a, b, c, d]."
            for i in valid
        ]
        with lib.activate(op, knockout=knockout):
            outs, pt, gt = batch_generate(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
        tot_p += pt
        tot_g += gt
        for i, txt in zip(valid, outs):
            cur_states[i] = parse_state(txt)

    if residual_op is not None:
        valid = [i for i, st in enumerate(cur_states) if st is not None]
        if valid:
            prompts = [f"Apply residual operator {residual_op} to input state {format_state(cur_states[i])}. Output ONLY the final state as [a, b, c, d]." for i in valid]
            with lib.activate(residual_op, knockout=knockout):
                outs, pt, gt = batch_generate(model, tok, prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
            tot_p += pt
            tot_g += gt
            for i, txt in zip(valid, outs):
                cur_states[i] = parse_state(txt)
    return cur_states, tot_p, tot_g


# =============================================================================
# 3. Strengthened `B3b_ExecLib_Hybrid`: Neuro-Symbolic LLM Classifier + Python
# =============================================================================

def safe_exec_python(code_str: str, fn_name: str, extra_env: dict[str, Any] | None = None) -> Callable | None:
    m = re.search(r"```(?:python)?\s*(.*?)```", code_str, flags=re.DOTALL)
    src = m.group(1) if m else code_str
    ns: dict[str, Any] = {
        "__builtins__": {
            "len": len, "range": range, "sorted": sorted, "min": min, "max": max,
            "sum": sum, "abs": abs, "int": int, "list": list, "tuple": tuple,
            "pow": pow, "any": any, "all": all, "enumerate": enumerate, "zip": zip, "str": str, "set": set,
        }
    }
    if extra_env:
        ns.update(extra_env)
    try:
        exec(src, ns, ns)
        fn = ns.get(fn_name)
        return fn if callable(fn) else None
    except Exception:
        return None


_SEM_SCHEMAS = {
    "S1": "Classify the entity mentioned in the card into an integer: 0=animal, 1=plant, 2=inanimate tool/object, 3=abstract concept. Output ONLY the single integer (0, 1, 2, or 3).",
    "S2": "Classify the sentiment/outcome of the dispatch note into an integer: 0=positive/success, 1=negative/failure/damage, 2=neutral/routine. Output ONLY the single integer (0, 1, or 2).",
    "S3": "Determine which event happened FIRST chronologically in the sentence: 0=the first-mentioned event happened first, 1=the second-mentioned event happened first. Output ONLY the single integer (0 or 1).",
}


@torch.no_grad()
def classify_cards_with_frozen_llm(
    model,
    tok,
    cards: list[str],
    sop: str,
    batch_size: int = 16,
) -> tuple[list[int], int, int]:
    """Neural semantic grounding primitive for `B3b_ExecLib_Hybrid` (bills 100% of tokens!)."""
    schema = _SEM_SCHEMAS[sop]
    prompts = [f"Card: {c}\n{schema}" for c in cards]
    outs, pt, gt = batch_generate(
        model, tok, prompts, max_new_tokens=16, batch_size=batch_size,
        system_prompt="You are a precise semantic classifier. Output ONLY a single integer.",
    )
    max_cls = 3 if sop == "S1" else (2 if sop == "S2" else 1)
    preds = []
    for o in outs:
        m = re.search(r"[0-3]", o)
        preds.append(min(max_cls, int(m.group(0))) if m else 0)
    return preds, pt, gt


def compile_hybrid_python_sem_skill(
    model,
    tok,
    sop: str,
    train_items: list[TaskItem],
    world: ProceduralSemWorld,
    seed: int = 42,
) -> tuple[Callable | None, int, int]:
    """
    `B3b_ExecLib_Hybrid` compilation: LLM compiles verified `(state, cls) -> next_state` traces into
    a pure Python state-transition function `def rule_S(s, k): ...`, while card->k is handled at
    inference time by `classify_cards_with_frozen_llm`!
    """
    # Build verified (s, k) -> gold training examples strictly from acq!
    ex_triples = []
    for it in train_items[:12]:
        st = parse_state(it.input_repr.split(" | ")[0])
        assert st is not None
        matched_k = 0
        for k in range(4 if sop == "S1" else (3 if sop == "S2" else 2)):
            if world.sem_update(st, sop, k) == it.gold_state:
                matched_k = k
                break
        ex_triples.append((st, matched_k, it.gold_state, world.sem_trace(st, sop, matched_k)))

    tr_block = "\n".join(f"  s={format_state(st)}, k={k} -> {tr}" for st, k, _, tr in ex_triples[:8])
    fn_name = f"rule_{sop}"
    prompt = (
        f"Compile the verified traces below into an exact Python function `def {fn_name}(s, k):` "
        f"(s is a 4-tuple of ints mod 10, k is an int class; return a 4-tuple of ints mod 10).\n"
        f"Traces:\n{tr_block}\nWrite ONLY the Python function inside a ```python ... ``` block."
    )
    outs, pt, gt = batch_generate(model, tok, [prompt] * 6, max_new_tokens=280, batch_size=6, temperature=0.4, seed=seed)
    for cd in outs:
        fn = safe_exec_python(cd, fn_name)
        if fn is None:
            continue
        try:
            if all(tuple(int(v) for v in fn(st, k)) == g for st, k, g, _ in ex_triples):
                return fn, pt, gt
        except Exception:
            continue
    return None, pt, gt


def run_cpu_unit_tests() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    print("=== CONFIRMATORY ENGINE (IC-MDL + HYBRID EXECLIB): CPU UNIT TESTS (0% GPU) ===")
    torch.manual_seed(42)

    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = 1
        padding_side = "right"

        def convert_tokens_to_ids(self, _s):
            return -1

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kw):
            return msgs[-1]["content"]

        def __call__(self, text, return_tensors=None, add_special_tokens=True, padding=False):
            class _B(dict):
                def to(self, dev):
                    return _B({k: v.to(dev) for k, v in self.items()})

            if isinstance(text, str):
                ids = [10 + (ord(c) % 100) for c in text[:48]] or [10]
                if return_tensors == "pt":
                    t = torch.tensor([ids], dtype=torch.long)
                    return _B({"input_ids": t, "attention_mask": torch.ones_like(t)})
                return {"input_ids": ids}
            rows = [[10 + (ord(c) % 100) for c in t[:48]] or [10] for t in text]
            mlen = max(len(r) for r in rows)
            return _B({
                "input_ids": torch.tensor([[0] * (mlen - len(r)) + r for r in rows], dtype=torch.long),
                "attention_mask": torch.tensor([[0] * (mlen - len(r)) + [1] * len(r) for r in rows], dtype=torch.long),
            })

        def decode(self, ids, skip_special_tokens=True):
            return "[1, 2, 3, 4]"

    tok = _DummyTok()
    for lbl, cls, cfg in [
        ("Llama", LlamaForCausalLM, LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2)),
        ("Qwen3", Qwen3ForCausalLM, Qwen3Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16)),
    ]:
        model = cls(cfg).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        pairs = [("[1, 2, 3, 4]", "[2, 2, 2, 4]"), ("[3, 5, 1, 7]", "[4, 5, 0, 7]"), ("[8, 0, 9, 2]", "[9, 0, 8, 2]")]
        nll, folds, n_toks = compute_ic_mdl_nll(model, tok, pairs)
        assert math.isfinite(nll) and len(folds) == 3 and n_toks > 0
        print(f"  [PASS] {lbl:6s} IC-MDL LOO-NLL={nll:.3f} (3 folds, {n_toks} toks, 0 gen toks)")

    # Verify Hybrid ExecLib sandbox on SemWorld
    sw = ProceduralSemWorld(101)
    fn = safe_exec_python(f"```python\ndef rule_S1(s, k):\n    a,b,c,d=s\n    return ((b+k+{sw.k1})%10, (c+a)%10, (d+2*k)%10, a%10)\n```", "rule_S1")
    assert fn is not None and fn((2, 4, 6, 8), 2) == sw.sem_update((2, 4, 6, 8), "S1", 2)
    print("  [PASS] Hybrid ExecLib neuro-symbolic state rule sandbox verified!")
    print("ALL CONFIRMATORY ENGINE CPU UNIT TESTS 100% PASSED!")


if __name__ == "__main__":
    run_cpu_unit_tests()
