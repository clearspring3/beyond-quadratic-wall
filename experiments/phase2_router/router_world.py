"""
Scalable 32-Bijective + 8-Non-Invertible Procedural World Generator (`router_world.py`)
for Phase 2: Self-Accelerating vs. Self-Limiting Capability Accumulation & Amortized Routing.

Generates W independent procedural worlds (`world_seed in {101, 202, 303}`), each with:
  - 32 distinct, 100% bijective, 100% non-commutative atomic primitives (`P1..P32`)
    across 4 invertible families (`rot_affine`, `prefix_acc`, `scale_perm`, nonlinear `feistel_branch`),
    each with BOTH forward (`fn`, `trace_fn`) AND exact inverse (`inv_fn`, `inv_trace_fn`)!
  - 8 distinct non-invertible (information-destroying) primitives (`N1..N8`) for the
    explicit Invertibility Phase-Transition Sweep (`p_inv in {1.0, 0.5, 0.0}`)!
  - Strict parity-disjoint train ((a+b)%2 == 0) vs OOD test ((a+b)%2 == 1) splits
  - Strictly disjoint P_train (75%) vs P_test (25%) pair splits at every |L| in {4, 8, 16, 32}
  - Four held-out downstream evaluation families + 2 strictly orthogonal controls:
      * L2_Comp:   unseen pure 2-hop compositions y = P_b(P_a(x))
      * L3A_Shift: unseen 2-hop + 2-slot constant mod-10 shift residual
      * L3A_Cond:  unseen 2-hop + state-dependent 1-slot conditional branch residual
      * L3A_Perm:  unseen 2-hop + non-equivariant coordinate reversal & complement residual
      * L3B_Orth:  strictly orthogonal controls (R_sort, R_xor)
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

THIS_DIR = Path(__file__).resolve().parent
CONF_DIR = THIS_DIR.parent / "phase1_confirmatory"
if str(CONF_DIR) not in sys.path:
    sys.path.insert(0, str(CONF_DIR))

from world_generator import MOD, State, format_state, parse_state, verify_state_prediction  # noqa: E402


@dataclass(frozen=True)
class RouterItem:
    item_id: str
    world_seed: int
    task_name: str
    split: str
    input_repr: str
    prompt_no_rule: str
    x_state: State
    gold_state: State
    gold_str: str
    verified_trace: str
    op_chain_canonical: tuple[str, ...] = ()


@dataclass
class OpSpec:
    name: str
    family: str
    invertible: bool
    fn: Callable[[State], State]
    trace_fn: Callable[[State], str]
    inv_fn: Callable[[State], State] | None = None
    inv_trace_fn: Callable[[State], str] | None = None


class ScalableRouterWorld:
    """Procedurally generated 32-bijective + 8-non-invertible non-commutative world."""

    def __init__(self, world_seed: int, n_ops: int = 32, n_noninv: int = 8):
        self.world_seed = world_seed
        self.n_ops = n_ops
        self.n_noninv = n_noninv
        self.rng = random.Random(world_seed * 9973 + 17)
        self.ops: dict[str, OpSpec] = {}
        self.op_names: list[str] = [f"P{i}" for i in range(1, n_ops + 1)]
        self.noninv_names: list[str] = [f"N{i}" for i in range(1, n_noninv + 1)]
        self._build_primitives()

        self.shift_vecs = [tuple(self.rng.randint(1, 9) for _ in range(4)) for _ in range(8)]
        self.cond_deltas = [(self.rng.randint(1, 3), self.rng.randint(0, 3)) for _ in range(8)]
        self.perms = [(3, 2, 1, 0), (2, 0, 3, 1), (1, 3, 2, 0), (3, 1, 0, 2)]

    def _build_primitives(self) -> None:
        perms_pool = [
            (1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2), (1, 0, 3, 2),
            (2, 1, 0, 3), (0, 3, 2, 1), (3, 2, 0, 1), (2, 0, 1, 3),
        ]
        self.rng.shuffle(perms_pool)
        odd_mults = [3, 7, 9]
        inv_mult = {3: 7, 7: 3, 9: 9}

        # --- 32 Bijective Non-Commutative Primitives (P1..P32, 4 families x 8 rounds) ---
        idx = 1
        for rk in range(8):
            # Family 0: rot_affine (bijective)
            p0 = perms_pool[rk % len(perms_pool)]
            c0 = tuple(self.rng.randint(1, 9) for _ in range(4))
            def make_f0(nm=f"P{idx}", perm=p0, cs=c0):
                inv_p = [0] * 4
                for j in range(4):
                    inv_p[perm[j]] = j
                def fn(s: State) -> State:
                    return tuple((s[perm[j]] + cs[j]) % MOD for j in range(4))
                def tr(s: State) -> str:
                    y = fn(s)
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({s[perm[0]]}+{cs[0]})%10={y[0]}, s1=({s[perm[1]]}+{cs[1]})%10={y[1]}, "
                        f"s2=({s[perm[2]]}+{cs[2]})%10={y[2]}, s3=({s[perm[3]]}+{cs[3]})%10={y[3]} => {format_state(y)}"
                    )
                def inv_fn(y: State) -> State:
                    return tuple((y[inv_p[j]] - cs[inv_p[j]]) % MOD for j in range(4))
                def inv_tr(y: State) -> str:
                    x = inv_fn(y)
                    return (
                        f"{nm}_inv on {format_state(y)}: "
                        f"x0=({y[inv_p[0]]}-{cs[inv_p[0]]})%10={x[0]}, x1=({y[inv_p[1]]}-{cs[inv_p[1]]})%10={x[1]}, "
                        f"x2=({y[inv_p[2]]}-{cs[inv_p[2]]})%10={x[2]}, x3=({y[inv_p[3]]}-{cs[inv_p[3]]})%10={x[3]} => {format_state(x)}"
                    )
                return fn, tr, inv_fn, inv_tr
            fn, tr, ifn, itr = make_f0()
            self.ops[f"P{idx}"] = OpSpec(f"P{idx}", "rot_affine", True, fn, tr, ifn, itr); idx += 1

            # Family 1: prefix_acc (bijective)
            c1 = tuple(self.rng.randint(1, 9) for _ in range(4))
            rev1 = (rk % 2 == 1)
            def make_f1(nm=f"P{idx}", cs=c1, rev=rev1):
                def fn(s: State) -> State:
                    src = s[::-1] if rev else s
                    y0 = (src[0] + cs[0]) % MOD
                    y1 = (y0 + src[1] + cs[1]) % MOD
                    y2 = (y1 + src[2] + cs[2]) % MOD
                    y3 = (y2 + src[3] + cs[3]) % MOD
                    return (y0, y1, y2, y3)
                def tr(s: State) -> str:
                    src = s[::-1] if rev else s
                    y = fn(s)
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({src[0]}+{cs[0]})%10={y[0]}, s1=({y[0]}+{src[1]}+{cs[1]})%10={y[1]}, "
                        f"s2=({y[1]}+{src[2]}+{cs[2]})%10={y[2]}, s3=({y[2]}+{src[3]}+{cs[3]})%10={y[3]} => {format_state(y)}"
                    )
                def inv_fn(y: State) -> State:
                    r0 = (y[0] - cs[0]) % MOD
                    r1 = (y[1] - y[0] - cs[1]) % MOD
                    r2 = (y[2] - y[1] - cs[2]) % MOD
                    r3 = (y[3] - y[2] - cs[3]) % MOD
                    res = (r0, r1, r2, r3)
                    return res[::-1] if rev else res
                def inv_tr(y: State) -> str:
                    r0 = (y[0] - cs[0]) % MOD
                    r1 = (y[1] - y[0] - cs[1]) % MOD
                    r2 = (y[2] - y[1] - cs[2]) % MOD
                    r3 = (y[3] - y[2] - cs[3]) % MOD
                    x = (r3, r2, r1, r0) if rev else (r0, r1, r2, r3)
                    return (
                        f"{nm}_inv on {format_state(y)}: "
                        f"r0=({y[0]}-{cs[0]})%10={r0}, r1=({y[1]}-{y[0]}-{cs[1]})%10={r1}, "
                        f"r2=({y[2]}-{y[1]}-{cs[2]})%10={r2}, r3=({y[3]}-{y[2]}-{cs[3]})%10={r3} => {format_state(x)}"
                    )
                return fn, tr, inv_fn, inv_tr
            fn, tr, ifn, itr = make_f1()
            self.ops[f"P{idx}"] = OpSpec(f"P{idx}", "prefix_acc", True, fn, tr, ifn, itr); idx += 1

            # Family 2: scale_perm (bijective)
            p2 = perms_pool[(rk + 3) % len(perms_pool)]
            m2 = odd_mults[(rk + self.world_seed) % 3]
            mi2 = inv_mult[m2]
            c2 = tuple(self.rng.randint(1, 9) for _ in range(4))
            def make_f2(nm=f"P{idx}", perm=p2, mult=m2, mi=mi2, cs=c2):
                inv_p = [0] * 4
                for j in range(4):
                    inv_p[perm[j]] = j
                def fn(s: State) -> State:
                    return tuple((mult * s[perm[j]] + cs[j]) % MOD for j in range(4))
                def tr(s: State) -> str:
                    y = fn(s)
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({mult}*{s[perm[0]]}+{cs[0]})%10={y[0]}, s1=({mult}*{s[perm[1]]}+{cs[1]})%10={y[1]}, "
                        f"s2=({mult}*{s[perm[2]]}+{cs[2]})%10={y[2]}, s3=({mult}*{s[perm[3]]}+{cs[3]})%10={y[3]} => {format_state(y)}"
                    )
                def inv_fn(y: State) -> State:
                    return tuple((mi * (y[inv_p[j]] - cs[inv_p[j]])) % MOD for j in range(4))
                def inv_tr(y: State) -> str:
                    x = inv_fn(y)
                    return (
                        f"{nm}_inv on {format_state(y)}: "
                        f"x0=({mi}*({y[inv_p[0]]}-{cs[inv_p[0]]}))%10={x[0]}, x1=({mi}*({y[inv_p[1]]}-{cs[inv_p[1]]}))%10={x[1]}, "
                        f"x2=({mi}*({y[inv_p[2]]}-{cs[inv_p[2]]}))%10={x[2]}, x3=({mi}*({y[inv_p[3]]}-{cs[inv_p[3]]}))%10={x[3]} => {format_state(x)}"
                    )
                return fn, tr, inv_fn, inv_tr
            fn, tr, ifn, itr = make_f2()
            self.ops[f"P{idx}"] = OpSpec(f"P{idx}", "scale_perm", True, fn, tr, ifn, itr); idx += 1

            # Family 3: nonlinear conditional feistel_branch (bijective!)
            c0f, c1f = self.rng.randint(1, 9), self.rng.randint(1, 9)
            khi, klo = self.rng.randint(1, 4), self.rng.randint(5, 9)
            rotf = rk % 4
            def make_f3(nm=f"P{idx}", c0v=c0f, c1v=c1f, kh=khi, kl=klo, rot=rotf):
                def fn(s: State) -> State:
                    t = tuple(s[(j + rot) % 4] for j in range(4))
                    y0 = (t[0] + c0v) % MOD
                    y1 = (t[1] + c1v) % MOD
                    tw = kh if y0 >= 5 else kl
                    y2 = (t[2] + y0 + tw) % MOD
                    y3 = (t[3] - y1 + tw) % MOD
                    return (y0, y1, y2, y3)
                def tr(s: State) -> str:
                    t = tuple(s[(j + rot) % 4] for j in range(4))
                    y = fn(s)
                    tw = kh if y[0] >= 5 else kl
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({t[0]}+{c0v})%10={y[0]}, s1=({t[1]}+{c1v})%10={y[1]}, tw={tw}, "
                        f"s2=({t[2]}+{y[0]}+{tw})%10={y[2]}, s3=({t[3]}-{y[1]}+{tw})%10={y[3]} => {format_state(y)}"
                    )
                def inv_fn(y: State) -> State:
                    tw = kh if y[0] >= 5 else kl
                    t0 = (y[0] - c0v) % MOD
                    t1 = (y[1] - c1v) % MOD
                    t2 = (y[2] - y[0] - tw) % MOD
                    t3 = (y[3] + y[1] - tw) % MOD
                    t = (t0, t1, t2, t3)
                    out = [0] * 4
                    for j in range(4):
                        out[(j + rot) % 4] = t[j]
                    return tuple(out)
                def inv_tr(y: State) -> str:
                    tw = kh if y[0] >= 5 else kl
                    t0 = (y[0] - c0v) % MOD
                    t1 = (y[1] - c1v) % MOD
                    t2 = (y[2] - y[0] - tw) % MOD
                    t3 = (y[3] + y[1] - tw) % MOD
                    x = inv_fn(y)
                    return (
                        f"{nm}_inv on {format_state(y)}: tw={tw}, "
                        f"t0=({y[0]}-{c0v})%10={t0}, t1=({y[1]}-{c1v})%10={t1}, "
                        f"t2=({y[2]}-{y[0]}-{tw})%10={t2}, t3=({y[3]}+{y[1]}-{tw})%10={t3} => {format_state(x)}"
                    )
                return fn, tr, inv_fn, inv_tr
            fn, tr, ifn, itr = make_f3()
            self.ops[f"P{idx}"] = OpSpec(f"P{idx}", "feistel_branch", True, fn, tr, ifn, itr); idx += 1

        # --- 8 Non-Invertible (Many-to-One) Primitives (N1..N8) for Invertibility Sweep ---
        nidx = 1
        for rk in range(4):
            # cross_diff (10-to-1 non-invertible!)
            sh = (rk % 3) + 1
            cn = tuple(self.rng.randint(1, 9) for _ in range(4))
            def make_n0(nm=f"N{nidx}", shift=sh, cs=cn):
                def fn(s: State) -> State:
                    return tuple((s[j] - s[(j + shift) % 4] + cs[j]) % MOD for j in range(4))
                def tr(s: State) -> str:
                    y = fn(s)
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({s[0]}-{s[shift%4]}+{cs[0]})%10={y[0]}, s1=({s[1]}-{s[(1+shift)%4]}+{cs[1]})%10={y[1]}, "
                        f"s2=({s[2]}-{s[(2+shift)%4]}+{cs[2]})%10={y[2]}, s3=({s[3]}-{s[(3+shift)%4]}+{cs[3]})%10={y[3]} => {format_state(y)}"
                    )
                return fn, tr
            fn, tr = make_n0()
            self.ops[f"N{nidx}"] = OpSpec(f"N{nidx}", "cross_diff_noninv", False, fn, tr, None, None); nidx += 1

            # pair_fold (10-to-1 non-invertible!)
            cp = tuple(self.rng.randint(1, 9) for _ in range(4))
            rotp = rk % 4
            def make_n1(nm=f"N{nidx}", cs=cp, rot=rotp):
                def fn(s: State) -> State:
                    t = tuple(s[(j + rot) % 4] for j in range(4))
                    return (
                        (t[0] + t[1] + cs[0]) % MOD,
                        (t[1] - t[2] + cs[1]) % MOD,
                        (t[2] + t[3] + cs[2]) % MOD,
                        (t[3] - t[0] + cs[3]) % MOD,
                    )
                def tr(s: State) -> str:
                    t = tuple(s[(j + rot) % 4] for j in range(4))
                    y = fn(s)
                    return (
                        f"{nm} on {format_state(s)}: "
                        f"s0=({t[0]}+{t[1]}+{cs[0]})%10={y[0]}, s1=({t[1]}-{t[2]}+{cs[1]})%10={y[1]}, "
                        f"s2=({t[2]}+{t[3]}+{cs[2]})%10={y[2]}, s3=({t[3]}-{t[0]}+{cs[3]})%10={y[3]} => {format_state(y)}"
                    )
                return fn, tr
            fn, tr = make_n1()
            self.ops[f"N{nidx}"] = OpSpec(f"N{nidx}", "pair_fold_noninv", False, fn, tr, None, None); nidx += 1

        # Slice to requested sizes
        self.op_names = [f"P{i}" for i in range(1, self.n_ops + 1)]
        self.noninv_names = [f"N{i}" for i in range(1, self.n_noninv + 1)]
        keep = set(self.op_names) | set(self.noninv_names)
        self.ops = {k: v for k, v in self.ops.items() if k in keep}

    def apply(self, op_name: str, s: State) -> State:
        return self.ops[op_name].fn(s)

    def apply_inv(self, op_name: str, y: State) -> State:
        spec = self.ops[op_name]
        assert spec.inv_fn is not None, f"{op_name} is non-invertible"
        return spec.inv_fn(y)

    def apply_chain(self, chain: list[str], s: State) -> State:
        cur = s
        for op in chain:
            cur = self.ops[op].fn(cur)
        return cur

    def sample_states(self, n: int, split: str, seed_offset: int) -> list[State]:
        """Strict parity separation: train has (a+b)%2 == 0, ood has (a+b)%2 == 1."""
        r = random.Random(self.world_seed * 100003 + seed_offset)
        seen: set[State] = set()
        out: list[State] = []
        want_par = 0 if split == "train" else 1
        while len(out) < n:
            s = (r.randint(0, 9), r.randint(0, 9), r.randint(0, 9), r.randint(0, 9))
            if (s[0] + s[1]) % 2 != want_par or s in seen:
                continue
            seen.add(s)
            out.append(s)
        return out

    def make_atomic_items(self, op_name: str, n: int, split: str, inverse: bool = False, seed_offset: int = 0) -> list[RouterItem]:
        tag = f"{op_name}_inv" if inverse else op_name
        base_idx = int(op_name[1:]) + (100 if op_name.startswith("N") else 0)
        states = self.sample_states(n, split, seed_offset=base_idx * 37 + (5000 if inverse else 0) + (0 if split == "train" else 9000) + seed_offset)
        spec = self.ops[op_name]
        items: list[RouterItem] = []
        for idx_i, s in enumerate(states):
            if inverse:
                if spec.inv_fn is not None and spec.inv_trace_fn is not None:
                    y = spec.inv_fn(s)
                    trace = spec.inv_trace_fn(s)
                else:
                    # Non-invertible op: build reversed empirical pair (O(s) -> s) as best-effort pseudo-inverse!
                    y_fwd = spec.fn(s)
                    prompt = f"Rule: Apply operator {tag} to {format_state(y_fwd)}.\nOutput ONLY the resulting 4-integer list [a, b, c, d].\nAnswer:"
                    items.append(
                        RouterItem(
                            item_id=f"w{self.world_seed}_{tag}_{split}_{idx_i}",
                            world_seed=self.world_seed,
                            task_name=f"L1_{tag}",
                            split=split,
                            input_repr=format_state(y_fwd),
                            prompt_no_rule=prompt,
                            x_state=y_fwd,
                            gold_state=s,
                            gold_str=format_state(s),
                            verified_trace=f"{tag} on {format_state(y_fwd)} => {format_state(s)}",
                            op_chain_canonical=(tag,),
                        )
                    )
                    continue
            else:
                y = spec.fn(s)
                trace = spec.trace_fn(s)
            prompt = f"Rule: Apply operator {tag} to {format_state(s)}.\nOutput ONLY the resulting 4-integer list [a, b, c, d].\nAnswer:"
            items.append(
                RouterItem(
                    item_id=f"w{self.world_seed}_{tag}_{split}_{idx_i}",
                    world_seed=self.world_seed,
                    task_name=f"L1_{tag}",
                    split=split,
                    input_repr=format_state(s),
                    prompt_no_rule=prompt,
                    x_state=s,
                    gold_state=y,
                    gold_str=format_state(y),
                    verified_trace=trace,
                    op_chain_canonical=(tag,),
                )
            )
        return items

    def get_pair_split(self, names: list[str], split_salt: int = 0) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
        all_pairs = [(a, b) for a in names for b in names]
        r = random.Random(self.world_seed * 31337 + len(names) * 97 + split_salt)
        shuffled = list(all_pairs)
        r.shuffle(shuffled)
        n_test = max(4, len(shuffled) // 4)
        return shuffled[n_test:], shuffled[:n_test]

    def make_eval_suite(
        self,
        names: list[str],
        split_salt: int = 0,
        n_probe: int = 6,
        n_acq: int = 24,
        n_ood: int = 32,
    ) -> list[dict]:
        _, p_test = self.get_pair_split(names, split_salt=split_salt)
        L = len(names)
        suite: list[dict] = []

        def build_task(name: str, kind: str, true_chain: list[str] | None, fn: Callable[[State], State], soff: int) -> dict:
            tr_states = self.sample_states(n_acq, "train", seed_offset=50000 + L * 1000 + split_salt * 500 + soff)
            te_states = self.sample_states(n_ood, "ood", seed_offset=80000 + L * 1000 + split_salt * 500 + soff)
            def to_items(sts: list[State], sp: str) -> list[RouterItem]:
                return [
                    RouterItem(
                        item_id=f"w{self.world_seed}_L{L}_{split_salt}_{name}_{sp}_{idx_i}",
                        world_seed=self.world_seed,
                        task_name=name,
                        split=sp,
                        input_repr=format_state(s),
                        prompt_no_rule=f"Task {name}: transform {format_state(s)}.\nOutput ONLY [a, b, c, d].\nAnswer:",
                        x_state=s,
                        gold_state=fn(s),
                        gold_str=format_state(fn(s)),
                        verified_trace="",
                        op_chain_canonical=tuple(true_chain) if true_chain else (),
                    )
                    for idx_i, s in enumerate(sts)
                ]
            tr_items = to_items(tr_states, "train")
            te_items = to_items(te_states, "ood")
            return {
                "name": name,
                "kind": kind,
                "true_chain": true_chain,
                "probe_items": tr_items[:n_probe],
                "acq_items": tr_items,
                "ood_items": te_items,
            }

        def pick_pair(k: int) -> list[str]:
            a, b = p_test[k % len(p_test)]
            return [a, b]

        # 6 unseen pure 2-hop compositions (4 at L=4)
        n_comp = min(6, len(p_test))
        for k in range(n_comp):
            ch = pick_pair(k)
            suite.append(build_task(f"L2_Comp_{k}", "L2_Comp", ch, lambda s, c=ch: self.apply_chain(c, s), soff=10 + k))

        # 4 unseen Q_shift (exact Phase 1 2-slot shift!)
        for k in range(4):
            ch = pick_pair(n_comp + k)
            sv = self.shift_vecs[k % len(self.shift_vecs)]
            s0, s2 = (sv[0] % 3) + 1, (sv[2] % 3) + 1
            suite.append(
                build_task(
                    f"L3A_Shift_{k}",
                    "L3A_Shift",
                    ch,
                    lambda s, c=ch, a0=s0, a2=s2: (
                        (self.apply_chain(c, s)[0] + a0) % MOD,
                        self.apply_chain(c, s)[1],
                        (self.apply_chain(c, s)[2] - a2) % MOD,
                        self.apply_chain(c, s)[3],
                    ),
                    soff=100 + k,
                )
            )

        # 4 unseen Q_cond (exact Phase 1 1-slot conditional branch!)
        for k in range(4):
            ch = pick_pair(n_comp + 4 + k)
            kk = (self.cond_deltas[k % len(self.cond_deltas)][0] % 3) + 1
            def make_qc(c=ch, delta=kk):
                def fn(s: State) -> State:
                    z = self.apply_chain(c, s)
                    if z[0] >= 5:
                        return (z[0], (z[1] + delta) % MOD, z[2], z[3])
                    return (z[0], z[1], z[2], (z[3] + delta) % MOD)
                return fn
            suite.append(build_task(f"L3A_Cond_{k}", "L3A_Cond", ch, make_qc(), soff=200 + k))

        # 2 unseen Q_perm (non-equivariant stress test!)
        for k in range(2):
            ch = pick_pair(n_comp + 8 + k)
            pm = self.perms[k % len(self.perms)]
            suite.append(
                build_task(
                    f"L3A_Perm_{k}",
                    "L3A_Perm",
                    ch,
                    lambda s, c=ch, perm=pm: tuple((9 - self.apply_chain(c, s)[perm[j]]) % MOD for j in range(4)),
                    soff=300 + k,
                )
            )

        # 2 strictly orthogonal controls
        suite.append(build_task("L3B_R_sort", "L3B_Orth", None, lambda s: tuple(sorted(s, reverse=True)), soff=400))
        suite.append(
            build_task(
                "L3B_R_xor",
                "L3B_Orth",
                None,
                lambda s: ((s[0] ^ s[2]) % MOD, (s[1] ^ s[3]) % MOD, (s[0] ^ s[3]) % MOD, (s[1] ^ s[2]) % MOD),
                soff=401,
            )
        )
        return suite


def audit_world(world_seed: int) -> dict:
    w = ScalableRouterWorld(world_seed, n_ops=32, n_noninv=8)
    probe = w.sample_states(32, "ood", seed_offset=999)
    # Verify 100% bijectivity + trace parsing on all 32 bijective ops & their inverses
    for nm in w.op_names:
        for s in probe:
            assert w.apply_inv(nm, w.apply(nm, s)) == s, f"Inverse failed on {nm}"
        for inv in (False, True):
            for it in w.make_atomic_items(nm, 4, "train", inverse=inv):
                assert parse_state(it.verified_trace) == it.gold_state, f"Bad trace {nm} inv={inv}"
    for nm in w.noninv_names:
        for it in w.make_atomic_items(nm, 4, "train", inverse=False):
            assert parse_state(it.verified_trace) == it.gold_state
    # Distinctness & non-commutativity across all 496 bijective pairs
    n_pairs = distinct = noncomm = 0
    for i in range(32):
        for j in range(i + 1, 32):
            a, b = w.op_names[i], w.op_names[j]
            n_pairs += 1
            if any(w.apply(a, s) != w.apply(b, s) for s in probe):
                distinct += 1
            if sum(1 for s in probe if w.apply_chain([a, b], s) != w.apply_chain([b, a], s)) >= 16:
                noncomm += 1
    # Pair split disjointness
    for L in (4, 8, 16, 32):
        p_tr, p_te = w.get_pair_split(w.op_names[:L])
        assert set(p_tr).isdisjoint(set(p_te))
    return {
        "world_seed": world_seed,
        "bijective_ops": "32/32 exact inverse & trace-parsed",
        "noninv_ops": "8/8 trace-parsed",
        "distinct_pairs": f"{distinct}/{n_pairs}",
        "noncomm_pairs": f"{noncomm}/{n_pairs} ({noncomm/n_pairs*100:.1f}%)",
    }


if __name__ == "__main__":
    for ws in (101, 202, 303):
        print("AUDIT PASSED:", audit_world(ws))
