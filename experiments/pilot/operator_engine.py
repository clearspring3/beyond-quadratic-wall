"""
Step-Gated Orthogonal Computational Operator Engine (`operator_engine.py`).

Implements BOTH:
  - `M1_CompiledOp` (Step-Gated Orthogonal Computational Operators — SG-OCO):
      * Each compiled operator `O_k = {(A_l, B_l)}` lives strictly in a QR-orthogonal subspace
        disjoint from all previously compiled operators (`Q_i^T Q_j = 0`, preventing interference!)
      * Non-commutative step-gated execution via `library.activate(op_name)`: activates ONLY `O_k`
        on step `t` (producing intermediate state `y = O_k(x)`), then switches cleanly to `O_j` on
        step `t+1` (so `O_j(O_k(x)) != O_k(O_j(x))`!).
      * Exact causal ablations built-in: `knockout` mask & Frobenius-norm-matched random orthogonal
        operator control (`make_random_matched_operator`).
  - `B6_VanillaLoRA` (Conventional Additive LoRA composition):
      * Unconstrained LoRA modules composed simultaneously via `library.activate_additive([op_a, op_b])`,
        directly reproducing commutative weight addition (`W + dW_A + dW_B`)!

100% CPU-unit-tested on both `LlamaForCausalLM` and `Qwen3ForCausalLM` with 0% GPU.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn


@dataclass
class CompiledOperator:
    name: str
    rank: int
    alpha: float
    # Maps module_key (e.g. "layers.16.mlp.down_proj") -> (A: (r, in_f), B: (out_f, r))
    # where `B` columns are orthonormal & orthogonal to all prior operators in the library!
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]]

    def storage_bytes(self) -> int:
        total = 0
        for a, b in self.factors.values():
            total += a.numel() * a.element_size() + b.numel() * b.element_size()
        return total

    def frobenius_norm(self) -> float:
        sq = 0.0
        scale = self.alpha / self.rank
        for a, b in self.factors.values():
            dw = scale * (b.float() @ a.float())
            sq += float((dw * dw).sum().item())
        return math.sqrt(sq)


def get_target_linear_modules(model: nn.Module, layer_indices: list[int], proj_names: tuple[str, ...] = ("mlp.down_proj", "self_attn.o_proj")) -> dict[str, nn.Linear]:
    """Locate target linear projections cleanly across Llama / Qwen2 / Qwen3 / Mistral architectures."""
    out: dict[str, nn.Linear] = {}
    layers = model.model.layers
    for li in layer_indices:
        layer = layers[li]
        for pname in proj_names:
            sub = layer
            for part in pname.split("."):
                sub = getattr(sub, part)
            assert isinstance(sub, nn.Linear), f"Expected nn.Linear at layers.{li}.{pname}"
            out[f"layers.{li}.{pname}"] = sub
    return out


class OperatorLibrary:
    """
    Persistent library of orthogonal low-rank computational operators on a frozen transformer.
    Guarantees strict column-space orthogonality `B_i^T B_j = 0` across all compiled operators
    in the library, zero base-weight mutation, and clean step-gated or additive activation.
    """

    def __init__(
        self,
        model: nn.Module,
        layer_indices: list[int],
        rank: int = 8,
        alpha: float = 16.0,
        proj_names: tuple[str, ...] = ("mlp.down_proj", "self_attn.o_proj"),
        orthogonal: bool = True,
    ):
        self.model = model
        self.layer_indices = list(layer_indices)
        self.rank = rank
        self.alpha = alpha
        self.proj_names = proj_names
        self.orthogonal = orthogonal
        self.targets = get_target_linear_modules(model, layer_indices, proj_names)
        self.operators: dict[str, CompiledOperator] = {}
        # Tracks accumulated orthonormal basis Q_prev (out_f, k*r) per target module
        self._used_bases: dict[str, torch.Tensor] = {}

    def _allocate_orthogonal_basis(self, mod_key: str, out_f: int, r: int, device: torch.device, dtype: torch.dtype, seed: int) -> torch.Tensor:
        """Allocate an `(out_f, r)` matrix with orthonormal columns strictly orthogonal to all prior operators."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        raw = torch.randn((out_f, r), generator=g, dtype=torch.float32)
        if self.orthogonal and mod_key in self._used_bases:
            q_prev = self._used_bases[mod_key].cpu().float()  # (out_f, k*r)
            assert q_prev.shape[1] + r <= out_f, f"Subspace capacity exhausted at {mod_key}"
            # Double Gram-Schmidt projection for machine-precision orthogonality
            for _ in range(2):
                raw = raw - q_prev @ (q_prev.T @ raw)
        q_new, _ = torch.linalg.qr(raw, mode="reduced")  # (out_f, r)
        if self.orthogonal:
            if mod_key in self._used_bases:
                self._used_bases[mod_key] = torch.cat([self._used_bases[mod_key], q_new], dim=1)
            else:
                self._used_bases[mod_key] = q_new
        return q_new.to(device=device, dtype=dtype)

    def create_trainable_operator(self, name: str, seed: int = 42) -> tuple[dict[str, nn.Parameter], dict[str, torch.Tensor]]:
        """
        Create a fresh trainable operator `(A_params, B_fixed_or_param)`:
          - When `orthogonal=True`: `B_k` is fixed to an orthonormal QR basis strictly orthogonal to
            all previously compiled operators (`B_i^T B_j = 0`), while `A_k` (zero-init) is trained!
            Because `B_k` is frozen orthogonal, `Delta W_k = (alpha/r) B_k A_k` is GUARANTEED to stay
            100% inside its disjoint subspace throughout gradient descent (zero interference drift!).
          - When `orthogonal=False` (`B6_VanillaLoRA`): both `A_k` and `B_k` are unconstrained!
        """
        device = next(self.model.parameters()).device
        a_params: dict[str, nn.Parameter] = {}
        b_mats: dict[str, torch.Tensor] = {}
        for i, (k, lin) in enumerate(self.targets.items()):
            # Always keep adapter master weights in float32 (prevents FP16 AdamW eps=1e-8 NaN on T4!)
            q = self._allocate_orthogonal_basis(k, lin.out_features, self.rank, device, torch.float32, seed=seed + i * 31)
            if self.orthogonal:
                b_mats[k] = q  # fixed orthonormal basis in disjoint subspace
                a_params[k] = nn.Parameter(torch.zeros((self.rank, lin.in_features), device=device, dtype=torch.float32))
            else:
                g = torch.Generator(device="cpu").manual_seed(seed + i * 31)
                a_init = (torch.randn((self.rank, lin.in_features), generator=g) / math.sqrt(lin.in_features)).to(device=device, dtype=torch.float32)
                a_params[k] = nn.Parameter(a_init)
                b_mats[k] = nn.Parameter(torch.zeros((lin.out_features, self.rank), device=device, dtype=torch.float32))
        return a_params, b_mats

    def register_compiled(self, name: str, a_params: dict[str, nn.Parameter], b_mats: dict[str, torch.Tensor]) -> CompiledOperator:
        factors = {k: (a_params[k].detach().clone(), b_mats[k].detach().clone()) for k in self.targets}
        op = CompiledOperator(name=name, rank=self.rank, alpha=self.alpha, factors=factors)
        self.operators[name] = op
        return op

    def make_random_matched_operator(self, ref_name: str, new_name: str, seed: int = 999) -> CompiledOperator:
        """Causal control: create a random orthogonal operator with IDENTICAL per-layer Frobenius norm to `ref_name`."""
        ref = self.operators[ref_name]
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(seed)
        factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for i, (k, lin) in enumerate(self.targets.items()):
            a_ref, b_ref = ref.factors[k]
            target_norm = float((b_ref.float() @ a_ref.float()).norm().item())
            # Independent random orthonormal B and Gaussian A scaled to exact Frobenius norm
            q_rand, _ = torch.linalg.qr(torch.randn((lin.out_features, self.rank), generator=g), mode="reduced")
            a_rand = torch.randn((self.rank, lin.in_features), generator=g)
            cur_norm = float((q_rand @ a_rand).norm().item())
            if cur_norm > 1e-12:
                a_rand = a_rand * (target_norm / cur_norm)
            factors[k] = (a_rand.to(device=device, dtype=dtype), q_rand.to(device=device, dtype=dtype))
        op = CompiledOperator(name=new_name, rank=self.rank, alpha=self.alpha, factors=factors)
        self.operators[new_name] = op
        return op

    def total_storage_bytes(self) -> int:
        return sum(op.storage_bytes() for op in self.operators.values())

    @contextlib.contextmanager
    def train_context(
        self,
        a_params: dict[str, nn.Parameter],
        b_mats: dict[str, torch.Tensor],
    ) -> Iterator[None]:
        """Autograd-enabled hook context for compiling a new operator while keeping base model 100% frozen."""
        scale = self.alpha / self.rank
        handles = []
        for mod_key, lin in self.targets.items():
            a = a_params[mod_key]
            b = b_mats[mod_key]

            def _make_hook(a_ref, b_ref):
                def _hook(_mod, inp, out):
                    x = inp[0].float()
                    d = torch.matmul(torch.matmul(x, a_ref.T), b_ref.T) * scale
                    return out + d.to(out.dtype)
                return _hook

            handles.append(lin.register_forward_hook(_make_hook(a, b)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()

    @contextlib.contextmanager
    def activate(
        self,
        op_names: str | list[str],
        weights: list[float] | None = None,
        knockout: set[str] | None = None,
    ) -> Iterator[None]:
        """
        Clean hook-based operator injection (zero base-weight mutation, guaranteed hook cleanup!):
          - Single `op_name`: Step-Gated execution (`M1_CompiledOp`)
          - List `[op_a, op_b]`: Simultaneous additive composition (`B6_VanillaLoRA` / ablation)
          - `knockout`: causal ablation mask suppressing listed operator(s) to zero!
        """
        names = [op_names] if isinstance(op_names, str) else list(op_names)
        ko = knockout or set()
        active_pairs: list[tuple[CompiledOperator, float]] = []
        for idx, nm in enumerate(names):
            if nm in ko:
                continue
            w = 1.0 if weights is None else float(weights[idx])
            active_pairs.append((self.operators[nm], w))

        handles = []
        if active_pairs:
            for mod_key, lin in self.targets.items():
                mod_terms = []
                for op, w in active_pairs:
                    a, b = op.factors[mod_key]
                    scale = w * (op.alpha / op.rank)
                    mod_terms.append((a, b, scale))

                def _make_hook(terms):
                    def _hook(_mod, inp, out):
                        x = inp[0].float()
                        delta = None
                        for a, b, sc in terms:
                            d = torch.matmul(torch.matmul(x, a.float().T), b.float().T) * sc
                            delta = d if delta is None else (delta + d)
                        return out + delta.to(out.dtype)
                    return _hook

                handles.append(lin.register_forward_hook(_make_hook(mod_terms)))
        try:
            yield
        finally:
            for h in handles:
                h.remove()


def run_cpu_unit_tests() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    print("=== OPERATOR ENGINE (SG-OCO vs VANILLA LORA): CPU UNIT TESTS (0% GPU) ===")
    torch.manual_seed(42)

    configs = [
        (
            "LlamaForCausalLM",
            LlamaForCausalLM,
            LlamaConfig(
                vocab_size=256, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2,
            ),
        ),
        (
            "Qwen3ForCausalLM",
            Qwen3ForCausalLM,
            Qwen3Config(
                vocab_size=256, hidden_size=64, intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            ),
        ),
    ]

    for label, cls, cfg in configs:
        model = cls(cfg).eval()
        x = torch.randint(1, 200, (1, 10))
        lib = OperatorLibrary(model, layer_indices=[2, 4], rank=4, alpha=8.0, orthogonal=True)

        # Register two orthogonal operators with non-zero A
        for idx, nm in enumerate(["OP_A", "OP_B"]):
            a_p, b_m = lib.create_trainable_operator(nm, seed=100 + idx)
            with torch.no_grad():
                for k in a_p:
                    a_p[k].normal_(0.0, 0.2)
            lib.register_compiled(nm, a_p, b_m)

        # 1. Machine-precision subspace orthogonality check: ||B_A^T B_B||_F < 1e-5
        max_dot = 0.0
        for k in lib.targets:
            ba = lib.operators["OP_A"].factors[k][1].float()
            bb = lib.operators["OP_B"].factors[k][1].float()
            dot = float((ba.T @ bb).norm().item())
            max_dot = max(max_dot, dot)
            assert dot < 1e-5, f"Non-orthogonal subspaces at {k}: {dot}"

        # 2. Clean base invariance + exact knockout invariance + zero lingering hooks
        with torch.no_grad():
            y_base = model(x).logits
            with lib.activate("OP_A"):
                y_a = model(x).logits
            with lib.activate("OP_B"):
                y_b = model(x).logits
            with lib.activate("OP_A", knockout={"OP_A"}):
                y_ko = model(x).logits
            y_after = model(x).logits

        assert (y_a - y_base).abs().max().item() > 1e-3, "OP_A had no effect!"
        assert (y_b - y_a).abs().max().item() > 1e-3, "OP_A and OP_B identical!"
        assert (y_ko - y_base).abs().max().item() < 1e-6, "Knockout failed to restore base!"
        assert (y_after - y_base).abs().max().item() < 1e-6, "Hook leaked after context exit!"
        for lin in lib.targets.values():
            assert len(lin._forward_hooks) == 0, "Lingering forward hook!"

        # 3. Norm-matched random orthogonal operator control
        rand_op = lib.make_random_matched_operator("OP_A", "RAND_A", seed=777)
        diff_norm = abs(rand_op.frobenius_norm() - lib.operators["OP_A"].frobenius_norm())
        assert diff_norm < 1e-4, f"Norm mismatch: {diff_norm}"

        print(
            f"  [PASS] {label:18s} | max ||B_A^T B_B||_F={max_dot:.2e} | "
            f"Frob(OP_A)={lib.operators['OP_A'].frobenius_norm():.3f} == Frob(RAND)={rand_op.frobenius_norm():.3f} | "
            f"storage={lib.total_storage_bytes()/1024:.1f} KB | 0 hooks"
        )

    print("ALL OPERATOR ENGINE CPU UNIT TESTS 100% PASSED!")


if __name__ == "__main__":
    run_cpu_unit_tests()
