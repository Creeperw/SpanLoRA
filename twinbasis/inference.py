"""Packed QKV inference and reference operations used by the SuperNI runs."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .adapters import pas_logits

_registered = False


def register():
    """vLLM plugin entry point, also called by each spawned worker."""
    global _registered
    if _registered:
        return
    from vllm import ModelRegistry

    for name in (
        "SpanLoRAQwen2ForCausalLM",
        "SpanLoRALlamaForCausalLM",
        # Compatibility aliases for existing vLLM model configs.
        "TwinBasisQwen2ForCausalLM",
        "TwinBasisLlamaForCausalLM",
    ):
        ModelRegistry.register_model(name, f"twinbasis.vllm_model:{name}")
    _registered = True


class InferenceAdapter(nn.Module):
    """One FP32 update for a single projection of the packed attention layer."""

    def __init__(self, spec, tensors, prefix, device, expected_in, expected_out):
        super().__init__()
        self.in_features = expected_in
        self.out_features = expected_out
        target = prefix.rsplit(".", 1)[-1]
        if "basis_groups" in spec or "branch_ranks_by_target" in spec:
            self._init_grouped(spec, tensors, prefix, device, target, expected_in, expected_out)
            return
        self.common_rank = spec["common_rank_by_target"][target]
        self.private_rank = spec["private_rank"]
        if any(type(r) is not int or r <= 0 for r in (self.common_rank, self.private_rank)):
            raise ValueError("Both branch ranks must be positive integers")
        alpha = float(spec["alpha"])
        self.pas_lambda = float(spec["pas_lambda"])
        self.pas_eps = float(spec.get("pas_eps", 1e-6))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid adapter alpha")
        if not math.isfinite(self.pas_lambda) or self.pas_lambda < 0:
            raise ValueError("Invalid evaluation PAS coefficient")
        if not math.isfinite(self.pas_eps) or self.pas_eps <= 0:
            raise ValueError("Invalid PAS epsilon")
        self.common_scale = alpha / self.common_rank
        self.private_scale = alpha / self.private_rank
        self.used_keys = set()

        def get(suffix, rows, columns):
            key = f"{prefix}.{suffix}.weight"
            value = tensors[key]
            if tuple(value.shape) != (rows, columns):
                raise ValueError(f"Adapter shape mismatch for {key}")
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Expected finite FP32 weights for {key}")
            self.used_keys.add(key)
            return value.to(device=device)

        self.register_buffer("common_a", get("common_A", self.common_rank, expected_in))
        self.register_buffer("common_b", get("common_B", expected_out, self.common_rank))
        private = [get(f"private_A.{i}", self.private_rank, expected_in) for i in range(3)]
        self.register_buffer("private_a", torch.cat(private, dim=0))
        self.register_buffer("private_b", get("private_B", expected_out, self.private_rank))
        self.register_buffer("route", get("lora_route", 4, expected_in))

    def _init_grouped(self, spec, tensors, prefix, device, target, expected_in, expected_out):
        groups = spec["basis_groups"]
        ranks = spec["branch_ranks_by_target"][target]
        if len(groups) != 4 or len(ranks) != 4:
            raise ValueError("Grouped adapters require four branch groups and ranks")
        if any(len({ranks[i] for i, group in enumerate(groups) if group == g}) != 1 for g in set(groups)):
            raise ValueError("Branches sharing a basis must have the same rank")
        self.grouped = True
        self.branch_ranks = tuple(ranks)
        self.basis_groups = tuple(groups)
        alpha = float(spec["alpha"])
        self.scales = tuple(alpha / rank for rank in ranks)
        self.pas_lambda = float(spec["pas_lambda"])
        self.pas_eps = float(spec.get("pas_eps", 1e-6))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Invalid adapter alpha")
        if not math.isfinite(self.pas_lambda) or self.pas_lambda < 0:
            raise ValueError("Invalid evaluation PAS coefficient")
        if not math.isfinite(self.pas_eps) or self.pas_eps <= 0:
            raise ValueError("Invalid PAS epsilon")
        self.used_keys = set()

        def get(suffix, rows, columns):
            key = f"{prefix}.{suffix}.weight"
            value = tensors[key]
            if tuple(value.shape) != (rows, columns):
                raise ValueError(f"Adapter shape mismatch for {key}")
            if value.dtype != torch.float32 or not torch.isfinite(value).all():
                raise ValueError(f"Expected finite FP32 weights for {key}")
            self.used_keys.add(key)
            return value.to(device=device)

        for i, rank in enumerate(ranks):
            self.register_buffer(f"branch_a_{i}", get(f"branch_A.{i}", rank, expected_in))
        for group in range(max(groups) + 1):
            rank = next(rank for i, rank in enumerate(ranks) if groups[i] == group)
            self.register_buffer(
                f"basis_b_{group}", get(f"basis_B.{group}", expected_out, rank)
            )
        self.register_buffer("route", get("lora_route", 4, expected_in))

    def forward(self, x):
        if getattr(self, "grouped", False):
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = x.float()
                activations = [F.linear(x, getattr(self, f"branch_a_{i}")) for i in range(4)]
                logits = pas_logits(
                    F.linear(x, self.route), activations, self.pas_lambda, self.pas_eps
                )
                gates = logits.softmax(dim=-1)
                terms = []
                for i, activation in enumerate(activations):
                    value = F.linear(
                        activation, getattr(self, f"basis_b_{self.basis_groups[i]}")
                    )
                    terms.append(gates[..., i : i + 1] * value * self.scales[i])
                return torch.stack(terms, dim=-2).sum(dim=-2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            common_h = F.linear(x, self.common_a)
            private_h = F.linear(x, self.private_a).unflatten(-1, (3, self.private_rank))
            logits = pas_logits(
                F.linear(x, self.route),
                [common_h, *private_h.unbind(dim=-2)],
                self.pas_lambda,
                self.pas_eps,
            )
            gates = logits.softmax(dim=-1)
            common = F.linear(common_h, self.common_b) * self.common_scale
            # Keep the serving implementation's order of FP32 operations.
            mass = gates[..., 1:].sum(dim=-1, keepdim=True)
            mix = gates[..., 1:] / mass.clamp_min(1e-8)
            terms = [
                F.linear(private_h[..., i, :], self.private_b) * (mass * mix[..., i : i + 1])
                for i in range(3)
            ]
            private = torch.stack(terms, dim=-2).sum(dim=-2) * self.private_scale
            return gates[..., :1] * common + private


class AdaptedQKV(nn.Module):
    """Preserve the packed base projection and add separate Q, K and V updates."""

    def __init__(self, base, adapters, sizes):
        super().__init__()
        if len(adapters) != 3 or len(sizes) != 3:
            raise ValueError("Expected separate Q/K/V adapters")
        if any(adapter.out_features != size for adapter, size in zip(adapters, sizes)):
            raise ValueError("QKV adapter output shape mismatch")
        if len({adapter.in_features for adapter in adapters}) != 1:
            raise ValueError("QKV adapter input shape mismatch")
        self.base = base
        self.adapters = nn.ModuleList(adapters)
        self.sizes = sizes

    def forward(self, x):
        original, deferred_bias = self.base(x)
        if deferred_bias is not None:
            raise RuntimeError("Expected the packed projection to apply its own bias")
        parts = original.split(self.sizes, dim=-1)
        result = [
            (part.float() + adapter(x)).to(part.dtype)
            for part, adapter in zip(parts, self.adapters)
        ]
        return torch.cat(result, dim=-1), None


class ReferenceRMSNorm(nn.Module):
    """Round the residual addition and normalization at the same points as training."""

    def __init__(self, weight, epsilon):
        super().__init__()
        self.weight = weight
        self.epsilon = epsilon

    def forward(self, x, residual=None):
        if residual is not None:
            x = x + residual
        fp = x.float()
        normalized = fp * torch.rsqrt(fp.pow(2).mean(-1, keepdim=True) + self.epsilon)
        output = self.weight * normalized.to(x.dtype)
        return (output, x) if residual is not None else output


class ReferenceSiluAndMul(nn.Module):
    def forward(self, x):
        gate, up = x.chunk(2, dim=-1)
        return F.silu(gate) * up


class ReferenceRotary(nn.Module):
    def __init__(self, cos, sin, head_dim):
        super().__init__()
        self.head_dim = head_dim
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, positions, q, k):
        cos = self.cos[positions].unsqueeze(1)
        sin = self.sin[positions].unsqueeze(1)

        def rotate(x):
            heads = x.reshape(-1, x.shape[-1] // self.head_dim, self.head_dim)
            left, right = heads.chunk(2, dim=-1)
            half = torch.cat((-right, left), dim=-1)
            return (heads * cos + half * sin).reshape(x.shape)

        return rotate(q), rotate(k)
