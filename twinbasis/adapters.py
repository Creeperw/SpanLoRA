"""TwinBasis-LoRA with PAS routing based on each token's branch activations."""

import math
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn


def pas_logits(
    logits: Tensor,
    activations: Sequence[Tensor],
    pas_lambda: float,
    pas_eps: float = 1e-6,
) -> Tensor:
    """Adjust logits using the pre-dropout activations of the four A factors.

    The first entry is the independent branch. Energy is normalized by each
    branch's own rank. Gradients from routing only pass through the router.
    """
    if pas_lambda == 0:
        return logits
    with torch.no_grad():
        energy = torch.stack(
            [h.float().square().sum(dim=-1) / h.shape[-1] for h in activations],
            dim=-1,
        )
        normalized = (energy + pas_eps) / (energy.mean(dim=-1, keepdim=True) + pas_eps)
        correction = pas_lambda * normalized.log()
    return logits + correction


class TwinBasisLinear(nn.Module):
    """Adapt one projection with two output bases and four input factors.

    Branch 0 (common_A, common_B) has its own output basis. Branches 1-3
    learn separate private_A factors and share private_B. Every input can
    use all four branches.
    """

    def __init__(self, base: nn.Linear, spec: dict, target: str):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError("TwinBasis requires an unquantized nn.Linear")
        self.common_rank = spec["common_rank_by_target"][target]
        self.private_rank = spec["private_rank"]
        if any(type(r) is not int or r <= 0 for r in (self.common_rank, self.private_rank)):
            raise ValueError("Both branch ranks must be positive integers")
        alpha = float(spec["alpha"])
        self.pas_lambda = float(spec["pas_lambda"])
        self.pas_eps = float(spec.get("pas_eps", 1e-6))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not math.isfinite(self.pas_lambda) or self.pas_lambda < 0:
            raise ValueError("pas_lambda must be finite and nonnegative")
        if not math.isfinite(self.pas_eps) or self.pas_eps <= 0:
            raise ValueError("pas_eps must be finite and positive")

        self.common_scale = alpha / self.common_rank
        self.private_scale = alpha / self.private_rank
        self.dropout = nn.Dropout(float(spec["dropout"]))
        self.base = base.requires_grad_(False)
        options = {"device": base.weight.device, "dtype": torch.float32, "bias": False}
        self.common_A = nn.Linear(base.in_features, self.common_rank, **options)
        self.common_B = nn.Linear(self.common_rank, base.out_features, **options)
        self.private_A = nn.ModuleList(
            nn.Linear(base.in_features, self.private_rank, **options) for _ in range(3)
        )
        self.private_B = nn.Linear(self.private_rank, base.out_features, **options)
        self.lora_route = nn.Linear(base.in_features, 4, **options)

        # Preserve the initialization order used by the reference training runs.
        nn.init.kaiming_uniform_(self.lora_route.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.common_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.common_B.weight)
        for a in self.private_A:
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.private_B.weight)
        self.train(base.training)

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        output = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            logits = self.lora_route(x)
            if self.pas_lambda:
                with torch.no_grad():
                    activations = [self.common_A(x), *(a(x) for a in self.private_A)]
                logits = pas_logits(logits, activations, self.pas_lambda, self.pas_eps)
            weights = logits.softmax(dim=-1)

            # Keep separate dropout draws and the original FP32 accumulation order.
            common = self.common_B(self.common_A(self.dropout(x))) * self.common_scale
            private_mass = weights[..., 1:].sum(dim=-1, keepdim=True)
            private_mix = weights[..., 1:] / private_mass.clamp_min(1e-8)
            private = None
            for i, a in enumerate(self.private_A):
                weight = private_mass * private_mix[..., i : i + 1]
                term = weight * self.private_B(a(self.dropout(x))) * self.private_scale
                private = term if private is None else private + term
            delta = weights[..., :1] * common + private
            return (output.float() + delta).to(output.dtype)


def inject_adapters(model: nn.Module, spec: dict) -> list[str]:
    """Freeze the backbone and wrap every matching linear layer in place."""
    targets = set(spec["target_modules"])
    candidates = [
        (name, layer) for name, layer in model.named_modules() if name.rsplit(".", 1)[-1] in targets
    ]
    missing = targets - {name.rsplit(".", 1)[-1] for name, _ in candidates}
    if not targets or missing:
        raise ValueError(f"Expected nonempty, present target modules. Missing: {missing}")
    if any(not isinstance(layer, nn.Linear) for _, layer in candidates):
        raise TypeError("All targets must be unwrapped nn.Linear modules")
    if targets - set(spec["common_rank_by_target"]):
        raise ValueError("Missing independent rank for a target module")
    model.requires_grad_(False)
    for name, layer in candidates:
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, TwinBasisLinear(layer, spec, leaf))
    return [name for name, _ in candidates]


def _adapter_parameters(model: nn.Module) -> dict[str, nn.Parameter]:
    params = {}
    for prefix, layer in model.named_modules():
        if isinstance(layer, TwinBasisLinear):
            for name, parameter in layer.named_parameters():
                if not name.startswith("base."):
                    params[f"{prefix}.{name}" if prefix else name] = parameter
    if not params:
        raise ValueError("No TwinBasis layers found")
    return params


def adapter_state(model: nn.Module) -> dict[str, Tensor]:
    """Return only adapter parameters, even if the model is frozen for inference."""
    return {name: p.detach().cpu().contiguous() for name, p in _adapter_parameters(model).items()}


def save_adapter(model: nn.Module, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    save_file(adapter_state(model), str(directory / "adapter.safetensors"))


@torch.no_grad()
def load_adapter(model: nn.Module, directory: str | Path) -> None:
    """Validate the entire checkpoint before changing any parameters."""
    state = load_file(str(Path(directory) / "adapter.safetensors"), device="cpu")
    params = _adapter_parameters(model)
    if state.keys() != params.keys():
        missing = params.keys() - state.keys()
        extra = state.keys() - params.keys()
        raise ValueError(f"Adapter keys mismatch: missing={missing}, extra={extra}")
    for name, value in state.items():
        if value.shape != params[name].shape:
            raise ValueError(f"Adapter shape mismatch: {name}")
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"Expected finite FP32 weights for {name}")
    for name, value in state.items():
        params[name].copy_(value)


def parameter_report(model: nn.Module) -> dict[str, int]:
    return {
        "total": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "adapted_modules": sum(isinstance(m, TwinBasisLinear) for m in model.modules()),
    }
