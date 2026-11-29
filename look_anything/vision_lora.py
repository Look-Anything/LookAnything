
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


_SKIP_NAME_PARTS = ("patch_embed", "patch_embedding", "patch_embedder")


class LoRALinear(nn.Module):

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.linear = linear
        for parameter in self.linear.parameters():
            parameter.requires_grad = False
        in_features = linear.in_features
        out_features = linear.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=linear.weight.dtype))
        self.lora_B = nn.Parameter(torch.empty(out_features, rank, dtype=linear.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        self.in_features = in_features
        self.out_features = out_features
        self.bias = linear.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.linear(x)
        lora = F.linear(x, self.lora_A)
        lora = F.linear(lora, self.lora_B) * self.scaling
        return base + lora.to(dtype=base.dtype)


def _should_skip(module_name: str) -> bool:
    lowered = module_name.lower()
    return any(part in lowered for part in _SKIP_NAME_PARTS)


def inject_vision_lora(visual: nn.Module, rank: int, alpha: float) -> int:
    replaced = 0
    for parent_name, parent in list(visual.named_modules()):
        if isinstance(parent, LoRALinear):
            continue
        for child_name, child in list(parent.named_children()):
            qualified = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, LoRALinear):
                continue
            if not isinstance(child, nn.Linear):
                continue
            if _should_skip(qualified):
                continue
            setattr(
                parent,
                child_name,
                LoRALinear(child, rank=rank, alpha=alpha).to(
                    device=child.weight.device, dtype=child.weight.dtype
                ),
            )
            replaced += 1
    return replaced


def vision_has_lora(visual: nn.Module) -> bool:
    return any(isinstance(module, LoRALinear) for module in visual.modules())


def collect_vision_lora_state(visual: nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, parameter in visual.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            state[name] = parameter.detach().cpu()
    return state


def load_vision_lora_state(visual: nn.Module, state: dict[str, torch.Tensor] | None) -> None:
    if not state:
        return
    current = {name: parameter for name, parameter in visual.named_parameters()
               if "lora_A" in name or "lora_B" in name}
    missing = [name for name in current if name not in state]
    unexpected = [name for name in state if name not in current]
    if missing or unexpected:
        raise RuntimeError(
            "vision LoRA state does not match injected modules "
            f"(missing={missing[:8]}, unexpected={unexpected[:8]})"
        )
    for name, parameter in current.items():
        parameter.data.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))


def unfreeze_vision_lora(visual: nn.Module) -> int:
    n = 0
    for name, parameter in visual.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            parameter.requires_grad = True
            n += 1
    return n


def remap_backbone_state_without_lora(
    state_dict: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    backbone: dict[str, torch.Tensor] = {}
    lora: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if "lora_A" in key or "lora_B" in key:
            lora[key] = value
            continue
        remapped = key.replace(".linear.weight", ".weight").replace(".linear.bias", ".bias")
        backbone[remapped] = value
    return backbone, lora


def lora_state_from_model_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    prefix = "backbone."
    visual_prefix = "backbone.model.visual."
    out: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if "lora_A" not in key and "lora_B" not in key:
            continue
        if key.startswith(visual_prefix):
            out[key[len(visual_prefix):]] = value
        elif key.startswith(prefix) and ".visual." in key:
            _, _, rest = key.partition(".visual.")
            out[rest] = value
    return out


def iter_lora_parameter_names(named_parameters: Iterable[tuple[str, nn.Parameter]]) -> Iterable[str]:
    for name, _ in named_parameters:
        if ".lora_" in name or name.endswith("lora_A") or name.endswith("lora_B"):
            yield name
