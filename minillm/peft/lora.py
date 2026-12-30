from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from minillm.config import LoRAConfig


class LoRALinear(nn.Module):
    """Pure PyTorch Low-Rank Adaptation wrapper for nn.Linear:
    y = base(x) + (dropout(x) @ A^T @ B^T) * (alpha / r)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base_layer
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        self.lora_A = nn.Parameter(torch.empty((r, in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((out_features, r), device=device, dtype=dtype))
        # Kaiming init for A, zero init for B => delta_W = B @ A = 0 at step 0
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return base_out + lora_out * self.scaling

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """Fold LoRA delta weights into a plain nn.Linear with zero inference overhead."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def inject_lora(model: nn.Module, cfg: LoRAConfig) -> dict[str, Any]:
    """Freeze base model and inject LoRALinear into target linear layers."""
    for p in model.parameters():
        p.requires_grad = False

    targets = set(cfg.target_modules)
    replaced = 0

    def _replace(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(
                    module,
                    name,
                    LoRALinear(child, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout),
                )
                replaced += 1
            else:
                _replace(child)

    _replace(model)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "replaced_layers": replaced,
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round((trainable / total) * 100.0, 3) if total else 0.0,
    }


def merge_lora(model: nn.Module) -> int:
    """Replace all LoRALinear modules with merged plain nn.Linear layers."""
    merged_count = 0

    def _merge(module: nn.Module) -> None:
        nonlocal merged_count
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged_linear())
                merged_count += 1
            else:
                _merge(child)

    _merge(model)
    return merged_count


def save_lora_adapter(model: nn.Module, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    adapter_state = {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if "lora_A" in k or "lora_B" in k
    }
    torch.save(adapter_state, str(p))
    return p


def load_lora_adapter(model: nn.Module, path: str | Path) -> None:
    adapter_state = torch.load(str(path), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(adapter_state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected LoRA keys: {unexpected}")
    _ = missing
