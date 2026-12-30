from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8WeightOnlyLinear(nn.Module):
    """Per-output-channel symmetric INT8 weight-only quantization layer.

    Stores weights as int8 + per-channel fp16/fp32 scale (~4x smaller than fp32),
    dequantizing on the fly during forward.
    """

    def __init__(self, qweight: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("qweight", qweight)  # (out_features, in_features), int8
        self.register_buffer("scale", scale)      # (out_features, 1), float32/float16
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear) -> "Int8WeightOnlyLinear":
        w = linear.weight.detach().float()
        max_abs = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        qweight = torch.round(w / scale).clamp(-127, 127).to(torch.int8)
        return cls(qweight=qweight, scale=scale.to(linear.weight.dtype), bias=linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def quantize_model_int8(
    model: nn.Module,
    skip_names: tuple[str, ...] = ("lm_head",),
    inplace: bool = False,
) -> nn.Module:
    """Replace nn.Linear layers (except skip_names) with Int8WeightOnlyLinear."""
    target = model if inplace else copy.deepcopy(model)
    skip_set = set(skip_names)

    def _convert(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and name not in skip_set:
                setattr(module, name, Int8WeightOnlyLinear.from_linear(child))
            else:
                _convert(child)

    _convert(target)
    return target


def _module_weight_bytes(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.numel() * p.element_size()
    for b in model.buffers():
        total += b.numel() * b.element_size()
    return total


@torch.no_grad()
def quantization_report(
    fp_model: nn.Module,
    q_model: nn.Module,
    sample_input: torch.Tensor,
) -> dict[str, Any]:
    fp_model.eval()
    q_model.eval()
    fp_logits, _ = fp_model(sample_input)
    q_logits, _ = q_model(sample_input)

    diff = (fp_logits.float() - q_logits.float()).abs()
    cos_sim = F.cosine_similarity(
        fp_logits.float().reshape(-1),
        q_logits.float().reshape(-1),
        dim=0,
    ).item()

    fp_mb = _module_weight_bytes(fp_model) / (1024 * 1024)
    q_mb = _module_weight_bytes(q_model) / (1024 * 1024)
    return {
        "fp_size_mb": round(fp_mb, 3),
        "int8_size_mb": round(q_mb, 3),
        "compression_ratio": round(fp_mb / q_mb, 2) if q_mb > 0 else 0.0,
        "max_abs_err": round(float(diff.max().item()), 6),
        "mean_abs_err": round(float(diff.mean().item()), 6),
        "cosine_similarity": round(float(cos_sim), 6),
    }
