from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config import ModelConfig
from minillm.model.layers import apply_rope


class KVCache:
    """Per-layer Key/Value cache for O(T) autoregressive decoding."""

    def __init__(self, n_layers: int) -> None:
        self.k_cache: list[torch.Tensor | None] = [None] * n_layers
        self.v_cache: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        first = self.k_cache[0]
        return 0 if first is None else int(first.shape[1])

    def update(
        self, layer_idx: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # k, v: (B, T_new, n_kv_heads, head_dim)
        prev_k = self.k_cache[layer_idx]
        prev_v = self.v_cache[layer_idx]
        if prev_k is None or prev_v is None:
            new_k, new_v = k, v
        else:
            new_k = torch.cat([prev_k, k], dim=1)
            new_v = torch.cat([prev_v, v], dim=1)
        self.k_cache[layer_idx] = new_k
        self.v_cache[layer_idx] = new_v
        return new_k, new_v

    def memory_bytes(self) -> int:
        total = 0
        for t in self.k_cache + self.v_cache:
            if t is not None:
                total += t.numel() * t.element_size()
        return total


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads (B, T, n_kv_heads, D) -> (B, T, n_kv_heads * n_rep, D)."""
    if n_rep == 1:
        return x
    bsz, seqlen, n_kv_heads, head_dim = x.shape
    return (
        x[:, :, :, None, :]
        .expand(bsz, seqlen, n_kv_heads, n_rep, head_dim)
        .reshape(bsz, seqlen, n_kv_heads * n_rep, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) with RoPE and optional KV-Cache."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({cfg.n_heads}) must be divisible by n_kv_heads ({cfg.n_kv_heads})"
            )
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape

        q = self.wq(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.wk(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)

        # Transpose to (B, H, T, D) for SDPA
        q_t = q.transpose(1, 2)
        k_t = k_exp.transpose(1, 2)
        v_t = v_exp.transpose(1, 2)

        total_kv_len = k_t.shape[2]
        if kv_cache is None and seqlen == total_kv_len:
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
        elif seqlen == 1:
            # Single-token decode step: attends to all cached KV tokens
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)
        else:
            # Chunked prefill with existing KV-Cache: explicit causal mask
            start_pos = total_kv_len - seqlen
            q_pos = torch.arange(start_pos, total_kv_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_kv_len, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos  # True = attend
            out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.n_heads * self.head_dim)
        return self.wo(out)
