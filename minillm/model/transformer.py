from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from minillm.config import ModelConfig
from minillm.model.attention import GroupedQueryAttention, KVCache
from minillm.model.layers import RMSNorm, SwiGLU, precompute_rope_cache


class TransformerBlock(nn.Module):
    """Pre-Norm Transformer Block: RMSNorm + GQA + RMSNorm + SwiGLU."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.norm2 = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.resolved_hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, kv_cache=kv_cache)
        x = x + self.ffn(self.norm2(x))
        return x


class MiniLLM(nn.Module):
    """Modern Decoder-Only Causal LM (Llama / Qwen style)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_cache(cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seqlen = input_ids.shape
        end_pos = start_pos + seqlen
        if end_pos > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len {self.cfg.max_seq_len}")

        x = self.tok_emb(input_ids)
        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        for layer in self.layers:
            x = layer(x, cos, sin, kv_cache=kv_cache)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def estimate_kv_cache_bytes(
        self, batch_size: int, seq_len: int, bytes_per_elem: int = 2
    ) -> dict[str, float]:
        """Compare GQA KV-Cache memory vs standard MHA."""
        gqa_bytes = 2 * self.cfg.n_layers * batch_size * seq_len * self.cfg.n_kv_heads * self.cfg.head_dim * bytes_per_elem
        mha_bytes = 2 * self.cfg.n_layers * batch_size * seq_len * self.cfg.n_heads * self.cfg.head_dim * bytes_per_elem
        return {
            "gqa_mb": round(gqa_bytes / (1024 * 1024), 3),
            "mha_mb": round(mha_bytes / (1024 * 1024), 3),
            "saving_ratio": round(1.0 - (gqa_bytes / mha_bytes), 3) if mha_bytes else 0.0,
        }
