from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 261
    dim: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    hidden_dim: int | None = None
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        return self.dim // self.n_heads

    @property
    def resolved_hidden_dim(self) -> int:
        if self.hidden_dim is not None:
            return self.hidden_dim
        # Llama/Qwen SwiGLU standard: round(2/3 * 4 * dim) aligned to multiple of 64
        raw = int(2 * (4 * self.dim) / 3)
        return ((raw + 63) // 64) * 64


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 40
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dtype: str = "bfloat16"  # float32 | bfloat16 | float16
    log_interval: int = 10
    save_dir: str = "checkpoints/default"


@dataclass
class LoRAConfig:
    r: int = 8
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["wq", "wk", "wv", "wo"])


@dataclass
class LabConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)


def load_lab_config(path: str | Path) -> LabConfig:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    m = raw.get("model", {}) or {}
    t = raw.get("train", {}) or {}
    l = raw.get("lora", {}) or {}

    return LabConfig(
        model=ModelConfig(**m),
        train=TrainConfig(**t),
        lora=LoRAConfig(**l),
    )
