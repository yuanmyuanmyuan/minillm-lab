from __future__ import annotations

import torch
from torch.utils.data import Dataset

from minillm.tokenizer import ByteTokenizer


class PretrainDataset(Dataset):
    """Next-token prediction dataset over a contiguous token ID stream."""

    def __init__(self, token_ids: list[int], seq_len: int) -> None:
        if len(token_ids) <= seq_len:
            # Repeat short debug corpus so at least a few windows exist
            repeats = (seq_len * 4) // max(1, len(token_ids)) + 2
            token_ids = token_ids * repeats
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return max(1, (len(self.data) - 1) // self.seq_len)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        x = self.data[start : start + self.seq_len]
        y = self.data[start + 1 : start + 1 + self.seq_len]
        return x, y


class SFTDataset(Dataset):
    """Instruction fine-tuning dataset with -100 label masking on prompt tokens."""

    def __init__(
        self,
        samples: list[dict[str, str]],
        tokenizer: ByteTokenizer,
        max_seq_len: int,
    ) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.samples[idx]
        prompt_ids = (
            [self.tokenizer.BOS_ID, self.tokenizer.USER_ID]
            + self.tokenizer.encode(item["instruction"])
            + [self.tokenizer.ASSISTANT_ID]
        )
        answer_ids = self.tokenizer.encode(item["output"]) + [self.tokenizer.EOS_ID]

        full_ids = (prompt_ids + answer_ids)[: self.max_seq_len + 1]
        prompt_len = min(len(prompt_ids), len(full_ids))

        x = full_ids[:-1]
        y = full_ids[1:]

        # Mask prompt tokens with -100 so loss is computed ONLY on assistant output tokens
        masked_y = [
            -100 if (i + 1) < prompt_len else tok
            for i, tok in enumerate(y)
        ]

        pad_len = self.max_seq_len - len(x)
        if pad_len > 0:
            x = x + [self.tokenizer.PAD_ID] * pad_len
            masked_y = masked_y + [-100] * pad_len

        return torch.tensor(x, dtype=torch.long), torch.tensor(masked_y, dtype=torch.long)


def default_pretrain_corpus() -> str:
    return (
        "Transformer 架构通过自注意力机制捕获长距离依赖。"
        "现代大语言模型普遍采用 RMSNorm、RoPE 旋转位置编码、GQA 分组查询注意力与 SwiGLU 前馈网络。"
        "KV-Cache 将自回归解码复杂度从 O(T^2) 降低至 O(T)，显著提升推理吞吐。"
        "LoRA 通过冻结基座权重并训练低秩矩阵 A 与 B，实现参数高效微调与零开销权重合并。\n"
    ) * 40


def default_sft_samples() -> list[dict[str, str]]:
    base = [
        {
            "instruction": "什么是 RMSNorm？",
            "output": "RMSNorm 去掉了 LayerNorm 中的均值中心化，仅按均方根缩放特征，计算更高效且训练稳定。",
        },
        {
            "instruction": "为什么现代 LLM 使用 GQA？",
            "output": "GQA 让多个 Query 头共享同一组 Key/Value 头，大幅降低 KV-Cache 显存占用同时保持模型质量。",
        },
        {
            "instruction": "LoRA 的核心思想是什么？",
            "output": "冻结预训练权重 W，引入低秩增量 delta_W = B @ A * (alpha / r)，推理前可合并回 W 实现零额外延迟。",
        },
        {
            "instruction": "KV-Cache 如何加速生成？",
            "output": "缓存历史 token 的 Key 和 Value 矩阵，解码新 token 时只需计算当前步的 Q/K/V 并与历史拼接。",
        },
    ]
    return base * 8
