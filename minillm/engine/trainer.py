from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from minillm.config import TrainConfig


def _resolve_amp_dtype(dtype_name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda":
        return None
    if dtype_name == "bfloat16" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return None


class Trainer:
    """Modern PyTorch training loop: BF16/FP16 AMP, grad accumulation, cosine+warmup LR, grad clip."""

    def __init__(
        self,
        model: torch.nn.Module,
        train_cfg: TrainConfig,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.cfg = train_cfg
        self.amp_dtype = _resolve_amp_dtype(train_cfg.dtype, self.device)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(self.amp_dtype == torch.float16)
        )

    def _lr_for_step(self, step: int) -> float:
        if step < self.cfg.warmup_steps:
            return self.cfg.lr * (step + 1) / max(1, self.cfg.warmup_steps)
        if step >= self.cfg.max_steps:
            return self.cfg.min_lr
        progress = (step - self.cfg.warmup_steps) / max(1, self.cfg.max_steps - self.cfg.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.cfg.min_lr + cosine * (self.cfg.lr - self.cfg.min_lr)

    def train(self, dataset: Dataset, save_checkpoint: bool = True) -> dict[str, Any]:
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            drop_last=False,
        )
        data_iter = iter(loader)
        self.model.train()

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        history: list[dict[str, float]] = []
        t0 = time.perf_counter()
        total_tokens = 0

        for step in range(1, self.cfg.max_steps + 1):
            lr = self._lr_for_step(step - 1)
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for _ in range(self.cfg.grad_accum_steps):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    x, y = next(data_iter)

                x = x.to(self.device)
                y = y.to(self.device)
                total_tokens += int(x.numel())

                if self.amp_dtype is not None:
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                        _, loss = self.model(x, labels=y)
                else:
                    _, loss = self.model(x, labels=y)

                scaled_loss = loss / self.cfg.grad_accum_steps
                self.scaler.scale(scaled_loss).backward()
                accum_loss += float(loss.detach().item()) / self.cfg.grad_accum_steps

            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.cfg.grad_clip,
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            ppl = math.exp(min(20.0, accum_loss))
            if step == 1 or step % self.cfg.log_interval == 0 or step == self.cfg.max_steps:
                elapsed = max(1e-6, time.perf_counter() - t0)
                tok_s = total_tokens / elapsed
                entry = {"step": float(step), "loss": round(accum_loss, 4), "ppl": round(ppl, 2), "lr": lr}
                history.append(entry)
                print(
                    f"[step {step:04d}/{self.cfg.max_steps}] "
                    f"loss={accum_loss:.4f} ppl={ppl:.2f} lr={lr:.2e} tok/s={tok_s:.0f}"
                )

        peak_vram_mb = 0.0
        if self.device.type == "cuda":
            peak_vram_mb = round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 2)

        ckpt_path = ""
        if save_checkpoint:
            out_dir = Path(self.cfg.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_file = out_dir / "model_last.pt"
            torch.save({"model": self.model.state_dict(), "step": self.cfg.max_steps}, str(ckpt_file))
            ckpt_path = str(ckpt_file)

        return {
            "steps": self.cfg.max_steps,
            "initial_loss": history[0]["loss"] if history else 0.0,
            "final_loss": history[-1]["loss"] if history else 0.0,
            "peak_vram_mb": peak_vram_mb,
            "checkpoint": ckpt_path,
            "history": history,
        }
