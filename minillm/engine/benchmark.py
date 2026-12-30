from __future__ import annotations

import copy
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from minillm.config import LabConfig
from minillm.engine.generator import generate
from minillm.model.transformer import MiniLLM
from minillm.peft.lora import inject_lora
from minillm.quant.int8_linear import quantization_report, quantize_model_int8
from minillm.tokenizer import ByteTokenizer


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_benchmarks(
    cfg: LabConfig,
    device: torch.device | None = None,
    gen_tokens: int = 64,
    report_dir: str | Path = "reports",
) -> tuple[dict[str, Any], Path]:
    """Benchmark KV-Cache speedup, INT8 quantization fidelity/compression, and LoRA param savings."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = ByteTokenizer()
    model = MiniLLM(cfg.model).to(dev)
    model.eval()

    prompt = "Transformer 架构通过自注意力机制捕获长距离依赖。"
    # Warmup
    _, _ = generate(model, tokenizer, prompt, max_new_tokens=8, temperature=0.0, use_kv_cache=True)
    _sync(dev)

    # 1. No KV-Cache vs KV-Cache
    _sync(dev)
    t0 = time.perf_counter()
    _, stats_no_cache = generate(
        model, tokenizer, prompt, max_new_tokens=gen_tokens, temperature=0.0, use_kv_cache=False
    )
    _sync(dev)
    no_cache_ms = (time.perf_counter() - t0) * 1000.0

    _sync(dev)
    t1 = time.perf_counter()
    _, stats_kv = generate(
        model, tokenizer, prompt, max_new_tokens=gen_tokens, temperature=0.0, use_kv_cache=True
    )
    _sync(dev)
    kv_ms = (time.perf_counter() - t1) * 1000.0
    kv_speedup = round(no_cache_ms / max(1e-3, kv_ms), 2)

    # 2. INT8 Weight-Only Quantization
    sample_input = torch.randint(0, cfg.model.vocab_size, (2, 32), device=dev)
    q_model = quantize_model_int8(model).to(dev)
    q_rep = quantization_report(model, q_model, sample_input)

    # 3. LoRA Parameter Efficiency
    lora_model = copy.deepcopy(model)
    lora_stats = inject_lora(lora_model, cfg.lora)

    # 4. GQA KV-Cache Theoretical Savings
    gqa_stats = model.estimate_kv_cache_bytes(batch_size=1, seq_len=cfg.model.max_seq_len)

    device_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    results = {
        "device": device_name,
        "params": model.count_parameters(),
        "kv_cache": {
            "no_cache_total_ms": round(no_cache_ms, 2),
            "kv_cache_total_ms": round(kv_ms, 2),
            "speedup": kv_speedup,
            "no_cache_tok_s": stats_no_cache["decode_tok_per_s"],
            "kv_cache_tok_s": stats_kv["decode_tok_per_s"],
        },
        "gqa_memory": gqa_stats,
        "quant_int8": q_rep,
        "lora": lora_stats,
    }

    out_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = out_dir / f"benchmark_{ts}.md"

    md = "\n".join(
        [
            f"# MiniLLM-Lab 基准压测报告（{ts}）",
            "",
            f"- 运行设备：**{device_name}**",
            f"- 模型参数量：**{results['params']['total']:,}**（dim={cfg.model.dim}, layers={cfg.model.n_layers}, heads={cfg.model.n_heads}, kv_heads={cfg.model.n_kv_heads}）",
            "",
            "## 1. KV-Cache 推理加速对比",
            "",
            "| 模式 | 生成 Token 数 | 总耗时 (ms) | Decode 吞吐 (tok/s) | 加速比 |",
            "|---|---:|---:|---:|---:|",
            f"| 无 KV-Cache | {gen_tokens} | {results['kv_cache']['no_cache_total_ms']} | {results['kv_cache']['no_cache_tok_s']} | 1.00x |",
            f"| 开启 KV-Cache | {gen_tokens} | {results['kv_cache']['kv_cache_total_ms']} | {results['kv_cache']['kv_cache_tok_s']} | **{kv_speedup}x** |",
            "",
            "## 2. GQA vs MHA 显存对比（BF16, batch=1, max_seq_len）",
            "",
            f"- 标准 MHA KV-Cache：{gqa_stats['mha_mb']} MB",
            f"- GQA KV-Cache：{gqa_stats['gqa_mb']} MB（节省 **{gqa_stats['saving_ratio'] * 100:.1f}%**）",
            "",
            "## 3. INT8 Per-Channel Weight-Only 量化",
            "",
            f"- FP 权重体积：{q_rep['fp_size_mb']} MB → INT8 体积：**{q_rep['int8_size_mb']} MB**（压缩 **{q_rep['compression_ratio']}x**）",
            f"- Logits 余弦相似度：**{q_rep['cosine_similarity']}**，最大绝对误差：`{q_rep['max_abs_err']}`",
            "",
            "## 4. LoRA 参数效率",
            "",
            f"- 注入层数：{lora_stats['replaced_layers']}，可训练参数：**{lora_stats['trainable_params']:,} / {lora_stats['total_params']:,} ({lora_stats['trainable_pct']}%)**",
            "",
        ]
    )
    report_path.write_text(md, encoding="utf-8")
    return results, report_path
