from __future__ import annotations

import argparse
import json
from pathlib import Path

from minillm.config import load_lab_config
from minillm.tokenizer import ByteTokenizer


def _require_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("当前 Python 环境未安装 PyTorch。请先在项目目录运行：")
        print("  .\\setup_env.ps1")
        print("然后激活虚拟环境后再执行：")
        print("  .\\.venv\\Scripts\\python.exe -m minillm <command>")
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m minillm",
        description="MiniLLM-Lab：PyTorch 现代 Transformer + LoRA + KV-Cache + INT8 量化实验框架",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="configs/tiny_debug.yaml",
        help="YAML 配置文件路径（默认 configs/tiny_debug.yaml）",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("inspect", help="查看模型架构、参数量与 GQA KV-Cache 显存节省估算")

    p_pre = sub.add_parser("pretrain", help="运行自回归语言模型预训练")
    p_pre.add_argument("--text", default=None, help="可选：自定义纯文本语料文件路径")

    p_lora = sub.add_parser("finetune-lora", help="冻结基座并运行纯 PyTorch LoRA 指令微调")
    p_lora.add_argument("--ckpt", default=None, help="可选：基座权重 checkpoint 路径")

    p_gen = sub.add_parser("generate", help="使用 KV-Cache 生成文本")
    p_gen.add_argument("--prompt", default="什么是 RMSNorm？", help="输入提示词")
    p_gen.add_argument("--ckpt", default=None, help="可选：模型权重路径")
    p_gen.add_argument("--max-new-tokens", type=int, default=64)
    p_gen.add_argument("--no-cache", action="store_true", help="关闭 KV-Cache（用于对比）")

    p_bm = sub.add_parser("benchmark", help="运行 KV-Cache / INT8 量化 / LoRA 基准压测并生成 Markdown 报告")
    p_bm.add_argument("--gen-tokens", type=int, default=64)

    args = parser.parse_args(argv)
    cfg = load_lab_config(args.config)
    _require_torch()

    import torch
    from minillm.data.dataset import (
        PretrainDataset,
        SFTDataset,
        default_pretrain_corpus,
        default_sft_samples,
    )
    from minillm.engine.benchmark import run_benchmarks
    from minillm.engine.generator import generate
    from minillm.engine.trainer import Trainer
    from minillm.model.transformer import MiniLLM
    from minillm.peft.lora import inject_lora, save_lora_adapter

    tokenizer = ByteTokenizer()

    if args.cmd == "inspect":
        model = MiniLLM(cfg.model)
        info = {
            "device_cuda_available": torch.cuda.is_available(),
            "params": model.count_parameters(),
            "head_dim": cfg.model.head_dim,
            "swiglu_hidden_dim": cfg.model.resolved_hidden_dim,
            "kv_cache_bf16_b1": model.estimate_kv_cache_bytes(1, cfg.model.max_seq_len),
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "pretrain":
        text = Path(args.text).read_text(encoding="utf-8") if args.text else default_pretrain_corpus()
        ids = tokenizer.encode(text)
        ds = PretrainDataset(ids, seq_len=min(128, cfg.model.max_seq_len))
        model = MiniLLM(cfg.model)
        trainer = Trainer(model, cfg.train)
        res = trainer.train(ds)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "finetune-lora":
        model = MiniLLM(cfg.model)
        if args.ckpt:
            state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
            model.load_state_dict(state["model"])
        lora_stats = inject_lora(model, cfg.lora)
        print("LoRA 注入完成：", json.dumps(lora_stats, ensure_ascii=False))
        ds = SFTDataset(default_sft_samples(), tokenizer, max_seq_len=min(192, cfg.model.max_seq_len))
        trainer = Trainer(model, cfg.train)
        res = trainer.train(ds, save_checkpoint=False)
        adapter_path = save_lora_adapter(model, Path(cfg.train.save_dir) / "lora_adapter.pt")
        res["lora_adapter"] = str(adapter_path)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "generate":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MiniLLM(cfg.model).to(dev)
        if args.ckpt:
            state = torch.load(args.ckpt, map_location=dev, weights_only=True)
            model.load_state_dict(state["model"])
        text, stats = generate(
            model,
            tokenizer,
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            use_kv_cache=not args.no_cache,
        )
        print("生成结果：", text)
        print("统计信息：", json.dumps(stats, ensure_ascii=False))
        return 0

    if args.cmd == "benchmark":
        res, report_path = run_benchmarks(cfg, gen_tokens=args.gen_tokens)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"压测报告已保存：{report_path}")
        return 0

    return 0
