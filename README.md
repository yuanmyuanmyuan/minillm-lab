# MiniLLM-Lab：纯 PyTorch 现代 Transformer + LoRA + KV-Cache + INT8 量化实验框架

专为深入掌握现代大语言模型底层原理与工程优化而构建的轻量级 PyTorch 实验框架，面向 **NVIDIA RTX 5070 Ti (16GB)** 本地训练与压测：

- **现代 Decoder-Only 架构（Llama / Qwen 风格）**：从零纯 PyTorch 实现 `RMSNorm`、`RoPE`（实数旋转，兼容 BF16/`torch.compile`/ONNX）、`GQA` 分组查询注意力、`SwiGLU` 前馈网络。
- **KV-Cache 推理引擎**：支持 Prefill + O(T) Decode 缓存，单元测试严格验证数值等价性（`atol=1e-4`）。
- **纯 PyTorch 手写 LoRA**：不依赖黑盒 `peft`，完整实现 `LoRALinear` 零初始化、选择性注入、仅保存 Adapter 权重、以及推理前零开销权重合并（`merge_lora`）。
- **INT8 Per-Channel Weight-Only 量化**：手写逐通道对称量化层，自动统计显存压缩比、最大绝对误差与 Logits 余弦相似度。
- **现代训练与压测闭环**：BF16/FP16 AMP 混合精度、梯度累积、Linear Warmup + Cosine LR、梯度裁剪、SFT Prompt `-100` 掩码，以及一键输出 Markdown 基准压测报告。

---

## 一、环境安装（RTX 5070 Ti 独立虚拟环境）

在 PowerShell 中进入本项目目录并运行一键安装脚本（自动创建 `.venv` 并安装 CUDA 12.8 版 PyTorch，不污染系统 Python）：

```powershell
cd F:\workout\minillm-lab
.\setup_env.ps1
```

---

## 二、快速运行

安装完成后，使用虚拟环境中的 Python 运行各模块：

```powershell
# 1. 查看模型参数量与 GQA 相对 MHA 的 KV-Cache 显存节省
.\.venv\Scripts\python.exe -m minillm inspect

# 2. 几秒跑通迷你预训练（保存 checkpoint）
.\.venv\Scripts\python.exe -m minillm pretrain -c configs/tiny_debug.yaml

# 3. 冻结基座并运行纯 PyTorch LoRA 指令微调
.\.venv\Scripts\python.exe -m minillm finetune-lora -c configs/tiny_debug.yaml

# 4. 运行 KV-Cache / INT8 量化 / LoRA 压测，自动生成 Markdown 报告到 reports/
.\.venv\Scripts\python.exe -m minillm benchmark -c configs/rtx5070ti_small.yaml --gen-tokens 64

# 5. 运行全部单元测试（含 RoPE 不变性、KV-Cache 数值等价、LoRA 合并等价、训练收敛验证）
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 三、数学原理与后续优化路线图

详见 [docs/ARCHITECTURE_AND_ROADMAP.md](docs/ARCHITECTURE_AND_ROADMAP.md)。
