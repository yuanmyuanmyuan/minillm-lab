# MiniLLM-Lab 数学原理速查与后续优化路线图

## 一、核心模块数学原理（面试高频推导）

### 1. RMSNorm（均方根归一化）
去掉 LayerNorm 中的均值中心化，仅按均方根缩放：
$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
计算时在 `float32` 下求方差防 BF16/FP16 下溢，再转回原精度。

### 2. RoPE（旋转位置编码）
将相邻维度两两配对视为二维平面向量，在位置 $m$ 处施加旋转角 $m\theta_k$（$\theta_k = \text{base}^{-2k/d}$）：
$$\begin{pmatrix} x_{2k}' \\ x_{2k+1}' \end{pmatrix} = \begin{pmatrix} \cos m\theta_k & -\sin m\theta_k \\ \sin m\theta_k & \cos m\theta_k \end{pmatrix} \begin{pmatrix} x_{2k} \\ x_{2k+1} \end{pmatrix}$$
**关键性质**：位置 $m$ 的 Query 与位置 $n$ 的 Key 的内积满足 $\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$，只依赖**相对位置 $n-m$**。

### 3. GQA（Grouped-Query Attention）与 KV-Cache 显存公式
每层 KV-Cache 显存占用（以字节计）：
$$\text{Bytes}_{\text{KV}} = 2 \times L \times B \times T \times H_{\text{kv}} \times D_{\text{head}} \times \text{sizeof}(\text{dtype})$$
当 $H_q = 8, H_{\text{kv}} = 2$ 时，KV-Cache 显存直接节省 **75%**；开启 KV-Cache 后，自回归 Decode 每步仅计算 1 个新 token 的 Q/K/V，复杂度从 $O(T^2)$ 降至 $O(T)$。

### 4. SwiGLU 前馈层
$$\text{SwiGLU}(x) = W_2(\text{SiLU}(W_1 x) \odot W_3 x)$$
为了与传统 2 矩阵 FFN（$4d$）保持相近参数量，隐藏层维度取 $\frac{2}{3} \times 4d$ 并向上对齐到 64 的倍数。

### 5. LoRA（低秩自适应）与零开销合并
冻结基座权重 $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，仅训练低秩分解 $B \in \mathbb{R}^{d_{\text{out}} \times r}, A \in \mathbb{R}^{r \times d_{\text{in}}}$（$r \ll \min(d_{\text{in}}, d_{\text{out}})$）：
$$W = W_0 + \frac{\alpha}{r} B A$$
初始化时 $B=0$，保证第 0 步输出与原模型严格一致；训练结束后直接合并回 $W$，推理零额外延迟。

### 6. INT8 Per-Channel 对称权重量化
对输出通道 $i$ 计算缩放因子 $s_i = \frac{\max_j |W_{i,j}|}{127}$，量化为 $Q_{i,j} = \text{clip}(\text{round}(W_{i,j}/s_i), -127, 127) \in \text{int8}$，权重显存相比 FP32 压缩约 **4 倍**（相比 BF16 约 **2 倍**），前向按需反量化。

---

## 二、后续在 RTX 5070 Ti (16GB) 上的进阶优化路线图

1. **阶段一：真实中文语料 + BPE 分词器训练**
   - 接入 `tokenizers` / `sentencepiece` 训练 16K–32K BPE 词表，替代当前字节级分词器；
   - 在 `configs/rtx5070ti_small.yaml`（~45M 参数）上用公开中文语料跑完整预训练 + LoRA SFT，记录 Loss/PPL 曲线。
2. **阶段二：编译加速与算子级优化**
   - 对 `MiniLLM` 开启 `torch.compile(model, mode="reduce-overhead")`，在 RTX 5070 Ti 上对比编译前后的 Prefill / Decode 吞吐；
   - 使用 `torch.profiler` 定位热点算子，尝试用 **Triton** 手写 Fused RMSNorm 或 Fused RoPE kernel 并做数值与速度基准对比。
3. **阶段三：后训练对齐（DPO / GRPO）**
   - 在 `minillm/engine/` 新增 `dpo_trainer.py`（Direct Preference Optimization）或轻量 **GRPO**（面向数学/逻辑可验证奖励任务），直接发挥数理建模优势。
4. **阶段四：加载真实开源权重与量化对比**
   - 写一个权重映射脚本加载 `Qwen2.5-0.5B / Qwen3-0.6B` 真实权重到你的 `MiniLLM` 中，对比你手写的 INT8 量化、KV-Cache 与原生推理的速度与精度误差。
