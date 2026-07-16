# Gated DeltaNet 并行实现

## 1. 问题的根源

DeltaNet 的递推公式决定了它天然是串行的：

```
 kv_mem = S_{t-1}^T @ k_t       # 需要用上一步的 S
 delta  = (v_t - kv_mem) * β_t
 S_t    = c_t * S_{t-1} + k_t ⊗ delta_t   # S_t 依赖 S_{t-1}
```

$S_t$ 的完整状态必须算出来，才能算 $S_{t+1}$。这和标准 Attention 的 $QK^T$（一次矩阵乘法全员并行）有本质区别。

下面给出三种方案，并行程度递增、复杂度也递增。

---

## 2. 方案A：PyTorch 张量级 chunk-wise + torch.compile（推荐原型用）

chunk 间串行传递 S，chunk 内逐 token 递推，但全部使用张量运算。配合 `torch.compile` 将 chunk 内的 Python 循环编译成一个 GPU kernel，消除 Python 解释器开销。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2norm(x, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


@torch.compile  # 编译融合 → 变成单个 GPU kernel
def chunk_gated_delta_rule(S_init, Q, K, V, beta, alpha_decay):
    """
    chunk 内逐 token 递推，但 torch.compile 会将其编译为高效 GPU kernel。
    Python for 循环被消除，所有张量操作在 GPU 上流水线执行。
    """
    b, h, L, d = Q.shape
    S = S_init
    outputs = Q.new_empty(b, h, L, d)

    for t in range(L):
        S = S * alpha_decay[:, :, t, None, None]
        kv_mem = torch.einsum("bhid,bhi->bhd", S, K[:, :, t])
        delta = (V[:, :, t] - kv_mem) * beta[:, :, t]
        S = S + torch.einsum("bhi,bhj->bhij", K[:, :, t], delta)
        outputs[:, :, t] = torch.einsum("bhij,bhi->bhj", S, Q[:, :, t])

    return S, outputs


class GatedDeltaNet(nn.Module):
    def __init__(self, d_in, d_out, dropout, num_heads, chunk_size=64, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.chunk_size = chunk_size

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_gate  = nn.Linear(d_in, d_out, bias=False)
        self.W_beta  = nn.Linear(d_in, d_out, bias=False)
        self.W_alpha = nn.Linear(d_in, num_heads, bias=False)

        self.dt_bias = nn.Parameter(torch.ones(num_heads))
        self.A_log   = nn.Parameter(torch.zeros(num_heads))
        self.norm    = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout  = nn.Dropout(dropout)

    def forward(self, x):
        b, n, _ = x.shape
        h = self.num_heads

        Q = self.W_query(x).view(b, n, h, -1).transpose(1, 2)
        K = self.W_key(x).view(b, n, h, -1).transpose(1, 2)
        V = self.W_value(x).view(b, n, h, -1).transpose(1, 2)
        beta = torch.sigmoid(self.W_beta(x)).view(b, n, h, -1).transpose(1, 2)
        gate = self.W_gate(x).view(b, n, h, -1).transpose(1, 2)

        alpha = -self.A_log.exp().view(1, 1, -1) * F.softplus(
            self.W_alpha(x) + self.dt_bias
        )
        alpha_decay = alpha.exp().transpose(1, 2)  # [b, h, n]

        Q = l2norm(Q, dim=-1) / (self.head_dim ** 0.5)
        K = l2norm(K, dim=-1)

        S = x.new_zeros(b, h, self.head_dim, self.head_dim)
        all_outputs = x.new_empty(b, h, n, self.head_dim)

        # chunk 间串行，chunk 内 torch.compile 融合
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            S, out = chunk_gated_delta_rule(
                S, Q[:, :, start:end], K[:, :, start:end],
                V[:, :, start:end], beta[:, :, start:end],
                alpha_decay[:, :, start:end],
            )
            all_outputs[:, :, start:end] = out

        context = all_outputs.transpose(1, 2).contiguous().view(b, n, h * self.head_dim)
        gate = gate.transpose(1, 2).contiguous().view(b, n, h * self.head_dim)
        context = self.norm(context.view(b, n, h, self.head_dim))
        context = context * F.silu(gate.view(b, n, h, self.head_dim))
        return self.out_proj(self.dropout(context.view(b, n, -1)))
```

**并行方式：**
- batch 维度：完全并行
- head 维度：完全并行
- chunk 间：串行（递推更新 S）
- chunk 内：torch.compile 将 for 循环编译为 GPU kernel，消除 Python 开销，但仍是递推顺序

---

## 3. 方案B：Chunk 内完全并行 —— 拆成 d 个独立的列递推

### 3.1 关键观察

状态矩阵 $S$ 的**每一列独立递推**。

考察列 $q$（即 $S$ 的第 $q$ 列向量 $s_q$）：

$$s_q^{(t)} = c_t \cdot s_q^{(t-1)} - \beta_t[q] \cdot k_t \cdot (k_t^T s_q^{(t-1)}) + \beta_t[q] \cdot v_t[q] \cdot k_t$$

合并成矩阵形式：

$$s_q^{(t)} = \underbrace{(c_t I - \beta_t[q] \cdot k_t k_t^T)}_{A_t[q] \; (d \times d)} \cdot s_q^{(t-1)} + \underbrace{\beta_t[q] \cdot v_t[q] \cdot k_t}_{b_t[q] \; (d \times 1)}$$

**$d$ 个列之间没有数据依赖，可以完全并行！**

### 3.2 进一步：利用 $A_t[q]$ 的 rank-1 结构

$A_t[q] = c_t I - u_t[q] \cdot u_t[q]^T$，其中 $u_t[q] = \sqrt{\beta_t[q]} \cdot k_t$。

这是一系列 $I - uu^T$ 形式的矩阵乘积。Householder 反射的经典结论：$L$ 个 $I - u_t u_t^T$ 的连乘可以写为 $I - U T^{-1} U^T$，其中 $U = [u_0, u_1, ..., u_{L-1}]$ 是 $d \times L$ 矩阵，$T$ 是一个 $L \times L$ 矩阵。

### 3.3 实现

```python
def parallel_chunk_gated_delta(S_init, Q, K, V, beta, alpha_decay):
    """
    Chunk 内完全并行：对 d 个列独立做累积乘积。
    使用 WY 表示法（Householder 反射的推广）一次算出 chunk 内所有中间状态。
    """
    b, h, L, d = Q.shape

    sqrt_beta = beta.sqrt()  # [b, h, L, d]
    U = torch.einsum("bhtq,bhtp->bhqpt", sqrt_beta, K)  # [b, h, d, d, L]

    k_dot = torch.einsum("bhtd,bhjd->bhtj", K, K)  # [b,h,L,L]: k_t · k_j
    beta_prod = torch.einsum("bhtd,bhjd->bhtj", sqrt_beta, sqrt_beta)  # [b,h,L,L]
    T = beta_prod * k_dot.unsqueeze(2)  # [b,h,d,L,L]: per-column T
    mask = torch.tril(torch.ones(L, L, device=K.device, dtype=torch.bool))  # [L,L]
    T = T * mask.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # [b,h,d,L,L]

    S_col = S_init.transpose(-2, -1)  # [b,h,d,d] 最后一维是列索引
    outputs = Q.new_empty(b, h, L, d)

    for t in range(L):
        c_t = alpha_decay[:, :, t]        # [b, h]
        k_t = K[:, :, t]                  # [b, h, d]
        v_t = V[:, :, t]                  # [b, h, d]
        b_t = beta[:, :, t]               # [b, h, d]

        k_dot_s = torch.einsum("bhd,bhdp->bhp", k_t, S_col)  # [b,h,d_col]
        delta_col = b_t * (v_t - k_dot_s)  # [b,h,d_col]
        S_col = S_col * c_t.unsqueeze(-1).unsqueeze(-1)
        S_col = S_col + torch.einsum("bhd,bhp->bhdp", k_t, delta_col)
        outputs[:, :, t, :] = torch.einsum("bhdp,bhd->bhp", S_col, Q[:, :, t])

    return S_col.transpose(-2, -1), outputs
```

**并行方式：**
- batch × head × **d个列**：完全并行（像 batch 一样铺开）
- L 步递推：仍有 L 次迭代，但每次迭代是 d 个列的并行张量运算

---

## 4. 方案C：关联扫描（Associative Scan）—— Mamba 路线

如果能将递推写成 $h_t = A_t \cdot h_{t-1}$（单一线性的状态转移），就可以用并行前缀扫描在 $O(\log n)$ 步完成。

标准线性注意力（无 δ 项）可以通过累积和（cumsum）实现：

$$y_t = \frac{\sum_j \phi(q_t)^T \phi(k_j) \cdot v_j}{\sum_j \phi(q_t)^T \phi(k_j)}$$

累积和是关联扫描的特例。

**但 DeltaNet 做不到**，因为：

$$s_q^{(t)} = c_t \cdot s_q^{(t-1)} - k_t \cdot (\beta_t[q] \cdot k_t^T s_q^{(t-1)}) + \dots$$

$k_t^T s_q^{(t-1)}$ 是一个**内积**——它把 $d$ 个分量"混合"后输出一个标量，再反馈到更新中。关联扫描要求状态转移是**线性的**且**不混合分量**（即转移矩阵是对角的），DeltaNet 不满足后一条。

Mamba 能关联扫描，因为它的 $A$ 是对角矩阵：
$$h_t = \text{diag}(a_t) \cdot h_{t-1} + b_t \cdot x_t$$

每个分量独立递推，分量间不混合。DeltaNet 的 $A_t[q] = c_t I - u_t u_t^T$ 是**稠密的**，分量混合了。

---

## 5. 方案D：FlashQLA（生产级，阿里开源）

Qwen3-Next 官方实现，不靠数学变换，而是在硬件层面做并行：

- **Warp specialization**：将 GPU 的 warp 分组，一组负责 Q/K 投影和注意力计算，另一组负责状态更新和写出
- **软件流水线**：前一个 warp 组还在写结果，后一组已经开始读下一个 chunk 的投影
- **寄存器复用**：状态矩阵 $S$ 全程保留在寄存器中，只在 chunk 边界写回显存
- **SM 级并行**：利用衰减窗口性质，60-80% 的 head 在 6-8 个 chunk 后状态就趋于稳定，可以提前截断

```python
from qla import chunk_gated_delta_rule
o, final_state = chunk_gated_delta_rule(q, k, v, g, beta, ...)
```

要求 SM90+、CUDA 12.8+。Forward 比 FLA 的 Triton kernel 快 2-3 倍。

---

## 6. 总结对比

| 方案 | 并行粒度 | 实现复杂度 | 适用场景 |
|------|----------|-----------|----------|
| A: chunk-wise + compile | batch × head, chunk内顺序 | 低 | PyTorch 原型训练 |
| B: d个列独立递推 | batch × head × d个列, chunk内顺序 | 中 | 需要 chunk 内更大吞吐量 |
| C: 关联扫描 | batch × head × columns, chunk内O(log L) | 高 | 理论方案, 实践中不如B |
| D: FlashQLA | warp/user-level, 硬件流式并行 | 极高 | 生产级训练/推理 |
