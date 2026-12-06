"""M4：Triton RMSNorm 和「残差加 + RMSNorm」融合。

对齐的是 nano-vllm 原来 @torch.compile 版本「实际算出来的」数值，不是它源码字面上的：
    源码：            y = bf16(x · rsqrt(mean(x²) + eps)) · w           （先舍入到 bf16 再乘 w）
    inductor 实际：   y = bf16(x · rsqrt(mean(x²) + eps) · w)           （全程 fp32，只在最后舍入一次）
inductor 默认 emulate_precision_casts=False，融合后会把中间的 .to(bf16) 去掉。照源码字面写（中间舍入一次）时，
和 compile 版有 26% 的元素差 1 个 bf16 ulp；改成只舍入一次后，不一致的元素 < 0.01%（剩下的来自平方和的归约顺序）。
    add_rms_norm：    s = fp32(x) + fp32(r)；r_out = bf16(s)；y = bf16(s · rsqrt(mean(s²) + eps) · w)
                      注意 norm 用的是 fp32 的 s，不是舍入后的 r_out

add_rms_norm 是原地的（同 vLLM 的 fused_add_rms_norm）：y 写回 x，r_out 写回 r。一层里 x 是 o_proj / down_proj
的输出，r 是上一层的残差，用完都不再需要，原地写省两次分配。

访存账（一行 hidden = 4096，bf16）：
    rms_norm：读 x、写 y，各 8 KB（w 在 L2 里，忽略）
    add_rms_norm：读 x、r，写 y、r_out，各 8 KB
不融合的话（eager）：add 读 2 写 1，norm 里 pow / mean / mul / to / mul 每步都要读写一遍。
inductor 也会把它们融合成一个 kernel，所以这里和 torch.compile 比，预期差别不大，主要看 launch 和 tile 选择。

一个 program 处理 ROWS 行 × BLOCK 列：
- hidden = 4096：ROWS = 1，一行 8 KB 一次读进寄存器
- head_dim = 128（Qwen3 的 q_norm / k_norm，对每个 head 单独做 norm）：一行只有 256 字节，一个 program 一行的话
  T × H 个 program 每个只干一点活，所以一个 program 处理 ROWS = 16 行
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(X, R, W, Y, n_rows, N, H,
                     sx_t, sx_h, sr_t, sr_h, sy_t, sy_h, eps,
                     HAS_RESIDUAL: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """行号 row = t · H + h，地址 = t · s_t + h · s_h。2D 输入时 H = 1。
    这样 q_norm / k_norm 能直接作用在 qkv 切出来的不连续视图上，不用先拷成连续的"""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    t, h = rows // H, rows % H
    mask = (rows[:, None] < n_rows) & (cols[None, :] < N)
    x_off = (t * sx_t + h * sx_h)[:, None] + cols[None, :]
    x = tl.load(X + x_off, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        r_off = (t * sr_t + h * sr_h)[:, None] + cols[None, :]
        r = tl.load(R + r_off, mask=mask, other=0.0).to(tl.float32)
        x = x + r
        tl.store(R + r_off, x.to(R.dtype.element_ty), mask=mask)
    var = tl.sum(x * x, axis=1) / N                     # 补的 0 不影响平方和，除以真实的 N
    rstd = tl.math.rsqrt(var + eps)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]                  # 全程 fp32，最后舍入一次（inductor 实际算的就是这个，见文件开头）
    tl.store(Y + (t * sy_t + h * sy_h)[:, None] + cols[None, :], y.to(Y.dtype.element_ty), mask=mask)


def _as3d(x):
    """[..., N] → (T, H, N) 的 stride 描述；只支持 2D [T, N] 和 3D [T, H, N]，最后一维连续"""
    assert x.stride(-1) == 1
    if x.dim() == 2:
        return x.shape[0], 1, x.stride(0), 0
    assert x.dim() == 3
    return x.shape[0], x.shape[1], x.stride(0), x.stride(1)


def _launch(x, r, w, y, eps):
    N = x.shape[-1]
    T, H, sx_t, sx_h = _as3d(x)
    _, _, sy_t, sy_h = _as3d(y)
    sr_t, sr_h = _as3d(r)[2:] if r is not None else (0, 0)
    n_rows = T * H
    BLOCK = triton.next_power_of_2(N)
    ROWS = max(1, min(16, 4096 // BLOCK))               # 一个 program 大约 4096 个元素
    num_warps = 8 if BLOCK >= 4096 else 4
    _rms_norm_kernel[(triton.cdiv(n_rows, ROWS),)](
        x, r if r is not None else x, w, y, n_rows, N, H,
        sx_t, sx_h, sr_t, sr_h, sy_t, sy_h, eps,
        HAS_RESIDUAL=r is not None, ROWS=ROWS, BLOCK=BLOCK, num_warps=num_warps)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """x：[T, N] 或 [T, H, N]（可以是不连续的视图），返回新的连续张量（同 nano 原实现）。"""
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _launch(x, None, w, y, eps)
    return y


def add_rms_norm(x: torch.Tensor, residual: torch.Tensor, w: torch.Tensor, eps: float):
    """原地：x ← norm(x + residual)，residual ← x + residual。返回 (x, residual)。"""
    _launch(x, residual, w, x, eps)
    return x, residual
