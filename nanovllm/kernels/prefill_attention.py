"""M4：prefill attention，由 W5 的 Triton FlashAttention（02_cuda_and_kernels/w05_tensorcore_triton_fa/triton/flash_attn.py）
改成引擎要的接口：

| | W5 版本 | 这里 |
|---|---|---|
| 布局 | padded [B, H, N, D] | varlen：所有请求的 token 拼成 [T, H, D]，cu_seqlens 给每个请求的起止 |
| 头数 | q、k、v 头数相同 | GQA：H 个 query head 共用 H_kv 个 KV head，第 h 个用第 h // (H / H_kv) 个 |
| dtype | fp16 | fp16 / bf16（P 矩阵转成输入的 dtype 再走 Tensor Core） |
| 其余 | causal / bias / ALiBi / seqlens | 只留 causal（引擎只用到它），去掉 bias 等分支 |

只覆盖「没有 prefix 命中、没有切块」的 prefill：每个请求的 q 和 k 是同一段 token，cu_seqlens_q == cu_seqlens_k。
命中 prefix cache 或切块（q 只是后半段、k 要从 paged cache 里读）的情况仍走 flash-attn。

grid = (cdiv(max_seqlen, BLOCK_M), B, H)：一个 program 负责一个请求、一个 query head 的一个 query 块。比这个请求
短的那些 query 块直接 return（短请求和长请求混在一个 batch 里时，有一部分 program 是空的，开销只是一次 launch）。
沿 key 的循环和 W5 一样拆成两段（FA2 的做法）：对角线左下方的完整块不做 mask，对角线上的块和尾块才 mask。
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_n, offs_d, stride_kt, stride_vt,
           lo, hi, seqlen, qk_scale, BLOCK_N: tl.constexpr, MASKED: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        cols = start_n + offs_n
        k_ptrs = k_base + cols[None, :] * stride_kt + offs_d[:, None]   # [D, BLOCK_N]
        v_ptrs = v_base + cols[:, None] * stride_vt + offs_d[None, :]   # [BLOCK_N, D]
        if MASKED:
            k = tl.load(k_ptrs, mask=cols[None, :] < seqlen, other=0.0)
            v = tl.load(v_ptrs, mask=cols[:, None] < seqlen, other=0.0)
        else:
            k = tl.load(k_ptrs)
            v = tl.load(v_ptrs)
        s = tl.dot(q, k) * qk_scale
        if MASKED:
            valid = (cols[None, :] < seqlen) & (cols[None, :] <= offs_m[:, None])
            s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    return acc, l_i, m_i


@triton.jit
def _prefill_fwd(Q, K, V, O, CuSeqlens,
                 stride_qt, stride_qh, stride_kt, stride_kh, stride_vt, stride_vh, stride_ot, stride_oh,
                 GROUP, sm_scale,
                 HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)
    start = tl.load(CuSeqlens + b)
    seqlen = tl.load(CuSeqlens + b + 1) - start
    if pid_m * BLOCK_M >= seqlen:
        return
    kvh = h // GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)    # 请求内的行号
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    q_base = Q + start.to(tl.int64) * stride_qt + h * stride_qh
    q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :], mask=offs_m[:, None] < seqlen, other=0.0)

    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + start.to(tl.int64) * stride_kt + kvh * stride_kh
    v_base = V + start.to(tl.int64) * stride_vt + kvh * stride_vh
    hi = tl.minimum((pid_m + 1) * BLOCK_M, seqlen)                                  # causal：对角线右上方不算
    full_end = tl.minimum((seqlen // BLOCK_N) * BLOCK_N, (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N)
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_n, offs_d, stride_kt, stride_vt,
                           0, full_end, seqlen, qk_scale, BLOCK_N, False)
    acc, l_i, m_i = _inner(acc, l_i, m_i, q, k_base, v_base, offs_m, offs_n, offs_d, stride_kt, stride_vt,
                           full_end, hi, seqlen, qk_scale, BLOCK_N, True)

    acc = acc / l_i[:, None]
    o_base = O + start.to(tl.int64) * stride_ot + h * stride_oh
    tl.store(o_base + offs_m[:, None] * stride_ot + offs_d[None, :], acc.to(O.dtype.element_ty),
             mask=offs_m[:, None] < seqlen)


def prefill_attention(q, k, v, cu_seqlens, max_seqlen, sm_scale=None,
                      BLOCK_M=128, BLOCK_N=64, num_warps=8, num_stages=2):
    """q：[T, H, D]，k / v：[T, H_kv, D]（最后一维连续），cu_seqlens：[B+1] int32。返回 [T, H, D]。
    默认配置沿用 W5 在 4090 上 D=128 扫出来的最快一档（128×64、8 warp、2 stage）。"""
    T, H, D = q.shape
    Hk = k.shape[1]
    assert H % Hk == 0 and D in (64, 128) and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1
    sm_scale = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    o = torch.empty_like(q)
    B = cu_seqlens.numel() - 1
    grid = (triton.cdiv(max_seqlen, BLOCK_M), B, H)
    _prefill_fwd[grid](q, k, v, o, cu_seqlens,
                       q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                       o.stride(0), o.stride(1), H // Hk, sm_scale,
                       HEAD_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=num_warps, num_stages=num_stages)
    return o
