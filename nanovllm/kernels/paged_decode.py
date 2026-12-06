"""M4 目标线：paged flash-decoding，由 W5 的 flash_decode.py（_decode_split_gqa + _decode_combine）改成引擎接口：

| | W5 版本 | 这里 |
|---|---|---|
| KV 布局 | 连续 [B, H_kv, L, D] | paged：k_cache [num_blocks, block_size, H_kv, D]，第 b 条序列第 j 个 token 在 |
|        |                    | block_tables[b, j // block_size] 这个物理块的第 j % block_size 行 |
| 切分 | host 上按 L 选 S、chunk | S 由 batch 大小定（同一个 bs 的 CUDA Graph 里不变）；每条序列的 chunk 在 kernel 里 |
|      |                       | 按它自己的 context_len 算：chunk = roundup(cdiv(L, S), BLOCK_N)，所以 graph 回放时 |
|      |                       | 长度变了也不用重新 capture |
| dtype | fp16 | fp16 / bf16 |
| 补齐的行 | 无 | graph 按档位补齐的那些行 context_len = 0：所有段都是空的，combine 里输出 0（不产生 NaN） |

tile 不跨物理块：chunk 是 BLOCK_N 的倍数，block_size（256）也是 BLOCK_N（64）的倍数，所以一个 tile 的 64 个 token
一定落在同一个物理块里，每个 tile 只查一次 block table（一个标量 load），之后就是普通的连续读。

GQA packing（同 W5）：一个 program 负责一个 KV head，把同组的 GROUP 个 query head 拼成 [BLOCK_H=16, D] 用 tl.dot，
KV 每组只读一次。Qwen3-8B：H=32、H_kv=8，GROUP=4，补到 16 行（3/4 的 MMA 是空算，但 decode 是访存瓶颈，不在乎）。
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_split(Q, KC, VC, BlockTables, ContextLens, Opart, Lse,
                 stride_qb, stride_qh,
                 stride_kblk, stride_kt, stride_kh,
                 stride_vblk, stride_vt, stride_vh,
                 stride_bt,
                 stride_ob, stride_oh, stride_os,
                 stride_lb, stride_lh,
                 HK, GROUP, S, sm_scale, k_scale, v_scale,
                 BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr):
    off_bk = tl.program_id(0)
    split = tl.program_id(1)
    b = off_bk // HK
    kvh = off_bk % HK

    L = tl.load(ContextLens + b)
    chunk = tl.cdiv(tl.cdiv(L, S), BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, L)

    offs_h = tl.arange(0, BLOCK_H)
    hmask = offs_h < GROUP
    heads = kvh * GROUP + offs_h
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    lse_ptrs = Lse + b * stride_lb + heads * stride_lh + split
    o_ptrs = Opart + b * stride_ob + heads[:, None] * stride_oh + split * stride_os + offs_d[None, :]
    if lo >= hi:                                          # 空段：权重为 0，combine 会跳过
        tl.store(lse_ptrs, tl.full([BLOCK_H], float("-inf"), tl.float32), mask=hmask)
        return

    q = tl.load(Q + b * stride_qb + heads[:, None] * stride_qh + offs_d[None, :], mask=hmask[:, None], other=0.0)
    LOG2E: tl.constexpr = 1.4426950408889634
    qk_scale = sm_scale * LOG2E * k_scale                 # M5：FP8 KV 的 K scale 乘进 qk_scale，循环里不用反量化成真实值
    m_i = tl.full([BLOCK_H], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)
    bt = BlockTables + b * stride_bt
    for start in range(lo, hi, BLOCK_N):
        phys = tl.load(bt + start // BLOCK_SIZE).to(tl.int64)
        rows = start % BLOCK_SIZE + offs_n
        mask = start + offs_n < hi
        k = tl.load(KC + phys * stride_kblk + kvh * stride_kh + rows[None, :] * stride_kt + offs_d[:, None],
                    mask=mask[None, :], other=0.0).to(q.dtype)   # [D, BLOCK_N]；fp8 → bf16 是精确的
        v = tl.load(VC + phys * stride_vblk + kvh * stride_vh + rows[:, None] * stride_vt + offs_d[None, :],
                    mask=mask[:, None], other=0.0).to(q.dtype)   # [BLOCK_N, D]
        s = tl.dot(q, k) * qk_scale
        s = tl.where(mask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    tl.store(o_ptrs, acc * (v_scale / l_i[:, None]), mask=hmask[:, None])
    tl.store(lse_ptrs, m_i + tl.log2(l_i), mask=hmask)


@triton.jit
def _paged_combine(Opart, Lse, Out,
                   stride_ob, stride_oh, stride_os, stride_lb, stride_lh, stride_outb, stride_outh,
                   H, S, HEAD_DIM: tl.constexpr, BLOCK_S: tl.constexpr):
    off_bh = tl.program_id(0)
    b = off_bh // H
    h = off_bh % H
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    smask = offs_s < S
    lse = tl.load(Lse + b * stride_lb + h * stride_lh + offs_s, mask=smask, other=float("-inf"))
    m = tl.max(lse, 0)
    valid = smask & (lse > float("-inf"))
    w = tl.where(valid, tl.exp2(lse - tl.where(m > float("-inf"), m, 0.0)), 0.0)
    o = tl.load(Opart + b * stride_ob + h * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :],
                mask=valid[:, None], other=0.0)           # 空段的 o 没写过，不能读
    den = tl.sum(w, 0)
    out = tl.sum(w[:, None] * o, axis=0) / tl.where(den > 0, den, 1.0)
    tl.store(Out + b * stride_outb + h * stride_outh + offs_d, out.to(Out.dtype.element_ty))


def num_splits_for(bs: int, num_kv_heads: int, max_splits: int = 16) -> int:
    """只依赖 batch 大小（CUDA Graph 每个档位一个固定值）：让 program 数 ≈ 4 × SM 数。
    短序列时多出来的段是空的，进 kernel 读一个 context_len 就退出，代价很小"""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    return max(1, min(max_splits, triton.cdiv(4 * sms, bs * num_kv_heads)))


def paged_decode(q, k_cache, v_cache, block_tables, context_lens, sm_scale=None, num_splits=None,
                 BLOCK_N=64, BLOCK_H=16, num_warps=4, num_stages=2, k_scale=1.0, v_scale=1.0):
    """q：[B, H, D]；k_cache / v_cache：[num_blocks, block_size, H_kv, D]；block_tables：[B, max_blocks] int32；
    context_lens：[B] int32（包含这一步刚写进去的 token）。返回 [B, H, D]，dtype 同 q。
    M5：cache 可以是 float8_e4m3fn，真实值 = 存储值 × k_scale / v_scale；读进来先转成 q 的 dtype（bf16 能精确表示所有 e4m3 值）"""
    B, H, D = q.shape
    _, block_size, Hk, _ = k_cache.shape
    G = H // Hk
    assert H % Hk == 0 and G <= BLOCK_H and block_size % BLOCK_N == 0 and q.stride(-1) == 1
    sm_scale = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    S = num_splits or num_splits_for(B, Hk)
    opart = torch.empty(B, H, S, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(B, H, S, dtype=torch.float32, device=q.device)
    out = torch.empty(B, H, D, dtype=q.dtype, device=q.device)
    _paged_split[(B * Hk, S)](q, k_cache, v_cache, block_tables, context_lens, opart, lse,
                              q.stride(0), q.stride(1),
                              k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                              v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                              block_tables.stride(0),
                              opart.stride(0), opart.stride(1), opart.stride(2),
                              lse.stride(0), lse.stride(1),
                              Hk, G, S, sm_scale, k_scale, v_scale,
                              BLOCK_SIZE=block_size, HEAD_DIM=D, BLOCK_N=BLOCK_N, BLOCK_H=BLOCK_H,
                              num_warps=num_warps, num_stages=num_stages)
    _paged_combine[(B * H,)](opart, lse, out,
                             opart.stride(0), opart.stride(1), opart.stride(2), lse.stride(0), lse.stride(1),
                             out.stride(0), out.stride(1), H, S,
                             HEAD_DIM=D, BLOCK_S=triton.next_power_of_2(S), num_warps=4)
    return out
