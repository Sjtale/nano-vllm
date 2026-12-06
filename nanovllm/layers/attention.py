import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context
from nanovllm.kernels import kernel_enabled
from nanovllm.kernels.prefill_attention import prefill_attention
from nanovllm.kernels.paged_decode import paged_decode


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    k_scale_inv,
    v_scale_inv,
    D: tl.constexpr,
    QUANT: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    if QUANT:    # M5：FP8 KV，x / scale 后截到 e4m3 的范围（±448）再转换（round-to-nearest-even）
        key = tl.clamp(key.to(tl.float32) * k_scale_inv, -448.0, 448.0)
        value = tl.clamp(value.to(tl.float32) * v_scale_inv, -448.0, 448.0)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key.to(k_cache_ptr.dtype.element_ty))
    tl.store(v_cache_ptr + cache_offsets, value.to(v_cache_ptr.dtype.element_ty))


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor,
                  k_scale: float = 1.0, v_scale: float = 1.0):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    quant = k_cache.dtype == torch.float8_e4m3fn
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping,
                               1.0 / k_scale, 1.0 / v_scale, D, quant)


def dequant_blocks(k_cache, v_cache, block_tables, k_scale, v_scale, dtype):
    """M5：FP8 KV 时 prefix 命中 / 切块的 prefill 仍走 flash-attn（它不认 fp8），先把这个 batch 用到的块反量化成
    一个临时的 bf16 cache，block table 重映射到临时 cache 里的编号。只在 prefill 用（torch.unique 有 host 同步）"""
    uniq, inv = torch.unique(block_tables.long().clamp(min=0), return_inverse=True)
    kc = (k_cache[uniq].float() * k_scale).to(dtype)
    vc = (v_cache[uniq].float() * v_scale).to(dtype)
    return kc, vc, inv.view(block_tables.shape).to(torch.int32)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])
        self.layer_id = -1
        self.kv_hook = None    # M3 逐层传输：这一层的 KV 写进 cache 之后通知 KVTransfer 发出去
        self.triton_prefill = kernel_enabled("prefill")
        self.triton_decode = kernel_enabled("decode")
        self.k_scale = self.v_scale = 1.0    # M5：FP8 KV 的 per-tensor scale（ModelRunner.calibrate_kv_scales 设置）
        self.calib = False
        self.k_amax = self.v_amax = 0.0

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if self.calib:
            self.k_amax = max(self.k_amax, k.abs().max().item())
            self.v_amax = max(self.v_amax, v.abs().max().item())
        fp8 = k_cache.dtype == torch.float8_e4m3fn
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping, self.k_scale, self.v_scale)
            if self.kv_hook is not None and context.is_prefill:
                self.kv_hook(self.layer_id)
        if context.is_prefill and self.triton_prefill and context.block_tables is None:
            # M4：没有 prefix 命中 / 切块时 q、k 是同一段 token，走自己的 varlen kernel；否则仍用 flash-attn
            o = prefill_attention(q, k, v, context.cu_seqlens_q, context.max_seqlen_q, self.scale)
        elif not context.is_prefill and (self.triton_decode or fp8):    # flash-attn 2 不支持 fp8 KV，fp8 时一定走自己的
            o = paged_decode(q, k_cache, v_cache, context.block_tables, context.context_lens, self.scale,
                             k_scale=self.k_scale, v_scale=self.v_scale)
        elif context.is_prefill:
            block_tables = context.block_tables
            if block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
                if fp8:
                    k, v, block_tables = dequant_blocks(k_cache, v_cache, block_tables, self.k_scale, self.v_scale, q.dtype)
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
