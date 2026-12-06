"""M4 单元正确性 + 单算子 benchmark：三个 Triton kernel 对照原实现（torch.compile RMSNorm / flash-attn）。
    CUDA_VISIBLE_DEVICES=2 python test_m4_kernels.py [--bench]
误差标准：bf16 输出和参考比 max |diff|；attention 额外和 fp32 的 torch 参考比，看是不是和 flash-attn 同一量级。"""
import argparse
import math

import torch
import torch.nn.functional as F
import triton
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

from nanovllm.kernels.rmsnorm import rms_norm, add_rms_norm
from nanovllm.kernels.prefill_attention import prefill_attention
from nanovllm.kernels.paged_decode import paged_decode

torch.manual_seed(0)
dev = "cuda"
bf = torch.bfloat16


# ---------------- RMSNorm ----------------
@torch.compile
def ref_rms(x, w, eps):
    o = x.float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)
    return o.to(x.dtype) * w


@torch.compile
def ref_add_rms(x, r, w, eps):
    s = x.float() + r.float()
    r2 = s.to(x.dtype)
    o = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return o.to(x.dtype) * w, r2


def test_rmsnorm():
    eps = 1e-6
    for T in (1, 7, 512, 4096):
        x = torch.randn(T, 4096, device=dev, dtype=bf)
        r = torch.randn_like(x)
        w = torch.randn(4096, device=dev, dtype=bf)
        y = rms_norm(x, w, eps)
        d1 = (y.float() - ref_rms(x, w, eps).float()).abs().max().item()
        ry, rr = ref_add_rms(x, r, w, eps)
        x2, r2 = x.clone(), r.clone()
        add_rms_norm(x2, r2, w, eps)
        d2 = (x2.float() - ry.float()).abs().max().item()
        d3 = (r2.float() - rr.float()).abs().max().item()
        # q_norm：qkv split 出来的不连续 3D 视图，head_dim = 128
        qkv = torch.randn(T, (32 + 16) * 128, device=dev, dtype=bf)
        q = qkv[:, :4096].view(T, 32, 128)
        wq = torch.randn(128, device=dev, dtype=bf)
        d4 = (rms_norm(q, wq, eps).float() - ref_rms(q.contiguous(), wq, eps).float()).abs().max().item()
        mism = (rms_norm(q, wq, eps) != ref_rms(q.contiguous(), wq, eps)).float().mean().item()
        print(f"rmsnorm T={T:5d}: norm {d1:.3g} | add_norm y {d2:.3g} r {d3:.3g} | q_norm(strided) {d4:.3g} (bitwise mismatch {mism:.2%})")
        assert max(d1, d2, d3, d4) < 0.07


# ---------------- prefill ----------------
def ref_attn_fp32(q, k, v, cu, scale):
    out = torch.empty_like(q, dtype=torch.float32)
    G = q.shape[1] // k.shape[1]
    for i in range(cu.numel() - 1):
        a, b = cu[i].item(), cu[i + 1].item()
        qi = q[a:b].float().transpose(0, 1)
        ki = k[a:b].float().repeat_interleave(G, 1).transpose(0, 1)
        vi = v[a:b].float().repeat_interleave(G, 1).transpose(0, 1)
        out[a:b] = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, scale=scale).transpose(0, 1)
    return out


def test_prefill():
    H, Hk, D = 32, 8, 128
    scale = 1 / math.sqrt(D)
    for lens in ([1], [17], [128], [300, 1, 64, 1000], [4096], [513, 2047, 7]):
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=dev)
        T = sum(lens)
        q = torch.randn(T, H, D, device=dev, dtype=bf)
        kv = torch.randn(T, 2 * Hk, D, device=dev, dtype=bf)
        k, v = kv[:, :Hk], kv[:, Hk:]              # 不连续视图（同引擎里 qkv split 后的 k / v）
        o = prefill_attention(q, k, v, cu, max(lens), scale)
        fa = flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), softmax_scale=scale, causal=True)
        ref = ref_attn_fp32(q, k, v, cu, scale)
        e_tri = (o.float() - ref).abs().max().item()
        e_fa = (fa.float() - ref).abs().max().item()
        e_x = (o.float() - fa.float()).abs().max().item()
        print(f"prefill lens={lens}: triton-ref {e_tri:.3g} | flash_attn-ref {e_fa:.3g} | triton-fa {e_x:.3g}")
        assert e_tri < 2 * e_fa + 1e-2


# ---------------- paged decode ----------------
def make_paged(lens, Hk, D, block_size=256, num_blocks=None):
    nb = [triton.cdiv(L, block_size) for L in lens]
    num_blocks = num_blocks or sum(nb) + 8
    kc = torch.randn(num_blocks, block_size, Hk, D, device=dev, dtype=bf)
    vc = torch.randn_like(kc)
    perm = torch.randperm(num_blocks, device=dev)[:sum(nb)].int()   # 物理块打乱，检验 block table 寻址
    bt = torch.zeros(len(lens), max(nb), dtype=torch.int32, device=dev)
    o = 0
    for i, n in enumerate(nb):
        bt[i, :n] = perm[o:o + n]
        o += n
    return kc, vc, bt, torch.tensor(lens, dtype=torch.int32, device=dev)


def test_decode():
    H, Hk, D = 32, 8, 128
    scale = 1 / math.sqrt(D)
    for lens in ([1], [255], [256], [257], [4096], [1, 300, 5000, 17, 2048], [0, 100], [8192] * 4):
        kc, vc, bt, cl = make_paged(lens, Hk, D)
        q = torch.randn(len(lens), H, D, device=dev, dtype=bf)
        o = paged_decode(q, kc, vc, bt, cl, scale)
        fa = flash_attn_with_kvcache(q.unsqueeze(1), kc, vc, cache_seqlens=cl, block_table=bt,
                                     softmax_scale=scale, causal=True).squeeze(1)
        # fp32 参考
        errs = []
        for i, L in enumerate(lens):
            if L == 0:
                assert o[i].abs().max().item() == 0 and not o[i].isnan().any()
                continue
            nb = triton.cdiv(L, 256)
            k = kc[bt[i, :nb].long()].reshape(-1, Hk, D)[:L].float().repeat_interleave(H // Hk, 1)
            v = vc[bt[i, :nb].long()].reshape(-1, Hk, D)[:L].float().repeat_interleave(H // Hk, 1)
            p = torch.softmax(torch.einsum("hd,lhd->hl", q[i].float(), k) * scale, -1)
            r = torch.einsum("hl,lhd->hd", p, v)
            errs.append(((o[i].float() - r).abs().max().item(), (fa[i].float() - r).abs().max().item()))
        e_tri = max(e[0] for e in errs)
        e_fa = max(e[1] for e in errs)
        print(f"decode lens={lens[:6]}: triton-ref {e_tri:.3g} | flash_attn-ref {e_fa:.3g}")
        assert e_tri < 2 * e_fa + 1e-2
    # CUDA Graph：capture 一次，换长度回放
    lens = [1000, 3000]
    kc, vc, bt, cl = make_paged([8192, 8192], Hk, D)
    q = torch.randn(2, H, D, device=dev, dtype=bf)
    cl.copy_(torch.tensor(lens, dtype=torch.int32))
    paged_decode(q, kc, vc, bt, cl, scale)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = paged_decode(q, kc, vc, bt, cl, scale)
    for lens in ([1000, 3000], [7000, 5], [8192, 256]):
        cl.copy_(torch.tensor(lens, dtype=torch.int32))
        g.replay()
        fa = flash_attn_with_kvcache(q.unsqueeze(1), kc, vc, cache_seqlens=cl, block_table=bt,
                                     softmax_scale=scale, causal=True).squeeze(1)
        print(f"decode graph replay lens={lens}: triton-fa {(out.float() - fa.float()).abs().max().item():.3g}")
        assert (out.float() - fa.float()).abs().max().item() < 2e-2


# ---------------- bench ----------------
def bench(fn, rep=200):
    return triton.testing.do_bench(fn, warmup=25, rep=rep)


def run_bench():
    print("\n== 单算子耗时（ms），do_bench 中位数 ==")
    eps = 1e-6
    w = torch.randn(4096, device=dev, dtype=bf)
    for T in (1, 64, 512, 8192):
        x = torch.randn(T, 4096, device=dev, dtype=bf)
        r = torch.randn_like(x)
        t_ref = bench(lambda: ref_add_rms(x, r, w, eps))
        t_tri = bench(lambda: add_rms_norm(x, r, w, eps))
        gb = 4 * x.numel() * 2 / 1e9
        print(f"add_rmsnorm T={T:5d}: compile {t_ref*1e3:7.1f} us | triton {t_tri*1e3:7.1f} us | "
              f"x{t_ref/t_tri:.2f} | triton {gb/(t_tri/1e3):.0f} GB/s")
    qkv = torch.randn(8192, 48 * 128, device=dev, dtype=bf)
    wq = torch.randn(128, device=dev, dtype=bf)
    for T in (64, 8192):
        q = qkv[:T, :4096].view(T, 32, 128)
        t_ref = bench(lambda: ref_rms(q, wq, eps))
        t_tri = bench(lambda: rms_norm(q, wq, eps))
        print(f"q_norm      T={T:5d}: compile {t_ref*1e3:7.1f} us | triton {t_tri*1e3:7.1f} us | x{t_ref/t_tri:.2f}")

    H, Hk, D = 32, 8, 128
    scale = 1 / math.sqrt(D)
    for lens in ([512] * 16, [2048] * 4, [8192], [4096] * 4, [256] * 64):
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=dev)
        T = sum(lens)
        q = torch.randn(T, H, D, device=dev, dtype=bf)
        kv = torch.randn(T, 2 * Hk, D, device=dev, dtype=bf)
        k, v = kv[:, :Hk], kv[:, Hk:]
        t_fa = bench(lambda: flash_attn_varlen_func(q, k, v, cu, cu, max(lens), max(lens), softmax_scale=scale, causal=True))
        t_tri = bench(lambda: prefill_attention(q, k, v, cu, max(lens), scale))
        flops = sum(2 * 2 * H * D * L * L / 2 for L in lens)
        print(f"prefill {len(lens)}x{lens[0]:5d}: flash_attn {t_fa*1e3:7.1f} us | triton {t_tri*1e3:7.1f} us | "
              f"x{t_fa/t_tri:.2f} | triton {flops/(t_tri/1e3)/1e12:.0f} TFLOPS")

    for B, L in ((1, 4096), (8, 1024), (32, 1024), (64, 512), (128, 1024), (256, 512), (32, 8192)):
        kc, vc, bt, cl = make_paged([L] * B, Hk, D)
        q = torch.randn(B, H, D, device=dev, dtype=bf)
        t_fa = bench(lambda: flash_attn_with_kvcache(q.unsqueeze(1), kc, vc, cache_seqlens=cl, block_table=bt,
                                                     softmax_scale=scale, causal=True))
        t_tri = bench(lambda: paged_decode(q, kc, vc, bt, cl, scale))
        gb = 2 * B * L * Hk * D * 2 / 1e9
        print(f"decode B={B:3d} L={L:5d}: flash_attn {t_fa*1e3:7.1f} us | triton {t_tri*1e3:7.1f} us | "
              f"x{t_fa/t_tri:.2f} | triton {gb/(t_tri/1e3):.0f} GB/s, fa {gb/(t_fa/1e3):.0f} GB/s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    test_rmsnorm()
    test_prefill()
    test_decode()
    print("ALL OK")
    if a.bench:
        run_bench()
