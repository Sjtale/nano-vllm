"""M5 单元测试：FP8 KV 的写入（量化）和 paged decode 的读出（反量化）。
    CUDA_VISIBLE_DEVICES=2 python test_m5_fp8.py [--bench]"""
import argparse
import math

import torch
import triton
from flash_attn import flash_attn_with_kvcache

from nanovllm.layers.attention import store_kvcache, dequant_blocks
from nanovllm.kernels.paged_decode import paged_decode

torch.manual_seed(0)
dev, bf, f8 = "cuda", torch.bfloat16, torch.float8_e4m3fn
H, Hk, D, BS = 32, 8, 128, 256


def test_store():
    """Triton 里 fp32 → e4m3 的转换和 torch 的逐位一致（都是 round-to-nearest-even + 饱和到 ±448）"""
    N = 1000
    k = torch.randn(N, Hk, D, device=dev, dtype=bf) * 3
    v = torch.randn(N, Hk, D, device=dev, dtype=bf)
    k[0, 0, :4] = torch.tensor([1000.0, -1000.0, 1e-6, 0.0])     # 饱和、下溢
    kc = torch.zeros(8, BS, Hk, D, device=dev, dtype=f8)
    vc = torch.zeros_like(kc)
    slots = torch.randperm(8 * BS, device=dev)[:N].int()
    ks, vs = 0.05, 0.02
    store_kvcache(k, v, kc, vc, slots, ks, vs)
    ref_k = (k.float() / ks).clamp(-448, 448).to(f8)
    ref_v = (v.float() / vs).clamp(-448, 448).to(f8)
    got_k = kc.view(-1, Hk, D)[slots.long()]
    got_v = vc.view(-1, Hk, D)[slots.long()]
    mk = (got_k.view(torch.uint8) != ref_k.view(torch.uint8)).float().mean().item()
    mv = (got_v.view(torch.uint8) != ref_v.view(torch.uint8)).float().mean().item()
    rel = ((got_k.float() * ks - k.float()).abs() / k.float().abs().clamp(min=1e-3))[k.float().abs() > 0.1].median().item()
    print(f"store fp8: bitwise mismatch vs torch K {mk:.4%} V {mv:.4%} | median rel err {rel:.3%} (e4m3 3 位尾数，理论约 1.6%)")
    assert mk < 1e-4 and mv < 1e-4


def make(lens, dtype):
    nb = [triton.cdiv(L, BS) for L in lens]
    n = sum(nb) + 4
    kc = torch.randn(n, BS, Hk, D, device=dev, dtype=bf) * 2
    vc = torch.randn_like(kc)
    perm = torch.randperm(n, device=dev)[:sum(nb)].int()
    bt = torch.zeros(len(lens), max(nb), dtype=torch.int32, device=dev)
    o = 0
    for i, c in enumerate(nb):
        bt[i, :c] = perm[o:o + c]
        o += c
    return kc, vc, bt, torch.tensor(lens, dtype=torch.int32, device=dev)


def test_decode():
    scale = 1 / math.sqrt(D)
    ks, vs = 4.0 / 200, 4.0 / 100
    for lens in ([1], [300], [4096], [1, 2048, 5000, 0, 17]):
        kc, vc, bt, cl = make(lens, bf)
        kq = (kc.float() / ks).clamp(-448, 448).to(f8)
        vq = (vc.float() / vs).clamp(-448, 448).to(f8)
        q = torch.randn(len(lens), H, D, device=dev, dtype=bf)
        o8 = paged_decode(q, kq, vq, bt, cl, scale, k_scale=ks, v_scale=vs)
        # 参考 1：把 fp8 cache 精确反量化成 bf16（e4m3 × 2 的幂次 scale 在 bf16 里是精确的吗？不一定，所以用 fp32 算参考）
        kd, vd = kq.float() * ks, vq.float() * vs
        # 参考 2：flash-attn 跑原始 bf16 cache —— 两者之差就是量化误差本身
        o16 = flash_attn_with_kvcache(q.unsqueeze(1), kc, vc, cache_seqlens=cl, block_table=bt,
                                      softmax_scale=scale, causal=True).squeeze(1)
        e_kernel, e_quant = 0.0, 0.0
        for i, L in enumerate(lens):
            if L == 0:
                assert o8[i].abs().max().item() == 0
                continue
            nb = triton.cdiv(L, BS)
            k = kd[bt[i, :nb].long()].reshape(-1, Hk, D)[:L].repeat_interleave(H // Hk, 1)
            v = vd[bt[i, :nb].long()].reshape(-1, Hk, D)[:L].repeat_interleave(H // Hk, 1)
            p = torch.softmax(torch.einsum("hd,lhd->hl", q[i].float(), k) * scale, -1)
            r = torch.einsum("hl,lhd->hd", p, v)
            e_kernel = max(e_kernel, (o8[i].float() - r).abs().max().item())
            e_quant = max(e_quant, (o16[i].float() - r).abs().max().item())
        print(f"decode fp8 lens={lens}: kernel vs fp32 参考(同一份 fp8 数据) {e_kernel:.3g} | "
              f"量化误差(bf16 cache 的结果 vs fp8 参考) {e_quant:.3g}")
        assert e_kernel < 2e-2


def test_dequant_blocks():
    kc, vc, bt, cl = make([300, 700], bf)
    kq, vq = kc.to(f8), vc.to(f8)
    bt[0, 2:] = -1
    k2, v2, bt2 = dequant_blocks(kq, vq, bt, 0.5, 0.25, bf)
    for i in range(2):
        for j in range(bt.shape[1]):
            if bt[i, j] >= 0:
                assert torch.equal(k2[bt2[i, j]], (kq[bt[i, j]].float() * 0.5).to(bf))
                assert torch.equal(v2[bt2[i, j]], (vq[bt[i, j]].float() * 0.25).to(bf))
    print("dequant_blocks: ok")


def run_bench():
    print("\n== decode attention：bf16 cache vs fp8 cache（同一个 Triton kernel），us ==")
    scale = 1 / math.sqrt(D)
    for B, L in ((1, 4096), (32, 1024), (64, 2048), (128, 1024), (32, 8192), (256, 1024)):
        kc, vc, bt, cl = make([L] * B, bf)
        kq, vq = kc.to(f8), vc.to(f8)
        q = torch.randn(B, H, D, device=dev, dtype=bf)
        t16 = triton.testing.do_bench(lambda: paged_decode(q, kc, vc, bt, cl, scale))
        t8 = triton.testing.do_bench(lambda: paged_decode(q, kq, vq, bt, cl, scale, k_scale=0.1, v_scale=0.1))
        gb16 = 2 * B * L * Hk * D * 2 / 1e9
        print(f"B={B:3d} L={L:5d}: bf16 {t16*1e3:7.1f} ({gb16/(t16/1e3):.0f} GB/s) | fp8 {t8*1e3:7.1f} "
              f"({gb16/2/(t8/1e3):.0f} GB/s) | x{t16/t8:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    test_store()
    test_decode()
    test_dequant_blocks()
    print("ALL OK")
    if a.bench:
        run_bench()
