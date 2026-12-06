"""M4：ncu 看 RMSNorm 是不是带宽瓶颈（自己的 Triton 版 vs torch.compile 版），T = 1 / 64 / 512 / 8192，hidden 4096。
    sudo -n /usr/local/cuda/bin/ncu --kernel-name regex:"rms_norm|rsqrt" \\
        --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_bytes.sum \\
        ~/miniforge3/envs/engine/bin/python m4/ncu_rmsnorm.py
每个 T 先各跑 3 次热身（编译），再各跑 1 次给 ncu 录（ncu 默认会清 cache，所以小 T 也是从 DRAM 读）。"""
import torch

from nanovllm.kernels.rmsnorm import add_rms_norm


@torch.compile
def ref_add_rms(x, r, w, eps):
    s = x.float() + r.float()
    r2 = s.to(x.dtype)
    o = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return o.to(x.dtype) * w, r2


w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
for T in (1, 64, 512, 8192):
    x = torch.randn(T, 4096, device="cuda", dtype=torch.bfloat16)
    r = torch.randn_like(x)
    for _ in range(3):
        ref_add_rms(x, r, w, 1e-6)
        add_rms_norm(x.clone(), r.clone(), w, 1e-6)
    torch.cuda.synchronize()
    print(f"T={T}", flush=True)
    ref_add_rms(x, r, w, 1e-6)
    add_rms_norm(x, r, w, 1e-6)
    torch.cuda.synchronize()
