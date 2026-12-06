"""M4：自己写的 Triton kernel。开关是环境变量 NANOVLLM_KERNELS（Config.kernels 会在建模型前写进去，TP 子进程继承）：
    ""                     全部用原实现（torch.compile 的 RMSNorm、flash-attn）
    "all"                  = "norm,prefill,decode"
    "norm" / "prefill" / "decode" 的逗号组合，单独打开某一个，用来拆每个 kernel 对端到端的贡献
各层在 __init__ 里读一次，forward 里不再查。"""
import os

_ALL = ("norm", "prefill", "decode")


def kernel_enabled(name: str) -> bool:
    assert name in _ALL
    v = os.environ.get("NANOVLLM_KERNELS", "")
    return v == "all" or name in v.split(",")
