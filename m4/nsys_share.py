"""M4：nsys sqlite 里按类别统计 kernel 时间（每步平均），看 RMSNorm / attention 各占多少。
    python m4/nsys_share.py x.sqlite --steps 20
类别按 kernel 名归类：原实现的 RMSNorm 是 inductor 生成的 triton_*fused*（名字里有 rsqrt / mean），
自己的是 _rms_norm_kernel；attention 原实现是 flash-attn 的 flash_fwd*，自己的是 _prefill_fwd / _paged_*。"""
import argparse
import re
import sqlite3
from collections import defaultdict

CATS = [
    ("rmsnorm", r"_rms_norm_kernel|rsqrt"),
    ("attention", r"flash_fwd|flash::|_prefill_fwd|_paged_split|_paged_combine|_inner"),
    ("gemm", r"gemm|cutlass|sm80_|sm89_|sm90_|xmma|ampere|cublas|s16816|nvjet"),
    ("store_kv", r"store_kvcache"),
    ("rope", r"rotary|rope|apply_rotary"),
    ("act", r"silu|act_and_mul|mul_silu"),
    ("sample/logits", r"softmax|argmax|exponential|gumbel|div_|sampler|topk"),
]


def cat(name):
    for c, pat in CATS:
        if re.search(pat, name, re.I):
            return c
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    db = sqlite3.connect(a.db)
    names = dict(db.execute("SELECT id, value FROM StringIds").fetchall())
    ks = db.execute("SELECT start, end, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    tot = defaultdict(float)
    per_name = defaultdict(float)
    for s, e, n in ks:
        nm = names[n]
        tot[cat(nm)] += (e - s) / 1e6
        per_name[nm] += (e - s) / 1e6
    busy = sum(tot.values())
    span = (ks[-1][1] - ks[0][0]) / 1e6
    print(f"{a.db}: span/step {span / a.steps:.3f} ms, kernel busy/step {busy / a.steps:.3f} ms, "
          f"#kernels/step {len(ks) / a.steps:.0f}")
    for c, t in sorted(tot.items(), key=lambda x: -x[1]):
        print(f"  {c:14s} {t / a.steps:8.3f} ms/step  {100 * t / busy:5.1f}%")
    print("  -- top kernels --")
    for nm, t in sorted(per_name.items(), key=lambda x: -x[1])[:a.top]:
        print(f"  {t / a.steps:8.3f} ms  [{cat(nm)}] {nm[:110]}")


if __name__ == "__main__":
    main()
