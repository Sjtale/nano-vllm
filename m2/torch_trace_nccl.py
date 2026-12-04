"""M2：从 torch profiler 的 trace（vLLM 每个 rank 一个 *.json.gz）统计每步 NCCL kernel 的时间。

    python m2/torch_trace_nccl.py ~/bench/m2/vt/32b_b64 --steps 20

和 nsys_nccl.py 的 window 模式一样：每个 rank 上录到的 kernel 按步数平均。nccl_min 把各 rank 的第 i 个
NCCL kernel 配对取最短，去掉等待对端的时间；lag 是第 i 个 NCCL kernel 最晚的 rank 比最早的晚开始多少（中位数）。
"""
import glob
import gzip
import json
import os
import sys
from statistics import median


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        ev = json.load(f)["traceEvents"]
    ks = sorted((e["ts"], e["ts"] + e["dur"], e["name"]) for e in ev
                if e.get("cat") == "kernel" and "dur" in e)
    return ks


def main(d, steps):
    files = sorted(f for f in glob.glob(os.path.join(d, "**", "*.json*"), recursive=True) if "rank" in f.lower()
                   or "worker" in f.lower() or "tp" in os.path.basename(f).lower()) or \
        sorted(glob.glob(os.path.join(d, "**", "*.json*"), recursive=True))
    ranks = [(f, load(f)) for f in files]
    ranks = [(f, k) for f, k in ranks if k]
    is_nccl = lambda n: "nccl" in n.lower()
    nccl = [[k for k in ks if is_nccl(k[2])] for _, ks in ranks]
    print("文件：", [os.path.basename(f) for f, _ in ranks])
    print("通信 kernel：", sorted({k[2][:60] for ns in nccl for k in ns}))
    same = len({len(n) for n in nccl}) == 1
    lag = median(max(n[i][0] for n in nccl) - min(n[i][0] for n in nccl) for i in range(len(nccl[0]))) / 1e3 \
        if same and nccl[0] else float("nan")
    for r, ((f, ks), ns) in enumerate(zip(ranks, nccl)):
        span = (ks[-1][1] - ks[0][0]) / 1e3 / steps
        busy = sum(b - a for a, b, _ in ks) / 1e3 / steps
        nc = sum(b - a for a, b, _ in ns) / 1e3 / steps
        mn = sum(min(n[i][1] - n[i][0] for n in nccl) for i in range(len(ns))) / 1e3 / steps if same else float("nan")
        print(f"rank {r}: span/step {span:.2f} ms  busy {busy:.2f}  nccl {nc:.2f} ({100 * nc / span:.1f}%)  "
              f"nccl_min {mn:.2f} ({100 * mn / span:.1f}%)  #nccl/step {len(ns) / steps:.1f}  lag(median) {lag:.3f} ms")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 20)
