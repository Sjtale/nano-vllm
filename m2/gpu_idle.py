"""M2：一段录制窗口里 GPU 有多少时间空着（rank 0 那张卡），看在线负载下 CPU 开销是否暴露出来。

    python m2/gpu_idle.py x.sqlite            # nsys（nano-vllm，bench_m1.py --profile-window）
    python m2/gpu_idle.py ~/bench/m2/vt/dir   # vLLM torch profiler 的 trace 目录（取 rank0）

把 rank 0 上的 kernel 按时间合并成忙碌区间，相邻区间之间的空隙就是 GPU 空闲。>= 0.3 ms 的空隙基本都是
「上一步结束 → 下一步开始」之间 CPU 在做调度 / 准备输入 / 采样同步，按大小分档统计。
"""
import glob
import gzip
import json
import os
import sqlite3
import sys


def kernels_nsys(path):
    db = sqlite3.connect(path)
    ks = db.execute("SELECT start, end, deviceId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
    dev0 = min(k[2] for k in ks)
    return [(a / 1e3, b / 1e3) for a, b, d in ks if d == dev0]          # µs


def kernels_torch(d):
    f = sorted(glob.glob(os.path.join(d, "rank0*.json*")))[0]
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        ev = json.load(fh)["traceEvents"]
    return sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "kernel" and "dur" in e)


def main(src):
    ks = kernels_torch(src) if os.path.isdir(src) else kernels_nsys(src)
    busy, gaps = 0.0, []
    cur_a, cur_b = ks[0]
    for a, b in ks[1:]:
        if a > cur_b:
            busy += cur_b - cur_a
            gaps.append(a - cur_b)
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    busy += cur_b - cur_a
    window = ks[-1][1] - ks[0][0]
    big = [g for g in gaps if g >= 300]
    print(f"window {window / 1e6:.2f} s  GPU 忙 {100 * busy / window:.1f}%  空闲 {100 * (window - busy) / window:.1f}%")
    print(f"  空隙 >= 0.3 ms：{len(big)} 个，合计 {sum(big) / 1e3:.0f} ms，平均 {sum(big) / max(len(big), 1) / 1e3:.2f} ms")
    for lo, hi in [(300, 1000), (1000, 3000), (3000, 10000), (10000, 1e12)]:
        sel = [g for g in big if lo <= g < hi]
        print(f"  [{lo / 1e3:g}, {hi / 1e3:g}) ms：{len(sel)} 个，合计 {sum(sel) / 1e3:.0f} ms")
    small = [g for g in gaps if g < 300]
    print(f"  空隙 < 0.3 ms：{len(small)} 个，合计 {sum(small) / 1e3:.0f} ms")


if __name__ == "__main__":
    main(sys.argv[1])
