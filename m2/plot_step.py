"""M2：从 nsys 的 sqlite 画一步 decode 的 kernel 时间线（每个 rank 一行，NCCL 标红），代替 nsys GUI 截图。

    python m2/plot_step.py out.png 标题1 a.sqlite 标题2 b.sqlite ...

取 rank 0 上第 10 个 run_* NVTX 区间对应的 kernel（路径写成 x.sqlite:run_mixed 时取第 1 个 run_mixed），时间轴以 rank 0 这一步第一个 kernel 为 0。
"""
import sqlite3
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]

STEP = 10


def step_kernels(path):
    path, _, kind = path.partition(":")
    db = sqlite3.connect(path)
    q = lambda s: db.execute(s).fetchall()
    names = dict(q("SELECT id, value FROM StringIds"))
    ranges = []
    for s, e, t, tid, g in q("SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL"):
        t = t if t is not None else names.get(tid)
        if t and t.startswith(kind or "run_"):
            ranges.append((s, e, g))
    ranges.sort()
    s, e, g = ranges[0 if kind else STEP]
    corr = {c for (c,) in q(f"SELECT correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid={g} "
                           f"AND start BETWEEN {s} AND {e}")}
    ks = q("SELECT start, end, deviceId, correlationId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
    mine = [k for k in ks if k[3] in corr]
    dev0 = mine[0][2]
    t0 = min(k[0] for k in mine if k[2] == dev0)
    t1 = max(k[1] for k in mine if k[2] == dev0)
    # 其他 rank：落在 rank 0 这一步时间窗口里（前后各放宽 2 ms）的 kernel
    win = [k for k in ks if k[1] > t0 - 2e6 and k[0] < t1 + 2e6]
    return [(k[0] - t0, k[1] - t0, k[2], "nccl" in names[k[4]].lower()) for k in win], (t1 - t0)


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    n = len(pairs) // 2
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.6 + 1.1 * n * 2), squeeze=False)
    for ax, (title, path) in zip(axes[:, 0], zip(pairs[::2], pairs[1::2])):
        ks, span = step_kernels(path)
        devs = sorted({k[2] for k in ks})
        for row, d in enumerate(devs):
            for a, b, dd, is_nccl in ks:
                if dd == d:
                    ax.barh(row, (b - a) / 1e6, left=a / 1e6, height=0.6,
                            color="#d62728" if is_nccl else "#4c72b0", linewidth=0)
        ax.set_yticks(range(len(devs)), [f"rank {i}" for i in range(len(devs))])
        ax.set_xlim(-0.5, span / 1e6 + 0.5)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10, loc="left")
    axes[-1, 0].set_xlabel("ms（rank 0 这一步的第一个 kernel 为 0；红色 = NCCL kernel，蓝色 = 计算）")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == "__main__":
    main()
