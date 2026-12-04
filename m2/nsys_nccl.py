"""M2：从 nsys 的 sqlite 里统计每一步 NCCL kernel 占多少时间。

    nsys export --type sqlite -o x.sqlite -f true x.nsys-rep
    python m2/nsys_nccl.py x.sqlite
    python m2/nsys_nccl.py x.sqlite --steps 20     # 没有 NVTX（vLLM）：整个录制窗口按步数平均

步的划分用 rank 0 上的 NVTX（nsys_m1.py / nsys_m2.py 打的 run_decode / run_mixed / run_prefill）：这段时间里
rank 0 线程发出的 CUDA runtime 调用（包括 cudaGraphLaunch）的 correlationId 对应的 kernel，就是这一步的 kernel。
--cuda-graph-trace=node 时 graph 里每个 kernel 都带着 cudaGraphLaunch 的 correlationId。

每一步报告（rank 0，各步取中位数）：
- wall：NVTX 区间长度（CPU 视角的一步，含准备输入、采样、.tolist() 同步）
- span：这一步第一个 kernel 开始到最后一个 kernel 结束（GPU 视角）
- nccl：NCCL kernel 时间之和。NCCL kernel 从「本卡到了」开始计时，对端没到时在里面空等，所以它包含了
  两卡之间的不同步
- lag：每步第一个 NCCL kernel（embedding 的 AllReduce）上，最晚的 rank 比 rank 0 晚开始多少，
  也就是 rank 0 把这一步发给其他 rank（共享内存 + Event）之后，它们晚了多久才把 kernel 发上 GPU
- nccl_min：把两个 rank 上第 i 个 NCCL kernel 配对，取两者较短的那个。后到的那一方几乎不用等，它的时长
  更接近真正的传输时间；两者之差就是等待（skew）
"""
import sqlite3
import sys
from collections import defaultdict
from statistics import mean, median


def window(q, names, n_steps):
    """vLLM 的 worker 里没有我们的 NVTX：每张卡上录到的所有 kernel 按步数平均。"""
    kernels = q("SELECT start, end, deviceId, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start")
    per = defaultdict(list)
    for k in kernels:
        per[k[2]].append(k)
    devs = sorted(per)
    nccl = {d: [k for k in per[d] if "nccl" in names[k[3]].lower() or "allreduce" in names[k[3]].lower()]
            for d in devs}
    print("通信 kernel 名：", sorted({names[k[3]] for d in devs for k in nccl[d]}))
    same = len({len(nccl[d]) for d in devs}) == 1
    for i, d in enumerate(devs):
        ks = per[d]
        span = (ks[-1][1] - ks[0][0]) / 1e6 / n_steps
        busy = sum(k[1] - k[0] for k in ks) / 1e6 / n_steps
        nc = sum(k[1] - k[0] for k in nccl[d]) / 1e6 / n_steps
        mn = sum(min(nccl[e][j][1] - nccl[e][j][0] for e in devs) for j in range(len(nccl[d]))) / 1e6 / n_steps \
            if same else float("nan")
        print(f"device {d}: span/step {span:.2f} ms  busy {busy:.2f}  nccl {nc:.2f} ({100 * nc / span:.1f}%)  "
              f"nccl_min {mn:.2f} ({100 * mn / span:.1f}%)  #comm/step {len(nccl[d]) / n_steps:.1f}")


def main(path, steps_arg=0):
    db = sqlite3.connect(path)
    q = lambda sql: db.execute(sql).fetchall()
    names = dict(q("SELECT id, value FROM StringIds"))

    if steps_arg:
        return window(q, names, steps_arg)
    ranges = q("SELECT start, end, text, textId, globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL")
    ranges = [(s, e, t if t is not None else names.get(tid), g) for s, e, t, tid, g in ranges]
    steps = sorted((s, e, t, g) for s, e, t, g in ranges if t and t.startswith("run_"))
    if not steps:
        sys.exit("没有 run_* 的 NVTX 区间")
    tid0 = steps[0][3]

    rt = q(f"SELECT start, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE globalTid = {tid0} ORDER BY start")
    kernels = q("SELECT start, end, deviceId, correlationId, globalPid, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL "
                "ORDER BY start")
    by_corr = defaultdict(list)
    for k in kernels:
        by_corr[k[3]].append(k)
    pid0 = (tid0 >> 24) << 24   # globalTid 的高位就是 globalPid
    dev0 = next(k[2] for k in kernels if k[4] == pid0)

    # 两个 rank 的 NCCL kernel 按顺序配对
    nccl_seq = defaultdict(list)
    for k in kernels:
        if "nccl" in names[k[5]].lower():
            nccl_seq[k[2]].append(k)
    devs = sorted(nccl_seq)
    pair_min, pair_lag = {}, {}
    if len(devs) >= 2 and len({len(nccl_seq[d]) for d in devs}) == 1:
        for i, k in enumerate(nccl_seq[dev0]):
            pair_min[(k[0], k[2])] = min(nccl_seq[d][i][1] - nccl_seq[d][i][0] for d in devs)
            # 最晚到达的 rank 比 rank 0 晚开始多少（正数 = rank 0 在等别人）
            pair_lag[(k[0], k[2])] = max(nccl_seq[d][i][0] for d in devs) - k[0]
    elif len(devs) >= 2:
        print(f"[warn] 各卡 NCCL kernel 数不同 {[len(nccl_seq[d]) for d in devs]}，不做配对", file=sys.stderr)

    rows = defaultdict(list)
    ri = 0
    for s, e, text, _ in steps:
        corr = []
        while ri < len(rt) and rt[ri][0] < s:
            ri += 1
        j = ri
        while j < len(rt) and rt[j][0] <= e:
            corr.append(rt[j][1])
            j += 1
        ks = [k for c in corr for k in by_corr.get(c, []) if k[2] == dev0]
        if not ks:
            continue
        nccl = [k for k in ks if "nccl" in names[k[5]].lower()]
        ar = [k for k in nccl if "allreduce" in names[k[5]].lower()]
        rows[text].append(dict(
            wall=(e - s) / 1e6,
            span=(max(k[1] for k in ks) - min(k[0] for k in ks)) / 1e6,
            busy=sum(k[1] - k[0] for k in ks) / 1e6,
            nccl=sum(k[1] - k[0] for k in nccl) / 1e6,
            n_nccl=len(nccl), n_ar=len(ar),
            nccl_first=(nccl[0][1] - nccl[0][0]) / 1e6 if nccl else 0.0,
            lag_first=pair_lag.get((nccl[0][0], nccl[0][2]), 0) / 1e6 if nccl else 0.0,
            nccl_min=sum(pair_min.get((k[0], k[2]), k[1] - k[0]) for k in nccl) / 1e6,
        ))

    print(f"rank 0 = device {dev0}，NCCL kernel 名：",
          sorted({names[k[5]] for d in devs for k in nccl_seq[d]}))
    hdr = f"{'kind':<12}{'n':>4}{'wall_ms':>9}{'span_ms':>9}{'busy_ms':>9}{'nccl_ms':>9}{'nccl%':>7}" \
          f"{'min_ms':>8}{'min%':>6}{'#nccl':>6}{'#AR':>5}{'first_ms':>9}{'lag_ms':>8}"
    print(hdr)
    for kind, rs in rows.items():
        m = {k: median(r[k] for r in rs) for k in rs[0]}   # 中位数：录制开头偶尔有一步几十 ms 的离群值
        print(f"{kind:<12}{len(rs):>4}{m['wall']:>9.2f}{m['span']:>9.2f}{m['busy']:>9.2f}{m['nccl']:>9.2f}"
              f"{100 * m['nccl'] / m['span']:>6.1f}%{m['nccl_min']:>8.2f}{100 * m['nccl_min'] / m['span']:>5.1f}%"
              f"{m['n_nccl']:>6.0f}{m['n_ar']:>5.0f}{m['nccl_first']:>9.3f}{m['lag_first']:>8.3f}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--steps" else 0)
