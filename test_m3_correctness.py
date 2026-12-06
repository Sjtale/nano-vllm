"""M3 正确性：1P1D 的 greedy 输出和单实例一致，KV 逐块传对。

    python test_m3_correctness.py --mode single --gpus 2 --out /tmp/m3_single.json
    NANOVLLM_KV_CHECK=1 python test_m3_correctness.py --mode pd --gpus 2 3 --out /tmp/m3_pd.json
    NANOVLLM_KV_CHECK=1 python test_m3_correctness.py --mode pd --gpus 2 3 --layerwise 1 --out /tmp/m3_pd_lw.json
    python test_m3_correctness.py --compare /tmp/m3_single.json /tmp/m3_pd.json

两层检查：
1. KV 校验和（NANOVLLM_KV_CHECK=1）：P 发出去的每一层、每个 block 的校验和与 D 收到的逐个比较，必须完全相等。
   这一项和数值噪声无关，查的是传输本身（block 号对不对、顺序、有没有漏、staging buffer 有没有被覆盖）
2. greedy token：和单实例比。D 上的 decode batch 组成和单实例不同，bf16 下 kernel 结果在最后几位不同，
   分叉点的 top1 - top2 logit 差应当在噪声量级（同 M1 的判据）

负载在 M1 的基础上加了边界情况：prompt 恰好 256 / 512 个 token（P 的最后一块是满的，D 的 decode 第一步就要
追加新块）、257 个 token、max_tokens=1（P 自己做完，不交接）。
"""
import argparse
import json
import os
import time

from nanovllm import SamplingParams
from nanovllm.engine.pd import Cluster
from test_m1_correctness import make_requests, compare


def requests():
    from random import Random
    rng = Random(2)
    reqs = [(0.0 if t < 4 else 0.1 * t, p, 128) for t, p in make_requests()]   # M1 的负载，长请求晚一点到
    for n in (256, 512, 257):
        reqs.append((0.2, [rng.randint(0, 10000) for _ in range(n)], 128))
    reqs.append((0.2, [rng.randint(0, 10000) for _ in range(300)], 1))
    return reqs


def run(args):
    kw = dict(max_model_len=4096, max_num_batched_tokens=args.budget, gpu_memory_utilization=args.mem,
              enforce_eager=bool(args.eager), record_logit_gap=True, enable_mixed_batching=True)
    mode = "pd" if args.mode == "pd" else "dp"
    cluster = Cluster(os.path.expanduser(args.model), mode=mode, gpus=args.gpus, kwargs=kw, layerwise=bool(args.layerwise))
    reqs = requests()
    results = {}
    t0 = time.perf_counter()
    i = 0
    while len(results) < len(reqs):
        while i < len(reqs) and reqs[i][0] <= time.perf_counter() - t0:
            cluster.add(i, reqs[i][1], SamplingParams(temperature=0, ignore_eos=True, max_tokens=reqs[i][2]))
            i += 1
        for r in cluster.poll(timeout=0.01):
            results[r["rid"]] = r
    cluster.shutdown()

    bad = 0
    if mode == "pd":
        if args.layerwise:    # 逐层：按 P 的每一步比对（一步里所有请求的块拼在一起传）
            pairs = [(v.get("p_checksum"), v.get("d_checksum")) for v in cluster.xfer_steps.values()]
            what = "步"
        else:                 # 整请求传输：D 把一轮能分配的请求拼成一批，按批比对
            pairs = [(v.get("p_checksum"), v.get("d_checksum")) for v in cluster.xfer_batches.values()]
            what = "批"
        pairs = [(p, d) for p, d in pairs if p is not None]
        bad = sum(p != d for p, d in pairs)
        print(f"[kv check] {len(pairs)} {what}比对了逐块校验和，不一致 {bad} 个" if pairs else
              "[kv check] 没开 NANOVLLM_KV_CHECK=1，跳过")
        print(f"[stats] {cluster.stats}")
    json.dump(dict(tokens=[results[k]["token_ids"] for k in range(len(reqs))],
                   gaps=[results[k]["gaps"] for k in range(len(reqs))]), open(args.out, "w"))
    assert bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--mode", choices=["single", "pd"], default="pd")
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--layerwise", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
