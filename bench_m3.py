"""M3 实验：1P1D vs DP=2（同样两张卡），以及 KV 传输耗时。

    python bench_m3.py --mode pd --gpus 2 3 --workload interference
    python bench_m3.py --mode dp --gpus 2 3 --workload interference
    python bench_m3.py --mode pd --gpus 2 3 --workload sweep          # 单个请求依次进来，测不同 prompt 长度的传输时间
    python bench_m3.py --mode pd --gpus 2 3 --workload sweep --layerwise 1    # 逐层传输

负载和指标沿用 M1（m1_workloads.py）。时间都用 perf_counter（Linux 上是 CLOCK_MONOTONIC，跨进程可比）。

PD 下 TTFT = P 采样出第一个 token 的时刻（P 可以直接把它流式返回）。D 的第一个 token 要等 KV 传完，这段
交接时间算在第 1 → 2 个 token 的间隔里，所以也计入了 TPOT / ITL。

传输相关（每个交接的请求）：
- p_gpu_ms：P 的 transfer stream 上从第一层 gather 到最后一层 send 完成的 GPU 时间（CUDA event）
- 交接：P 出第一个 token → D 把请求放进 running 的墙钟时间 = 消息往返 + D 等 block + 传输 + poll 间隔
- 逐层模式没有按请求的 p_gpu_ms（一步里所有请求一起传），改报每一步的 p_tail_ms：最后一层 KV 写完 →
  最后一层传完，即没被计算盖住、暴露在外的传输时间
"""
import argparse
import json
import os
import time

from transformers import AutoConfig

from nanovllm import SamplingParams
from nanovllm.engine.pd import Cluster
from m1_workloads import make_workload, fingerprint, report, percentile


def make_sweep(lengths=(256, 1024, 2048, 4096, 8192), reps=3, gap=2.5):
    from random import Random
    rng = Random(0)
    reqs, t = [], 0.0
    for _ in range(reps):
        for n in lengths:
            reqs.append((t, [rng.randint(0, 10000) for _ in range(n)], 8, "short"))
            t += gap
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--mode", choices=["pd", "dp"], default="pd")
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--workload", default="interference", choices=["interference", "short_only", "poisson", "sweep"])
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--budget", type=int, default=2048, help="DP 实例和 D 的 max_num_batched_tokens（混合调度）")
    ap.add_argument("--p-budget", type=int, default=8192, help="P 的 max_num_batched_tokens：P 上没有 decode 要保护，可以开大")
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--tpot-slo", type=float, default=0.05)
    ap.add_argument("--layerwise", type=int, default=0)
    ap.add_argument("--json")
    args = ap.parse_args()
    model = os.path.expanduser(args.model)

    reqs = make_sweep() if args.workload == "sweep" else make_workload(args.workload, rate=args.rate, duration=args.duration)
    print(fingerprint(args.workload, reqs), flush=True)
    print(f"[config] mode={args.mode} gpus={args.gpus} budget={args.budget} p_budget={args.p_budget} "
          f"layerwise={args.layerwise}", flush=True)

    kw = dict(max_model_len=10240, max_num_batched_tokens=args.budget, gpu_memory_utilization=args.mem,
              enable_mixed_batching=True)
    cluster = Cluster(model, mode=args.mode, gpus=args.gpus, kwargs=kw,
                      p_kwargs=dict(max_num_batched_tokens=args.p_budget), layerwise=bool(args.layerwise))

    # 预热：每个实例都走一遍 prefill + decode（PD 下也把 KV 传输走一遍）
    for k in range(len(args.gpus)):
        cluster.add(-1 - k, list(range(100, 400)), SamplingParams(max_tokens=4))
    n = 0
    while n < len(args.gpus):
        n += len(cluster.poll(timeout=0.1))
    cluster.xfer.clear()
    cluster.xfer_steps.clear()

    results = {}
    t0 = time.perf_counter()
    i = 0
    while len(results) < len(reqs):
        now = time.perf_counter() - t0
        while i < len(reqs) and reqs[i][0] <= now:
            cluster.add(i, reqs[i][1], SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=reqs[i][2]))
            i += 1
        for r in cluster.poll(timeout=0.002):
            results[r["rid"]] = r
    elapsed = time.perf_counter() - t0
    cluster.shutdown()

    token_times = [[t - t0 for t in results[k]["token_times"]] for k in range(len(reqs))]
    out = report(reqs, token_times, elapsed, ttft_slo=args.ttft_slo, tpot_slo=args.tpot_slo)
    for role, stats in cluster.stats.items():
        for s in stats:
            print(f"[sched {role}] prefill_steps={s['prefill_steps']} decode_steps={s['decode_steps']} "
                  f"mixed_steps={s['mixed_steps']} preempt={s['num_preempt']} "
                  f"avg_decode_batch={s['decode_seqs'] / max(s['decode_steps'] + s['mixed_steps'], 1):.1f} loop={s['loop']}")
            if role == "decode" and s["slow_steps"]:
                print(f"[slow decode steps > 100 ms] (相对 t0 的秒, ms, batch): "
                      f"{[(round(t - t0, 2), ms, b) for t, ms, b in s['slow_steps']]}")

    if args.mode == "pd":
        hf = AutoConfig.from_pretrained(model)
        head_dim = getattr(hf, "head_dim", hf.hidden_size // hf.num_attention_heads)
        tp = len(args.gpus[0].split(","))
        token_bytes = 2 * hf.num_hidden_layers * (hf.num_key_value_heads // tp) * head_dim * 2    # 每个 rank
        rows = []
        for k in range(len(reqs)):
            x, h = cluster.xfer.get(k), results[k].get("handoff")
            if x is None or h is None:
                continue
            plen = len(reqs[k][1])
            ttft = token_times[k][0] - reqs[k][0]
            rows.append(dict(kind=reqs[k][3], plen=plen, blocks=x["blocks"],
                             mb=plen * token_bytes / 2**20, mb_blocks=x["blocks"] * 256 * token_bytes / 2**20,
                             p_gpu_ms=x["p_gpu_ms"] if x["p_gpu_ms"] is not None else float("nan"), ttft_ms=ttft * 1e3,
                             wait_ms=(h["t_alloc"] - h["first_time"]) * 1e3,          # P 出 token → D 分配好 block
                             msg_ms=(h["t_handoff_at_d"] - h["first_time"]) * 1e3,    # 其中消息到 D 读到
                             handoff_ms=(h["t_commit"] - h["first_time"]) * 1e3,      # P 出 token → D 放进 running
                             gap12_ms=(results[k]["token_times"][1] - results[k]["token_times"][0]) * 1e3))
        print(f"\n[kv] 每 token {token_bytes / 1024:.0f} KiB / rank；传输按整块（256 token）")
        print(f"{'kind':>5} {'prompt':>6} {'MiB':>7} {'p_gpu_ms':>9} {'GB/s':>6} {'TTFT_ms':>8} {'xfer/TTFT':>9} "
              f"{'wait_ms':>8} {'handoff':>8} {'tok1→2':>8}")
        groups = {}
        for r in rows:
            groups.setdefault((r["kind"], r["plen"]) if args.workload == "sweep" else (r["kind"], 0), []).append(r)
        for key in sorted(groups):
            g = groups[key]
            m = lambda f: sum(r[f] for r in g) / len(g)
            plen = m("plen")
            print(f"{key[0]:>5} {plen:6.0f} {m('mb_blocks'):7.1f} {m('p_gpu_ms'):9.2f} "
                  f"{m('mb_blocks') * 2**20 / (m('p_gpu_ms') * 1e-3) / 1e9:6.2f} {m('ttft_ms'):8.1f} "
                  f"{m('p_gpu_ms') / m('ttft_ms'):9.1%} {m('wait_ms'):8.1f} {m('handoff_ms'):8.1f} {m('gap12_ms'):8.1f}"
                  f"   (n={len(g)}, handoff p95={percentile([r['handoff_ms'] for r in g], 95):.1f}, msg={m('msg_ms'):.1f})")
        out["xfer"] = rows
        tails = [v["p_tail_ms"] for v in cluster.xfer_steps.values() if v.get("p_tail_ms") is not None]
        if tails:
            print(f"[layerwise] {len(tails)} 步，暴露在外的传输 p_tail_ms：mean={sum(tails) / len(tails):.2f} "
                  f"p50={percentile(tails, 50):.2f} p95={percentile(tails, 95):.2f} max={max(tails):.2f}")
            out["p_tail_ms"] = tails

    if args.json:
        out.update(vars(args))
        with open(args.json, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
