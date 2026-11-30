"""M0 实验（vLLM 0.34，conda 环境 vllm）：和 bench_m0.py 相同的负载和参数。

    CUDA_VISIBLE_DEVICES=0 python bench_m0_vllm.py --workload shared --prefix-caching 0

抢占次数、prefix cache 命中从 llm.get_metrics() 取（需要 disable_log_stats=False）。
"""
import argparse
import os
import time

from vllm import LLM, SamplingParams
from m0_workloads import make_workload, fingerprint, percentile


def metric_value(m):
    # Counter / Gauge 有 value；Histogram 有 sum / count
    if hasattr(m, "value"):
        return m.value
    return {k: getattr(m, k) for k in ("count", "sum") if hasattr(m, k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=int(os.environ.get("TP", "1")))
    ap.add_argument("--workload", default="random", choices=["random", "shared"])
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--prefix-caching", type=int, default=1)
    args = ap.parse_args()

    prompts, max_tokens = make_workload(args.workload, args.num_seqs)
    print(fingerprint(args.workload, prompts, max_tokens), flush=True)
    print(f"[config] prefix_caching={args.prefix_caching} tp={args.tp}", flush=True)

    llm = LLM(os.path.expanduser(args.model), tensor_parallel_size=args.tp, max_model_len=4096,
              gpu_memory_utilization=0.9, max_num_seqs=512, max_num_batched_tokens=16384,
              enable_prefix_caching=bool(args.prefix_caching), disable_log_stats=False)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    before = {m.name: metric_value(m) for m in llm.get_metrics()}

    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=n) for n in max_tokens]
    t0 = time.perf_counter()
    outs = llm.generate([dict(prompt_token_ids=p) for p in prompts], sps, use_tqdm=False)
    elapsed = time.perf_counter() - t0

    out_tokens = sum(max_tokens)
    print(f"Total: {out_tokens}tok, Time: {elapsed:.2f}s, Throughput: {out_tokens / elapsed:.2f}tok/s")

    # 计数器取「正式运行 - 预热之后」的差值
    for m in llm.get_metrics():
        if any(k in m.name for k in ("preempt", "prefix_cache", "time_to_first_token", "num_cached_tokens")):
            v, b = metric_value(m), before.get(m.name)
            if isinstance(v, dict) and isinstance(b, dict):
                v = {k: v[k] - b.get(k, 0) for k in v}
            elif isinstance(v, (int, float)) and isinstance(b, (int, float)):
                v = v - b
            print(f"[metric] {m.name} {v}")

    # 每个请求的首 token 时间（如果这个版本的 RequestOutput 带 metrics）
    o = outs[0]
    if getattr(o, "metrics", None) is not None:
        print(f"[debug] metrics type={type(o.metrics).__name__} fields={sorted(vars(o.metrics))[:20]}")
    if getattr(o, "num_cached_tokens", None) is not None:
        cached = sum(x.num_cached_tokens or 0 for x in outs)
        total = sum(map(len, prompts))
        print(f"[cache] prompt_tokens={total} cached_tokens={cached} hit_rate={cached / total:.3f}", flush=True)


if __name__ == "__main__":
    main()
