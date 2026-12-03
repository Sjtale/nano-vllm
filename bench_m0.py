"""M0 实验（nano-vllm）：block size、prefix caching、请求数。

    CUDA_VISIBLE_DEVICES=0 python bench_m0.py --workload random --block-size 512
    CUDA_VISIBLE_DEVICES=0 python bench_m0.py --workload shared --prefix-caching 0

所有请求在 t0 一次性提交，所以 TTFT = 排队 + prefill 的时间（离线批处理下的首 token 延迟）。
"""
import argparse
import os
import time

from nanovllm import LLM, SamplingParams
from m0_workloads import make_workload, fingerprint, percentile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=int(os.environ.get("TP", "1")))
    ap.add_argument("--workload", default="random", choices=["random", "shared"])
    ap.add_argument("--num-seqs", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--prefix-caching", type=int, default=1)
    # M1 的开关（见 Config）
    ap.add_argument("--mixed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--hash-at-schedule", type=int, default=0)
    ap.add_argument("--defer", type=int, default=0)
    ap.add_argument("--hash-decode", type=int, default=1)
    ap.add_argument("--free-uncached-first", type=int, default=0)
    args = ap.parse_args()

    prompts, max_tokens = make_workload(args.workload, args.num_seqs)
    print(fingerprint(args.workload, prompts, max_tokens), flush=True)
    print(f"[config] block_size={args.block_size} prefix_caching={args.prefix_caching} tp={args.tp} "
          f"mixed={args.mixed} budget={args.budget} hash_at_schedule={args.hash_at_schedule} defer={args.defer} "
          f"hash_decode={args.hash_decode} free_uncached_first={args.free_uncached_first}", flush=True)

    llm = LLM(os.path.expanduser(args.model), enforce_eager=False, max_model_len=4096,
              tensor_parallel_size=args.tp, kvcache_block_size=args.block_size,
              enable_prefix_caching=bool(args.prefix_caching), max_num_batched_tokens=args.budget,
              enable_mixed_batching=bool(args.mixed), hash_at_schedule=bool(args.hash_at_schedule),
              defer_shared_prefix=bool(args.defer), hash_decode_blocks=bool(args.hash_decode),
              free_uncached_first=bool(args.free_uncached_first))
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    llm.scheduler.reset_stats()

    seqs = []
    for p, n in zip(prompts, max_tokens):
        llm.add_request(p, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=n))
        seqs.append(llm.scheduler.waiting[-1])

    t0 = time.perf_counter()
    while not llm.is_finished():
        llm.step()
    elapsed = time.perf_counter() - t0

    out_tokens = sum(max_tokens)
    ttft = [s.first_token_time - t0 for s in seqs]
    s = llm.scheduler.stats
    print(f"Total: {out_tokens}tok, Time: {elapsed:.2f}s, Throughput: {out_tokens / elapsed:.2f}tok/s")
    print(f"[ttft] mean={sum(ttft) / len(ttft):.2f}s p50={percentile(ttft, 50):.2f}s p95={percentile(ttft, 95):.2f}s "
          f"max={max(ttft):.2f}s")
    print(f"[sched] prefill_steps={s['prefill_steps']} decode_steps={s['decode_steps']} "
          f"avg_decode_batch={s['decode_seqs'] / max(s['kv_util_n'], 1):.1f} "
          f"max_decode_batch={s['max_decode_batch']} preempt={s['num_preempt']}")
    print(f"[cache] alloc_tokens={s['alloc_tokens']} hit_tokens={s['hit_tokens']} "
          f"hit_rate={s['hit_tokens'] / max(s['alloc_tokens'], 1):.3f} "
          f"kv_slot_util={s['kv_util_sum'] / max(s['kv_util_n'], 1):.3f}", flush=True)
    b = llm.scheduler.block_manager.stats
    print(f"[m1] prefill_tokens={s['prefill_tokens']} preempted_seqs={len(s['preempted_seqs'])} "
          f"mixed_steps={s['mixed_steps']} deferred={s['deferred']} hashed_prefill_blocks={b['hashed_prefill_blocks']} "
          f"hashed_decode_blocks={b['hashed_decode_blocks']} evicted_hashed_blocks={b['evicted_hashed_blocks']}", flush=True)


if __name__ == "__main__":
    main()
