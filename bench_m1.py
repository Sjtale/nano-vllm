"""M1 实验（nano-vllm）：互扰负载下短请求的 TPOT / ITL，上游调度 vs 混合调度。

    CUDA_VISIBLE_DEVICES=0 python bench_m1.py --workload interference --budget 2048 --mixed 0
    CUDA_VISIBLE_DEVICES=0 python bench_m1.py --workload interference --budget 2048 --mixed 1
    CUDA_VISIBLE_DEVICES=0 python bench_m1.py --workload poisson --rate 2 --mixed 1

请求按到达时间（墙钟）加入引擎，每个输出 token 的时间在 Scheduler.postprocess 里记（采样结果 .tolist()
之后，GPU 已经同步）。负载和指标见 m1_workloads.py。
"""
import argparse
import json
import os
import time

from nanovllm import LLM, SamplingParams
from m1_workloads import make_workload, fingerprint, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=int(os.environ.get("TP", "1")))
    ap.add_argument("--workload", default="interference", choices=["interference", "short_only", "poisson"])
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--budget", type=int, default=2048, help="max_num_batched_tokens（混合调度下就是 chunk 预算）")
    ap.add_argument("--mixed", type=int, default=1)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--ttft-slo", type=float, default=1.0, help="秒")
    ap.add_argument("--tpot-slo", type=float, default=0.05, help="秒；32B TP=2 不加负载时 TPOT 就有约 65 ms，要放宽")
    ap.add_argument("--json")
    ap.add_argument("--profile-window", default="", help="M2：例如 20,40，在这段时间（秒）里开 nsys capture，每步打 NVTX")
    args = ap.parse_args()
    win = [float(x) for x in args.profile_window.split(",")] if args.profile_window else None
    prof_state = 0   # 0 未开始，1 录制中，2 已结束

    reqs = make_workload(args.workload, rate=args.rate, duration=args.duration)
    print(fingerprint(args.workload, reqs), flush=True)
    print(f"[config] engine=nano-vllm mixed={args.mixed} budget={args.budget} eager={args.eager} tp={args.tp}", flush=True)

    llm = LLM(os.path.expanduser(args.model), enforce_eager=bool(args.eager), max_model_len=10240,
              tensor_parallel_size=args.tp, max_num_batched_tokens=args.budget, gpu_memory_utilization=args.mem,
              enable_mixed_batching=bool(args.mixed))
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    llm.scheduler.reset_stats()

    seqs = []
    t0 = time.perf_counter()
    i = 0
    while i < len(reqs) or not llm.is_finished():
        now = time.perf_counter() - t0
        while i < len(reqs) and reqs[i][0] <= now:
            _, prompt, max_tokens, _ = reqs[i]
            llm.add_request(prompt, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=max_tokens))
            seqs.append(llm.scheduler.waiting[-1])
            i += 1
        if llm.is_finished():
            time.sleep(max(0.0, reqs[i][0] - (time.perf_counter() - t0)))
            continue
        if win and prof_state == 0 and now >= win[0]:
            llm.model_runner.call("profiler", True)
            prof_state = 1
        if win and prof_state == 1 and now >= win[1]:
            llm.model_runner.call("profiler", False)
            prof_state = 2
        if prof_state == 1:
            from nsys_m1 import step as nvtx_step
            nvtx_step(llm)
        else:
            llm.step()
    if prof_state == 1:
        llm.model_runner.call("profiler", False)
    elapsed = time.perf_counter() - t0

    token_times = [[t - t0 for t in s.token_times] for s in seqs]
    out = report(reqs, token_times, elapsed, ttft_slo=args.ttft_slo, tpot_slo=args.tpot_slo)
    s = llm.scheduler.stats
    print(f"[sched] prefill_steps={s['prefill_steps']} mixed_steps={s['mixed_steps']} decode_steps={s['decode_steps']} "
          f"preempt={s['num_preempt']} avg_decode_batch={s['decode_seqs'] / max(s['kv_util_n'], 1):.1f}", flush=True)
    if args.json:
        out.update(vars(args), engine="nano-vllm", preempt=s["num_preempt"], mixed_steps=s["mixed_steps"],
                   spin=os.environ.get("NANOVLLM_SPIN", "0"), graph_step=os.environ.get("NANOVLLM_GRAPH_STEP", "16"))
        with open(args.json, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
