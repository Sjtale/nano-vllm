"""M1 实验（vLLM 0.34，conda 环境 vllm）：和 bench_m1.py 相同的负载、相同的到达时间。

    CUDA_VISIBLE_DEVICES=0 python bench_m1_vllm.py --workload interference --budget 2048

不走 LLM.generate（它一次性提交），而是直接驱动 llm.llm_engine：按到达时间 add_request，循环 step()。
输出用 DELTA 模式，每次 step 返回的新 token 记当时的时间。vLLM V1 的引擎核心在另一个进程，时间是前端收到
输出的时间，比 nano-vllm（同进程）多一次进程间传输，量级在 0.1 ms，不影响 TPOT / ITL 的比较。
"""
import argparse
import json
import os
import time

from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from m1_workloads import make_workload, fingerprint, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=int(os.environ.get("TP", "1")))
    ap.add_argument("--workload", default="interference", choices=["interference", "short_only", "poisson"])
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--ttft-slo", type=float, default=1.0, help="秒")
    ap.add_argument("--tpot-slo", type=float, default=0.05, help="秒；32B TP=2 不加负载时 TPOT 就有约 65 ms，要放宽")
    ap.add_argument("--json")
    ap.add_argument("--extra", default="{}", help="M2：额外的 LLM(...) 参数，JSON，例如 '{\"async_scheduling\": false}'")
    ap.add_argument("--profile-window", default="", help="M2：例如 20,40，这段时间里开 vLLM 的 torch profiler")
    ap.add_argument("--torch-dir", default="")
    args = ap.parse_args()
    extra = json.loads(args.extra)
    win = [float(x) for x in args.profile_window.split(",")] if args.profile_window else None
    if win:
        extra["profiler_config"] = dict(profiler="torch", torch_profiler_dir=args.torch_dir,
                                        torch_profiler_with_stack=False, torch_profiler_activities=["CUDA"])
    prof_state = 0

    reqs = make_workload(args.workload, rate=args.rate, duration=args.duration)
    print(fingerprint(args.workload, reqs), flush=True)
    print(f"[config] engine=vllm budget={args.budget} tp={args.tp} extra={args.extra}", flush=True)

    llm = LLM(os.path.expanduser(args.model), tensor_parallel_size=args.tp, max_model_len=10240,
              gpu_memory_utilization=args.mem, max_num_seqs=512, max_num_batched_tokens=args.budget,
              enable_prefix_caching=True, **extra)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    engine = llm.llm_engine

    token_times = [[] for _ in reqs]
    t0 = time.perf_counter()
    i = 0
    unfinished = 0
    while i < len(reqs) or unfinished:
        now = time.perf_counter() - t0
        while i < len(reqs) and reqs[i][0] <= now:
            _, prompt, max_tokens, _ = reqs[i]
            sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=max_tokens,
                                output_kind=RequestOutputKind.DELTA)
            engine.add_request(str(i), dict(prompt_token_ids=prompt), sp)
            unfinished += 1
            i += 1
        if not unfinished:
            time.sleep(max(0.0, reqs[i][0] - (time.perf_counter() - t0)))
            continue
        if win and prof_state == 0 and now >= win[0]:
            llm.start_profile()
            prof_state = 1
        if win and prof_state == 1 and now >= win[1]:
            llm.stop_profile()
            prof_state = 2
        outs = engine.step()
        now = time.perf_counter() - t0
        for o in outs:
            k = int(o.request_id)
            token_times[k].extend([now] * len(o.outputs[0].token_ids))
            if o.finished:
                unfinished -= 1
    elapsed = time.perf_counter() - t0

    assert all(len(t) == r[2] for t, r in zip(token_times, reqs)), "missing tokens"
    out = report(reqs, token_times, elapsed, ttft_slo=args.ttft_slo, tpot_slo=args.tpot_slo)
    if args.json:
        out.update(vars(args), engine="vllm")
        with open(args.json, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
