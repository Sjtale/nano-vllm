"""M1 的 nsys 时间线：64 个短请求在 decode，插入一个 8K prompt，对比上游和混合调度每一步的时间花在哪。

    nsys profile -t cuda,nvtx -s none --cpuctxsw=none --cuda-graph-trace=node \\
        --capture-range=cudaProfilerApi --capture-range-end=stop -o m1_mixed -f true \\
        python nsys_m1.py --mixed 1 --budget 2048
    nsys stats -q -r nvtx_sum,nvtx_gpu_proj_sum m1_mixed.nsys-rep

每一步用 NVTX 标成 decode / mixed / prefill（这一步有没有 decode、有没有 prefill token），里面再分
schedule / run / postprocess 三段。只录插入长 prompt 前后的几十步（cudaProfilerStart / Stop）。
"""
import argparse
import os

import torch
from torch.cuda import nvtx

from nanovllm import LLM, SamplingParams
from m1_workloads import make_workload


def step(llm):
    sched = llm.scheduler
    nvtx.range_push("schedule")
    seqs, is_prefill = sched.schedule()
    nvtx.range_pop()
    n_dec = sum(not s.is_prefill for s in seqs)
    n_pre = sum(s.num_scheduled_tokens for s in seqs if s.is_prefill)
    kind = "decode" if not is_prefill else ("mixed" if n_dec else "prefill")
    nvtx.range_push(f"run_{kind}")
    token_ids = llm.model_runner.call("run", seqs, is_prefill)
    nvtx.range_pop()
    nvtx.range_push("postprocess")
    sched.postprocess(seqs, token_ids, is_prefill)
    nvtx.range_pop()
    return kind, n_dec, n_pre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--mixed", type=int, default=1)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=40, help="插入长 prompt 之后录多少步")
    ap.add_argument("--tp", type=int, default=1, help="M2：TP>1 时每个 rank 都开关 capture range")
    args = ap.parse_args()

    reqs = make_workload("interference")
    shorts = [r for r in reqs if r[3] == "short"]
    long_prompt = next(r[1] for r in reqs if r[3] == "long")

    llm = LLM(os.path.expanduser(args.model), max_model_len=10240, max_num_batched_tokens=args.budget,
              tensor_parallel_size=args.tp,
              enable_mixed_batching=bool(args.mixed))
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    for _, p, n, _ in shorts:
        llm.add_request(p, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=n))
    # 先把短请求的 prefill 跑完，进入稳定的 decode
    while llm.scheduler.waiting or any(s.is_prefill for s in llm.scheduler.running):
        llm.step()
    for _ in range(20):
        llm.step()

    llm.model_runner.call("profiler", True)
    for _ in range(5):                 # 插入前的纯 decode
        print(step(llm))
    llm.add_request(long_prompt, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=8))
    for _ in range(args.steps):
        print(step(llm))
    llm.model_runner.call("profiler", False)


if __name__ == "__main__":
    main()
