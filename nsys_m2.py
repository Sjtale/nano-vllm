"""M2 的 nsys 时间线：固定 batch 的纯 decode，看 TP 时每一步里 NCCL 占多少。

    nsys profile -t cuda,nvtx -s none --cpuctxsw=none --cuda-graph-trace=node \\
        --capture-range=cudaProfilerApi --capture-range-end=stop -o m2_8b_tp2_b64 -f true \\
        python nsys_m2.py --tp 2 --batch 64
    nsys export --type sqlite -o m2_8b_tp2_b64.sqlite -f true m2_8b_tp2_b64.nsys-rep
    python m2/nsys_nccl.py m2_8b_tp2_b64.sqlite

混合步（decode + 2048 token 的 prefill chunk）用 nsys_m1.py --tp 2。
"""
import argparse
import os

from nanovllm import LLM, SamplingParams
from m2_workloads import make_batch
from nsys_m1 import step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    llm = LLM(os.path.expanduser(args.model), max_model_len=2048, tensor_parallel_size=args.tp,
              enforce_eager=bool(args.eager), enable_prefix_caching=False)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    for p in make_batch(args.batch):
        llm.add_request(p, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.steps + 40))
    while llm.scheduler.waiting:
        llm.step()
    for _ in range(10):
        llm.step()
    llm.model_runner.call("profiler", True)
    for _ in range(args.steps):
        step(llm)
    llm.model_runner.call("profiler", False)


if __name__ == "__main__":
    main()
