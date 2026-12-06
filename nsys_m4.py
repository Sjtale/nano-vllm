"""M4 的 nsys：纯 prefill 步 / 纯 decode 步里各类 kernel 的时间占比（换 kernel 前后各录一次）。

    NANOVLLM_KERNELS=all nsys profile -t cuda,nvtx -s none --cpuctxsw=none --cuda-graph-trace=node \\
        --capture-range=cudaProfilerApi --capture-range-end=stop -o m4_all_decode -f true \\
        python nsys_m4.py --phase decode --batch 64
    nsys export --type sqlite -o m4_all_decode.sqlite -f true m4_all_decode.nsys-rep
    python m4/nsys_share.py m4_all_decode.sqlite --steps 20
"""
import argparse
import os
from random import Random

from nanovllm import LLM, SamplingParams
from m2_workloads import make_batch
from nsys_m1 import step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--phase", choices=["prefill", "decode"], default="decode")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--prompt-len", type=int, default=1024, help="prefill：每条 prompt 长度")
    ap.add_argument("--steps", type=int, default=20)
    args = ap.parse_args()

    llm = LLM(os.path.expanduser(args.model), max_model_len=4096, enable_prefix_caching=False,
              max_num_batched_tokens=max(16384, args.batch * args.prompt_len))
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    if args.phase == "decode":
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
    else:
        rng = Random(0)
        sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=1)
        for r in range(args.steps + 2):        # 前两步是热身（Triton autotune / 编译），不录
            for _ in range(args.batch):
                llm.add_request([rng.randint(0, 10000) for _ in range(args.prompt_len)], sp)
            if r == 2:
                llm.model_runner.call("profiler", True)
            kind, _, _ = step(llm)
            assert kind == "prefill" and llm.is_finished()
        llm.model_runner.call("profiler", False)


if __name__ == "__main__":
    main()
