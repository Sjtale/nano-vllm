"""M2：vLLM 0.34 的固定 batch 纯 decode（和 nsys_m2.py 相同的负载），统计每步 NCCL 占多少。

用 vLLM 自带的 torch profiler，每个 rank 写一个 trace，再用 m2/torch_trace_nccl.py 统计：
    CUDA_VISIBLE_DEVICES=2,3 MODEL=~/models/Qwen3-32B python nsys_m2_vllm.py --tp 2 --batch 64 --torch-dir ~/bench/m2/vt/32b_b64
    python m2/torch_trace_nccl.py ~/bench/m2/vt/32b_b64 --steps 20

为什么不用 nsys（试过，记在这里）：
- NCCL 2.28 初始化时注册 NVTX payload 枚举（nvtxPayloadEnumRegister），在 nsys 的 NVTX 注入下段错误
  （pynccl 的 ncclGetUniqueId 里），要设 NCCL_NVTX_DISABLE=1。nano-vllm 走 torch.distributed，没有触发
- 设了以后能跑完，但退出时 vLLM 强制 kill EngineCore 和 worker 进程，nsys 收不到它们的数据，报告是空的
- 不加 --torch-dir 时仍是 nsys 方式：profiler_config={"profiler": "cuda"}，worker 在 start_profile / stop_profile
  时调 cudaProfilerStart / Stop

disable_custom_all_reduce=True：这台机器没有 P2P，vLLM 本来就会禁用 custom all-reduce（日志里只用 PYNCCL），
显式关掉只是跳过启动时的 P2P 检测，不改变行为。
"""
import argparse
import os

from vllm import LLM, SamplingParams
from m2_workloads import make_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--torch-dir", default="", help="不用 nsys，改用 vLLM 的 torch profiler，每个 rank 写一个 trace 到这个目录")
    args = ap.parse_args()
    prof = dict(profiler="torch", torch_profiler_dir=args.torch_dir, torch_profiler_with_stack=False,
                torch_profiler_activities=["CUDA"]) if args.torch_dir else {"profiler": "cuda"}

    llm = LLM(os.path.expanduser(args.model), tensor_parallel_size=args.tp, max_model_len=2048,
              gpu_memory_utilization=0.9, enable_prefix_caching=False, disable_custom_all_reduce=True,
              profiler_config=prof)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    engine = llm.llm_engine
    for i, p in enumerate(make_batch(args.batch)):
        engine.add_request(str(i), dict(prompt_token_ids=p),
                           SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.steps + 60))
    for _ in range(15):     # prefill + 进入稳定 decode
        engine.step()
    llm.start_profile()
    n = 0
    for _ in range(args.steps):
        outs = engine.step()
        n += bool(outs)
    llm.stop_profile()
    print(f"[nsys] profiled {args.steps} engine steps, {n} with outputs")


if __name__ == "__main__":
    main()
