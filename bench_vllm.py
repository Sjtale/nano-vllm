"""vLLM 跑和 bench.py 完全相同的负载（同一个随机种子、同样的调用顺序），用于 M0 基线对比。

用法（conda 环境 vllm）：
    CUDA_VISIBLE_DEVICES=0 MODEL=~/models/Qwen3-8B TP=1 python bench_vllm.py
"""
import os
import time
from random import randint, seed

from vllm import LLM, SamplingParams


def main():
    # 负载生成和 bench.py 逐行一致，保证 prompt 和输出长度完全相同
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 1024

    # 负载要在创建引擎之前生成：引擎初始化可能会消耗全局 random（容器里的 vLLM 就会），负载就变了
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    print(f"[workload] seqs={num_seqs} prompt_tokens={sum(map(len, prompt_token_ids))} "
          f"output_tokens={sum(sp.max_tokens for sp in sampling_params)}", flush=True)

    path = os.path.expanduser(os.environ.get("MODEL", "~/models/Qwen3-8B"))
    tp = int(os.environ.get("TP", "1"))
    # 引擎参数对齐 nano-vllm 的默认值（config.py）
    llm = LLM(
        path,
        tensor_parallel_size=tp,
        max_model_len=4096,
        gpu_memory_utilization=0.9,
        max_num_seqs=512,
        max_num_batched_tokens=16384,
        enforce_eager=False,
    )

    prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = time.time() - t
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
