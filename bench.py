import os
import time
from random import randint, seed
from nanovllm import LLM, SamplingParams
# from vllm import LLM, SamplingParams


def main():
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
    llm = LLM(path, enforce_eager=False, max_model_len=4096, tensor_parallel_size=tp)

    # uncomment the following line for vllm
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    llm.generate(["Benchmark: "], SamplingParams())
    llm.scheduler.reset_stats()
    t = time.time()
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    t = (time.time() - t)
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    throughput = total_tokens / t
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")
    s = llm.scheduler.stats
    avg = s["decode_seqs"] / max(s["decode_steps"], 1)
    print(f"[sched] prefill_steps={s['prefill_steps']} decode_steps={s['decode_steps']} "
          f"avg_decode_batch={avg:.1f} max_decode_batch={s['max_decode_batch']} preempt={s['num_preempt']}")


if __name__ == "__main__":
    main()
