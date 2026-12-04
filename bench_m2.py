"""M2 实验（nano-vllm）：固定 batch 下 TP=1/2/4 的 TPOT 和吞吐。

    CUDA_VISIBLE_DEVICES=2 python bench_m2.py --tp 1 --batch 1 16 64
    CUDA_VISIBLE_DEVICES=2,3 python bench_m2.py --tp 2 --batch 1 16 64 --label same_numa
    CUDA_VISIBLE_DEVICES=2,3 MODEL=~/models/Qwen3-32B python bench_m2.py --tp 2

一个引擎实例里依次跑每个 batch（负载见 m2_workloads.py），默认调度（上游），decode 走 CUDA Graph。
"""
import argparse
import json
import os
import time

from nanovllm import LLM, SamplingParams
from m2_workloads import make_batch, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=2, help="每个 batch 跑几次，取 TPOT 最小的一次")
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    args = ap.parse_args()
    print(f"[config] engine=nano-vllm model={args.model} tp={args.tp} eager={args.eager} label={args.label} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)

    llm = LLM(os.path.expanduser(args.model), enforce_eager=bool(args.eager), max_model_len=2048,
              tensor_parallel_size=args.tp, gpu_memory_utilization=args.mem, enable_prefix_caching=False)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)

    for b in args.batch:
        best = None
        for r in range(args.repeat):
            prompts = make_batch(b, args.prompt_len, seed=r)
            seqs = []
            t0 = time.perf_counter()
            for p in prompts:
                llm.add_request(p, SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.output_len))
                seqs.append(llm.scheduler.waiting[-1])
            while not llm.is_finished():
                llm.step()
            elapsed = time.perf_counter() - t0
            out = summarize([s.token_times for s in seqs], t0, elapsed, b, args.output_len)
            if best is None or out["tpot_ms"] < best["tpot_ms"]:
                best = out
        print(f"[result] batch={b} TPOT={best['tpot_ms']:.2f} ms (P50 {best['tpot_p50_ms']:.2f}) "
              f"TTFT={best['ttft_ms']:.0f} ms throughput={best['throughput']:.0f} tok/s "
              f"decode_throughput={best['decode_throughput']:.0f} tok/s", flush=True)
        if args.json:
            best.update(engine="nano-vllm", model=os.path.basename(os.path.expanduser(args.model)), tp=args.tp,
                        eager=args.eager, label=args.label, gpus=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            with open(args.json, "a") as f:
                f.write(json.dumps(best) + "\n")


if __name__ == "__main__":
    main()
