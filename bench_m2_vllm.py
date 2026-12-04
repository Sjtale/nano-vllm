"""M2 实验（vLLM 0.34，conda 环境 vllm）：和 bench_m2.py 相同的固定 batch 负载。

    CUDA_VISIBLE_DEVICES=2,3 MODEL=~/models/Qwen3-32B python bench_m2_vllm.py --tp 2 2>&1 | tee vllm.log
    grep -i "all.reduce\\|allreduce\\|p2p" vllm.log      # 看用的是哪种 AllReduce

和 bench_m1_vllm.py 一样直接驱动 llm.llm_engine：一次 add 完 b 个请求，循环 step()，输出用 DELTA 模式，
每个新 token 记前端收到它的时间。
"""
import argparse
import json
import os
import time

from vllm import LLM, SamplingParams
from vllm.sampling_params import RequestOutputKind
from m2_workloads import make_batch, summarize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    ap.add_argument("--extra", default="{}", help="额外的 LLM(...) 参数，JSON，例如 '{\"disable_custom_all_reduce\": true}'")
    args = ap.parse_args()
    print(f"[config] engine=vllm model={args.model} tp={args.tp} label={args.label} extra={args.extra} "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)

    llm = LLM(os.path.expanduser(args.model), tensor_parallel_size=args.tp, max_model_len=2048,
              gpu_memory_utilization=args.mem, enable_prefix_caching=False, **json.loads(args.extra))
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    engine = llm.llm_engine

    rid = 0
    for b in args.batch:
        best = None
        for r in range(args.repeat):
            prompts = make_batch(b, args.prompt_len, seed=r)
            token_times = {}
            t0 = time.perf_counter()
            for p in prompts:
                sp = SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=args.output_len,
                                    output_kind=RequestOutputKind.DELTA)
                engine.add_request(str(rid), dict(prompt_token_ids=p), sp)
                token_times[str(rid)] = []
                rid += 1
            unfinished = b
            while unfinished:
                outs = engine.step()
                now = time.perf_counter()
                for o in outs:
                    token_times[o.request_id].extend([now] * len(o.outputs[0].token_ids))
                    if o.finished:
                        unfinished -= 1
            elapsed = time.perf_counter() - t0
            out = summarize(list(token_times.values()), t0, elapsed, b, args.output_len)
            if best is None or out["tpot_ms"] < best["tpot_ms"]:
                best = out
        print(f"[result] batch={b} TPOT={best['tpot_ms']:.2f} ms (P50 {best['tpot_p50_ms']:.2f}) "
              f"TTFT={best['ttft_ms']:.0f} ms throughput={best['throughput']:.0f} tok/s "
              f"decode_throughput={best['decode_throughput']:.0f} tok/s", flush=True)
        if args.json:
            best.update(engine="vllm", model=os.path.basename(os.path.expanduser(args.model)), tp=args.tp,
                        label=args.label, extra=args.extra, gpus=os.environ.get("CUDA_VISIBLE_DEVICES", ""))
            with open(args.json, "a") as f:
                f.write(json.dumps(best) + "\n")


if __name__ == "__main__":
    main()
