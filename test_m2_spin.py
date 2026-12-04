"""M2 正确性：spin 模式只改 rank 0 → rank 1+ 的通知方式，计算完全相同，greedy 输出应逐 token 一致。

    CUDA_VISIBLE_DEVICES=2,3 NANOVLLM_SPIN=0 python test_m2_spin.py --out spin0.json
    CUDA_VISIBLE_DEVICES=2,3 NANOVLLM_SPIN=1 python test_m2_spin.py --out spin1.json
    python test_m2_spin.py --compare spin0.json spin1.json
"""
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        a, b = (json.load(open(f)) for f in args.compare)
        same = sum(x == y for x, y in zip(a, b))
        print(f"{same}/{len(a)} 个请求逐 token 一致")
        sys.exit(0 if same == len(a) else 1)

    from nanovllm import LLM, SamplingParams
    from m2_workloads import make_batch
    llm = LLM(os.path.expanduser(args.model), tensor_parallel_size=args.tp, max_model_len=2048,
              enable_prefix_caching=False)
    prompts = make_batch(16, 256) + make_batch(8, 1000, seed=1)
    outs = llm.generate(prompts, SamplingParams(temperature=0, ignore_eos=True, max_tokens=128), use_tqdm=False)
    json.dump([o["token_ids"] for o in outs], open(args.out, "w"))
    print(f"SPIN={os.environ.get('NANOVLLM_SPIN', '0')} 写出 {len(outs)} 个请求")


if __name__ == "__main__":
    main()
