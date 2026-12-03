"""M1 正确性：开 / 关混合调度（以及 M1 的几个 BlockManager 开关），greedy 输出是否一致。

    # 每个配置跑一次，结果写 json（一个进程只能建一个引擎）
    python test_m1_correctness.py --out /tmp/up.json
    python test_m1_correctness.py --out /tmp/mixed.json --mixed 1
    python test_m1_correctness.py --compare /tmp/up.json /tmp/mixed.json

负载：16 个短请求一开始就到，3 个 3000 token 的长请求分别在第 4 / 8 / 12 步到达（按步数而不是时间，
保证两次运行的到达顺序完全一样）；max_num_batched_tokens=1024，所以两种调度都会切块，混合调度下会出现
「decode + 多个请求的 chunk」的混合步。另外有 8 个请求共享 600 token 前缀，覆盖 prefix cache 命中后的切块。

bf16 下不同 batch 组成会让 GEMM / attention 选不同的 kernel，结果在最后几位上不同，greedy 遇到 top1 和 top2
几乎打平的位置就可能分叉。所以除了逐 token 比较，还记录每个位置的 top1 - top2 logit 差：分叉点的差应当在
bf16 噪声量级（远小于平均值）。同时跑一组「上游 eager vs 上游 CUDA Graph」，作为同一个调度器换 kernel 时的噪声基线。
"""
import argparse
import json
import os
from random import Random

from nanovllm import LLM, SamplingParams


def make_requests():
    rng = Random(1)
    reqs = []    # (arrive_step, prompt)
    for _ in range(16):
        reqs.append((0, [rng.randint(0, 10000) for _ in range(rng.randint(50, 400))]))
    shared = [rng.randint(0, 10000) for _ in range(600)]
    for i in range(8):
        reqs.append((2 + i % 2, shared + [rng.randint(0, 10000) for _ in range(rng.randint(20, 200))]))
    for step in (4, 8, 12):
        reqs.append((step, [rng.randint(0, 10000) for _ in range(3000)]))
    return reqs


def run(args):
    llm = LLM(os.path.expanduser(args.model), enforce_eager=bool(args.eager), max_model_len=4096,
              max_num_batched_tokens=args.budget, gpu_memory_utilization=args.mem,
              enable_mixed_batching=bool(args.mixed), hash_at_schedule=bool(args.hash_at_schedule),
              free_uncached_first=bool(args.free_uncached_first), defer_shared_prefix=bool(args.defer),
              record_logit_gap=True)
    reqs = make_requests()
    sp = SamplingParams(temperature=0, ignore_eos=True, max_tokens=args.max_tokens)
    seqs = [None] * len(reqs)
    step = 0
    while True:
        for i, (t, p) in enumerate(reqs):
            if t == step:
                llm.add_request(p, sp)
                seqs[i] = llm.scheduler.waiting[-1]
        if llm.is_finished() and step > max(t for t, _ in reqs):
            break
        if not llm.is_finished():
            llm.step()
        step += 1
    s = llm.scheduler.stats
    print(f"[sched] steps={step} prefill_steps={s['prefill_steps']} mixed_steps={s['mixed_steps']} "
          f"decode_steps={s['decode_steps']} preempt={s['num_preempt']} hit_tokens={s['hit_tokens']}")
    json.dump(dict(tokens=[q.completion_token_ids for q in seqs], gaps=[q.logit_gaps for q in seqs],
                   stats={k: v for k, v in s.items() if not isinstance(v, set)}), open(args.out, "w"))


def compare(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    n = len(a["tokens"])
    same = 0
    all_gaps = [g for gs in a["gaps"] for g in gs]
    mean_gap = sum(all_gaps) / len(all_gaps)
    print(f"{a_path} vs {b_path}: mean top1-top2 gap = {mean_gap:.3f}")
    for i in range(n):
        ta, tb = a["tokens"][i], b["tokens"][i]
        if ta == tb:
            same += 1
            continue
        k = next(j for j in range(len(ta)) if ta[j] != tb[j])
        print(f"  req {i:2d}: diverges at token {k:3d}/{len(ta)}, gap a={a['gaps'][i][k]:.4f} b={b['gaps'][i][k]:.4f}")
    print(f"identical: {same}/{n}")
    return same == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--mixed", type=int, default=0)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--hash-at-schedule", type=int, default=0)
    ap.add_argument("--free-uncached-first", type=int, default=0)
    ap.add_argument("--defer", type=int, default=0)
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
