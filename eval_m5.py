"""M5 精度评估：FP8 KV vs bf16 KV。

    # 1) bf16 生成参考输出（greedy，遇到 EOS 停）
    CUDA_VISIBLE_DEVICES=2 python eval_m5.py --ref m5/ref.json
    # 2) 某个配置在「同样的历史」下 teacher forcing：逐位置算参考 token 的 log 概率、top1 是否命中；同时自由生成看分叉位置
    CUDA_VISIBLE_DEVICES=2 NANOVLLM_KV_DTYPE=fp8 python eval_m5.py --eval m5/ref.json --label fp8_calib

为什么要 teacher forcing：自由生成一旦在某个位置分叉，后面就是两段不同的文本，没法逐 token 比。强制两边都喂参考 token，
每个位置的历史完全相同，差别只来自 KV 的精度。指标：
- ΔNLL：参考 token 的平均负 log 概率，fp8 减 bf16（越接近 0 越好；换算成困惑度比 = exp(ΔNLL)）
- top1 一致率：模型自己的 argmax 等于参考 token 的比例（bf16 自己跑是 100%，除了打平的位置）
注意：纯 prefill 步的 attention 用的是刚算出来的 bf16 K/V，不读 cache，所以 prompt 部分不受 FP8 影响；
从第一个 decode 步开始，读的才是量化后的 cache —— prompt 越长，被量化的 KV 越多。
"""
import argparse
import json
import os
from statistics import mean

from transformers import AutoTokenizer

from nanovllm import LLM, SamplingParams

QUESTIONS = [
    "用三段话解释 TCP 的拥塞控制，包括慢启动、拥塞避免和快速恢复。",
    "Write a Python function that merges overlapping intervals, then explain its time complexity.",
    "一个水池有两个进水管和一个出水管，甲管 6 小时注满，乙管 8 小时注满，丙管 12 小时放空。三管齐开，几小时注满？请写出步骤。",
    "Summarize the causes and consequences of the 2008 financial crisis in about 200 words.",
    "解释一下 Transformer 里多头注意力的计算过程，并说明为什么要除以根号 d。",
    "Translate into English and keep the tone: 秋天的风吹过空荡荡的站台，最后一班车早已开走，他却还站在那里。",
    "List five differences between processes and threads in operating systems, with one example each.",
    "写一个 SQL 查询：找出每个部门工资最高的前三名员工，表结构是 employees(id, name, dept_id, salary)。",
    "What is the derivative of x^x? Show the steps using logarithmic differentiation.",
    "给一个刚入门的同学写一份学习 CUDA 编程的两周计划，每天一行。",
    "Explain the difference between optimistic and pessimistic concurrency control in databases.",
    "用通俗的语言解释为什么天空是蓝色的，而日落时是红色的。",
]


def long_prompts(tok, max_tokens=3000):
    """长上下文：拿仓库里的源码 / README 当材料（和 FP8 校准文本无关），让模型做总结或回答问题"""
    out = []
    for path, q in (("nanovllm/engine/model_runner.py", "上面是一个推理引擎的源码。请逐个说明每个方法的作用，并指出 CUDA Graph 是在哪里捕获和回放的。"),
                    ("README.md", "Based on the document above, explain what this project is, how to install it, and what its benchmark shows.")):
        body = open(path).read()
        ids = tok.encode(body)[:max_tokens]
        out.append(tok.decode(ids) + "\n\n" + q)
    return out


def chat(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return tok.encode(s, add_special_tokens=False)


def make_llm(args):
    return LLM(os.path.expanduser(args.model), max_model_len=4096, enforce_eager=bool(args.eager),
               record_logit_gap=True, enable_prefix_caching=False, gpu_memory_utilization=args.mem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("MODEL", "~/models/Qwen3-8B"))
    ap.add_argument("--ref")
    ap.add_argument("--eval")
    ap.add_argument("--label", default="")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--eager", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--json")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(os.path.expanduser(args.model))
    prompts = [chat(tok, q) for q in QUESTIONS] + [chat(tok, p) for p in long_prompts(tok)]
    llm = make_llm(args)

    if args.ref:
        outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=args.max_tokens), use_tqdm=False)
        json.dump(dict(prompts=prompts, tokens=[o["token_ids"] for o in outs]), open(args.ref, "w"))
        print(f"[ref] {len(prompts)} prompts, prompt tokens {[len(p) for p in prompts]}, "
              f"output tokens {[len(o['token_ids']) for o in outs]}")
        return

    ref = json.load(open(args.eval))
    # teacher forcing
    seqs = []
    for p, t in zip(ref["prompts"], ref["tokens"]):
        llm.add_request(p, SamplingParams(temperature=0, ignore_eos=True, max_tokens=len(t)))
        s = llm.scheduler.waiting[-1]
        s.forced = t
        seqs.append(s)
    while not llm.is_finished():
        llm.step()
    # 自由生成（greedy），看和参考在哪分叉
    outs = llm.generate(ref["prompts"], [SamplingParams(temperature=0, ignore_eos=True, max_tokens=len(t)) for t in ref["tokens"]],
                        use_tqdm=False)

    rows = []
    for i, (s, o, t) in enumerate(zip(seqs, outs, ref["tokens"])):
        lps = [lp for lp, _ in s.forced_lp]
        hit = [h for _, h in s.forced_lp]
        free = o["token_ids"]
        div = next((j for j in range(len(t)) if free[j] != t[j]), len(t))
        rows.append(dict(i=i, prompt_len=len(ref["prompts"][i]), n=len(t), nll=-mean(lps), top1=mean(hit), diverge=div))
    nll = mean(r["nll"] for r in rows)
    top1 = sum(r["top1"] * r["n"] for r in rows) / sum(r["n"] for r in rows)
    same = sum(r["diverge"] == r["n"] for r in rows)
    long = [r for r in rows if r["prompt_len"] > 1000]
    print(f"[{args.label}] NLL={nll:.4f} top1={top1:.4%} free-run identical {same}/{len(rows)} | "
          f"long-ctx NLL={mean(r['nll'] for r in long):.4f} top1={mean(r['top1'] for r in long):.4%}")
    for r in rows:
        print(f"  #{r['i']:2d} prompt {r['prompt_len']:5d} out {r['n']:4d}: NLL {r['nll']:.4f} top1 {r['top1']:.3%} "
              f"diverge@{r['diverge']}")
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps(dict(label=args.label, nll=nll, top1=top1, same=same, rows=rows)) + "\n")


if __name__ == "__main__":
    main()
