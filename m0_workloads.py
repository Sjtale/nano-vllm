"""M0 实验的负载，nano-vllm 和 vLLM 的脚本共用，保证两边完全相同。

- random：和 bench.py 一样（seed 0，256 个请求，输入 100–1024、输出 100–1024 个随机 token），num_seqs 可调
- shared：所有请求带同一段 2048 token 的「system prompt」，后面接 100–1024 个各不相同的 token，输出固定 128
"""
from random import Random

SHARED_PREFIX_LEN = 2048


def make_workload(name: str, num_seqs: int = 256):
    """返回 (prompts, max_tokens)，prompts 是 token id 列表的列表。

    用独立的 Random(0)，不碰全局 random：引擎初始化消耗全局随机状态也不会影响负载。
    """
    rng = Random(0)
    if name == "random":
        # 调用顺序和 bench.py 一致：先生成全部 prompt，再生成全部输出长度
        prompts = [[rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))] for _ in range(num_seqs)]
        max_tokens = [rng.randint(100, 1024) for _ in range(num_seqs)]
    elif name == "shared":
        prefix = [rng.randint(0, 10000) for _ in range(SHARED_PREFIX_LEN)]
        prompts = [prefix + [rng.randint(0, 10000) for _ in range(rng.randint(100, 1024))] for _ in range(num_seqs)]
        max_tokens = [128] * num_seqs
    else:
        raise ValueError(name)
    return prompts, max_tokens


def fingerprint(name, prompts, max_tokens):
    return (f"[workload] {name} seqs={len(prompts)} prompt_tokens={sum(map(len, prompts))} "
            f"output_tokens={sum(max_tokens)}")


def percentile(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
