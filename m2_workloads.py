"""M2 的负载：固定 batch。b 个请求同时提交，prompt 都是 512 个随机 token，都输出 256 个 token（ignore_eos），
所以整个 decode 阶段 batch 一直是 b，TPOT 就是「batch = b 时一步 decode 的时间」。nano-vllm（bench_m2.py）
和 vLLM（bench_m2_vllm.py）共用。

指标：
- TPOT：每个请求 (最后一个 token 时间 - 第一个 token 时间) / (输出数 - 1)，取所有请求的平均和 P50
- 吞吐：b × 输出长度 / 从提交到全部结束的时间（含 prefill）；decode 吞吐 = b / TPOT
"""
from random import Random
from statistics import mean, median


def make_batch(b: int, prompt_len: int = 512, seed: int = 0):
    rng = Random(seed)
    return [[rng.randint(0, 10000) for _ in range(prompt_len)] for _ in range(b)]


def summarize(token_times, t_submit, elapsed, b, output_len):
    assert all(len(t) == output_len for t in token_times), "missing tokens"
    tpot = [(t[-1] - t[0]) / (len(t) - 1) for t in token_times]
    ttft = [t[0] - t_submit for t in token_times]
    return dict(batch=b, tpot_ms=mean(tpot) * 1e3, tpot_p50_ms=median(tpot) * 1e3,
                ttft_ms=mean(ttft) * 1e3, elapsed_s=elapsed,
                throughput=b * output_len / elapsed, decode_throughput=b / mean(tpot))
