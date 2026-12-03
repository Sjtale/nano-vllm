"""M1 实验的负载和指标，nano-vllm（bench_m1.py）和 vLLM（bench_m1_vllm.py）共用。

负载（请求都带到达时间，压测循环按墙钟时间把请求加进引擎，模拟在线到达）：
- interference：64 个短请求（prompt 128–512、输出 256）在 t=0 到达；4 个 8K 长 prompt（输出 32）在
  t=1/2/3/4 s 到达，这时短请求正在 decode。长 prompt 的 prefill 会不会把短请求的 decode 卡住，就是 M1 要看的
- short_only：只有上面的 64 个短请求，作为「没有干扰」的基线
- poisson：泊松到达，90% 短请求（prompt 256–1024、输出 128–256）+ 10% 8K 长请求（输出 64），用来扫 goodput

指标（只统计短请求，长请求单独报 TTFT）：
- TPOT：每个请求 (最后一个 token 时间 - 第一个 token 时间) / (输出数 - 1)，和 vLLM bench 的定义相同
- ITL（inter-token latency）：相邻两个 token 的间隔，所有短请求的所有间隔放在一起取分位数，最能看出「卡一下」
- TTFT：第一个 token 时间 - 到达时间
"""
from random import Random

LONG_LEN = 8192


def make_workload(name: str, rate: float = 1.0, duration: float = 60.0, seed: int = 0, num_short: int = 64):
    """返回 [(arrival_s, prompt_token_ids, max_tokens, kind)]，kind 是 'short' 或 'long'。"""
    rng = Random(seed)
    reqs = []
    if name in ("interference", "short_only"):
        for _ in range(num_short):
            reqs.append((0.0, [rng.randint(0, 10000) for _ in range(rng.randint(128, 512))], 256, "short"))
        longs = [(t, [rng.randint(0, 10000) for _ in range(LONG_LEN)], 32, "long") for t in (1.0, 2.0, 3.0, 4.0)]
        if name == "interference":
            reqs += longs
    elif name == "poisson":
        t = 0.0
        while True:
            t += rng.expovariate(rate)
            if t > duration:
                break
            if rng.random() < 0.1:
                reqs.append((t, [rng.randint(0, 10000) for _ in range(LONG_LEN)], 64, "long"))
            else:
                reqs.append((t, [rng.randint(0, 10000) for _ in range(rng.randint(256, 1024))],
                             rng.randint(128, 256), "short"))
    else:
        raise ValueError(name)
    reqs.sort(key=lambda r: r[0])
    return reqs


def fingerprint(name, reqs):
    return (f"[workload] {name} reqs={len(reqs)} long={sum(r[3] == 'long' for r in reqs)} "
            f"prompt_tokens={sum(len(r[1]) for r in reqs)} output_tokens={sum(r[2] for r in reqs)}")


def percentile(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def report(reqs, token_times, elapsed, ttft_slo=1.0, tpot_slo=0.05):
    """token_times[i]：第 i 个请求每个输出 token 的时间（相对 t0，秒）。打印并返回指标 dict。"""
    out = {}
    short = [i for i, r in enumerate(reqs) if r[3] == "short"]
    long_ = [i for i, r in enumerate(reqs) if r[3] == "long"]
    tpot = [(token_times[i][-1] - token_times[i][0]) / (len(token_times[i]) - 1) for i in short]
    itl = [b - a for i in short for a, b in zip(token_times[i], token_times[i][1:])]
    ttft_s = [token_times[i][0] - reqs[i][0] for i in short]
    ttft_l = [token_times[i][0] - reqs[i][0] for i in long_]
    out_tokens = sum(len(t) for t in token_times)
    out.update(throughput=out_tokens / elapsed, elapsed=elapsed,
               tpot_p50=percentile(tpot, 50) * 1e3, tpot_p95=percentile(tpot, 95) * 1e3,
               itl_p50=percentile(itl, 50) * 1e3, itl_p95=percentile(itl, 95) * 1e3,
               itl_p99=percentile(itl, 99) * 1e3, itl_max=max(itl) * 1e3,
               ttft_short_p50=percentile(ttft_s, 50), ttft_short_p95=percentile(ttft_s, 95),
               ttft_long_mean=sum(ttft_l) / len(ttft_l) if ttft_l else float("nan"),
               ttft_long_max=max(ttft_l) if ttft_l else float("nan"))
    # goodput：TTFT 和 TPOT 都满足 SLO 的请求占比（长请求只看 TTFT 不现实，这里所有请求统一用同一个 SLO）
    ok = 0
    for i, r in enumerate(reqs):
        tt = token_times[i]
        t_ttft = tt[0] - r[0]
        t_tpot = (tt[-1] - tt[0]) / max(len(tt) - 1, 1)
        ok += t_ttft < ttft_slo and t_tpot < tpot_slo
    out["goodput_frac"] = ok / len(reqs)
    out["goodput_rps"] = ok / elapsed
    print(f"Total: {out_tokens}tok, Time: {elapsed:.2f}s, Throughput: {out['throughput']:.1f}tok/s")
    print(f"[short] TPOT p50={out['tpot_p50']:.1f}ms p95={out['tpot_p95']:.1f}ms | "
          f"ITL p50={out['itl_p50']:.1f} p95={out['itl_p95']:.1f} p99={out['itl_p99']:.1f} max={out['itl_max']:.1f}ms | "
          f"TTFT p50={out['ttft_short_p50']:.2f}s p95={out['ttft_short_p95']:.2f}s")
    if long_:
        print(f"[long] TTFT mean={out['ttft_long_mean']:.2f}s max={out['ttft_long_max']:.2f}s")
    print(f"[goodput] SLO TTFT<{ttft_slo}s & TPOT<{tpot_slo * 1e3:.0f}ms: {ok}/{len(reqs)} = {out['goodput_frac']:.3f}, "
          f"{out['goodput_rps']:.2f} req/s", flush=True)
    return out
