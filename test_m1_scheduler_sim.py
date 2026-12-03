"""M1 调度器的 CPU 模拟测试（不用 GPU、不加载模型）。

用一个「假 KV cache」检查调度和 BlockManager：每步先按 slot 把本步所有 token 的 (token, position) 写进去，
再对每个请求检查它要 attend 的 [0, end) 每个位置在 block_table 指向的 slot 里是不是自己的 (token, position)。
这和真实 forward 的顺序一样（每层先 store_kvcache 再做 attention），所以能查出 prefix cache 命中错块、
调度时登记 hash 之后块被提前复用、切块的 slot 算错、抢占后 block 泄漏等问题。

「模型」输出的 token 是 (前一个 token, 位置) 的确定函数，所以不同调度下每个请求的输出必须完全相同。

    python test_m1_scheduler_sim.py
"""
import itertools
from random import Random
from types import SimpleNamespace

from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams

BS = 256


def fake_next_token(prev, pos):
    return (prev * 31 + pos * 7) % 10007


def make_config(num_blocks, budget, **flags):
    cfg = dict(max_num_seqs=512, max_num_batched_tokens=budget, eos=-1, kvcache_block_size=BS,
               num_kvcache_blocks=num_blocks, enable_prefix_caching=True, enable_mixed_batching=False,
               hash_at_schedule=False, defer_shared_prefix=False, hash_decode_blocks=True,
               free_uncached_first=False)
    cfg.update(flags)
    return SimpleNamespace(**cfg)


def make_workload(seed):
    rng = Random(seed)
    shared = [rng.randint(0, 9999) for _ in range(rng.choice([300, 600, 1100]))]
    reqs = []
    for i in range(40):
        arrive = rng.randint(0, 60)
        if rng.random() < 0.15:
            prompt = [rng.randint(0, 9999) for _ in range(rng.randint(2000, 5000))]   # 长 prompt
        elif rng.random() < 0.4:
            prompt = shared + [rng.randint(0, 9999) for _ in range(rng.randint(1, 300))]
            if seed % 2:
                arrive = 0    # 奇数 seed：共享前缀的请求同一步到达，覆盖「同批互相命中」和 defer 的路径
        else:
            prompt = [rng.randint(0, 9999) for _ in range(rng.randint(1, 600))]
        reqs.append((arrive, prompt, rng.randint(1, 300)))
    return reqs


def simulate(reqs, cfg):
    Sequence.block_size = BS
    Sequence.counter = itertools.count()
    sched = Scheduler(cfg)
    kv = {}    # slot -> (token, position)
    seqs = [None] * len(reqs)
    step = 0
    while step <= max(r[0] for r in reqs) or not sched.is_finished():
        for i, (t, p, n) in enumerate(reqs):
            if t == step:
                seqs[i] = Sequence(p, SamplingParams(temperature=1.0, max_tokens=n, ignore_eos=True))
                sched.add(seqs[i])
        step += 1
        if sched.is_finished():
            continue
        batch, is_prefill = sched.schedule()
        assert batch
        if cfg.enable_mixed_batching:
            assert sum(s.num_scheduled_tokens for s in batch) <= cfg.max_num_batched_tokens
        else:
            assert is_prefill or all(s.num_scheduled_tokens == 1 for s in batch)
        assert len({s.seq_id for s in batch}) == len(batch)
        # 写 KV（整个 batch 先写）
        for s in batch:
            start, end = s.num_cached_tokens, s.num_cached_tokens + s.num_scheduled_tokens
            assert end <= s.num_tokens and s.num_scheduled_tokens > 0
            assert len(s.block_table) == s.num_blocks, (len(s.block_table), s.num_blocks)
            for pos in range(start, end):
                kv[s.block_table[pos // BS] * BS + pos % BS] = (s.token_ids[pos], pos)
        # 读 KV（attention）
        for s in batch:
            end = s.num_cached_tokens + s.num_scheduled_tokens
            # prefill：整段都查；decode：每块抽一个位置 + 最后一块整块（全查太慢）
            positions = range(end) if s.is_prefill else itertools.chain(range(step % 97, end, 97), range(max(0, end - BS), end))
            for pos in positions:
                got = kv.get(s.block_table[pos // BS] * BS + pos % BS)
                assert got == (s.token_ids[pos], pos), (step, s.seq_id, pos, got)
        tokens = []
        for s in batch:
            end = s.num_cached_tokens + s.num_scheduled_tokens
            tokens.append(fake_next_token(s.token_ids[end - 1], end - 1))
        sched.postprocess(batch, tokens, is_prefill)
    bm = sched.block_manager
    assert len(bm.free_block_ids) == len(bm.blocks) and not bm.used_block_ids, "block leak"
    assert all(b.ref_count == 0 for b in bm.blocks)
    outs = [s.completion_token_ids for s in seqs]
    for (t, p, n), o in zip(reqs, outs):
        assert len(o) == n
        prev, pos = p[-1], len(p) - 1
        for tok in o:    # 输出必须等于「无调度」的参考序列
            assert tok == fake_next_token(prev, pos), "wrong token"
            prev, pos = tok, pos + 1
    return outs, sched.stats, bm.stats


def main():
    variants = {
        "upstream": dict(),
        "mixed": dict(enable_mixed_batching=True),
        "mixed+hash_at_schedule": dict(enable_mixed_batching=True, hash_at_schedule=True),
        "upstream+hash_at_schedule": dict(hash_at_schedule=True),
        "upstream+defer": dict(defer_shared_prefix=True),
        "mixed+defer": dict(enable_mixed_batching=True, defer_shared_prefix=True),
        "upstream+free_uncached_first": dict(free_uncached_first=True),
        "upstream+no_decode_hash": dict(hash_decode_blocks=False),
        "mixed+all": dict(enable_mixed_batching=True, hash_at_schedule=True, free_uncached_first=True),
    }
    for seed in range(8):
        reqs = make_workload(seed)
        for num_blocks, budget in ((40, 1024), (80, 512), (200, 4096), (30, 256)):
            if max(len(p) + n for _, p, n in reqs) > (num_blocks - 1) * BS:
                continue    # 单个请求放不下整个 KV
            for name, flags in variants.items():
                cfg = make_config(num_blocks, budget, **flags)
                _, st, bst = simulate(reqs, cfg)
                if seed == 0:
                    print(f"blocks={num_blocks:3d} budget={budget:4d} {name:28s} prefill_steps={st['prefill_steps']:3d} "
                          f"mixed_steps={st['mixed_steps']:3d} decode_steps={st['decode_steps']:4d} "
                          f"preempt={st['num_preempt']:3d} hit={st['hit_tokens']:6d} prefill_tok={st['prefill_tokens']:6d} "
                          f"deferred={st['deferred']} decode_hashed={bst['hashed_decode_blocks']}")
    print("all simulations passed")


if __name__ == "__main__":
    main()
