"""M2：AllReduce 微基准，消息大小取 decode / prefill 实际会出现的 token 数 × hidden × 2 字节（bf16）。

    CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc-per-node 2 m2/allreduce_bench.py --json out.jsonl --label same_numa
    NCCL_PROTO=LL CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc-per-node 2 m2/allreduce_bench.py --label LL

每个大小测三个数（rank 0 上）：
- eager：连续发 iters 次 dist.all_reduce，用 CUDA event 量 GPU 上的平均每次时间。CPU 发得比 GPU 快时，
  这就是 NCCL kernel 本身的时间（含两卡之间的同步等待）
- launch：同一个循环在 CPU 上的墙钟时间 / iters，也就是每次 all_reduce 的 CPU 发起开销
  （ProcessGroupNCCL 的 Python → C++ → ncclAllReduce → kernel launch）
- graph：把 iters 次 all_reduce 捕获进一个 CUDA Graph，重放一次的时间 / iters。decode 走 CUDA Graph 时
  AllReduce 就是这样执行的

busbw = 2(N-1)/N · S / t，和 nccl-tests 的定义相同，方便对照 reports/w09_nccl_4x4090.md。
"""
import argparse
import json
import os
import time

import torch
import torch.distributed as dist

TOKENS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]


def time_eager(x, iters):
    torch.cuda.synchronize()
    dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    t = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
    cpu = time.perf_counter() - t
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1e3 / iters, cpu * 1e6 / iters


def time_graph(x, iters):
    # 捕获前先在侧流上 warmup，NCCL communicator 要在捕获之前建好
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            dist.all_reduce(x)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            dist.all_reduce(x)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()
    best = float("inf")
    for _ in range(5):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        e.synchronize()
        best = min(best, s.elapsed_time(e) * 1e3 / iters)
        dist.barrier()
    del g
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[4096, 5120], help="Qwen3-8B 4096，Qwen3-32B 5120")
    ap.add_argument("--tokens", type=int, nargs="+", default=TOKENS)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, ws = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if rank == 0:
        print(f"[allreduce] world={ws} label={args.label} NCCL_PROTO={os.environ.get('NCCL_PROTO', '')} "
              f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)
        print(f"{'hidden':>6} {'tokens':>6} {'size':>9} {'eager_us':>9} {'launch_us':>9} {'graph_us':>9} {'busbw_GB/s':>10}")
    for hidden in args.hidden:
        for t in args.tokens:
            # 全 0：反复 all_reduce 不会溢出成 inf，NCCL 的速度和数值无关
            x = torch.zeros(t, hidden, dtype=torch.bfloat16, device="cuda")
            for _ in range(10):
                dist.all_reduce(x)
            eager, launch = time_eager(x, args.iters)
            graph = time_graph(x, args.iters)
            size = x.numel() * x.element_size()
            busbw = 2 * (ws - 1) / ws * size / (graph * 1e-6) / 1e9
            if rank == 0:
                print(f"{hidden:>6} {t:>6} {size / 1024:>7.0f}KB {eager:>9.1f} {launch:>9.1f} {graph:>9.1f} {busbw:>10.2f}",
                      flush=True)
                if args.json:
                    with open(args.json, "a") as f:
                        f.write(json.dumps(dict(label=args.label, world=ws, hidden=hidden, tokens=t, bytes=size,
                                                eager_us=eager, launch_us=launch, graph_us=graph, busbw=busbw,
                                                proto=os.environ.get("NCCL_PROTO", ""),
                                                gpus=os.environ.get("CUDA_VISIBLE_DEVICES", ""))) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
