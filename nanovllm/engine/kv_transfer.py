"""M3：P / D 两个引擎之间按 block 传 KV cache（NCCL send / recv，P 推给 D）。

通信器：每个引擎的默认 process group 是它自己的 TP 组，模型代码不动。KV 传输另建一个只有两个成员的
ProcessGroupNCCL（P 的第 i 个 rank = 0，D 的第 i 个 rank = 1），用独立的 TCPStore 握手，不注册进 torch 的
world。vLLM 的 StatelessProcessGroup + PyNcclCommunicator 是同一个思路：P、D 的生命周期互不绑定。

KV cache 的布局是 [2, 层, block, block_size, kv 头, head_dim]，同一个请求的 block 在每层里不连续，所以按层传：
    P：index_select 把这一层的 block 收进连续的 staging buffer → send
    D：recv 进 staging buffer → index_copy_ 写到自己分配的 block
一个请求 = 层数 × 1 次 send，每次 2 × n_block × block_size × kv 头 × head_dim × 2 字节（8B、8K prompt 时约 33 MB）。

同步（这几条决定了传输会不会拖慢计算）：
- 全部操作放在专用的 transfer stream 上。ProcessGroupNCCL 的 send / recv 在调用时让 NCCL 的内部 stream 先等
  当前 stream（所以 send 一定在 gather 之后）；Work.wait() 只让当前 stream 等 NCCL，不阻塞 host
- D 的 decode 在默认 stream 上，和传输并行；如果 recv 放在默认 stream 上，decode 会被一个 8K 请求的传输卡住几十毫秒
- staging buffer 只有一份，前后两个请求、前后两层都在同一个 transfer stream 上排队，天然不会互相覆盖
- 传完以后 finish() 让默认 stream wait_event：D 端此后的 decode 读这些 block、P 端此后的 prefill 覆盖这些 block，
  都排在传输之后。rank 0 先 poll 到完成才调用，所以通常不会真的等
- NCCL 的 p2p 按发起顺序配对：P 必须按 D 发起 recv 的顺序发 send（引擎层保证）

逐层模式（kv_layerwise，begin_step / layer_ready）：以「P 的一步」为单位传，不再以请求为单位。
- NCCL 没有 tag，同一对 rank 之间的 send / recv 只按顺序配对。如果 D 按请求预先发起 36 层 recv，而 P 一步里
  按「层 0 的请求 A、B，层 1 的 A、B……」发，顺序就对不上。所以 P 每一步开始前先把计划（这一步要传哪些请求的
  哪几块）发给 D，两边都按「每层一次 send / recv，内容是这一步所有块拼起来」来做
- P：Attention 把第 l 层的 KV 写进 cache 后调用 layer_ready(l)：在默认 stream 上记一个 event，transfer
  stream 等它，再 gather + send。默认 stream 接着算第 l+1 层，传输和计算重叠
- D：收到计划就一次发起这一步全部层的 recv（transfer stream 上），和 D 自己的 decode 并行
"""
import os
from datetime import timedelta

import torch
import torch.distributed as dist


class KVTransfer:

    CHECK = os.environ.get("NANOVLLM_KV_CHECK", "0") == "1"    # 调试：P、D 两端按 block 算校验和，逐块比对

    def __init__(self, kv_cache: torch.Tensor, role: str, rank: int, port: int, max_blocks: int):
        assert role in ("prefill", "decode")
        self.kv = kv_cache
        self.num_layers = kv_cache.size(1)
        self.block_shape = kv_cache.shape[3:]                  # (block_size, kv 头, head_dim)
        self.block_numel = kv_cache[0, 0, 0].numel()
        self.is_sender = role == "prefill"
        me = 0 if self.is_sender else 1
        self.peer = 1 - me
        store = dist.TCPStore("127.0.0.1", port + rank, 2, is_master=self.is_sender, timeout=timedelta(minutes=30))
        self.pg = dist.ProcessGroupNCCL(store, me, 2)
        self.stream = torch.cuda.Stream()
        # 一开始就按 256 块分配（8B 每层 256 MiB）：按需扩容时的 cudaMalloc 可能让设备同步，落在压测里就是一次卡顿
        self.staging = torch.empty(2 * max(max_blocks, 256) * self.block_numel, dtype=kv_cache.dtype, device="cuda")
        self.pending = {}    # rid -> (start_event, end_event, checksum)
        # NCCL 通信器是第一次 send / recv 时懒创建的，创建时两端 host 都要阻塞等对方。启动时先传一次，
        # 免得第一个请求的 recv 把 D 的主循环卡住、等一个还没发出的 send
        x = torch.zeros(1, device="cuda")
        (self.pg.send if self.is_sender else self.pg.recv)([x], self.peer, 0).wait()
        torch.cuda.synchronize()

    def _ensure_staging(self, n):
        need = 2 * n * self.block_numel
        if need > self.staging.numel():
            # 旧 buffer 可能还在 transfer stream 上用着：record_stream 让缓存分配器等这条 stream 用完再复用它
            self.staging.record_stream(self.stream)
            self.staging = torch.empty(need, dtype=self.kv.dtype, device="cuda")

    def _staging(self, n):
        return self.staging[:2 * n * self.block_numel].view(2, n, *self.block_shape)

    def _block_sums(self, buf):
        # 每个 block 一个 int64 校验和（bf16 按位当 int16 加），能查出错块、漏块、顺序错
        return buf.view(torch.int16).view(2, buf.size(1), -1).sum(-1, dtype=torch.int64)

    def _transfer(self, rid, block_ids, send: bool):
        n = len(block_ids)
        self._ensure_staging(n)                                 # 一批请求的块数可能超过单个请求的上限
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        checksum = torch.zeros(self.num_layers, 2, n, dtype=torch.int64, device="cuda") if self.CHECK else None
        self.stream.wait_stream(torch.cuda.current_stream())   # P：prefill 已经把 KV 写进 cache
        with torch.cuda.stream(self.stream):
            # 必须 pinned + non_blocking：pageable 内存的 H2D 拷贝会同步当前 stream（也就是 transfer stream），
            # 而 D 端这条 stream 上还排着在等 P 发 send 的 recv，host 会被卡到 P 做完手上的 prefill 为止。
            # 第一版就是这样写的：互扰负载下 D 的主循环被卡住，decode 最长停了 5 s
            idx = torch.tensor(block_ids, dtype=torch.int64).pin_memory().cuda(non_blocking=True)
            start.record()
            for l in range(self.num_layers):
                buf = self._staging(n)
                layer = self.kv[:, l]                            # [2, num_blocks, block_size, kv 头, head_dim]
                if send:
                    torch.index_select(layer, 1, idx, out=buf)
                    self.pg.send([buf], self.peer, 0).wait()
                else:
                    self.pg.recv([buf], self.peer, 0).wait()
                    layer.index_copy_(1, idx, buf)
                if checksum is not None:
                    checksum[l] = self._block_sums(buf)
            end.record()
        self.pending[rid] = (start, end, checksum)

    def send(self, rid, block_ids):
        assert self.is_sender
        self._transfer(rid, block_ids, True)

    def recv(self, rid, block_ids):
        assert not self.is_sender
        self._transfer(rid, block_ids, False)

    def begin_step(self, step_id, block_ids):
        """逐层模式。P：登记这一步要发的块，之后由 layer_ready 逐层发；D：直接发起全部层的 recv。"""
        n = len(block_ids)
        self._ensure_staging(n)
        self.stream.wait_stream(torch.cuda.current_stream())
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        checksum = torch.zeros(self.num_layers, 2, n, dtype=torch.int64, device="cuda") if self.CHECK else None
        with torch.cuda.stream(self.stream):
            idx = torch.tensor(block_ids, dtype=torch.int64).pin_memory().cuda(non_blocking=True)
            start.record()
        key = ("step", step_id)
        if self.is_sender:
            self.active = (key, idx, n, start, end, checksum)
            return
        with torch.cuda.stream(self.stream):
            for l in range(self.num_layers):
                buf = self._staging(n)
                self.pg.recv([buf], self.peer, 0).wait()
                self.kv[:, l].index_copy_(1, idx, buf)
                if checksum is not None:
                    checksum[l] = self._block_sums(buf)
            end.record()
        self.pending[key] = (start, end, checksum)

    active = None

    def layer_ready(self, l):
        """P 的 Attention 在第 l 层写完 KV cache 之后调用（在 forward 里，默认 stream 上）。"""
        if self.active is None:
            return
        key, idx, n, start, end, checksum = self.active
        ev = torch.cuda.Event(enable_timing=l == self.num_layers - 1)
        ev.record()                      # 第 l 层的 KV 已经写进 cache
        self.stream.wait_event(ev)
        with torch.cuda.stream(self.stream):
            buf = self._staging(n)
            torch.index_select(self.kv[:, l], 1, idx, out=buf)
            self.pg.send([buf], self.peer, 0).wait()
            if checksum is not None:
                checksum[l] = self._block_sums(buf)
        if l == self.num_layers - 1:
            with torch.cuda.stream(self.stream):
                end.record()
            # 「暴露在外」的传输时间：最后一层的 KV 写完 → 最后一层传完。逐层传输理想情况下只剩最后一层
            self.pending[key] = (ev, end, checksum)
            self.active = None

    def poll(self):
        """rank 0 用：GPU 上已经传完的请求。"""
        return [rid for rid, (_, end, _) in self.pending.items() if end.query()]

    def finish(self, rid):
        """所有 rank：默认 stream 排到传输之后；rank 0 返回 GPU 上的传输耗时（ms）和校验和。"""
        start, end, checksum = self.pending.pop(rid)
        torch.cuda.current_stream().wait_event(end)
        if not end.query():
            return None
        return start.elapsed_time(end), (checksum.tolist() if checksum is not None else None)
