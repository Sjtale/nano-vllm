"""M3：PD 分离（1P1D / 2P2D）和对照组 DP=N，都是「主进程当 proxy + 每个引擎一个进程」。

    cluster = Cluster(model, mode="pd", gpus=["2", "3"])     # P 在 GPU2，D 在 GPU3
    cluster = Cluster(model, mode="dp", gpus=["2", "3"])     # 两个普通实例
    cluster.add(rid, prompt_token_ids, sampling_params)
    for r in cluster.poll(): ...                             # 已完成的请求
    cluster.shutdown()

一个请求在 PD 下的流程：
  proxy ──req──> P：和普通引擎一样调度 prefill（可以切块），采样出第一个 token（TTFT）
  P ──handoff──> D：prompt + 第一个 token + 采样参数；P 把请求移出 running，但 block 先不释放
  D：BlockManager 分配和 P 同样多的 block（够了才接，不够就排队，P 那边一直占着 block = 反压），
     先发 ready 给 P，再在 transfer stream 上发起每层的 recv
  P ──ready──> P 收到后发起每层的 send（按 ready 的到达顺序，和 D 发起 recv 的顺序一致，NCCL 才能配对）
  D：poll 到传完 → 请求以「prompt 已在 cache、下一个要算的是第一个 token」的状态进 running，正常 decode
  P：poll 到发完 → 释放 block（有 hash 的块留在 prefix cache 里）

和 SGLang 的区别：SGLang 是 D 先预分配、把 KV 索引告诉 P，P 用 RDMA write 直接写进 D 的显存（单边操作，
P 必须知道 D 的地址）。这里用 NCCL 双边 send / recv，D 的 recv 自己指定写到哪，P 只需要知道「D 准备好了」，
所以 ready 消息里不带 block 号。vLLM 的 NixlConnector 是反过来 D 拉（RDMA read），读完通知 P 释放。
"""
import os
import queue
import time
from collections import deque

import torch.multiprocessing as mp

from nanovllm.sampling_params import SamplingParams


def _drain(q):
    out = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


def _result(seq, **extra):
    return dict(rid=seq.rid, token_ids=seq.completion_token_ids, token_times=seq.token_times,
                gaps=seq.logit_gaps, **extra)


class _Worker:
    """引擎进程里的主循环。普通实例（DP 的一员）直接用这个类。"""

    IDLE_SLEEP = 2e-4

    def __init__(self, llm, in_q, out_q):
        self.llm = llm
        self.sched = llm.scheduler
        self.mr = llm.model_runner
        self.in_q, self.out_q = in_q, out_q
        self.stop = False

    def take_requests(self):
        for msg in _drain(self.in_q):
            if msg is None:
                self.stop = True
                continue
            self.on_message(msg)

    def on_message(self, msg):
        rid, prompt, sp = msg
        self.llm.add_request(prompt, sp)
        self.sched.waiting[-1].rid = rid

    def can_step(self):
        return not self.sched.is_finished()

    def after_step(self):
        for seq in self.llm.last_seqs:
            if seq.is_finished:
                self.out_q.put(("done", _result(seq)))

    def poll_transfers(self):
        pass

    def do_step(self):
        self.llm.step()
        self.after_step()

    def run(self):
        # 主循环每个阶段的耗时（总和 / 最大），用来查谁卡住了主循环
        self.loop_stats = {k: [0.0, 0.0, 0] for k in ("take", "xfer", "step")}
        self.slow_steps = []    # (开始时刻, 耗时 ms, 这一步的请求数)：超过 100 ms 的步

        def timed(name, fn):
            t = time.perf_counter()
            r = fn()
            dt = time.perf_counter() - t
            st = self.loop_stats[name]
            st[0] += dt
            st[1] = max(st[1], dt)
            st[2] += 1
            if name == "step" and dt > 0.1:
                self.slow_steps.append((round(t, 3), round(dt * 1e3, 1), len(self.llm.last_seqs)))
            return r

        while not self.stop:
            timed("take", self.take_requests)
            timed("xfer", self.poll_transfers)
            if self.can_step():
                timed("step", self.do_step)
            else:
                time.sleep(self.IDLE_SLEEP)


class _PrefillWorker(_Worker):

    def __init__(self, llm, in_q, out_q, to_d, from_d):
        super().__init__(llm, in_q, out_q)
        self.to_d, self.from_d = to_d, from_d
        self.layerwise = llm.model_runner.config.kv_layerwise
        self.held = {}       # rid -> seq：prefill 完、block 还没释放的请求
        self.batches = {}    # bid -> rids：D 一次接收的一批请求
        self.awaiting = {}   # 逐层：等 D 预分配好 block 的请求
        self.step_id = 0
        self.done_step = 0   # 逐层：GPU 上已经传完的最后一步

    def on_message(self, msg):
        if not self.layerwise:
            return super().on_message(msg)
        # 逐层：P 算第一层之前 D 就得准备好接收，所以先让 D 预分配（SGLang 也是 D 先分配），ready 之后才进调度
        rid, prompt, sp = msg
        self.awaiting[rid] = (prompt, sp, time.perf_counter())
        self.to_d.put(("prealloc", rid, prompt, sp))

    def can_step(self):
        # 上游调度器在「waiting 非空但一个都排不上」时会 assert 失败，这里先判断：block 被正在传输的请求
        # 占满时就先不 step，等传完释放
        w = self.sched.waiting
        if not w:
            return False
        head = w[0]
        return bool(head.block_table) or self.sched.block_manager.can_allocate(head) != -1

    def do_step(self):
        if not self.layerwise:
            return super().do_step()
        # 逐层：在 schedule 和 forward 之间插入「把这一步的传输计划发给 D」，其余同 LLMEngine.step
        seqs, is_prefill = self.sched.schedule()
        assert is_prefill
        self.step_id += 1
        bs = self.sched.block_size
        plan, block_ids = [], []
        for seq in seqs:
            start = seq.num_cached_tokens
            end = start + seq.num_scheduled_tokens
            # 第一块从 0 开始：P 上 prefix cache 命中的块 D 没有，也要传。切块边界上没写满的块下一步会再传一次
            i0 = start // bs if getattr(seq, "sent", False) else 0
            i1 = (end + bs - 1) // bs
            seq.sent = True
            seq.last_step = self.step_id
            plan.append((seq.rid, i0, i1))
            block_ids += seq.block_table[i0:i1]
        self.to_d.put(("plan", self.step_id, plan))
        self.mr.call("kv_begin_step", self.step_id, block_ids)
        token_ids = self.mr.call("run", seqs, True)
        if self.mr.config.record_logit_gap:
            for seq, gap in zip(seqs, self.mr.last_logit_gaps):
                if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                    seq.logit_gaps.append(gap)
        self.sched.postprocess(seqs, token_ids, True)
        self.llm.last_seqs = seqs
        if any(seq.is_finished for seq in seqs):
            # max_tokens == 1 的请求在 postprocess 里已经释放了 block，但这一步的逐层 send 可能还没 gather 完：
            # 让默认 stream 等 transfer stream，下一步写 KV 一定排在 gather 之后
            self.mr.call("kv_fence")
        self.after_step()

    def after_step(self):
        for seq in self.llm.last_seqs:
            if seq.is_finished and not self.layerwise:    # max_tokens == 1，P 自己就做完了
                self.out_q.put(("done", _result(seq)))
            elif not seq.is_prefill:                       # 刚出第一个 token：交给 D
                if not seq.is_finished:
                    self.sched.running.remove(seq)
                    self.held[seq.rid] = seq
                sp = SamplingParams(temperature=seq.temperature, max_tokens=seq.max_tokens, ignore_eos=seq.ignore_eos)
                self.to_d.put(("handoff", seq.rid, seq.prompt_token_ids, seq.last_token, sp, seq.first_token_time,
                               seq.logit_gaps[:1]))

    def poll_transfers(self):
        for msg in _drain(self.from_d):
            if self.layerwise:                     # D 预分配好了：进调度
                rid = msg
                prompt, sp, _ = self.awaiting.pop(rid)
                self.llm.add_request(prompt, sp)
                self.sched.waiting[-1].rid = rid
            else:                                  # D 已经为这一批发起 recv，按到达顺序发 send
                bid, rids = msg
                self.batches[bid] = rids
                self.mr.call("kv_send", ("batch", bid), [b for rid in rids for b in self.held[rid].block_table])
        done = self.mr.kv_poll()
        if done:
            for key, (gpu_ms, checksum) in zip(done, self.mr.call("kv_finish", done)):
                if self.layerwise:
                    self.done_step = max(self.done_step, key[1])
                    self.out_q.put(("xfer_step", dict(step=key[1], p_tail_ms=gpu_ms, p_checksum=checksum)))
                    continue
                rids = self.batches.pop(key[1])
                blocks = sum(len(self.held[rid].block_table) for rid in rids)
                self.out_q.put(("xfer_batch", dict(bid=key[1], rids=rids, blocks=blocks, p_gpu_ms=gpu_ms,
                                                   p_checksum=checksum)))
                for rid in rids:
                    seq = self.held.pop(rid)
                    self.out_q.put(("xfer", dict(rid=rid, blocks=len(seq.block_table), p_gpu_ms=gpu_ms,
                                                 batch_blocks=blocks, batch_size=len(rids))))
                    self.sched.block_manager.deallocate(seq)
        if self.layerwise:
            for rid in [r for r, seq in self.held.items() if seq.last_step <= self.done_step]:
                seq = self.held.pop(rid)
                self.out_q.put(("xfer", dict(rid=rid, blocks=len(seq.block_table), p_gpu_ms=None)))
                self.sched.block_manager.deallocate(seq)


class _DecodeWorker(_Worker):

    MAX_BATCH_BLOCKS = 128    # 一批最多 128 块：staging buffer 每层 128 MiB（8B）

    def __init__(self, llm, in_q, out_q, to_p):
        super().__init__(llm, in_q, out_q)
        self.to_p = to_p
        self.layerwise = llm.model_runner.config.kv_layerwise
        self.pending = deque()   # 等 block 的请求
        self.receiving = {}      # rid -> seq：已分配 block、KV 还没收完
        self.done_step = 0
        self.bid = 0
        self.batches = {}
        bm = self.sched.block_manager
        self.watermark = max(1, len(bm.blocks) // 100)    # 留 1% 的 block 给 running 的请求 decode 时追加（同 vLLM）

    def on_message(self, msg):
        from nanovllm.engine.sequence import Sequence
        kind = msg[0]
        if kind == "prealloc":                     # 逐层：请求一到 P 就来预分配
            _, rid, prompt, sp = msg
            seq = Sequence(prompt, sp)
            seq.rid = rid
            seq.handoff = dict(t_prealloc_at_d=time.perf_counter())
            seq.last_step = None
            self.pending.append(seq)
        elif kind == "plan":                       # 逐层：P 下一步要传的块，按计划发起这一步全部层的 recv
            _, step_id, plan = msg
            block_ids = []
            for rid, i0, i1 in plan:
                seq = self.receiving[rid]
                block_ids += seq.block_table[i0:i1]
                seq.last_step = step_id
            self.mr.call("kv_begin_step", step_id, block_ids)
        else:                                      # handoff：P 出了第一个 token
            _, rid, prompt, first_token, sp, first_time, first_gap = msg
            h = dict(first_token=first_token, first_time=first_time, first_gap=first_gap,
                     t_handoff_at_d=time.perf_counter())
            if self.layerwise:
                seq = self.receiving[rid]
                seq.handoff.update(h)
                seq.handed = True
            else:
                seq = Sequence(prompt, sp)
                seq.rid = rid
                seq.handoff = h
                self.pending.append(seq)

    def poll_transfers(self):
        bm = self.sched.block_manager
        batch, nblocks = [], 0
        while self.pending:
            seq = self.pending[0]
            if len(bm.free_block_ids) < seq.num_blocks + self.watermark:
                break
            if batch and nblocks + seq.num_blocks > self.MAX_BATCH_BLOCKS:
                break
            self.pending.popleft()
            bm.allocate(seq, 0)                     # 只覆盖 prompt，和 P 的 block 数一样；第一个 token 的 block 由 decode 追加
            seq.handoff["t_alloc"] = time.perf_counter()
            self.receiving[seq.rid] = seq
            if self.layerwise:
                self.to_p.put(seq.rid)
            else:
                batch.append(seq)
                nblocks += seq.num_blocks
        if batch:
            # 这一轮能分配的请求拼成一批传：每层一次 recv。按请求逐个发起的话，突发 64 个交接会在 transfer
            # stream 上排上万个在等 P 的操作，CUDA 的 launch 队列满了以后任何 launch 都会阻塞 host，
            # D 的主循环被卡到 P 做完手上的 prefill（第一版实测 decode 停了 3 s）
            self.bid += 1
            self.batches[self.bid] = [seq.rid for seq in batch]
            self.to_p.put((self.bid, self.batches[self.bid]))   # 先发 ready 再发起 recv；两边按同一顺序
            self.mr.call("kv_recv", ("batch", self.bid), [b for seq in batch for b in seq.block_table])
        done = self.mr.kv_poll()
        commit = []
        if done:
            for key, (gpu_ms, checksum) in zip(done, self.mr.call("kv_finish", done)):
                if self.layerwise:
                    self.done_step = max(self.done_step, key[1])
                    self.out_q.put(("xfer_step_d", dict(step=key[1], d_gpu_ms=gpu_ms, d_checksum=checksum)))
                else:
                    rids = self.batches.pop(key[1])
                    self.out_q.put(("xfer_batch_d", dict(bid=key[1], d_gpu_ms=gpu_ms, d_checksum=checksum)))
                    commit += rids
        if self.layerwise:
            commit = [rid for rid, seq in self.receiving.items()
                      if getattr(seq, "handed", False) and seq.last_step <= self.done_step]
        if commit:
            self._commit(commit)

    def _commit(self, rids):
        from nanovllm.engine.sequence import SequenceStatus
        now = time.perf_counter()
        for rid in rids:
            seq = self.receiving.pop(rid)
            h = seq.handoff
            seq.append_token(h["first_token"])
            seq.num_cached_tokens = seq.num_prompt_tokens
            seq.num_scheduled_tokens = 0
            seq.is_prefill = False
            seq.first_token_time = h["first_time"]
            seq.token_times = [h["first_time"]]
            seq.logit_gaps = list(h["first_gap"])
            h["t_commit"] = now
            if seq.num_completion_tokens >= seq.max_tokens:    # 逐层下 max_tokens == 1 的请求也交接过来，这里直接结束
                seq.status = SequenceStatus.FINISHED
                self.sched.block_manager.deallocate(seq)
                self.out_q.put(("done", _result(seq, handoff=h)))
                continue
            seq.status = SequenceStatus.RUNNING
            self.sched.running.append(seq)

    def can_step(self):
        return bool(self.sched.running or self.sched.waiting)    # waiting 里只有被抢占、要在 D 上重算的请求

    def after_step(self):
        for seq in self.llm.last_seqs:
            if seq.is_finished:
                self.out_q.put(("done", _result(seq, handoff=seq.handoff)))


def _engine_main(role, gpus, port, kv_port, model, kwargs, in_q, out_q, peer_out=None, peer_in=None):
    # CUDA_VISIBLE_DEVICES 已经由父进程在 start() 前设好：子进程重新 import 主模块时就可能初始化 CUDA，
    # 在这里再设就晚了（实测两个引擎都落到了物理 GPU0 上）
    assert os.environ["CUDA_VISIBLE_DEVICES"] == gpus
    os.environ["NANOVLLM_PORT"] = str(port)
    os.environ["NANOVLLM_SHM"] = f"nanovllm_{port}"
    from nanovllm.engine.llm_engine import LLMEngine
    kwargs = dict(kwargs)
    kwargs["tensor_parallel_size"] = len(gpus.split(","))
    if role == "prefill":
        kwargs["enable_mixed_batching"] = False    # P 上没有 decode，用上游的纯 prefill 调度（FCFS，队首可切块）
    if role == "decode":
        kwargs["enable_prefix_caching"] = False    # 收到的块没有登记 hash，接着 decode 时 hash 链对不上，干脆关掉
    llm = LLMEngine(model, pd_role="" if role == "normal" else role, kv_port=kv_port, **kwargs)
    # Sampler 是 torch.compile 的：第一次见到 batch 1、第一次见到别的 batch 各编译一次，每次 0.3–0.5 s。
    # 不预热的话会落在压测开始后的前几个 decode 步上（实测 D 上 230–800 ms 的步）。预热的 dtype、grad 模式、
    # 是不是 inference tensor 都要和线上一致，否则 guard 不过、照样重编译（TORCH_LOGS=recompiles 能看到原因）
    import gc
    import torch
    hf = llm.model_runner.config.hf_config
    # 和线上一致：logits 是 run_model（inference_mode）里产生的 inference tensor，但调用 sampler 时 grad 是开着的
    for bs in (1, 2, 7, 64):
        with torch.inference_mode():
            logits = torch.zeros(bs, hf.vocab_size, device="cuda", dtype=hf.dtype)
        for temp in (0.0, 0.6):
            llm.model_runner.sampler(logits, torch.full((bs,), temp, device="cuda"))
    torch.cuda.synchronize()
    # 学 vLLM：启动完把现有对象冻结，GC 以后不再扫描加载模型、编译、捕获 graph 留下的大量对象
    gc.collect()
    gc.freeze()
    if role == "prefill":
        w = _PrefillWorker(llm, in_q, out_q, peer_out, peer_in)
    elif role == "decode":
        w = _DecodeWorker(llm, in_q, out_q, peer_out)
    else:
        w = _Worker(llm, in_q, out_q)
    print(f"[pid] {role} pid={os.getpid()} ready_at={time.strftime('%H:%M:%S')}", flush=True)
    out_q.put(("ready", role, len(llm.scheduler.block_manager.blocks)))
    w.run()
    stats = {k: v for k, v in llm.scheduler.stats.items() if not isinstance(v, set)}
    stats["slow_steps"] = w.slow_steps
    stats["loop"] = {k: dict(total_s=round(v[0], 3), max_ms=round(v[1] * 1e3, 1), n=v[2]) for k, v in w.loop_stats.items()}
    out_q.put(("stats", role, stats))
    # spawn 出来的子进程结束时不跑 atexit，要自己退出（TP>1 时 rank 1+ 在等 exit 消息）
    import atexit
    atexit.unregister(llm.exit)
    llm.exit()


class Cluster:

    def __init__(self, model, mode="pd", gpus=("0", "1"), base_port=29500, kv_port=29700,
                 p_kwargs=None, d_kwargs=None, kwargs=None, layerwise=False):
        """mode="pd"：gpus[0] 做 P、gpus[1] 做 D（每项可以是 "0,1" 这样的 TP 组）；mode="dp"：每项一个普通实例。"""
        ctx = mp.get_context("spawn")
        self.mode = mode
        self.out_q = ctx.Queue()
        self.procs, self.in_qs = [], []
        kwargs = dict(kwargs or {})
        if layerwise:
            kwargs["kv_layerwise"] = True
        if mode == "pd":
            assert len(gpus) == 2
            p_q, d_q, d2p = ctx.Queue(), ctx.Queue(), ctx.Queue()
            roles = [("prefill", gpus[0], {**kwargs, **(p_kwargs or {})}, p_q, (d_q, d2p)),
                     ("decode", gpus[1], {**kwargs, **(d_kwargs or {})}, d_q, (d2p,))]
            self.in_qs = [p_q, d_q]
            for i, (role, g, kw, q, peers) in enumerate(roles):
                peer_args = peers if role == "prefill" else (peers[0], None)
                self.procs.append(ctx.Process(target=_engine_main, args=(
                    role, g, base_port + i, kv_port, model, kw, q, self.out_q, *peer_args)))
        else:
            for i, g in enumerate(gpus):
                q = ctx.Queue()
                self.in_qs.append(q)
                self.procs.append(ctx.Process(target=_engine_main, args=(
                    "normal", g, base_port + i, kv_port, model, kwargs, q, self.out_q)))
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        for p in self.procs:
            os.environ["CUDA_VISIBLE_DEVICES"] = p._args[1]    # spawn 的子进程在 start() 时继承环境变量
            p.start()
        if old is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES")
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = old
        self.num_blocks = {}
        while len(self.num_blocks) < len(self.procs):
            try:
                msg = self.out_q.get(timeout=5)
            except queue.Empty:
                dead = [p for p in self.procs if not p.is_alive()]
                if dead:
                    for p in self.procs:
                        p.kill()
                    raise RuntimeError(f"引擎进程启动失败：{[p.exitcode for p in dead]}")
                continue
            assert msg[0] == "ready", msg
            self.num_blocks[len(self.num_blocks)] = (msg[1], msg[2])
        self.outstanding = [0] * len(self.in_qs)    # DP：每个实例手上还没完成的请求数
        self.where = {}
        self.xfer = {}
        self.xfer_steps = {}    # 逐层：step -> P 的暴露传输时间、两端校验和
        self.xfer_batches = {}  # 整请求传输：bid -> 这一批的请求、块数、两端耗时和校验和
        self.stats = {}

    def add(self, rid, prompt, sp: SamplingParams):
        if self.mode == "pd":
            self.in_qs[0].put((rid, prompt, sp))
            return
        i = min(range(len(self.in_qs)), key=lambda j: self.outstanding[j])    # DP：发给手上请求最少的实例
        self.outstanding[i] += 1
        self.where[rid] = i
        self.in_qs[i].put((rid, prompt, sp))

    def poll(self, timeout=0.0):
        results = []
        try:
            msgs = [self.out_q.get(timeout=timeout)] if timeout else []
        except queue.Empty:
            msgs = []
        msgs += _drain(self.out_q)
        for msg in msgs:
            kind = msg[0]
            if kind == "done":
                r = msg[1]
                if self.mode != "pd":
                    self.outstanding[self.where.pop(r["rid"])] -= 1
                results.append(r)
            elif kind == "xfer":
                self.xfer[msg[1]["rid"]] = msg[1]
            elif kind in ("xfer_step", "xfer_step_d"):
                self.xfer_steps.setdefault(msg[1]["step"], {}).update(msg[1])
            elif kind in ("xfer_batch", "xfer_batch_d"):
                self.xfer_batches.setdefault(msg[1]["bid"], {}).update(msg[1])
            elif kind == "stats":
                self.stats.setdefault(msg[1], []).append(msg[2])
        return results

    def shutdown(self):
        for q in self.in_qs:
            q.put(None)
        # 子进程退出前要把 out_q 里的数据冲进管道，这边不读就会互相等，所以边 join 边读
        deadline = time.time() + 120
        while any(p.is_alive() for p in self.procs) and time.time() < deadline:
            self.poll(timeout=0.1)
        self.poll()
