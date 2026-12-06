import os
import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.context import set_context, get_context, reset_context
from nanovllm.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event

        # 端口可用 NANOVLLM_PORT 改，几个单卡实例同时跑时各用各的
        port = os.environ.get("NANOVLLM_PORT", "2333")
        dist.init_process_group("nccl", f"tcp://localhost:{port}", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        self.sampler = Sampler()
        self.warmup_model()
        if config.kv_cache_dtype == "fp8":
            self.calibrate_kv_scales()
        self.allocate_kv_cache()
        if config.pd_role:
            from nanovllm.engine.kv_transfer import KVTransfer
            max_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
            self.kv_xfer = KVTransfer(self.kv_cache, config.pd_role, rank, config.kv_port, max_blocks)
            if config.kv_layerwise and config.pd_role == "prefill":
                for module in self.model.modules():
                    if hasattr(module, "kv_hook"):
                        module.kv_hook = self.kv_xfer.layer_ready
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)
        self.warm_pinned_memory()

        if self.world_size > 1:
            self._last_seq = 0
            # M3：一台机器上起多个 TP>1 的引擎（2P2D）时共享内存不能重名
            shm_name = os.environ.get("NANOVLLM_SHM", "nanovllm")
            if rank == 0:
                self.shm = SharedMemory(name=shm_name, create=True, size=self.SHM_SIZE)
                self.shm.buf[self.ACK_OFF:self.SHM_SIZE] = bytes(self.SHM_SIZE - self.ACK_OFF)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=shm_name)
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    # M2：spin 模式（NANOVLLM_SPIN=1）。上游用 multiprocessing.Event 通知 rank 1+：Event.wait() 是阻塞的，
    # 进程要被内核唤醒、重新调度，实测 rank 1 每步比 rank 0 晚约 1 ms 才把 CUDA Graph 发上 GPU，rank 0
    # 在第一个 AllReduce 里空等。spin 模式学 vLLM 的 shm MessageQueue：共享内存末尾放一个递增的序号，
    # rank 1+ 忙等它变化（占一个 CPU 核），每个 rank 读完后写回自己的 ack，rank 0 写下一条前等所有 ack。
    SPIN = os.environ.get("NANOVLLM_SPIN", "0") == "1"
    SHM_SIZE = 2**20
    SEQ_OFF = SHM_SIZE - 8          # rank 0 写的序号
    ACK_OFF = SHM_SIZE - 8 * 16     # rank i 的 ack 在 ACK_OFF + 8 * i

    def _get_u64(self, off):
        return int.from_bytes(self.shm.buf[off:off + 8], "little")

    def _set_u64(self, off, v):
        self.shm.buf[off:off + 8] = v.to_bytes(8, "little")

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        if self.SPIN:
            seq = self._last_seq + 1
            while self._get_u64(self.SEQ_OFF) != seq:
                pass
            self._last_seq = seq
        else:
            self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        if self.SPIN:
            self._set_u64(self.ACK_OFF + 8 * self.rank, seq)
        else:
            self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        assert n + 4 <= self.ACK_OFF, f"消息 {n} 字节超过共享内存"
        if self.SPIN:   # 上一条消息所有 rank 都读完了才能覆盖
            while any(self._get_u64(self.ACK_OFF + 8 * i) != self._last_seq for i in range(1, self.world_size)):
                pass
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        if self.SPIN:   # 先写数据再写序号：x86 的 store 不会乱序，对端看到新序号时数据已经在了
            self._last_seq += 1
            self._set_u64(self.SEQ_OFF, self._last_seq)
            return
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    # M3：KV 传输。kv_send / kv_recv / kv_finish 经 call() 广播，每个 TP rank 传自己那份 KV 头；
    # kv_poll 只在 rank 0 上直接调用（不广播），用 rank 0 的完成情况代表整个请求
    def kv_send(self, rid, block_ids):
        self.kv_xfer.send(rid, block_ids)

    def kv_recv(self, rid, block_ids):
        self.kv_xfer.recv(rid, block_ids)

    def kv_poll(self):
        return self.kv_xfer.poll()

    def kv_begin_step(self, step_id, block_ids):
        self.kv_xfer.begin_step(step_id, block_ids)

    def kv_fence(self):
        torch.cuda.current_stream().wait_stream(self.kv_xfer.stream)

    def kv_finish(self, rids):
        return [self.kv_xfer.finish(rid) for rid in rids]

    def profiler(self, start: bool):
        # M2：nsys 的 capture range 由每个 rank 自己开关，TP 时 rank 1+ 的 kernel 也能录到
        torch.cuda.synchronize()
        if start:
            torch.cuda.cudart().cudaProfilerStart()
        else:
            torch.cuda.cudart().cudaProfilerStop()

    def warm_pinned_memory(self):
        # M3：prepare_* 每步都用 pin_memory=True 建小张量。缓存的 host 分配器里没有这个尺寸档位的空闲块时会调
        # cudaHostAlloc，它可能要等整个设备空闲：D 的 transfer stream 上排着在等 P 的 recv，于是第一次出现某个
        # batch 大小的 decode 步要等到 P 做完手上的 prefill（实测 400–740 ms）。启动时把各档位先分配、释放一遍。
        # vLLM 的做法是常驻的 pinned buffer（InputBatch），每步只拷切片
        blocks = []
        size = 256
        while size <= 2**22:
            blocks += [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in range(8)]
            size *= 2
        del blocks

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        kv_dtype = torch.float8_e4m3fn if config.kv_cache_dtype == "fp8" else hf_config.dtype
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * kv_dtype.itemsize
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        if self.rank == 0:
            gib = 1024 ** 3
            print(f"[kv] tp={self.world_size} total={total / gib:.1f}GiB used={used / gib:.1f}GiB "
                  f"peak={peak / gib:.1f}GiB current={current / gib:.1f}GiB | "
                  f"kv_heads/rank={num_kv_heads} dtype={kv_dtype} block={block_bytes / 1024 ** 2:.1f}MiB "
                  f"blocks={config.num_kvcache_blocks} kv={config.num_kvcache_blocks * block_bytes / gib:.1f}GiB "
                  f"tokens={config.num_kvcache_blocks * self.block_size}", flush=True)
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim,
                                    dtype=kv_dtype)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                module.layer_id = layer_id
                layer_id += 1

    def calibrate_kv_scales(self):
        """M5：定每层 K、V 的 per-tensor scale。在分配 KV cache 之前跑，这时 k_cache 是空的，不会写 cache。
        calib：用一段固定文本（中英文 + 代码，约 1–2K token）跑一次 prefill，记下每层 K、V 的 amax，
        scale = amax / C（C 取 K 200、V 100，凭记忆是 vLLM calculate_kv_scales 的常数，给没见过的输入留 2–4 倍余量）。
        TP 时每个 rank 只看到自己的 KV head，各自定 scale（D 端读的也是同一 rank 写的，不需要一致）。"""
        from nanovllm.layers.attention import Attention
        from nanovllm.engine.calib_text import CALIB_TEXT
        attns = [m for m in self.model.modules() if isinstance(m, Attention)]
        if self.config.kv_scale != "calib":
            for a in attns:
                a.k_scale = a.v_scale = float(self.config.kv_scale)
            return
        from transformers import AutoTokenizer
        ids = AutoTokenizer.from_pretrained(self.config.model).encode(CALIB_TEXT)[:self.config.max_num_batched_tokens]
        for a in attns:
            a.calib, a.k_amax, a.v_amax = True, 0.0, 0.0
        seq = Sequence(ids)
        seq.num_scheduled_tokens = len(ids)
        self.run([seq], True)
        ks, vs = [], []
        for a in attns:
            a.calib = False
            a.k_scale, a.v_scale = max(a.k_amax / 200, 1e-4), max(a.v_amax / 100, 1e-4)
            ks.append(a.k_amax)
            vs.append(a.v_amax)
        self.kv_amax = (ks, vs)
        if self.rank == 0:
            print(f"[kv fp8] calib {len(ids)} tok | K amax min/median/max = {min(ks):.1f}/{sorted(ks)[len(ks)//2]:.1f}/{max(ks):.1f} "
                  f"| V amax = {min(vs):.2f}/{sorted(vs)[len(vs)//2]:.2f}/{max(vs):.2f}", flush=True)

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            if seqlen_q == 1 and end == len(seq):
                # 混合 batch 里的 decode 请求：TP 的 worker 上只有 last_token（见 Sequence.__getstate__）
                input_ids.append(seq.last_token)
            else:
                input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            input_ids.append(seq.last_token)
            positions.append(len(seq) - 1)
            context_lens.append(len(seq))
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        if self.rank == 0 and self.config.record_logit_gap:
            top2 = logits.float().topk(2, dim=-1).values
            self.last_logit_gaps = (top2[:, 0] - top2[:, 1]).tolist()
            self.last_logits = logits
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # M2：NANOVLLM_GRAPH_STEP=8 时按 8 的倍数捕获（和 vLLM 一样），验证 padding 对在线负载 TPOT 的影响
        step = int(os.environ.get("NANOVLLM_GRAPH_STEP", "16"))
        self.graph_bs = [b for b in (1, 2, 4, 8) if b < step] + list(range(step, max_bs + 1, step))
        self.graphs = {}
        self.graph_pool = None

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        # M3：lm_head 在 graph 外面，每个 batch 档位先算一次。新的 M 会用到新的 cuBLAS kernel，CUDA 12 默认
        # 懒加载 kernel（CUDA_MODULE_LOADING=LAZY），加载时要等设备上正在跑的 kernel：PD 的 D 上有一个 NCCL recv
        # 在忙等 P 的 send，于是第一次出现 batch 24 的 decode 步里 compute_logits 花了 722 ms（≈ P 一个 8K
        # prefill 步）。CUDA 文档里也写了懒加载和互相等待的 kernel（NCCL）放在一起可能卡住
        # 用的是真实 batch 而不是补齐后的档位，所以 1..max_bs 每个都算一次（8B 上约 1 s）
        for bs in range(1, max_bs + 1):
            self.model.compute_logits(outputs[:bs])
        torch.cuda.synchronize()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
