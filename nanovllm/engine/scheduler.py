from collections import deque
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.mixed = config.enable_mixed_batching
        self.hash_at_schedule = config.hash_at_schedule and config.enable_prefix_caching
        self.defer_shared_prefix = config.defer_shared_prefix and config.enable_prefix_caching
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size, config.enable_prefix_caching,
                                          config.hash_decode_blocks, config.free_uncached_first)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.reset_stats()

    def reset_stats(self):
        # M0 观测用：抢占次数、prefill / decode 步数、decode batch 大小
        self.stats = dict(num_preempt=0, prefill_steps=0, decode_steps=0, decode_seqs=0, max_decode_batch=0,
                          alloc_tokens=0, hit_tokens=0,  # 分配 block 时的 token 数、其中 prefix cache 命中的
                          kv_util_sum=0., kv_util_n=0,   # decode 步的「有效 token / 已分配槽位」
                          # M1：
                          mixed_steps=0,                 # 同一步里既有 decode 又有 prefill chunk
                          prefill_tokens=0,              # 实际算的 prefill token（含抢占后的重算，不含命中）
                          preempted_seqs=set(),          # 被抢占过的不同请求
                          deferred=0)                    # defer_shared_prefix 推迟的次数
        for k in self.block_manager.stats:
            self.block_manager.stats[k] = 0

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def _on_scheduled(self, seq: Sequence):
        if seq.is_prefill:
            self.stats["prefill_tokens"] += seq.num_scheduled_tokens
        if self.hash_at_schedule:
            self.block_manager.hash_blocks(seq)

    def _allocate(self, seq: Sequence, num_cached_blocks: int):
        self.block_manager.allocate(seq, num_cached_blocks)
        self.stats["alloc_tokens"] += seq.num_tokens
        self.stats["hit_tokens"] += seq.num_cached_tokens

    def _defer(self, seq: Sequence, pending: set[int]) -> bool:
        """defer_shared_prefix：首块和本步已接纳的请求相同、cache 里还没有，就推迟到下一步。"""
        if not self.defer_shared_prefix:
            return False
        h = self.block_manager.first_block_hash(seq)
        if h == -1:
            return False
        if h in pending and h not in self.block_manager.hash_to_block_id:
            self.stats["deferred"] += 1
            return True
        pending.add(h)
        return False

    def schedule(self) -> tuple[list[Sequence], bool]:
        seqs, is_prefill = self._schedule_mixed() if self.mixed else self._schedule_upstream()
        if is_prefill:
            self.stats["prefill_steps"] += 1
            if any(not s.is_prefill for s in seqs):
                self.stats["mixed_steps"] += 1
        else:
            self.stats["decode_steps"] += 1
        decodes = [s for s in seqs if not s.is_prefill]
        if decodes:
            self.stats["decode_seqs"] += len(decodes)
            self.stats["max_decode_batch"] = max(self.stats["max_decode_batch"], len(decodes))
            slots = len(self.block_manager.used_block_ids) * self.block_size
            if slots:
                self.stats["kv_util_sum"] += sum(len(s) for s in decodes) / slots
                self.stats["kv_util_n"] += 1
        return seqs, is_prefill

    def _schedule_upstream(self) -> tuple[list[Sequence], bool]:
        """上游（PR #218）：只要 waiting 非空就整步 prefill，只有队首请求能切块。"""
        scheduled_seqs = []
        num_batched_tokens = 0
        pending = set()

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                if self._defer(seq, pending):
                    break    # 上游是严格 FCFS，推迟就是这一步到此为止
                num_cached_blocks = self.block_manager.can_allocate(seq)
                if num_cached_blocks == -1:
                    break
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                self._allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)
            self._on_scheduled(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft()
            while not self.block_manager.can_append(seq):
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
                self._on_scheduled(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def _schedule_mixed(self) -> tuple[list[Sequence], bool]:
        """decode 优先的混合调度（对照 vLLM V1 Scheduler.schedule）。

        running 里既有 decode 请求，也有还没 prefill 完的请求（切块中，可以有多个）。每一步：
          1. 先给所有 decode 请求各 1 个 token；KV 不够就从 running 队尾抢占
          2. 剩下的 max_num_batched_tokens 预算按 FCFS 分给 running 里切块中的请求
          3. 预算还有剩、且这一步没发生抢占（同 vLLM），再从 waiting 接纳新请求，第一块也可以只算一部分
        只要有 prefill token，这一步就走 varlen（eager）；纯 decode 的步仍走 CUDA Graph。
        """
        budget = self.max_num_batched_tokens
        decodes: list[Sequence] = []
        prefills: list[Sequence] = []
        preempted = False

        # 1. decode
        queue = deque(self.running)
        kept: list[Sequence] = []          # 留在 running 里的请求，保持原来的顺序
        while queue:
            seq = queue.popleft()
            if seq.is_prefill or budget == 0 or len(decodes) >= self.max_num_seqs:
                kept.append(seq)
                continue
            while not self.block_manager.can_append(seq):
                preempted = True
                victim = self._pick_victim(queue, kept)
                if victim is None:
                    self.preempt(seq)
                    break
                self.preempt(victim)
            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                decodes.append(seq)
                kept.append(seq)
                budget -= 1
                self._on_scheduled(seq)

        # 2. running 里切块中的请求（block 在接纳时已经整段分配好）
        for seq in kept:
            if budget == 0 or len(decodes) + len(prefills) >= self.max_num_seqs:
                break
            if seq.is_prefill:
                seq.num_scheduled_tokens = min(seq.num_tokens - seq.num_cached_tokens, budget)
                budget -= seq.num_scheduled_tokens
                prefills.append(seq)
                self._on_scheduled(seq)
        self.running = deque(kept)

        # 3. waiting
        pending = set()
        skipped: list[Sequence] = []
        # 发生抢占的这一步不接纳新请求（同 vLLM）；但如果这一步什么都没排上（唯一的请求把自己抢占了），还是要接纳
        admit = not preempted or not (decodes or prefills)
        while self.waiting and budget > 0 and admit and len(decodes) + len(prefills) < self.max_num_seqs:
            seq = self.waiting[0]
            if self._defer(seq, pending):
                skipped.append(self.waiting.popleft())    # SGLang 也是重排：跳过它，后面的先上
                continue
            num_cached_blocks = self.block_manager.can_allocate(seq)
            if num_cached_blocks == -1:
                break
            self._allocate(seq, num_cached_blocks)
            self.waiting.popleft()
            seq.status = SequenceStatus.RUNNING
            seq.num_scheduled_tokens = min(seq.num_tokens - seq.num_cached_tokens, budget)
            budget -= seq.num_scheduled_tokens
            prefills.append(seq)
            self.running.append(seq)
            self._on_scheduled(seq)
        self.waiting.extendleft(reversed(skipped))

        seqs = decodes + prefills
        assert seqs
        return seqs, bool(prefills)

    def _pick_victim(self, queue: deque[Sequence], kept: list[Sequence]) -> Sequence | None:
        """抢占对象：running 队尾还没排进这一步的请求；没有就找已经过去的切块中的请求。"""
        if queue:
            return queue.pop()
        for i in range(len(kept) - 1, -1, -1):
            if kept[i].is_prefill:
                return kept.pop(i)
        return None

    def preempt(self, seq: Sequence):
        self.stats["num_preempt"] += 1
        self.stats["preempted_seqs"].add(seq.seq_id)
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.num_scheduled_tokens = 0
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        now = perf_counter()
        for seq, token_id in zip(seqs, token_ids):
            if not self.hash_at_schedule:
                self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if seq.is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue    # prefill 还没切完，不出 token
            seq.is_prefill = False
            seq.append_token(token_id)
            seq.token_times.append(now)
            if seq.first_token_time is None:
                seq.first_token_time = now
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
