import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    enable_prefix_caching: bool = True
    num_kvcache_blocks: int = -1
    # M1：decode 优先的混合调度（关 = 上游「有 waiting 就整步 prefill」）
    enable_mixed_batching: bool = False
    # M1：BlockManager 的三个开关，单独验证
    hash_at_schedule: bool = False      # 调度时登记 hash（vLLM allocate_slots 末尾），同批请求能互相命中
    defer_shared_prefix: bool = False   # 学 SGLang：首块和本步已接纳请求相同、还没算出来的，推迟一步
    hash_decode_blocks: bool = True     # decode 写满的块也登记 hash（上游 postprocess 已经会登记，关掉用来对照）
    free_uncached_first: bool = False   # 空闲队列：无 hash 的块放队头先复用，有 hash 的放队尾（vLLM free_blocks）
    record_logit_gap: bool = False      # 正确性测试：记录每个输出 token 的 top1 - top2 logit 差

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
