import os
from dataclasses import dataclass, field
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
    # M3：PD 分离。"prefill" / "decode" 时 ModelRunner 额外和对端引擎的同号 rank 建一个 KV 传输用的 NCCL 通信器
    pd_role: str = ""
    kv_layerwise: bool = False          # 逐层传输：P 每算完一层就把这一层的 KV 发出去，和后面层的计算重叠
    kv_port: int = 29700                # 第 i 个 rank 的 KV 通信器用 kv_port + i 上的 TCPStore（P 端当 master）
    # M4：换成自己的 Triton kernel，取值见 nanovllm/kernels/__init__.py；None = 不动环境变量
    kernels: str | None = None
    # M5：KV cache 的存储类型。"auto" = 和模型一样（bf16）；"fp8" = float8_e4m3fn，每层 K、V 各一个 per-tensor scale，
    # 写入时 x / scale 量化，attention 读出时乘回去。默认值可用环境变量改，压测脚本不用加参数
    kv_cache_dtype: str = field(default_factory=lambda: os.environ.get("NANOVLLM_KV_DTYPE", "auto"))
    # "calib" = 启动时用一段固定文本跑一次 prefill，按每层 amax 定 scale；也可以直接给一个数（"1.0" 是 vLLM 没有校准时的默认）
    kv_scale: str = field(default_factory=lambda: os.environ.get("NANOVLLM_KV_SCALE", "calib"))

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert self.pd_role in ("", "prefill", "decode")
        assert self.kv_cache_dtype in ("auto", "fp8")
        if self.kernels is not None:
            os.environ["NANOVLLM_KERNELS"] = self.kernels
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
