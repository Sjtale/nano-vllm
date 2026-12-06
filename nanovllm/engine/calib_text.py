"""M5：FP8 KV cache 的 scale 校准文本。中文、英文、代码、数字混在一起，覆盖常见的激活分布；内容是随手写的，没有特别含义。"""

CALIB_TEXT = """
Large language model inference has two phases. During prefill, the model reads the whole prompt at once; the work is
dominated by large matrix multiplications and the GPU is compute bound. During decode, the model produces one token per
step for every running request; each step has to stream all of the weights and the key-value cache of every request from
memory, so the GPU is memory-bandwidth bound. Serving systems therefore batch many requests together, page the key-value
cache into fixed-size blocks, and schedule prefill chunks next to decode steps so that neither phase starves the other.

The key-value cache grows linearly with context length and with the number of concurrent requests. For an eight billion
parameter model with grouped-query attention, eight key-value heads of dimension 128 and 36 layers, every token costs
144 KiB in bfloat16. A 24 GiB budget holds roughly 170 thousand tokens. Storing the cache in an eight-bit floating point
format halves that cost, which doubles the number of tokens that fit, and halves the bytes the attention kernel has to
read during decode. The price is precision: e4m3 keeps only three mantissa bits, so values are rounded to about two
significant decimal digits, and anything larger than 448 times the scale saturates.

推理服务里最贵的资源往往不是算力，而是显存。模型权重是固定的开销，KV cache 则随着并发数和上下文长度一起增长。
当显存装不下更多的 KV 时，调度器只能让新请求排队，或者把正在运行的请求抢占掉、之后重新计算，吞吐和延迟都会变差。
把 KV cache 量化成 8 位，等于在不加卡的情况下把可用的 KV 容量翻倍。问题在于精度：注意力分数对 key 的误差比较敏感，
因为 softmax 会把小的差别放大；value 的误差则是线性地传到输出里。实际部署时通常会先在一小段数据上校准每层的缩放系数，
再观察困惑度、下游任务准确率，以及长对话里贪心解码的输出是否稳定。

def paged_attention_reference(q, k_cache, v_cache, block_table, context_len, block_size=256):
    # q: [num_heads, head_dim]; caches: [num_blocks, block_size, num_kv_heads, head_dim]
    num_heads, head_dim = q.shape
    group = num_heads // k_cache.shape[2]
    keys, values = [], []
    for j in range(context_len):
        block = block_table[j // block_size]
        keys.append(k_cache[block, j % block_size])
        values.append(v_cache[block, j % block_size])
    k = torch.stack(keys).repeat_interleave(group, dim=1)    # [L, H, D]
    v = torch.stack(values).repeat_interleave(group, dim=1)
    scores = torch.einsum("hd,lhd->hl", q.float(), k.float()) / math.sqrt(head_dim)
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("hl,lhd->hd", probs, v.float())

Quarterly numbers, for a quick sanity check: revenue 1,284.5 million (+12.7% year over year), operating margin 31.2%,
free cash flow 402 million; 2023: 3.14159, 2.71828, 1.41421, 0.57721; temperatures -12.5, 0, 37.0, 100.0 degrees.
Q: If a train leaves at 09:45 and arrives at 13:20, how long is the trip? A: 3 hours and 35 minutes.
问：一个长方形的长是 12 厘米，宽是 7 厘米，面积是多少？答：84 平方厘米。
SELECT user_id, COUNT(*) AS n FROM requests WHERE ttft_ms > 1000 GROUP BY user_id ORDER BY n DESC LIMIT 10;
{"model": "qwen3-8b", "max_tokens": 512, "temperature": 0.7, "messages": [{"role": "user", "content": "Explain KV cache."}]}
<|im_start|>user
用三句话解释什么是投机解码。<|im_end|>
<|im_start|>assistant
投机解码先用一个小模型连续猜出几个 token，再让大模型一次性并行验证这些猜测。验证通过的 token 直接采纳，第一个
不通过的位置用大模型自己的结果替换。因为大模型每一步都要读完整的权重，一次验证多个 token 几乎不增加耗时，所以整体更快。<|im_end|>
"""
