#!/bin/bash
# M5：GPU2 精度 + 固定 batch（nano）；GPU3 吞吐 + nsys（nano）+ vLLM 量化对比
cd ~/nano-vllm && source ~/miniforge3/etc/profile.d/conda.sh
R=m5/results; mkdir -p $R/nsys
NSYS="/usr/local/cuda/bin/nsys profile -t cuda,nvtx -s none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true"
(
conda activate engine
export CUDA_VISIBLE_DEVICES=2 NANOVLLM_PORT=2360
python eval_m5.py --eval $R/ref.json --label bf16 --json $R/eval.jsonl > $R/eval_bf16.log 2>&1
python eval_m5.py --eval $R/ref.json --label bf16_eager --eager 1 --json $R/eval.jsonl > $R/eval_bf16_eager.log 2>&1
NANOVLLM_KV_DTYPE=fp8 python eval_m5.py --eval $R/ref.json --label fp8_calib --json $R/eval.jsonl > $R/eval_fp8_calib.log 2>&1
NANOVLLM_KV_DTYPE=fp8 NANOVLLM_KV_SCALE=1.0 python eval_m5.py --eval $R/ref.json --label fp8_scale1 --json $R/eval.jsonl > $R/eval_fp8_scale1.log 2>&1
for pl in 512 1536; do
  B="1 16 64 128 256"; [ $pl = 1536 ] && B="16 64 128"
  python bench_m2.py --batch $B --prompt-len $pl --label bf16_p$pl --json $R/bench_m2.jsonl > $R/bench_m2_bf16_p$pl.log 2>&1
  NANOVLLM_KERNELS=decode python bench_m2.py --batch $B --prompt-len $pl --label bf16tri_p$pl --json $R/bench_m2.jsonl > $R/bench_m2_bf16tri_p$pl.log 2>&1
  NANOVLLM_KV_DTYPE=fp8 python bench_m2.py --batch $B --prompt-len $pl --label fp8_p$pl --json $R/bench_m2.jsonl > $R/bench_m2_fp8_p$pl.log 2>&1
done
echo GPU2 done
) &
(
conda activate engine
export CUDA_VISIBLE_DEVICES=3 NANOVLLM_PORT=2361
for r in 1 2; do
  python bench.py > $R/bench_bf16_r$r.log 2>&1
  NANOVLLM_KV_DTYPE=fp8 python bench.py > $R/bench_fp8_r$r.log 2>&1
done
for k in bf16 fp8; do
  D=auto; [ $k = fp8 ] && D=fp8
  NANOVLLM_KV_DTYPE=$D $NSYS -o $R/nsys/${k}_decode python nsys_m4.py --phase decode --batch 64 > $R/nsys/${k}_decode.log 2>&1
  /usr/local/cuda/bin/nsys export --type sqlite -o $R/nsys/${k}_decode.sqlite -f true $R/nsys/${k}_decode.nsys-rep > /dev/null 2>&1
  python m4/nsys_share.py $R/nsys/${k}_decode.sqlite --steps 20 > $R/nsys/${k}_decode.txt
done
conda activate vllm
VB="1 4 16 32 64 128 256"
python bench_m2_vllm.py --batch $VB --label vllm_bf16 --json $R/vllm.jsonl > $R/vllm_bf16.log 2>&1
python bench_m2_vllm.py --batch $VB --label vllm_fp8w --extra "{\"quantization\": \"fp8\"}" --json $R/vllm.jsonl > $R/vllm_fp8w.log 2>&1
python bench_m2_vllm.py --batch $VB --label vllm_fp8kv --extra "{\"kv_cache_dtype\": \"fp8\"}" --json $R/vllm.jsonl > $R/vllm_fp8kv.log 2>&1
MODEL=~/models/Qwen3-8B-AWQ python bench_m2_vllm.py --batch $VB --label vllm_awq --json $R/vllm.jsonl > $R/vllm_awq.log 2>&1
echo GPU3 done
) &
wait
