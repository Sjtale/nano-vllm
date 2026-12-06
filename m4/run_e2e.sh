#!/bin/bash
# M4 端到端：GPU2 正确性 + 固定 batch；GPU3 bench.py 吞吐
cd ~/nano-vllm && source ~/miniforge3/etc/profile.d/conda.sh && conda activate engine
R=m4/results
(
export CUDA_VISIBLE_DEVICES=2 NANOVLLM_PORT=2340
for k in base all; do
  K=$k; [ $k = base ] && K=""
  NANOVLLM_KERNELS=$K timeout 600 python test_m1_correctness.py --budget 4096 --out $R/correct_$k.json > $R/correct_$k.log 2>&1
done
NANOVLLM_KERNELS= timeout 600 python test_m1_correctness.py --budget 4096 --eager 1 --out $R/correct_eager.json > $R/correct_eager.log 2>&1
python test_m1_correctness.py --compare $R/correct_base.json $R/correct_all.json > $R/compare_all.txt 2>&1
python test_m1_correctness.py --compare $R/correct_base.json $R/correct_eager.json > $R/compare_eager.txt 2>&1
for k in base norm prefill decode all; do
  K=$k; [ $k = base ] && K=""
  NANOVLLM_KERNELS=$K timeout 900 python bench_m2.py --batch 1 16 64 128 --label $k --json $R/bench_m2.jsonl > $R/bench_m2_$k.log 2>&1
done
echo GPU2 done
) &
(
export CUDA_VISIBLE_DEVICES=3 NANOVLLM_PORT=2341
for r in 1 2; do for k in base norm prefill decode all; do
  K=$k; [ $k = base ] && K=""
  NANOVLLM_KERNELS=$K timeout 900 python bench.py > $R/bench_${k}_r$r.log 2>&1
done; done
echo GPU3 done
) &
wait
