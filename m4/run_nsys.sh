#!/bin/bash
cd ~/nano-vllm && source ~/miniforge3/etc/profile.d/conda.sh && conda activate engine
R=m4/results/nsys; mkdir -p $R
NSYS="/usr/local/cuda/bin/nsys profile -t cuda,nvtx -s none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true"
one() {  # gpu kernels phase args...
  g=$1; k=$2; ph=$3; shift 3
  K=$k; [ $k = base ] && K=""
  n=$R/${k}_${ph}
  CUDA_VISIBLE_DEVICES=$g NANOVLLM_PORT=235$g NANOVLLM_KERNELS=$K $NSYS -o $n python nsys_m4.py --phase $ph "$@" > $n.log 2>&1
  /usr/local/cuda/bin/nsys export --type sqlite -o $n.sqlite -f true $n.nsys-rep > /dev/null 2>&1
  python m4/nsys_share.py $n.sqlite --steps $([ $ph = decode ] && echo 20 || echo 5) > $n.txt
}
( one 2 base prefill --batch 8 --prompt-len 1024 --steps 5; one 2 base decode --batch 64 ) &
( one 3 all prefill --batch 8 --prompt-len 1024 --steps 5; one 3 all decode --batch 64 ) &
wait
cat $R/*.txt
