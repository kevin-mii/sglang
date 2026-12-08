#!/bin/bash
# Batch 3: Creatify #10/#12 prototypes, true-warm direct-GPU reruns, combined stacks.
cd /workspace/study
R=./scripts/run_gen.sh
P=/workspace/wt/proto/python
run2() { local tag=$1; shift; for i in 1 2; do $R ${tag}_r$i cold "$@"; $R ${tag}_r$i warm "$@"; done; }
( export PYTHONPATH=$P SGLANG_DIFFUSION_WORKER_PRESTART=1; run2 prestart )
( export PYTHONPATH=$P SGLANG_DIFFUSION_TE_DIRECT_GPU=1; run2 tedirect )
for i in 1 2; do $R directgpu_tw$i warm --direct-gpu-weight-loading true; done
# bytecode-cached stacks
export PYTHONPYCACHEPREFIX=/workspace/pycache; unset PYTHONDONTWRITEBYTECODE
( export PYTHONPATH=$P; $R proto_prime warm )
run2 pyc_direct --direct-gpu-weight-loading true
( export PYTHONPATH=$P SGLANG_DIFFUSION_TE_DIRECT_GPU=1 SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1; run2 stack_noprestart --direct-gpu-weight-loading true --weight-loader-prefetch-checkpoints true )
( export PYTHONPATH=$P SGLANG_DIFFUSION_WORKER_PRESTART=1 SGLANG_DIFFUSION_TE_DIRECT_GPU=1 SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1; run2 stack_all --direct-gpu-weight-loading true --weight-loader-prefetch-checkpoints true )
( export PYTHONPATH=$P SGLANG_DIFFUSION_WORKER_PRESTART=1 SGLANG_DIFFUSION_TE_DIRECT_GPU=1 SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1; run2 stack_noprefetch --direct-gpu-weight-loading true )
echo BATCH3 DONE
