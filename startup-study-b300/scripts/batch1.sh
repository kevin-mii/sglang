#!/bin/bash
# A/B batch 1: each arm 2x cold + 2x warm (alternating cold/warm).
cd /workspace/study
R=./scripts/run_gen.sh
run2() { local tag=$1; shift; for i in 1 2; do $R ${tag}_r$i cold "$@"; $R ${tag}_r$i warm "$@"; done; }
# .pyc persisted (prefix pre-populated by an earlier compile + import)
( export PYTHONPYCACHEPREFIX=/workspace/pycache; unset PYTHONDONTWRITEBYTECODE; run2 pyc )
( export PYTHONPATH=/workspace/wt/pr53295/python; run2 pr53295 )
( export PYTHONPATH=/workspace/wt/pr51774/python; run2 pr51774 --weight-loader-prefetch-checkpoints true )
run2 directgpu --direct-gpu-weight-loading true
( export PYTHONPATH=/workspace/wt/pr54525/python SGLANG_DIFFUSION_USE_PINNED_WEIGHT_READER=true; run2 pr54525 --direct-gpu-weight-loading true )
echo BATCH1 DONE
