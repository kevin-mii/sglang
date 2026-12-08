#!/bin/bash
# Batch 3: combined stacks. All with the .pyc cache (prefix pre-primed per tree).
cd /workspace/study
R=./scripts/run_gen.sh
run2() { local tag=$1; shift; for i in 1 2; do $R ${tag}_r$i cold "$@"; $R ${tag}_r$i warm "$@"; done; }
export PYTHONPYCACHEPREFIX=/workspace/pycache; unset PYTHONDONTWRITEBYTECODE
( export PYTHONPATH=/workspace/wt/stack/python; $R stack_prime warm )
run2 pyc_direct --direct-gpu-weight-loading true
( export PYTHONPATH=/workspace/wt/stack/python; run2 stack --direct-gpu-weight-loading true --weight-loader-prefetch-checkpoints true )
( export PYTHONPATH=/workspace/wt/stack/python; run2 stack_noprefetch --direct-gpu-weight-loading true )
echo BATCH3 DONE
