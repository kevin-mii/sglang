#!/bin/bash
# usage: run_gen.sh TAG cold|warm [extra sglang generate args...]
# Timestamps every output line relative to launch. cold = evict model files
# from the page cache first (posix_fadvise DONTNEED; drop_caches is RO here).
TAG=$1; MODE=$2; shift 2
L=/workspace/study/logs/runs; mkdir -p $L
M=/workspace/wan_i2v_720p
if [ "$MODE" = cold ]; then python /workspace/study/scripts/pagecache.py evict $M; fi
# warm = whole model in page cache (an O_DIRECT reader in the previous run leaves it out)
if [ "$MODE" = warm ]; then find -L $M -type f -name "*.safetensors" -print0 | xargs -0 -P 16 -n 1 cat > /dev/null; fi
python /workspace/study/scripts/pagecache.py resident $M > $L/$TAG.$MODE.resident
export SGLANG_DIFFUSION_START_TS=$(date +%s.%N)
T0=$(date +%s%N)
sglang generate --model-path Wan-AI/Wan2.1-I2V-14B-720P-Diffusers \
  --image-path /workspace/study/inputs/i2v_1280x720.jpg \
  --prompt "A cat walks on the grass, realistic" \
  --num-frames 17 --num-inference-steps 2 --seed 0 \
  --output-path /workspace/study/out "$@" 2>&1 | \
  python -u -c "
import sys,time
t0=$T0/1e9
for l in sys.stdin: sys.stdout.write(f'[{time.time()-t0:8.2f}] '+l)
" > $L/$TAG.$MODE.log
echo "exit=${PIPESTATUS[0]} total=$(( ($(date +%s%N)-T0)/1000000 ))ms" >> $L/$TAG.$MODE.log
tail -1 $L/$TAG.$MODE.log
