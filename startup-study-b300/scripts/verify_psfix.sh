#!/bin/bash
# Verify moonrise parallel_safetensors fix d7320c7467: auto, cold -> restart -> fully cached -> cold.
cd /workspace/study
export PYTHONPATH=/workspace/wt/psdiff/python SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1
R=./scripts/run_gen.sh
$R psfix_r1 cold --direct-gpu-weight-loading true
$R psfix_r1 warm --direct-gpu-weight-loading true          # restart right after an O_DIRECT start
cat /workspace/wan_i2v_720p/transformer/*.safetensors > /dev/null  # fully cache the DiT
$R psfix_r2 warm --direct-gpu-weight-loading true          # fully cached
$R psfix_r2 cold --direct-gpu-weight-loading true          # evict + restart
for f in logs/runs/psfix_r1.cold.log logs/runs/psfix_r1.warm.log logs/runs/psfix_r2.warm.log logs/runs/psfix_r2.cold.log; do
  echo "== $f $(tail -1 $f)"
  grep -h "parallel_safetensors:\|Max peak\|Misaligned" $f | sed 's/.*\] //' | cut -c1-160
  grep -o 'Loaded transformer.*vram: [0-9.]* GB' $f | grep -o 'vram.*'
done
python scripts/parse_runs.py logs/runs/psfix_*.log
