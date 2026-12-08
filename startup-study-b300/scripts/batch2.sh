#!/bin/bash
# Batch 2: moonrise parallel_safetensors diffusion branch (+controls), first-boot JIT cost.
cd /workspace/study
R=./scripts/run_gen.sh
run2() { local tag=$1; shift; for i in 1 2; do $R ${tag}_r$i cold "$@"; $R ${tag}_r$i warm "$@"; done; }
PS=/workspace/wt/psdiff/python
( export PYTHONPATH=$PS; run2 psbase )
( export PYTHONPATH=$PS; run2 psdirect --direct-gpu-weight-loading true )
( export PYTHONPATH=$PS SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1; run2 psreader --direct-gpu-weight-loading true )
( export PYTHONPATH=$PS SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1 STUDY_PS_DIRECT_IO=always; run2 psalways --direct-gpu-weight-loading true )
( export PYTHONPATH=$PS SGLANG_DIFFUSION_PARALLEL_SAFETENSORS=1 STUDY_PS_DIRECT_IO=never; run2 psnever --direct-gpu-weight-loading true )
# first boot: empty kernel caches (moved aside, restored after)
C="$HOME/.cache/sglang $HOME/.cache/sgl_diffusion $HOME/.nv/ComputeCache /tmp/torchinductor_root"
for c in $C; do [ -e $c ] && mv $c /workspace/jit_cache_backup/$(echo $c | tr / _); done
for i in 1 2; do
  for c in $C; do rm -rf $c; done
  $R firstboot_r$i cold
done
du -sh $C 2>/dev/null > logs/firstboot_cache_sizes.txt
for c in $C; do rm -rf $c; b=/workspace/jit_cache_backup/$(echo $c | tr / _); [ -e $b ] && mv $b $c; done
echo BATCH2 DONE
