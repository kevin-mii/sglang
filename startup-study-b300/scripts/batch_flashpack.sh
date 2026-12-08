#!/bin/bash
# flashpack vs safetensors: component x format x cold/warm x 2, one process each.
cd /workspace/study/scripts
OUT=../logs/flashpack_load.log; : > $OUT
for rep in 1 2; do
 for comp in transformer text_encoder image_encoder vae; do
  for fmt in orig st fp; do
   for mode in cold warm; do
    if [ $mode = cold ]; then python pagecache.py evict /workspace/wan_i2v_720p /workspace/flashpack_out > /dev/null;
    else python pagecache.py resident /workspace/wan_i2v_720p > /dev/null; fi
    s=$(date +%s%N)
    r=$(python flashpack_bench.py load $comp $fmt 2>&1 | grep RESULT)
    echo "$r mode=$mode rep=$rep proc_s=$(( ($(date +%s%N)-s)/1000000 ))ms" | tee -a $OUT
   done
  done
 done
done
echo FP DONE >> $OUT
