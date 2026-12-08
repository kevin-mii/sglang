#!/bin/bash
# Time a full SGLang server start (process launch -> first successful generate).
# usage: restart_bench.sh <gpu> <port> <model> <tag> [extra args...]
source ${HOTSWAP_ENV:-/workspace/hotswap/env.sh}
GPU=$1; PORT=$2; MODEL=$3; TAG=$4; shift 4
LOG=${HOTSWAP_RESULTS:-.}/restart_${TAG}.log
t0=$(date +%s.%N)
HIP_VISIBLE_DEVICES=$GPU python -m sglang.launch_server --model-path $MODEL --port $PORT --host 127.0.0.1 "$@" > $LOG 2>&1 &
PID=$!
until curl -s -m 600 -X POST localhost:$PORT/generate -H 'Content-Type: application/json' -d '{"text":"Hello","sampling_params":{"max_new_tokens":4,"temperature":0}}' | grep -q '"text"'; do
  sleep 1; kill -0 $PID 2>/dev/null || { echo "server died"; exit 1; }
done
t1=$(date +%s.%N)
echo "$TAG ready_s=$(python3 -c "print(round($t1-$t0,1))")" | tee -a ${HOTSWAP_RESULTS:-.}/restart_times.txt
kill $PID; wait $PID 2>/dev/null
