#!/usr/bin/env bash
# Run from repository root. Each process warms up on the same shape it measures.
set -eu
bench=${1:-/tmp/kv-fixed/fixed-bench}
dest=${2:-experiments/agent-kv-prefetch/runtime/fixed-length}
mkdir -p "$dest"
prompt=4096
generated=512
for mode in demand prefetch; do
    base="$dest/p$prompt-n$generated-$mode"
    KV_MODE="$mode" "$bench" --model models/Qwen3-0.6B-F32.gguf --backend cuda:0 \
        --mode pg -p "$prompt" -n "$generated" -t 8 --warmup 1 -r 1 --csv "$base.csv" >"$base.log" 2>&1
done
