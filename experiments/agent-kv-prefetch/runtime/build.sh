#!/usr/bin/env bash
set -eu
out=${1:-/tmp/kv-runtime}
mkdir -p "$out"
cmake --build benchmarks/cuda/build --target inferllm -j6
nvcc -std=c++20 -arch=sm_89 -ccbin=/usr/bin/g++-13 -O3 -Iinclude -DINFERLLM_WITH_CUDA -DINFERLLM_QUEST_EXPERIMENT -DINFERLLM_QUEST_OFFLOAD -c experiments/sparse-attention-accuracy/quest/kernel.cu -o "$out/kernel.o"
/usr/bin/g++-13 -std=c++23 -O3 -pthread -Iinclude -I/usr/local/cuda/include -DINFERLLM_QUEST_OFFLOAD '-DBENCH_DEFAULT_MODEL=""' '-DBENCH_GIT_COMMIT=""' '-DBENCH_BUILD_TYPE="Release"' experiments/agent-kv-prefetch/swe-replay/worker.cpp "$out/kernel.o" benchmarks/cuda/build/engine/libinferllm.a -L"$HOME/miniconda3/lib" -L/usr/local/cuda/lib64 -Wl,-rpath,"$HOME/miniconda3/lib":/usr/local/cuda/lib64 -lpcre2-8 -licuuc -lcudart -o "$out/worker"
/usr/bin/g++-13 -std=c++23 -O3 -pthread -Iinclude -I/usr/local/cuda/include -DINFERLLM_FIXED_KV_BENCH '-DBENCH_DEFAULT_MODEL=""' '-DBENCH_GIT_COMMIT=""' '-DBENCH_BUILD_TYPE="Release"' benchmarks/cuda/bench.cpp "$out/kernel.o" benchmarks/cuda/build/engine/libinferllm.a -L"$HOME/miniconda3/lib" -L/usr/local/cuda/lib64 -Wl,-rpath,"$HOME/miniconda3/lib":/usr/local/cuda/lib64 -lpcre2-8 -licuuc -lcudart -o "$out/fixed-bench"
