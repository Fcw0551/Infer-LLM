// Historical instrumentation is injected only into the experiment translation unit.
#define INFERLLM_QUEST_PROBE_HEADER "../../../experiments/sparse-attention-accuracy/quest/probe.cuh"
#include "../../../src/kernels/cuda/kernel_f32.cu"
