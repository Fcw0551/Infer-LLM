#ifdef INFERLLM_WITH_CUDA
#include <cassert>
#include "kvcache/kv_page_view.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <math_constants.h>
#include "../../../include/kernels/cuda/kernel_f32.hpp"
#include "../../../include/tensor.hpp"      // Tensor 的完整定义
#include "../../../include/op_params.hpp"  // AttnParams 的定义
#include "../../../include/util.hpp"        // INFERLLM_TENSOR_*_LOCALS 宏
#include "../../../include/kvcache/KVStorages/kvObjectCache.hpp"
#include <algorithm>
#include <cstdio>
#include <chrono>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>

namespace CUDA_F32
{
#ifdef INFERLLM_QUEST_EXPERIMENT
#include INFERLLM_QUEST_PROBE_HEADER
#endif
    // ------------------------------------------------------------------------------------------------------------------

    template <int BLOCK_SIZE>
    __global__ void rms_norm(const float *x_base, const float *weight, float *dst_base, const float eps, int64_t hidden_dim){
        static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0);

        const int64_t row = blockIdx.x;
        const int tid = threadIdx.x;

        const float *x = x_base + row * hidden_dim;
        float *dst = dst_base + row * hidden_dim;

        __shared__ float sums[BLOCK_SIZE];
        __shared__ float inv_rms;

        //  每个线程负责部分元素，局部平方和保存在寄存器中
        float local_sum = 0.0f;     // 不要用dst，直接用一个局部变量，用dst还得读回去显存
        for (int64_t c = tid; c < hidden_dim; c += BLOCK_SIZE){
            const float value = x[c];
            local_sum += value * value;
        }

        //  将各线程的局部结果放进共享内存
        sums[tid] = local_sum;  
        __syncthreads();            // 同步

        //  树形归约：最终 sums[0] 是整个向量的平方和
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2){
            if (tid < stride){
                sums[tid] += sums[tid + stride];        // 交叉分配 合并访存
            }
            __syncthreads(); // 每轮完了之后一定要同步
        }

        //  整个向量共享同一个缩放系数
        if (tid == 0){
            inv_rms = rsqrtf(sums[0] / static_cast<float>(hidden_dim) + eps);
        }
        __syncthreads(); // 一定要加，因为可能tid=0的warp跑的慢，别的warp跑的快，导致下面写回自己的就错了

        //  每个线程写回自己负责的元素
        for (int64_t c = tid; c < hidden_dim; c += BLOCK_SIZE){
            dst[c] = x[c] * inv_rms * weight[c];
        }
    }

    cudaError_t compute_rms_norm(Tensor *dst, cudaStream_t stream){
        // x            : [n_embd , n_tokens]
        // x            : [n_head_embd,head,n_tokens,batch]   //有可能是拆分多头的，但是都是统一沿着第一维度去做rms_norm的
        // weight       : [n_embd,1,1,1]        // gamma γ
        // rms_norm_i   : [n_embd , n_tokens]

        Tensor* src0 = dst->src[0];
        Tensor* src1 = dst->src[1];

        assert(src0->dims[0] == dst->dims[0]);
        assert(src0->dims[1] == dst->dims[1]);
        assert(src0->dims[2] == dst->dims[2]);
        assert(src0->dims[3] == dst->dims[3]);

        INFERLLM_TENSOR_BINARY_LOCALS

        float eps= 0;
        std::memcpy(&eps,&dst->op_params[0],sizeof(eps));

        const float *x_base = static_cast<const float *>(src0->data);
        const float *weight_base = static_cast<const float *>(src1->data);
        float *dst_base = static_cast<float *>(dst->data);
        // 配置核函数
        // 第一维度是要沿着去做rms_norm的，所以有依赖，不同归一化向量之间是没有依赖的
        constexpr int THREADS = 256;
        const int64_t hidden_dim = src0->dims[0];
        const int64_t rows = src0->dims[1] * src0->dims[2] * src0->dims[3];
        rms_norm<THREADS><<<static_cast<unsigned>(rows), THREADS, 0, stream>>>(x_base, weight_base, dst_base, eps, hidden_dim);

        return cudaGetLastError();
    }

    // -----------------------------------------------------------------------------------------------------------------------

    __global__ void get_rows(const float *table, const int32_t *indices, float *dst, int64_t hidden_dim, int64_t n_idx)
    {
        // 先找坐标
        const size_t row = blockIdx.x; //  计算第几token
        const size_t col = blockIdx.y * blockDim.x + threadIdx.x;
        if (row >= n_idx || col >= hidden_dim)
        {
            return;
        }
        // 计算偏移量
        const size_t token_id = indices[row];
        dst[row * hidden_dim + col] = table[token_id * hidden_dim + col];
    }
    cudaError_t compute_get_rows(Tensor *dst, cudaStream_t stream)
    {
        //  F32
        //  table:   [n_embd, n_vocab, B1, B2]      ← 4 维
        //  indices: [n_idx, B1, B2]                ← 3 维
        //  输出:    [n_embd, n_idx, B1, B2]        ← 4 维
        Tensor *src0 = dst->src[0];
        Tensor *src1 = dst->src[1];
        INFERLLM_TENSOR_BINARY_LOCALS // 宏展开

            assert(src0 && src1);
        assert(src0->dims[0] == dst->dims[0]);
        assert(src1->dims[0] == dst->dims[1]);
        assert(src0->dims[2] == src1->dims[1]);
        assert(src0->dims[3] == src1->dims[2]);

        // 注意tensor的所有材料都应该是在gpu上

        const float *table_base = static_cast<const float *>(src0->data);
        const int32_t *indices_base = static_cast<const int32_t *>(src1->data);
        float *dst_base = static_cast<float *>(dst->data);

        // 配置核函数 todo:
        constexpr int THREADS = 256;
        dim3 block_dims(THREADS, 1, 1);
        dim3 grid_dims(dims10 * dims11 * dims12, (dims00 + block_dims.x - 1) / block_dims.x); // 为了容纳更多的token数量，这里把token放在gridDims.x

        // 启动核函数
        get_rows<<<grid_dims, block_dims, 0, stream>>>(table_base, indices_base, dst_base, dims00, dims10 * dims11 * dims12); // 不使用共享内存，因为就是简单的gather

        return cudaGetLastError();
    }

    // ---------------------------------------------------------------------------------------------------------------

    template <int BLOCK_SIZE>
    __global__ void mul_mat(const float *w_base, const float *x_base, float *dst_base, int64_t hidden_dim)
    {
        static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0);
        const int tid = threadIdx.x;
        const int64_t n_out = blockIdx.x;
        const int64_t n_tokens = blockIdx.y;

        // 当前block负责的位置
        const float *w = w_base + n_out * hidden_dim;
        const float *x = x_base + n_tokens * hidden_dim;
        float *dst = dst_base + n_tokens * gridDim.x + n_out;

        // 共享内存的申请
        __shared__ float sums[BLOCK_SIZE];

        float local_sum = 0.0f;
        for (int64_t i = tid; i < hidden_dim; i += BLOCK_SIZE)
        {
            local_sum += x[i] * w[i];
        }

        sums[tid] = local_sum; // 放入共享内存，一会做归约
        __syncthreads();       // 同步，确保多有的warp都放到共享内存当中

        // 归约（交叉分配）
        for (int stride = BLOCK_SIZE / 2; stride > 0; stride /= 2)
        {
            if (tid < stride)
            {
                sums[tid] += sums[stride + tid];
            }
            __syncthreads(); // 每轮都要同步才能进入下一轮
        }
        // 共享内存第一个位置就是放着归约的结果了
        if (tid == 0)
            dst[0] = sums[0];
    }
    cudaError_t compute_mul_mat(Tensor *dst, cudaStream_t stream)
    {
        // w     : [n_embd, n_out]
        // x     : [n_embd, n_tokens]
        // out   : [n_out, n_tokens]
        //  x*w（转置）
        Tensor *src0 = dst->src[0];
        Tensor *src1 = dst->src[1];
        INFERLLM_TENSOR_BINARY_LOCALS
        assert(dims00 == dims10);
        assert(dims01 == dims0);
        assert(dims11 == dims1);

        const float *w_base = static_cast<const float *>(src0->data);
        const float *x_base = static_cast<const float *>(src1->data);
        float *dst_base = static_cast<float *>(dst->data);

        // 矩阵相乘就是对应位置相乘再相加
        // 一：可以利用局部变量先把中间值存下来，避免频繁的读取显存
        // 二：利用共享内存归约
        constexpr int THREADS = 256; // 一个block的大小
        // grid的大小就是dst的大小
        dim3 grid(static_cast<unsigned>(dims0), static_cast<unsigned>(dims1));
        mul_mat<THREADS><<<grid,THREADS, 0, stream>>>(w_base, x_base, dst_base, dims00);
        return cudaGetLastError();
    }

    // ------------------------------------------------------------------------------------------------------------------

    // 先暂时实现拷贝版本，因为view还没有完整的做好
    cudaError_t compute_reshape(Tensor *dst, cudaStream_t stream)
    {
        if (!dst || !dst->src[0])
        {
            return cudaErrorInvalidValue;
        }
        Tensor *src0 = dst->src[0];
        if (src0->dataType != dst->dataType || src0->element_count() != dst->element_count())
        {
            return cudaErrorInvalidValue;
        }

        // 与 CPU 版本相同：前提是输入、输出均为连续布局
        // 形状和 strides 已在建图时设置，这里只复制数据
        const size_t bytes = src0->byte_size();
        if (bytes == 0)
        {
            return cudaSuccess;
        }
        if (!src0->data || !dst->data)
        {
            return cudaErrorInvalidValue;
        }
        if (src0->data == dst->data)
        {
            return cudaSuccess;
        }

        // 在调用方的流上排队，不在算子内同步；直接返回复制 API 的错误码
        return cudaMemcpyAsync(dst->data, src0->data, bytes, cudaMemcpyDeviceToDevice, stream);
    }

    // 一个 block 处理一个 (token, head)，每个线程旋转前后半区的一对元素
    // x/dst: [hidden_dim, n_head, n_token, 1]，theta: [hidden_dim/2, n_ctx]
    __global__ void rope(const float *x_base, const int32_t *inp_pos_base, const float *theta_base, float *dst_base, int64_t hidden_dim, int64_t n_head, int64_t n_ctx, bool interleaved)
    {
        const int64_t row = blockIdx.x;
        const int64_t token = row / n_head;           // 计算的是第几个token
        const int64_t position = inp_pos_base[token]; // 该token的实际的下标
        // 位置值在显存中检查；非法位置触发设备错误，由调用方同步时检查
        if (position < 0 || position >= n_ctx)
        {
            __trap();
            return;
        }
        // 从哪里取，放到哪里
        const int64_t n_pairs = hidden_dim / 2;
        const float *x = x_base + row * hidden_dim;
        float *out = dst_base + row * hidden_dim;
        const float *theta = theta_base + position * n_pairs;

        for (int64_t j = threadIdx.x; j < n_pairs; j += blockDim.x)
        {
            float s, c;
            sincosf(theta[j], &s, &c); // 计算sinθ和cosθ
            // 先读完一对输入，允许 dst 与 x 完全同址
            const int64_t first = interleaved ? 2 * j : j;
            const int64_t second = interleaved ? first + 1 : n_pairs + j;
            const float x0 = x[first];
            const float x1 = x[second];
            out[first] = x0 * c - x1 * s;
            out[second] = x0 * s + x1 * c;
        }
    }

    cudaError_t compute_rope(Tensor *dst, cudaStream_t stream)
    {
        if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2])
        {
            return cudaErrorInvalidValue;
        }
        const Tensor *src0 = dst->src[0]; // x
        const Tensor *src1 = dst->src[1]; // inp_pos
        const Tensor *src2 = dst->src[2]; // theta
        const int64_t hidden_dim = src0->dims[0];
        const int64_t n_head = src0->dims[1];
        const int64_t n_token = src0->dims[2];

        if (n_token == 0)
        {
            return cudaSuccess;
        }

        const float *x_base = static_cast<const float *>(src0->data);
        const int32_t *inp_pos_base = static_cast<const int32_t *>(src1->data);
        const float *theta_base = static_cast<const float *>(src2->data);
        float *dst_base = static_cast<float *>(dst->data);
        constexpr unsigned THREADS = 64;
        const dim3 block(THREADS);
        const dim3 grid(static_cast<unsigned>(n_head * n_token));
        rope<<<grid, block, 0, stream>>>(x_base, inp_pos_base, theta_base, dst_base, hidden_dim, n_head, src2->dims[1], dst->op_params[0] != 0);
        return cudaGetLastError();
    }

    // -----------------------------------------------------------------------------------------

    cudaError_t compute_cpy(Tensor *dst, cudaStream_t stream)
    {
        if (!dst || !dst->src[0])
        {
            return cudaErrorInvalidValue;
        }
        const Tensor *src = dst->src[0];

        // ----- 检查源和目标 ------
        if (!src->data || !dst->data || src->dataType != dst->dataType || src->dims != dst->dims)
        {
            return cudaErrorInvalidValue;
        }
        return cudaMemcpyAsync(dst->data, src->data, src->byte_size(), cudaMemcpyDefault, stream);
    }

    // -----------------------------------------------------------------------------------------

    cudaError_t compute_view(Tensor *dst, cudaStream_t stream)
    {
        return cudaSuccess;
    }

    // ------------------------------------------------------------------------------------

    template <int BLOCK_SIZE>
    __global__ void score(const float *q_base, const float *k_base, float *scores, int64_t n_tokens_q, int64_t n_tokens_kv, int64_t n_heads, int64_t n_heads_kv,int64_t head_dim,int64_t group_size, int64_t n_past, float scale, int64_t window, int64_t sink){
        static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0);
        // 使用共享内存 + 局部变量（防止重复的读取dst）
        int tid = threadIdx.x;
        int64_t row = blockIdx.x; // 第几个任务

        // 以下的s标识score矩阵
        int64_t s_h = row / (n_tokens_q * n_tokens_kv);                             // 相当于要第几个头
        int64_t s_y = (row - (s_h * n_tokens_q * n_tokens_kv)) / n_tokens_kv;       // 相当于要q的第几个token
        int64_t s_x = row - (s_h * n_tokens_q * n_tokens_kv) - (s_y * n_tokens_kv); // 相当于要k的第几个token

        // GQA?
        const int64_t kv_head = s_h / group_size;

        // 同一个 block 的判断一致，可以在归约同步前整体返回
        const int64_t query = n_past + s_y;
        if (s_x > query || (window && s_x >= sink && s_x <= query - window)){
            if (tid == 0){
                scores[row] = -CUDART_INF_F;
            }
            return;
        }
        // 不会被掩码干扰的位置，score当中应该计算的位置

        // 计算src的位置
        const float *q_start = q_base + s_y * head_dim * n_heads + s_h * head_dim;
        const float *k_start = k_base + s_x * head_dim * n_heads_kv + kv_head * head_dim;

        __shared__ float sums[BLOCK_SIZE]; // 共享内存

        float local_sum = 0.0f;
        
        for (int64_t i = tid; i < head_dim; i += BLOCK_SIZE){
            local_sum += q_start[i] * k_start[i];
        }
        sums[tid] = local_sum;
        __syncthreads();

        // 开始归约
        for (int strides = BLOCK_SIZE / 2; strides > 0; strides /= 2){
            if(tid<strides){
                sums[tid]+=sums[tid+strides];
            }
            __syncthreads();
        }
        // 共享内存第一个就是放着每个block的每个任务的结果
        if (tid == 0){
            scores[row] = sums[0] * scale;
        }
    }
    template<int BLOCK_SIZE>
    __global__ void softmax(float* scores_base, float * dst_base,const float* v_base,int64_t n_heads,int64_t n_heads_kv,int64_t head_dim,int64_t n_tokens_q,int64_t n_tokens_kv,int64_t group_size){
        // 一个block处理一行
        int tid = threadIdx.x;
        int64_t row = blockIdx.x;
        float *scores = scores_base + row * n_tokens_kv;

        // 共享内存进行归约一行
       __shared__ float scratch[BLOCK_SIZE];
       float local_max = -CUDART_INF_F;
       for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE){
           local_max = fmaxf(local_max, scores[i]);
       }
       scratch[tid] = local_max;
       __syncthreads();
       for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1){
           if (tid < stride){
               scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
           }
           __syncthreads();
       }
       const float row_max = scratch[0];    // 一行里面的最大值
       __syncthreads();


       float local_sum = 0.0f;
       for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE){
           const float value = expf(scores[i] - row_max);
           scores[i] = value; // 原地保存指数值，后面归一化时使用
           local_sum += value;
       }
       scratch[tid] = local_sum;
       __syncthreads();

       // 再次归约，此时求的是分母
       for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1){
           if (tid < stride){
               scratch[tid] += scratch[tid+stride];
           }
           __syncthreads();
       }
       const float sum = scratch[0];
       __syncthreads();

       // 每个数值直接除以分母即可
       for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE){
           scores[i]/=sum;
       }
       __syncthreads();

       // Sh * Vh
       const int64_t q_head = row / n_tokens_q;
       const int64_t q_token = row % n_tokens_q;
       const int64_t kv_head = q_head / group_size;

       // 输出布局：[head_dim, n_heads, n_tokens_q]
       float *out = dst_base + (q_token * n_heads + q_head) * head_dim;

       // V 布局：[head_dim, n_heads_kv, n_tokens_kv]
       for (int64_t d = tid; d < head_dim; d += BLOCK_SIZE){
           float acc = 0.0f;

           for (int64_t k = 0; k < n_tokens_kv; ++k){
               const int64_t offset = (k * n_heads_kv + kv_head) * head_dim + d;

               acc += scores[k] * v_base[offset];
           }

           out[d] = acc;
       }
    }

    // 连续全量 Attention 执行核心（供 compute_flash_attn 与 Quest 分页 prefill 阶段复用）
    static cudaError_t run_dense_flash_attn(
        const float *q_base, const float *k_base, const float *v_base, float *dst_base,
        int64_t n_tokens_q, int64_t n_tokens_kv, int64_t n_heads, int64_t n_heads_kv,
        int64_t head_dim, int64_t group_size, float scale, const AttnParams &p, cudaStream_t stream)
    {
        const int64_t score_count = n_tokens_q * n_tokens_kv * n_heads;
        float *scores = nullptr;
        cudaError_t error = cudaMalloc(reinterpret_cast<void **>(&scores),static_cast<size_t>(score_count) * sizeof(float));
        if (error != cudaSuccess){
            return error;
        }

        constexpr unsigned THREADS = 32;
        dim3 block(THREADS);
        dim3 grid(static_cast<unsigned>(score_count));
        score<THREADS><<<grid, block, 0, stream>>>(q_base, k_base, scores,n_tokens_q, n_tokens_kv, n_heads, n_heads_kv, head_dim, group_size,static_cast<int64_t>(p.n_ctx), scale,
            p.sliding_window, p.attention_sink_tokens);
        cudaError_t err = cudaGetLastError();
#ifdef INFERLLM_QUEST_EXPERIMENT
        if (err == cudaSuccess && n_tokens_q == 1 && quest_probe::block_size)
            err = quest_probe::select(q_base, k_base, scores, n_tokens_kv, n_heads, n_heads_kv, head_dim, stream);
#endif
        // 一行一个softmax  所以开的个数就等于头数*行数即可
        if (err == cudaSuccess){
            softmax<THREADS><<<n_heads * n_tokens_q, block, 0, stream>>>(scores, dst_base, v_base, n_heads, n_heads_kv, head_dim, n_tokens_q, n_tokens_kv, group_size);
            err = cudaGetLastError();
        }

#ifdef INFERLLM_QUEST_EXPERIMENT
        if (err == cudaSuccess && n_tokens_q == 1)
            err = quest_probe::capture(q_base, k_base, scores, n_tokens_kv, n_heads, n_heads_kv, head_dim, stream);
#endif

        // 等待已提交的任务结束，再清理 scores
        // 即使第二次启动失败，也要考虑第一次已经提交的任务
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        cudaError_t free_err = cudaFree(scores);

        // 优先保留最先发现的错误
        if (err != cudaSuccess)
            return err;
        if (sync_err != cudaSuccess)
            return sync_err;
        return free_err;
    }

    cudaError_t compute_flash_attn(Tensor *dst, cudaStream_t stream){
        // q[head_dim, n_heads,n_tokens_q]
        // k[head_dim, n_heads_kv,n_tokens_kv]
        // v[head_dim, n_heads_kv,n_tokens_kv]
        // dst[head_dim, n_heads,n_tokens_q]

        if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2])
            return cudaErrorInvalidValue;
        Tensor *src0 = dst->src[0];
        Tensor *src1 = dst->src[1];
        Tensor *src2 = dst->src[2];

        const float *q_base = static_cast<const float *>(src0->data);
        const float *k_base = static_cast<const float *>(src1->data);
        const float *v_base = static_cast<const float *>(src2->data);
        float *dst_base = static_cast<float *>(dst->data);


        const int64_t n_tokens_q = src0->dims[2];
        const int64_t n_tokens_kv = src1->dims[2];
        const int64_t n_heads = src0->dims[1];
        const int64_t head_dim = src0->dims[0];
        const int64_t n_heads_kv = src1->dims[1];
        const int64_t group_size = n_heads / n_heads_kv;
        
        // Tensor 描述在 CPU，只有 data 指向显存；op_params 可以直接 memcpy
        AttnParams p{};
        std::memcpy(&p, dst->op_params, sizeof(p));

        const float scale = p.scale > 0.0f ? p.scale : 1.0f / std::sqrt(static_cast<float>(head_dim));
        return run_dense_flash_attn(q_base, k_base, v_base, dst_base, n_tokens_q, n_tokens_kv,
                                    n_heads, n_heads_kv, head_dim, group_size, scale, p, stream);
    }

// ---------------------------------------------------------------------------------------

    __global__ void add(const float *a_base, const float *b_base, float *dst_base,int64_t len){
        const int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;

        // 第一个元素
        if (offset < len){
            dst_base[offset] = a_base[offset] + b_base[offset];
        }

        // 第二个元素
        const int64_t second = offset + blockDim.x;
        if (second < len){
            dst_base[second] = a_base[second] + b_base[second];
        }
    }
    cudaError_t compute_add(Tensor *dst, cudaStream_t stream){
        Tensor* src0 = dst->src[0];
        Tensor* src1 = dst->src[1];

        INFERLLM_TENSOR_BINARY_LOCALS

        // a[dims,token]
        const float *a_base = static_cast<const float *>(src0->data);
        const float *b_base = static_cast<const float *>(src1->data);
        float *dst_base = static_cast<float *>(dst->data);

        const int64_t len = src0->element_count();
        if (len == 0){
            return cudaSuccess;
        }
        // 配置核函数
        constexpr unsigned THREADS = 32;
        constexpr unsigned ELEMENTS_PER_BLOCK = THREADS * 2;

        dim3 block(THREADS);
        dim3 grid(static_cast<unsigned>((len - 1) / ELEMENTS_PER_BLOCK + 1));

        add<<<grid, block, 0, stream>>>(a_base, b_base, dst_base, len);

        return cudaGetLastError();
    }


// --------------------------------------------------------------------------
    __global__ void mul(const float *a_base, const float *b_base, float *dst_base, int64_t len){
        const int64_t offset = static_cast<int64_t>(blockIdx.x) * blockDim.x * 2 + threadIdx.x;
        // 第一个元素
        if (offset < len){
            dst_base[offset] = a_base[offset] * b_base[offset];
        }

        // 第二个元素
        const int64_t second = offset + blockDim.x;
        if (second < len){
            dst_base[second] = a_base[second] * b_base[second];
        }
    }
    cudaError_t compute_mul(Tensor *dst, cudaStream_t stream){
        Tensor *src0 = dst->src[0];
        Tensor *src1 = dst->src[1];

        INFERLLM_TENSOR_BINARY_LOCALS

        const float *a_base = static_cast<const float *>(src0->data);
        const float *b_base = static_cast<const float *>(src1->data);
        float *dst_base = static_cast<float *>(dst->data);

        const int64_t len = src0->element_count();
        if (len == 0)
        {
            return cudaSuccess;
        }
        // 配置核函数
        constexpr unsigned THREADS = 32;
        constexpr unsigned ELEMENTS_PER_BLOCK = THREADS * 2;

        dim3 block(THREADS);
        dim3 grid(static_cast<unsigned>((len - 1) / ELEMENTS_PER_BLOCK + 1));

        mul<<<grid, block, 0, stream>>>(a_base, b_base, dst_base, len);

        return cudaGetLastError();
    }

// ------------------------------------------------------------------------------------------------
    __global__ void silu(const float* src_base,float* dst_base,int64_t width){
        const int64_t offset = 2 * blockIdx.x * blockDim.x + threadIdx.x;
         if (offset < width){
            dst_base[offset] = src_base[offset] / (1.0f + expf(-src_base[offset]));
        }

        // 第二个元素
        const int64_t second = offset + blockDim.x;
        if (second < width){
             dst_base[second] = src_base[second] / (1.0f + expf(-src_base[second]));
        }
    }
    cudaError_t compute_silu(Tensor *dst, cudaStream_t stream){
        Tensor* src0 = dst->src[0];
        INFERLLM_TENSOR_UNARY_LOCALS

        const float *src_base = static_cast<const float *>(src0->data);
        float *dst_base = static_cast<float *>(dst->data);

        const int64_t size = src0->element_count();

        // 配置核函数
        constexpr unsigned THREADS = 32;
        constexpr unsigned ELEMENTS_PER_BLOCK = THREADS * 2;

        dim3 block(THREADS);
        dim3 grid(static_cast<unsigned>((size- 1) / ELEMENTS_PER_BLOCK + 1));

        silu<<<grid, block, 0, stream>>>(src_base, dst_base, size);

        return cudaGetLastError();
    }





















    // ---------------- Quest 分页 F32 算子（GGML_OP_CPY_QUEST / GGML_OP_FLASH_ATTN_QUEST） ----------------
    //
    // 本节按「1. Util 工具与数据结构 → 2. CUDA 核函数 → 3. KVAttentionState 分页执行器 → 4. 对外算子入口」
    // 自底向上顺序组织，所有辅助工具集中在一起，阅读与调用关系呈线性展开：
    //   - 1. kv_blocks（Util）：Buffer / History / wait_copy_stream / transfer
    //   - 2. kv_blocks（Kernels）：summarize / rank_pages / score_quest / softmax_quest / launch_paged_attention
    //   - 3. KVAttentionState：summarize_on_write / prefill（全量分页）/ decode（稀疏分页）及各自子步骤
    //   - 4. 对外入口：compute_cpy_quest / compute_flash_attn_quest

    namespace kv_blocks
    {
        // ==================== 1. Util 工具与数据结构 ====================

        // 轻量级单块 GPU 临时缓冲区（只增不缩，RAII 自动释放）
        template <class T>
        struct Buffer
        {
            T *ptr = nullptr;
            size_t capacity = 0;
            Buffer() = default;
            Buffer(const Buffer &) = delete;
            Buffer &operator=(const Buffer &) = delete;
            ~Buffer() { cudaFree(ptr); }
            void reserve(size_t count)
            {
                if (capacity >= count)
                    return;
                T *next = nullptr;
                checked(cudaMalloc(&next, count * sizeof(T))); // 是在显存上开辟的一个小空间来存储
                cudaFree(ptr);
                ptr = next;
                capacity = count;
            }
        };

        // 单层在一条序列中的 Quest 稀疏注意力摘要状态（预取历史由 KVPrefetchPolicy 自行维护）
        struct History
        {
            int summarized = 0;         // 已经计算过 min/max 摘要的 token 前缀长度
            Buffer<float> low, high;    // 每页每个 KV 维度的最小值 / 最大值摘要向量 [max_pages, kv_heads*dim]
            std::uint64_t first_id = 0; // 第 0 页的 StorageId，用于检测序列是否已重置/切换
        };

        // 等待异步复制流 copy_stream 完成所有在途 H2D/D2H 搬运，并累计等待耗时
        static void wait_copy_stream(ObjectCache &cache)
        {
            auto started = std::chrono::steady_clock::now();
            checked(cudaStreamSynchronize(cache.copy_stream));
            cache.stats.copy_wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }

        // ==================== 2. Quest 分页 CUDA 核函数（按执行管线顺序） ====================

        // 核函数 0a：竖切模式写分发 —— 将上游 [head_dim, kv_heads, count] 按 (token, kv_head) 分散写到各 head 目标区
        // page_dsts[p_rel * kv_heads + h] 指向该页起始位置 p_begin = max(begin, p * page_size) 对应的 GPU 槽或暂存区起点
        __global__ void scatter_kv_heads(const float *src, float *const *page_dsts, int first_page,
                                         int begin, int kv_heads, int head_dim, int page_size)
        {
            const int t = blockIdx.x;
            const int h = blockIdx.y;
            const int pos = begin + t;
            const int p = pos / page_size;
            const int p_begin = max(begin, p * page_size);
            float *dst = page_dsts[(p - first_page) * kv_heads + h];
            if (!dst)
                return;
            const float *s = src + (size_t(t) * kv_heads + h) * head_dim;
            float *d = dst + size_t(pos - p_begin) * head_dim;
            for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
                d[i] = s[i];
        }

        // 核函数 0b：竖切模式兜底聚集 —— 将分散在各 head 槽/暂存区的区间拼回连续 [head_dim, kv_heads, count]
        __global__ void gather_kv_heads(const float *const *page_srcs, float *dst, int first_page,
                                        int begin, int kv_heads, int head_dim, int page_size)
        {
            const int t = blockIdx.x;
            const int h = blockIdx.y;
            const int pos = begin + t;
            const int p = pos / page_size;
            const int p_begin = max(begin, p * page_size);
            const float *src = page_srcs[(p - first_page) * kv_heads + h];
            if (!src)
                return;
            const float *s = src + size_t(pos - p_begin) * head_dim;
            float *d = dst + (size_t(t) * kv_heads + h) * head_dim;
            for (int i = threadIdx.x; i < head_dim; i += blockDim.x)
                d[i] = s[i];
        }

        // 按页切分读写连续 token 区间 [begin, begin + count)（compute_cpy_quest 写新 KV、兜底补摘要与超容兜底共用）：
        // - write_to_cache=true ：写入 KV 缓存（把刚算出的连续新 KV device 拆段写入各页）
        // - write_to_cache=false：读出 KV 缓存（把各页历史 KV 拼到连续 GPU 缓冲 device）
        static void transfer(const KVPageTableView &pages, int begin, int count, int stride, bool values, float *device,
                             bool write_to_cache, cudaStream_t stream,
                             Buffer<float *> *ptr_buf = nullptr, Buffer<float> *stage_buf = nullptr)
        {
            if (count <= 0)
                return;
            auto &cache = *pages.cache;                                                // 先把显存共享对象取出来
            const int size = pages.page_tokens ? pages.page_tokens : pages.context_capacity; // 一页多大
            const int sub_heads = static_cast<int>(pages.kv_heads);

            // 竖切模式（每个 kv_head 独立占 64 KiB 槽位）：用单次 Scatter/Gather 核函数替代按页循环拷贝
            if (sub_heads > 1)
            {
                const int head_dim = stride / sub_heads;
                const int first_page = begin / size;
                const int last_page = (begin + count - 1) / size;
                const int n_pages_span = last_page - first_page + 1;
                const size_t total_entries = size_t(n_pages_span) * size_t(sub_heads);

                // 若调用方未提供复用缓冲（如兜底路径），则使用局部作用域缓冲并在返回前同步
                Buffer<float *> local_ptrs;
                Buffer<float> local_stage;
                const bool use_local = (!ptr_buf || !stage_buf);
                auto &ptrs = use_local ? local_ptrs : *ptr_buf;
                auto &stage = use_local ? local_stage : *stage_buf;

                if (write_to_cache)
                {
                    struct PendingD2H {
                        size_t entry = 0;
                        float *host = nullptr;
                        size_t stage_offset = 0;
                        size_t bytes = 0;
                    };
                    std::vector<float *> host_ptrs(total_entries, nullptr);
                    std::vector<PendingD2H> pending_d2h;
                    size_t stage_floats = 0;

                    for (int p = first_page; p <= last_page; ++p)
                    {
                        const int p_begin = std::max(begin, p * size);
                        const int p_end = std::min(begin + count, (p + 1) * size);
                        const int off = p_begin % size;
                        const int n = p_end - p_begin;
                        for (int h = 0; h < sub_heads; ++h)
                        {
                            const size_t entry = size_t(p - first_page) * size_t(sub_heads) + size_t(h);
                            const auto id = pages.ids[size_t(p) * size_t(sub_heads) + size_t(h)];
                            auto &obj = cache.objects.at(id);
                            if (!obj.k)
                            {
                                // GPU-only 对象：Scatter 核函数直接写进该 head 槽位，零暂存、零 D2H
                                auto slot_it = cache.resident.find(id);
                                if (slot_it == cache.resident.end())
                                    throw cudaErrorInvalidValue;
                                auto &slot = cache.slots[slot_it->second];
                                host_ptrs[entry] = (values ? cache.slot_values(slot_it->second) : cache.slot_keys(slot_it->second)) + size_t(off) * head_dim;
                                if (values)
                                    slot.valid_v = std::max(slot.valid_v, off + n);
                                else
                                    slot.valid_k = std::max(slot.valid_k, off + n);
                                slot.valid = std::min(slot.valid_k, slot.valid_v);
                            }
                            else
                            {
                                // 带 CPU 后备对象：先让 Scatter 写进连续暂存区，再每 head 一次连续 D2H 写穿主机
                                auto slot_it = cache.resident.find(id);
                                if (slot_it != cache.resident.end() && off < cache.slots[slot_it->second].valid)
                                {
                                    checked(cudaStreamSynchronize(cache.copy_stream));
                                    cache.slots[slot_it->second].valid = off;
                                    cache.slots[slot_it->second].valid_k = off;
                                    cache.slots[slot_it->second].valid_v = off;
                                }
                                float *host_dst = (values ? obj.v : obj.k) + size_t(off) * head_dim;
                                pending_d2h.push_back(PendingD2H{entry, host_dst, stage_floats, size_t(n) * head_dim * sizeof(float)});
                                stage_floats += size_t(n) * head_dim;
                            }
                        }
                    }

                    // 若复用缓冲需要扩容，先同步 stream 避免释放仍在使用的旧设备指针
                    if (!use_local && (total_entries > ptrs.capacity || stage_floats > stage.capacity))
                        checked(cudaStreamSynchronize(stream));
                    ptrs.reserve(total_entries);
                    if (stage_floats > 0)
                    {
                        stage.reserve(stage_floats);
                        for (const auto &op : pending_d2h)
                            host_ptrs[op.entry] = stage.ptr + op.stage_offset;
                    }
                    checked(cudaMemcpyAsync(ptrs.ptr, host_ptrs.data(), total_entries * sizeof(float *), cudaMemcpyHostToDevice, stream));
                    scatter_kv_heads<<<dim3(static_cast<unsigned>(count), static_cast<unsigned>(sub_heads)), 128, 0, stream>>>(
                        device, ptrs.ptr, first_page, begin, sub_heads, head_dim, size);
                    checked(cudaGetLastError());
                    for (const auto &op : pending_d2h)
                        checked(cudaMemcpyAsync(op.host, stage.ptr + op.stage_offset, op.bytes, cudaMemcpyDeviceToHost, stream));
                    if (use_local)
                        checked(cudaStreamSynchronize(stream));
                    return;
                }
                else
                {
                    // 兜底读聚集：把各 head 的 GPU 槽或 CPU 后备统一聚合成连续 [head_dim, kv_heads, count]
                    struct PendingH2D {
                        size_t entry = 0;
                        const float *host = nullptr;
                        size_t stage_offset = 0;
                        size_t bytes = 0;
                    };
                    std::vector<const float *> host_ptrs(total_entries, nullptr);
                    std::vector<PendingH2D> pending_h2d;
                    size_t stage_floats = 0;

                    for (int p = first_page; p <= last_page; ++p)
                    {
                        const int p_begin = std::max(begin, p * size);
                        const int p_end = std::min(begin + count, (p + 1) * size);
                        const int off = p_begin % size;
                        const int n = p_end - p_begin;
                        for (int h = 0; h < sub_heads; ++h)
                        {
                            const size_t entry = size_t(p - first_page) * size_t(sub_heads) + size_t(h);
                            const auto id = pages.ids[size_t(p) * size_t(sub_heads) + size_t(h)];
                            const auto &obj = cache.objects.at(id);
                            if (!obj.k)
                            {
                                auto slot_it = cache.resident.find(id);
                                if (slot_it == cache.resident.end())
                                    throw cudaErrorInvalidValue;
                                host_ptrs[entry] = (values ? cache.slot_values(slot_it->second) : cache.slot_keys(slot_it->second)) + size_t(off) * head_dim;
                            }
                            else
                            {
                                const float *host_src = (values ? obj.v : obj.k) + size_t(off) * head_dim;
                                pending_h2d.push_back(PendingH2D{entry, host_src, stage_floats, size_t(n) * head_dim * sizeof(float)});
                                stage_floats += size_t(n) * head_dim;
                            }
                        }
                    }

                    if (!use_local && (total_entries > ptrs.capacity || stage_floats > stage.capacity))
                        checked(cudaStreamSynchronize(stream));
                    ptrs.reserve(total_entries);
                    if (stage_floats > 0)
                    {
                        stage.reserve(stage_floats);
                        for (const auto &op : pending_h2d)
                        {
                            host_ptrs[op.entry] = stage.ptr + op.stage_offset;
                            checked(cudaMemcpyAsync(stage.ptr + op.stage_offset, op.host, op.bytes, cudaMemcpyHostToDevice, stream));
                        }
                    }
                    checked(cudaMemcpyAsync(ptrs.ptr, host_ptrs.data(), total_entries * sizeof(float *), cudaMemcpyHostToDevice, stream));
                    gather_kv_heads<<<dim3(static_cast<unsigned>(count), static_cast<unsigned>(sub_heads)), 128, 0, stream>>>(
                        const_cast<const float *const *>(ptrs.ptr), device, first_page, begin, sub_heads, head_dim, size);
                    checked(cudaGetLastError());
                    if (use_local)
                        checked(cudaStreamSynchronize(stream));
                    return;
                }
            }

            while (count)
            {
                int offset = begin % size;         // 页内偏移
                int n = std::min(count, size - offset);
                auto id = pages.ids[begin / size]; // 取出底层的storageId
                auto &obj = cache.objects.at(id);  // backing
                size_t bytes = size_t(n) * stride * sizeof(float);
                // 如果这块缓存 是 纯gpu占用对象
                if (!obj.k)
                {
                    // GPU-only 对象（first_alloc=LayerBackend 或 Exclusive 驻留）：直接 GPU 内部 D2D 读写，零 PCIe 搬运
                    auto slot_it = cache.resident.find(id); // 槽位id
                    if (slot_it == cache.resident.end())        
                        throw cudaErrorInvalidValue;
                    auto &slot = cache.slots[slot_it->second]; // 找到槽位
                    float *gpu_slot = (values ? cache.slot_values(slot_it->second) : cache.slot_keys(slot_it->second)) + size_t(offset) * stride;
                    // 是否要写回页内缓存池
                    if (write_to_cache)
                    {
                        checked(cudaMemcpyAsync(gpu_slot, device, bytes, cudaMemcpyDeviceToDevice, stream));
                        if (values)
                            slot.valid_v = std::max(slot.valid_v, offset + n);
                        else
                            slot.valid_k = std::max(slot.valid_k, offset + n);
                        slot.valid = std::min(slot.valid_k, slot.valid_v);
                    }
                    else
                    {
                        checked(cudaMemcpyAsync(device, gpu_slot, bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                else
                {
                    // 存在 CPU/磁盘后备地址：写时同步落盘/主机并使重叠 GPU 槽位前缀回退；读时 H2D 拉取
                    float *host = (values ? obj.v : obj.k) + size_t(offset) * stride;
                    if (write_to_cache)
                    {
                        auto slot = cache.resident.find(id);
                        // 如果gpu当中有，并且offset还小于gpu的最新的
                        if (slot != cache.resident.end() && offset < cache.slots[slot->second].valid)
                        {
                            checked(cudaStreamSynchronize(cache.copy_stream));
                            cache.slots[slot->second].valid = offset;
                            cache.slots[slot->second].valid_k = offset;
                            cache.slots[slot->second].valid_v = offset;
                        }
                        checked(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, stream));
                    }
                    else
                    {
                        checked(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
                    }
                }
                device += size_t(n) * stride;
                count -= n;
                begin += n;
            }
        }

        // 核函数 1：Quest 建摘要 —— 对新增连续 Key 区间 [begin, end) 按页增量更新逐维最小值 low / 最大值 high
        // 支持单次 launch 跨多页并行（grid = last_page - first_page + 1）
        __global__ void summarize(const float *k, float *low, float *high, int begin, int end, int width, int size)
        {
            int page = begin / size + blockIdx.x;
            for (int d = threadIdx.x; d < width; d += blockDim.x)
            {
                int offset = page * width + d;
                int first = max(begin, page * size);
                // 若从页内非 0 位置继续追加，则继承该页已有极值；从页头开始则重置为正/负无穷
                float lo = first % size ? low[offset] : CUDART_INF_F;
                float hi = first % size ? high[offset] : -CUDART_INF_F;
                for (int t = first; t < min(end, (page + 1) * size); ++t)
                {
                    float key = k[(t - begin) * width + d];
                    lo = fminf(lo, key);
                    hi = fmaxf(hi, key);
                }
                low[offset] = lo;
                high[offset] = hi;
            }
        }

        // 核函数 2：Quest 逐头打分 —— 每个 warp（32 线程）负责一个 (query_head, page)，
        // 计算 q 与该页对应 KV head 的逐维点积上界 sum_d max(q_d * low_d, q_d * high_d)
        __global__ void rank_pages(const float *q, const float *low, const float *high, float *ranks, int pages, int heads, int kv_heads, int dim)
        {
            int head = blockIdx.x / pages, page = blockIdx.x % pages;
            int offset = (page * kv_heads + head / (heads / kv_heads)) * dim;
            float bound = 0;
            for (int d = threadIdx.x; d < dim; d += 32)
            {
                float query = q[head * dim + d];
                bound += fmaxf(query * low[offset + d], query * high[offset + d]);
            }
            // Warp 内归约求和
            for (int delta = 16; delta; delta /= 2)
                bound += __shfl_down_sync(0xffffffff, bound, delta);
            if (!threadIdx.x)
                ranks[blockIdx.x] = bound;
        }

        // 核函数 3：分页 Score —— 通过槽位表 slots[s_h * map_stride + page] 查物理 Key（未选中页 slot < 0 填 -inf）
        // - slot_heads == n_heads_kv：整层打包 512 KiB 槽位（按 kv_head 偏移）
        // - slot_heads == 1         ：按 kv_head 竖切 64 KiB 槽位（槽内仅 1 个 head，无跨头步长）
        template <int BLOCK_SIZE>
        __global__ void score_quest(const float *q_base, const float *k_base, float *scores,
                                    int64_t n_tokens_q, int64_t n_tokens_kv, int64_t n_heads, int64_t slot_heads,
                                    int64_t head_dim, int64_t group_size, int64_t n_past, float scale,
                                    int64_t window, int64_t sink, const int *slots, int map_stride, int page_size)
        {
            static_assert(BLOCK_SIZE > 0 && (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0);
            int tid = threadIdx.x;
            int64_t row = blockIdx.x;

            int64_t s_h = row / (n_tokens_q * n_tokens_kv);
            int64_t s_y = (row - (s_h * n_tokens_q * n_tokens_kv)) / n_tokens_kv;
            int64_t s_x = row - (s_h * n_tokens_q * n_tokens_kv) - (s_y * n_tokens_kv);
            const int64_t kv_head = s_h / group_size;

            const int64_t query = n_past + s_y;
            if (s_x > query || (window && s_x >= sink && s_x <= query - window))
            {
                if (tid == 0)
                    scores[row] = -CUDART_INF_F;
                return;
            }

            const int slot = slots[s_h * int64_t(map_stride) + s_x / page_size];
            if (slot < 0)
            {
                if (tid == 0)
                    scores[row] = -CUDART_INF_F;
                return;
            }
            // 单槽内部 [K | V] 连续排布，第 slot 槽的 K 位于 slot * 2 * page_size 起
            const int64_t phys_token = int64_t(slot) * 2 * page_size + s_x % page_size;
            const int64_t slot_kvh = slot_heads == 1 ? 0 : kv_head;

            const float *q_start = q_base + s_y * head_dim * n_heads + s_h * head_dim;
            const float *k_start = k_base + (phys_token * slot_heads + slot_kvh) * head_dim;

            __shared__ float sums[BLOCK_SIZE];
            float local_sum = 0.0f;
            for (int64_t i = tid; i < head_dim; i += BLOCK_SIZE)
                local_sum += q_start[i] * k_start[i];
            sums[tid] = local_sum;
            __syncthreads();

            for (int strides = BLOCK_SIZE / 2; strides > 0; strides /= 2)
            {
                if (tid < strides)
                    sums[tid] += sums[tid + strides];
                __syncthreads();
            }
            if (tid == 0)
                scores[row] = sums[0] * scale;
        }

        // 核函数 4：分页 Softmax + V 加权求和 —— 外层按页遍历，整页跳过未选中页（slot < 0）
        // 与 score_quest 一致，通过 map_stride 同时支持 Prefill 与 Decode，通过 slot_heads 兼容整层与竖切模式
        template <int BLOCK_SIZE>
        __global__ void softmax_quest(float *scores_base, float *dst_base, const float *v_base,
                                      int64_t n_heads, int64_t slot_heads, int64_t head_dim,
                                      int64_t n_tokens_q, int64_t n_tokens_kv, int64_t group_size,
                                      const int *slots, int map_stride, int page_size)
        {
            int tid = threadIdx.x;
            int64_t row = blockIdx.x;
            float *scores = scores_base + row * n_tokens_kv;

            __shared__ float scratch[BLOCK_SIZE];
            float local_max = -CUDART_INF_F;
            for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE)
                local_max = fmaxf(local_max, scores[i]);
            scratch[tid] = local_max;
            __syncthreads();
            for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
                __syncthreads();
            }
            const float row_max = scratch[0];
            __syncthreads();

            float local_sum = 0.0f;
            for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE)
            {
                const float value = expf(scores[i] - row_max);
                scores[i] = value;
                local_sum += value;
            }
            scratch[tid] = local_sum;
            __syncthreads();
            for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1)
            {
                if (tid < stride)
                    scratch[tid] += scratch[tid + stride];
                __syncthreads();
            }
            const float sum = scratch[0];
            __syncthreads();

            for (int64_t i = tid; i < n_tokens_kv; i += BLOCK_SIZE)
                scores[i] /= sum;
            __syncthreads();

            const int64_t q_head = row / n_tokens_q;
            const int64_t q_token = row % n_tokens_q;
            const int64_t kv_head = q_head / group_size;
            const int64_t slot_kvh = slot_heads == 1 ? 0 : kv_head;
            const int pages = (n_tokens_kv + page_size - 1) / page_size;
            float *out = dst_base + (q_token * n_heads + q_head) * head_dim;

            for (int64_t d = tid; d < head_dim; d += BLOCK_SIZE)
            {
                float acc = 0.0f;
                for (int p = 0; p < pages; ++p)
                {
                    const int slot = slots[q_head * int64_t(map_stride) + p];
                    if (slot < 0)
                        continue;
                    const int64_t k_begin = int64_t(p) * page_size;
                    const int64_t k_end = min(n_tokens_kv, k_begin + page_size);
                    // 单槽内部 [K | V] 连续排布，第 slot 槽的 V 位于 (slot * 2 + 1) * page_size 起
                    const int64_t slot_token_base = (int64_t(slot) * 2 + 1) * page_size;
                    for (int64_t k = k_begin; k < k_end; ++k)
                    {
                        const int64_t token = slot_token_base + (k - k_begin);
                        const int64_t offset = (token * slot_heads + slot_kvh) * head_dim + d;
                        acc += scores[k] * v_base[offset];
                    }
                }
                out[d] = acc;
            }
        }

        // 统一启动分页 Attention（Prefill 与 Decode 共用）：连续发射 score_quest 与 softmax_quest
        static void launch_paged_attention(const float *q, const ObjectCache &cache, float *scores, float *out,
                                           const int *slot_map, int map_stride, int n_tokens_q, int n_tokens_kv,
                                           int heads, int kv_heads, int slot_heads, int dim, float scale, int page_size,
                                           const AttnParams &params, cudaStream_t stream)
        {
            const int64_t score_grid = int64_t(heads) * n_tokens_q * n_tokens_kv;
            const int64_t softmax_grid = int64_t(heads) * n_tokens_q;
            if (score_grid > std::numeric_limits<int>::max() || softmax_grid > std::numeric_limits<int>::max())
                throw cudaErrorInvalidConfiguration;
            score_quest<32><<<static_cast<unsigned>(score_grid), 32, 0, stream>>>(
                q, cache.kv_ptr, scores, n_tokens_q, n_tokens_kv, heads, slot_heads, dim,
                heads / kv_heads, params.n_ctx, scale, params.sliding_window, params.attention_sink_tokens,
                slot_map, map_stride, page_size);
            checked(cudaGetLastError());
            softmax_quest<32><<<static_cast<unsigned>(softmax_grid), 32, 0, stream>>>(
                scores, out, cache.kv_ptr, heads, slot_heads, dim, n_tokens_q, n_tokens_kv,
                heads / kv_heads, slot_map, map_stride, page_size);
            checked(cudaGetLastError());
        }
    } // namespace kv_blocks

    using namespace kv_blocks;

    // ==================== 3. KVAttentionState 分页执行器 ====================

    // 单条序列的分页 Attention 执行状态（借用 BlockKVStrategy 传入的 KVPageTableView）
    // 仅常驻轻量辅助缓冲，不再为 Prefill 永久持有整层连续 dense_k / dense_v
    struct KVAttentionState
    {
        static constexpr size_t kMaxCachedScoreElements = 4 * 1024 * 1024; // <= 16 MiB 复用常驻 scores_buffer，超大 prefill 走作用域临时缓冲

        std::map<int, History> history; // layer -> 该层 Quest 摘要与上步选块历史
        Buffer<float> ranks_buffer;     // Decode 逐头打分结果缓冲 [heads, pages]
        Buffer<float> scores_buffer;    // Decode 与中小规模 Prefill 复用的分数矩阵缓冲
        Buffer<float> summary_k;        // 仅兜底补建摘要时暂存单页 Key（最多 1 页）
        Buffer<int> map_buffer;         // GPU 槽位映射表（Prefill: [pages] 或 [heads, pages]；Decode: [heads, pages]）
        Buffer<float *> scatter_ptrs;   // 竖切模式写入时复用的设备指针表
        Buffer<float> scatter_stage;    // 竖切模式写穿 CPU 时复用的轻量转置暂存区

        // ---------- 路径 A：写新 K 时顺手在 GPU 原地更新 Quest 摘要（零额外 D2D / H2D） ----------
        //
        //   Quest 摘要
        //   每页含 size(64) 个 token 的 Key，直接常驻 GPU 太占显存；Quest 只在 GPU 常驻每页的 2 个极值向量：
        //     low[page][d]  = 该页内所有 token 在第 d 维的最小值
        //     high[page][d] = 该页内所有 token 在第 d 维的最大值
        //   仅占原页 KV 体积的 1/64。后续 Decode 时，rank_pages 用 sum_d max(q_d * low_d, q_d * high_d)
        //   作为 q 与该页内任意 token 点积的数学上界，不用把页从 CPU/磁盘搬进 GPU 就能筛出 Top-K 重要页
        //
        // 为什么在 compute_cpy_quest 写 K 时顺手算？
        //   此时刚算出的新 Key (k_device = k_rope->data) 本来就连续躺在 GPU 显存里，顺手一次 kernel 即可
        //   增量更新涉及页的 low / high，避免之后 Decode 时再从缓存（甚至从 CPU 走 PCIe）把 Key 读回来
        static void summarize_on_write(const KVPageTableView &view, int layer, const float *k_device,
                                       int begin, int count, int width, cudaStream_t stream)
        {
            // 非分页模式、无状态指针、空区间或层号/区间越界时直接跳过（兜底逻辑在 decode 的 ensure_summaries）
            if (!view.attention || !view.page_tokens || view.ids.empty() || count <= 0)
                return;
            if (layer < 0 || static_cast<size_t>(layer) >= view.layers)
                return;
            const int size = static_cast<int>(view.page_tokens);
            if (begin < 0 || static_cast<size_t>(begin) + static_cast<size_t>(count) > view.context_capacity)
                return;

            // 懒创建本序列的注意力状态，取出当前层的摘要历史 h
            auto &state = *view.attention;
            if (!state)
                state = std::make_shared<KVAttentionState>();
            auto &h = state->history[layer];

            // 情况 1：换了新序列（第 0 页 StorageId 变了）或从 token 0 重新开始写 -> 重置本层摘要状态
            if (h.first_id != view.ids.front() || begin == 0)
            {
                h.first_id = view.ids.front();
                h.summarized = 0;
            }
            // 情况 2：写入位置回退到了已建摘要的区间内部 -> min/max 无法撤销旧值，把被改写页整页作废，
            // 回退到该页起始 token，留给后续 decode() 的 ensure_summaries 从页头重新扫描缓存重建
            else if (h.summarized > begin)
            {
                h.summarized = (begin / size) * size;
                return;
            }
            // 情况 3：begin > h.summarized（前面存在尚未建摘要的空洞）-> 不跳过空洞，留给 ensure_summaries 顺序补齐
            if (h.summarized != begin)
                return;

            // 正常顺序追加（h.summarized == begin）：按本序列最大页数预留 low / high 显存缓冲
            const size_t max_pages = 1 + (view.context_capacity - 1) / size;
            const size_t summary_size = max_pages * width;
            h.low.reserve(summary_size);
            h.high.reserve(summary_size);

            // 计算本次写入 [begin, end) 横跨了几个页（Prefill 可能跨多页，Decode 通常为 1 页），
            // 每个 CUDA block 负责一页，并行增量更新 low / high
            const int end = begin + count;
            const int num_pages = (end - 1) / size - begin / size + 1;
            summarize<<<num_pages, 256, 0, stream>>>(k_device, h.low.ptr, h.high.ptr, begin, end, width, size);
            checked(cudaGetLastError());
            h.summarized = end; // 推进已建摘要的前缀长度
        }

        // 单条序列的唯一标识（同一序列 28 层共享同一个 KVAttentionState 实例）
        std::uint64_t sequence_key() const noexcept
        {
            return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(this));
        }

        // ---------- 路径 B：Prefill 全量分页 Attention（无需拼接 dense_k / dense_v） ----------

        cudaError_t prefill(const KVPageTableView &view, const float *q, float *out, int n_tokens_q, int n_tokens_kv,
                            int heads, int kv_heads, int dim, float scale, int layer, const AttnParams &params, cudaStream_t stream)
        {
            auto &cache = *view.cache;
            const int size = static_cast<int>(view.page_tokens ? view.page_tokens : view.context_capacity);
            const int sub_heads = static_cast<int>(view.kv_heads);
            const int width = kv_heads * dim;
            const int obj_width = sub_heads > 1 ? dim : width;
            const int slot_heads = sub_heads > 1 ? 1 : kv_heads;
            const int pages = 1 + (n_tokens_kv - 1) / size;
            const size_t total_objs = size_t(pages) * size_t(sub_heads);

            auto notify_prefill_prefetch = [&] {
                if (view.page_tokens && view.layers > 0)
                    cache.run_prefetch(KVPrefetchContext{
                        .sequence_key = sequence_key(),
                        .current_layer = static_cast<std::size_t>(layer),
                        .total_layers = view.layers,
                        .is_prefill = true,
                    }, obj_width);
            };

            // 单层总对象数超过显存槽位上限时，退回临时连续缓冲兜底（算完立刻释放）
            if (size <= 0 || size_t(size) * obj_width != cache.slot_elements || cache.slots.empty() ||
                total_objs > cache.slots.size())
            {
                cudaError_t err = prefill_dense_fallback(view, q, out, n_tokens_q, n_tokens_kv, heads, kv_heads, dim, scale, params, stream);
                if (err == cudaSuccess)
                    notify_prefill_prefetch();
                return err;
            }

            // 1. 等待本轮 compute_cpy_quest 新写入的 K/V 完成，再由 copy_stream 按需补齐缺页
            checked(cudaStreamSynchronize(stream));

            std::unordered_set<ObjectCache::Id> pinned;
            pinned.reserve(total_objs * 2 + 8);
            for (size_t i = 0; i < total_objs; ++i)
                pinned.insert(view.ids[i]);
            for (int page = 0; page < pages; ++page)
            {
                const int toks = std::min(size, n_tokens_kv - page * size);
                for (int h = 0; h < sub_heads; ++h)
                    cache.load(view.ids[size_t(page) * sub_heads + h], toks, obj_width, pinned, false);
            }

            // 2. 生成页表并拷入 GPU（整层模式 1D [pages], map_stride=0；竖切模式 2D [heads, pages], map_stride=pages）
            int map_stride = 0;
            std::vector<int> table;
            if (sub_heads == 1)
            {
                table.resize(pages);
                for (int page = 0; page < pages; ++page)
                    table[page] = cache.resident.at(view.ids[page]);
            }
            else
            {
                const int group_size = heads / kv_heads;
                map_stride = pages;
                table.resize(size_t(heads) * size_t(pages));
                for (int head = 0; head < heads; ++head)
                {
                    const int kvh = head / group_size;
                    for (int page = 0; page < pages; ++page)
                        table[size_t(head) * pages + page] = cache.resident.at(view.ids[size_t(page) * sub_heads + kvh]);
                }
            }
            map_buffer.reserve(table.size());
            checked(cudaMemcpyAsync(map_buffer.ptr, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice, stream));

            // 3. 等待 copy_stream 搬运完成，在显存槽位池上直接执行全量分页 Attention
            wait_copy_stream(cache);

            const size_t score_count = size_t(heads) * n_tokens_q * n_tokens_kv;
            Buffer<float> temp_scores;
            float *scores_ptr = nullptr;
            if (score_count <= kMaxCachedScoreElements)
            {
                scores_buffer.reserve(score_count);
                scores_ptr = scores_buffer.ptr;
            }
            else
            {
                temp_scores.reserve(score_count);
                scores_ptr = temp_scores.ptr;
            }

            launch_paged_attention(q, cache, scores_ptr, out, map_buffer.ptr, map_stride,
                                   n_tokens_q, n_tokens_kv, heads, kv_heads, slot_heads, dim, scale, size, params, stream);
            checked(cudaStreamSynchronize(stream));

            // 4. 通知 KVPrefetchPolicy 本层 Prefill 结束（由策略决定是否在末层预热第 0 层）
            notify_prefill_prefetch();
            return cudaSuccess;
        }

        // Prefill 兜底路径：仅当单层总页数超出 ObjectCache 显存槽位上限（或实验探针模式）时使用局部临时缓冲
        static cudaError_t prefill_dense_fallback(const KVPageTableView &view, const float *q, float *out,
                                                  int n_tokens_q, int n_tokens_kv, int heads, int kv_heads,
                                                  int dim, float scale, const AttnParams &params, cudaStream_t stream)
        {
            const size_t count = size_t(n_tokens_kv) * kv_heads * dim;
            Buffer<float> tmp_k, tmp_v;
            tmp_k.reserve(count);
            tmp_v.reserve(count);
            transfer(view, 0, n_tokens_kv, kv_heads * dim, false, tmp_k.ptr, false, stream);
            transfer(view, 0, n_tokens_kv, kv_heads * dim, true, tmp_v.ptr, false, stream);
            return run_dense_flash_attn(q, tmp_k.ptr, tmp_v.ptr, out, n_tokens_q, n_tokens_kv,
                                        heads, kv_heads, dim, heads / kv_heads, scale, params, stream);
        }

        // ---------- 路径 C：Decode 稀疏分页 Attention（主流程 + 3 个按顺序排列的子步骤） ----------

        // 单 token 稀疏分页 Decode 全流程：
        //   1) ensure_summaries：确保摘要覆盖 [0, length)（正常已在写 K 时完成，直接跳过）
        //   2) select_pages：逐头打分 + 选 Top-K 页并统计多头投票数（内部同步 stream，确保前层算完且新 KV 可见）
        //   3) 按需加载需求页进 GPU 槽位并上传 2D 页表 [heads, pages]
        //   4) 等待 copy_stream 搬运并异步发射稀疏分页 Attention（不再强行阻塞同步 stream！）
        //   5) report_and_prefetch：向 KVPrefetchPolicy 上报观测，并继续锁住本层 pinned 集合异步预取下一层
        cudaError_t decode(const KVPageTableView &view, const float *q, float *out, int length, int heads, int kv_heads,
                           int dim, float scale, int layer, const AttnParams &params, cudaStream_t stream)
        {
            auto &cache = *view.cache;
            const int size = static_cast<int>(view.page_tokens), width = kv_heads * dim;
            const int sub_heads = static_cast<int>(view.kv_heads);
            const int obj_width = sub_heads > 1 ? dim : width;
            const int slot_heads = sub_heads > 1 ? 1 : kv_heads;
            const int group_size = heads / kv_heads;
            const int budget = view.tokens_per_head;
            if (size <= 0 || budget < size || budget % size || !view.layers ||
                size_t(size) * obj_width != cache.slot_elements || cache.slots.empty())
                throw cudaErrorInvalidValue;
            const int pages = 1 + (length - 1) / size;

            // 1. 兜底补齐未建摘要区间（正常流程已在 compute_cpy_quest 写 K 时原地建完）
            auto &h = history[layer];
            h.first_id = view.ids.front();
            ensure_summaries(view, h, length, size, width, stream);

            // 2. 逐 query head 打分并选出 Top-limit 页（内部同步 stream：保证前层算完、新 KV 写稳且 ranks 可读）
            std::vector<int> table;
            std::vector<std::uint16_t> required_votes;
            select_pages(q, h, pages, heads, kv_heads, sub_heads, dim, std::min(pages, budget / size), table, required_votes, stream);

            // 3. 锁定本层全部需求对象（禁止互相驱逐），按需加载并生成 (head, page) -> slot 映射表
            std::unordered_set<ObjectCache::Id> pinned;
            pinned.reserve(size_t(pages) * size_t(sub_heads) * 2 + 8);
            for (size_t idx = 0; idx < required_votes.size(); ++idx)
                if (required_votes[idx])
                    pinned.insert(view.ids[idx]);
            if (pinned.size() > cache.slots.size())
                throw cudaErrorMemoryAllocation;
            for (int page = 0; page < pages; ++page)
            {
                const int toks = std::min(size, length - page * size);
                for (int sh = 0; sh < sub_heads; ++sh)
                {
                    const size_t idx = size_t(page) * sub_heads + sh;
                    if (required_votes[idx])
                        cache.load(view.ids[idx], toks, obj_width, pinned, false);
                }
            }
            for (int head = 0; head < heads; ++head)
            {
                const int h_slot = sub_heads > 1 ? head / group_size : 0;
                int *row = table.data() + size_t(head) * pages;
                for (int page = 0; page < pages; ++page)
                    if (row[page] >= 0)
                        row[page] = cache.resident.at(view.ids[size_t(page) * sub_heads + h_slot]);
            }

            map_buffer.reserve(table.size());
            scores_buffer.reserve(size_t(heads) * length);
            checked(cudaMemcpyAsync(map_buffer.ptr, table.data(), table.size() * sizeof(int), cudaMemcpyHostToDevice, stream));

            // 4. 等待 copy_stream 搬运完成，异步发射稀疏分页 Attention（不阻塞等待 stream，与后续 O-proj/FFN 及下层预取流水重叠）
            wait_copy_stream(cache);
            launch_paged_attention(q, cache, scores_buffer.ptr, out, map_buffer.ptr, pages,
                                   1, length, heads, kv_heads, slot_heads, dim, scale, size, params, stream);

            // 5. 上报本层完整页选块观测，并继续锁住本层 pinned 集合交由 KVPrefetchPolicy 异步预取下一层
            report_and_prefetch(cache, view, layer, length, size, obj_width, sub_heads, required_votes, pinned, stream);
            return cudaSuccess;
        }

    private:
        // 子步骤 1：兜底补齐 [h.summarized, length) 摘要；已在 GPU 槽位且有效时零拷贝直读
        void ensure_summaries(const KVPageTableView &view, History &h, int length, int size, int width, cudaStream_t stream)
        {
            if (h.summarized >= length)
                return;
            const size_t max_pages = 1 + (view.context_capacity - 1) / size;
            const size_t summary_size = max_pages * width;
            h.low.reserve(summary_size);
            h.high.reserve(summary_size);

            auto &cache = *view.cache;
            for (int pos = h.summarized; pos < length;)
            {
                const int page = pos / size;
                const int offset = pos % size;
                const int n = std::min(length - pos, size - offset);
                const int end = pos + n;

                const float *k_src = nullptr;
                if (view.kv_heads == 1)
                {
                    const auto id = view.ids[page];
                    auto slot_it = cache.resident.find(id);
                    if (slot_it != cache.resident.end() && cache.slots[slot_it->second].valid_k >= offset + n)
                    {
                        // 带主机后备的对象由 copy_stream 填充，读前需同步 copy_stream；纯 GPU 对象就在 stream 上写入，免同步
                        if (cache.objects.at(id).k != nullptr)
                            wait_copy_stream(cache);
                        k_src = cache.slot_keys(slot_it->second) + size_t(offset) * width;
                    }
                }
                if (!k_src)
                {
                    summary_k.reserve(size_t(size) * width);
                    transfer(view, pos, n, width, false, summary_k.ptr, false, stream, &scatter_ptrs, &scatter_stage);
                    k_src = summary_k.ptr;
                }
                summarize<<<1, 256, 0, stream>>>(k_src, h.low.ptr, h.high.ptr, pos, end, width, size);
                checked(cudaGetLastError());
                pos = end;
            }
            h.summarized = length;
        }

        // 子步骤 2：逐 query head 打分并挑出 Top-limit 页（强制必选尾页 pages-1），输出 2D 页表初值与扁平对象投票数组
        void select_pages(const float *q, const History &h, int pages, int heads, int kv_heads, int sub_heads, int dim, int limit,
                          std::vector<int> &table, std::vector<std::uint16_t> &required_votes, cudaStream_t stream)
        {
            std::vector<float> ranks(heads * pages);
            if (pages > limit)
            {
                ranks_buffer.reserve(ranks.size());
                rank_pages<<<heads * pages, 32, 0, stream>>>(q, h.low.ptr, h.high.ptr, ranks_buffer.ptr, pages, heads, kv_heads, dim);
                checked(cudaGetLastError());
                checked(cudaMemcpyAsync(ranks.data(), ranks_buffer.ptr, ranks.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
            checked(cudaStreamSynchronize(stream)); // 始终同步 stream：既等前层读完与 ranks 就绪，也确保 compute_cpy_quest 写入完成

            const int group_size = heads / kv_heads;
            table.assign(size_t(heads) * pages, -1);
            required_votes.assign(size_t(pages) * sub_heads, 0);
            for (int head = 0; head < heads; ++head)
            {
                std::vector<int> order(pages);
                std::iota(order.begin(), order.end(), 0);
                if (limit < pages)
                {
                    const auto *row = ranks.data() + head * pages;
                    std::partial_sort(order.begin(), order.begin() + limit, order.end(), [&](int a, int b)
                                      {
                        if (a == pages - 1 || b == pages - 1) return a == pages - 1 && a != b;
                        return row[a] == row[b] ? a < b : row[a] > row[b]; });
                }
                const int h_slot = sub_heads > 1 ? head / group_size : 0;
                for (int i = 0; i < limit; ++i)
                {
                    const int p = order[i];
                    table[size_t(head) * pages + p] = 0;
                    ++required_votes[size_t(p) * sub_heads + h_slot];
                }
            }
        }

        // 子步骤 3：将本层选中的完整历史对象（含多头投票数）上报给 KVPrefetchPolicy，
        // 并携带当前层仍在读的 pinned 槽位集合触发异步预取（槽位够装两层时零阻塞同步，只踢 L-1/L-2 等旧层）
        void report_and_prefetch(ObjectCache &cache, const KVPageTableView &view, int layer, int length, int size, int obj_width,
                                 int sub_heads, const std::vector<std::uint16_t> &required_votes,
                                 const std::unordered_set<ObjectCache::Id> &active_pinned, cudaStream_t stream) const
        {
            if (!cache.prefetch)
                return;

            std::vector<KVBlockSelection> full_blocks;
            const int full_page_count = length / size;
            const size_t full_obj_count = size_t(full_page_count) * size_t(sub_heads);
            full_blocks.reserve(full_obj_count);
            for (size_t idx = 0; idx < full_obj_count; ++idx)
                if (required_votes[idx])
                    full_blocks.push_back(KVBlockSelection{view.ids[idx], required_votes[idx]});

            const std::uint64_t seq_key = sequence_key();
            cache.observe_access(KVAccessObservation{
                .sequence_key = seq_key,
                .layer = static_cast<std::size_t>(layer),
                .total_layers = view.layers,
                .page_tokens = static_cast<std::size_t>(size),
                .is_prefill = false,
                .full_blocks = full_blocks,
            });
            cache.run_prefetch(KVPrefetchContext{
                .sequence_key = seq_key,
                .current_layer = static_cast<std::size_t>(layer),
                .total_layers = view.layers,
                .is_prefill = false,
            }, obj_width, &active_pinned, stream);
        }
    };

    // ==================== 4. 对外算子入口（与 kernel_f32.hpp 一一对应） ====================

    // GGML_OP_CPY_QUEST：按页将本轮新算出的 K/V 区间写入分页对象缓存，并在写 K 时顺手更新 GPU Quest 摘要
    // 注意这里是把新生成的k/v写进对象缓存池里，然后真正搬运历史kv的地方是在compute_flash_attn_quest
    // 因为只有算出q之后，才能根据q做出quest决策，无法在建图的时候就提取搬运历史kv
    cudaError_t compute_cpy_quest(Tensor *dst, cudaStream_t stream)
    {
        if (!dst || !dst->src[0])
            return cudaErrorInvalidValue;
        const Tensor *src = dst->src[0];
        if (!src->data || !dst->data || src->dataType != dst->dataType || src->dims != dst->dims)
            return cudaErrorInvalidValue;
        // 分页，要把参数提取出来先
        KVWriteParams params{};
        std::memcpy(&params, dst->op_params, sizeof(params));
        if (!params.pages)
            return cudaErrorInvalidValue;
        try
        {
            const int begin = static_cast<int>(params.token_begin);
            const int count = static_cast<int>(dst->dims[2]);
            const int width = static_cast<int>(dst->dims[0] * dst->dims[1]);
            float *src_data = static_cast<float *>(src->data);

            Buffer<float *> *ptr_buf = nullptr;
            Buffer<float> *stage_buf = nullptr;
            if (params.pages->kv_heads > 1 && params.pages->attention)
            {
                auto &state = *params.pages->attention;
                if (!state)
                    state = std::make_shared<KVAttentionState>();
                ptr_buf = &state->scatter_ptrs;
                stage_buf = &state->scatter_stage;
            }
            transfer(*params.pages, begin, count, width, params.values, src_data, true, stream, ptr_buf, stage_buf);
            // 如果是k的话，此时直接用gpu上的新k原地建摘要
            if (!params.values)
                KVAttentionState::summarize_on_write(*params.pages, dst->layer, src_data, begin, count, width, stream);
            return cudaSuccess;
        }
        catch (cudaError_t e)
        {
            return e;
        }
    }

    // GGML_OP_FLASH_ATTN_QUEST：Quest 分页 Attention 统一入口
    // - 单 token Decode：走 KVAttentionState::decode（稀疏选页 + 异步预取）
    // - 多 token Prefill：走 KVAttentionState::prefill（全量分页直读，无拼接；超槽位上限时自动兜底）
    cudaError_t compute_flash_attn_quest(Tensor *dst, cudaStream_t stream)
    {
        if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2])
            return cudaErrorInvalidValue;
        Tensor *src0 = dst->src[0];
        Tensor *src1 = dst->src[1];

        const float *q_base = static_cast<const float *>(src0->data);
        float *dst_base = static_cast<float *>(dst->data);

        const int64_t n_tokens_q = src0->dims[2];
        const int64_t n_tokens_kv = src1->dims[2];
        const int64_t n_heads = src0->dims[1];
        const int64_t head_dim = src0->dims[0];
        const int64_t n_heads_kv = src1->dims[1];

        AttnParams p{};
        std::memcpy(&p, dst->op_params, sizeof(p));
        if (!p.pages)
            return cudaErrorInvalidValue;

        const float scale = p.scale > 0.0f ? p.scale : 1.0f / std::sqrt(static_cast<float>(head_dim));
        auto *cache = p.pages->cache;
        if (!cache || !p.pages->attention || src1->layer < 0 || static_cast<size_t>(src1->layer) >= p.pages->layers)
            return cudaErrorInvalidValue;

        cudaError_t failed = cudaSuccess;
        try
        {
            const auto &view = *p.pages;
            const auto size = view.page_tokens ? view.page_tokens : view.context_capacity;
            const size_t expected_pages = size ? (1 + (size_t(n_tokens_kv) - 1) / size) : 0;
            if (!size || n_tokens_kv <= 0 || size_t(n_tokens_kv) > view.context_capacity ||
                !view.kv_heads || (view.kv_heads != 1 && view.kv_heads != size_t(n_heads_kv)) ||
                view.ids.size() != expected_pages * view.kv_heads)
                return cudaErrorInvalidValue;

            auto &state = *view.attention;
            if (!state)
                state = std::make_shared<KVAttentionState>();
            auto past = state->history.find(src1->layer);
            if (past != state->history.end() &&
                (past->second.first_id != view.ids.front() || size_t(past->second.summarized) > size_t(n_tokens_kv)))
                state->history.erase(past);

#ifdef INFERLLM_QUEST_EXPERIMENT
            if (n_tokens_q == 1 && !quest_probe::block_size)
                return state->prefill(view, q_base, dst_base, n_tokens_q, n_tokens_kv, n_heads, n_heads_kv, head_dim, scale, src1->layer, p, stream);
#endif
            if (n_tokens_q == 1 && view.page_tokens)
                return state->decode(view, q_base, dst_base, n_tokens_kv, n_heads, n_heads_kv, head_dim, scale, src1->layer, p, stream);
            return state->prefill(view, q_base, dst_base, n_tokens_q, n_tokens_kv, n_heads, n_heads_kv, head_dim, scale, src1->layer, p, stream);
        }
        catch (cudaError_t error)
        {
            failed = error;
        }
        catch (const std::bad_alloc &)
        {
            failed = cudaErrorMemoryAllocation;
        }

        // 异常兜底：同步双流并清空缓存驻留表与摘要，防止残留半成品状态
        cudaStreamSynchronize(stream);
        cache->wait_copies();
        if (*p.pages->attention)
            (*p.pages->attention)->history.clear();
        cache->resident.clear();
        cache->global_unhit.clear();
        cache->global_hit.clear();
        for (auto &l : cache->layer_unhit) l.clear();
        for (auto &l : cache->layer_hit) l.clear();
        std::fill(cache->slots.begin(), cache->slots.end(), Slot{});
        cache->free_slots.clear();
        for (size_t i = cache->slots.size(); i > 0; --i)
            cache->free_slots.push_back(static_cast<int>(i - 1));
        return failed;
    }

    // -----------------------------------------------------------------------------------
};
#endif // INFERLLM_WITH_CUDA
