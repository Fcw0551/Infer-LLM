#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <memory>
#include <vector>

namespace CUDA_F32 {
    struct ObjectCache;
    struct KVAttentionState;
}

// 本层分页视图（写 KV 和算 Quest Attention 共用，生命周期由 KVLayerAccess 保活至本轮图执行结束）
struct KVPageTableView {
    std::span<const std::uint64_t> ids;                              // 本层对象表：kv_heads==1 时按 ids[page]；kv_heads>1 时按 ids[page * kv_heads + kv_head]
    size_t page_tokens = 0;                                          // 每页 token 数量（默认 64）
    size_t context_capacity = 0;                                     // 序列最大上下文长度（如 8192），用于计算 max_pages 给 Quest 的 low/high 摘要数组预留显存
    int tokens_per_head = 0;                                         // Quest 每个 query head 最多关注的历史 token 预算（如 2048 -> 每头选 2048 / 64 = 32 页）
    size_t layers = 0;                                               // 模型总层数（如 28），用于 decode 末尾计算 (layer + 1) % layers 触发下一层预取
    CUDA_F32::ObjectCache* cache = nullptr;                          // 指向各层共享的 CUDA_F32::ObjectCache（供算子调用 load / run_prefetch 及读写槽位）
    std::shared_ptr<CUDA_F32::KVAttentionState>* attention = nullptr;// 指向 BlockKVStrategy::_attention[seq_id]，存放本序列专属摘要与选块历史（策略不依赖其完整定义，由 kernel_f32.cu 首次执行时懒创建）
    size_t kv_heads = 1;                                             // 单逻辑页拆分的 KV 头对象数（1=整层打包 512 KiB；>1=按 kv_head 竖切 64 KiB）
    std::vector<std::uint64_t> owned_ids;                            // 按 kv_head 竖切时自持有完整展开的对象表，供 ids 安全引用
};

// 写缓存节点借用本层页表，起点来自本轮写区间的首个片段（供 GGML_OP_CPY_QUEST 传入 op_params）
struct KVWriteParams {
    const KVPageTableView* pages = nullptr; // 借用本层 KVPageTableView
    std::size_t token_begin = 0;            // 本轮新增 KV 写入的起始逻辑 token 坐标（写入条数取 dst->dims[2]）
    bool values = false;                    // false 写 K，true 写 V
};
