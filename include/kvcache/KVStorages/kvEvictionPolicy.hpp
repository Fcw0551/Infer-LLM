#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <tuple>

#include "../kvutil.hpp"

// 首次 alloc 时的默认分配位置
enum class KVFristAllocPlacement : std::uint8_t {
    CPU,          // 首次在 CPU 分配（页锁定后备内存）
    LayerBackend, // 首次直接在该层计算 backend（GPU 槽位）分配，驱逐时再下沉到 CPU
};

// 三级缓存包含策略（控制 GPU / CPU / Disk 副本留存与写回行为）
enum class KVInclusionMode : std::uint8_t {
    Inclusive, // 包含式：搬运保留源副本，下层存备份；驱逐上层零写回
    Exclusive, // 互斥式：三层仅存一份，确认晋升后释放源副本；驱逐必须先写回下层
    Hybrid,    // 混合式（NINE）：按需保留/释放源副本；驱逐有备份直接释放，唯一副本先写回
};

// Storage 提供的只读快照；策略不接触 backend、内存地址或使用计数
// candidates 已按目标设备过滤，且均可安全驱逐
struct KVEvictionCandidate{
    StorageId id = kInvalidStorageId;
    std::size_t resident_bytes = 0;
    std::size_t writeback_bytes = 0;
    std::uint64_t last_access_order = 0;
    std::uint64_t admission_order = 0;
    std::size_t layer = 0;                // 对象所属 Transformer 层号（供跨层循环距离策略使用）
};

// 驱逐决策上下文（由 Storage/ObjectCache 提供当前执行层位置）
struct KVEvictionContext{
    std::size_t current_layer = 0;        // 当前正在执行或加载的层号
    std::size_t total_layers = 0;         // 模型总层数（0 表示不区分层距，退化为 LRU）
};

class KVEvictionPolicy{
public:
    virtual ~KVEvictionPolicy() = default;

    // 一次选择一个候选；Storage 执行后重新检查预算，必要时再次选择
    // nullopt 表示没有建议；返回的 ID 必须属于 candidates
    // Storage 执行前仍需校验状态；策略不得自行写回或释放对象
    virtual std::optional<StorageId> select_victim(std::span<const KVEvictionCandidate> candidates) const = 0;

    // 带当前层上下文的驱逐接口（默认转发到无上下文版本，保持旧策略兼容）
    virtual std::optional<StorageId> select_victim(std::span<const KVEvictionCandidate> candidates,
                                                   const KVEvictionContext&) const {
        return select_victim(candidates);
    }
};

// 最近访问次序由 Storage 在每次成功 acquire 时维护，预取不算实际访问
class LRUKVEvictionPolicy final : public KVEvictionPolicy {
public:
    using KVEvictionPolicy::select_victim;
    std::string name() const {
        return "LRU";
    }
    std::optional<StorageId> select_victim(std::span<const KVEvictionCandidate> candidates) const override {
        if (candidates.empty())
            return std::nullopt;
        // 先看最近访问时间，再看入池时间，还相等比id
        auto rank = [](const KVEvictionCandidate &candidate){
            return std::tie(candidate.last_access_order, candidate.admission_order, candidate.id);
        };
        const auto *victim = &candidates.front();
        for (const auto &candidate : candidates.subspan(1)){
            if (rank(candidate) < rank(*victim))
                victim = &candidate;
        }
        return victim->id;
    }
};

// 循环层距优先驱逐策略（Layer-Dist）：
// 针对 Transformer 0 -> 1 -> ... -> (N-1) -> 0 的周期性逐层前向访问模式，
// 优先淘汰距下一次执行最远的层（L -> L-1 -> L-2 -> ...），重点保护即将执行的层（L+1, L+2...）；
// 同层内部按动态 LRU（last_access_order / admission_order / id）淘汰最冷或未命中的预取块。
class LayerDistKVEvictionPolicy final : public KVEvictionPolicy {
public:
    std::string name() const {
        return "Layer-Dist";
    }

    std::optional<StorageId> select_victim(std::span<const KVEvictionCandidate> candidates) const override {
        return select_victim(candidates, KVEvictionContext{});
    }

    std::optional<StorageId> select_victim(std::span<const KVEvictionCandidate> candidates,
                                           const KVEvictionContext &context) const override {
        if (candidates.empty())
            return std::nullopt;
        const std::size_t n = context.total_layers;
        const std::size_t cur = n ? (context.current_layer % n) : 0;

        // 计算距离下一次执行该层还要走多少层，范围 [1, n]：
        //   L+1 -> 1（马上要用，最优先保护）
        //   L-1 -> n-1（刚用完，几乎最远）
        //   L   -> n（本层未被 pinned 的非活跃/未命中预取块，整整一圈后才再用，最先淘汰）
        auto dist_to_next_use = [n, cur](std::size_t layer) -> std::size_t {
            if (!n)
                return 0;
            const std::size_t d = ((layer % n) + n - cur) % n;
            return d == 0 ? n : d;
        };

        auto is_better_victim = [&](const KVEvictionCandidate &a, const KVEvictionCandidate &b) {
            const std::size_t da = dist_to_next_use(a.layer);
            const std::size_t db = dist_to_next_use(b.layer);
            if (da != db)
                return da > db; // 距下一次执行越远，越先淘汰
            return std::tie(a.last_access_order, a.admission_order, a.id) <
                   std::tie(b.last_access_order, b.admission_order, b.id);
        };

        const auto *victim = &candidates.front();
        for (const auto &candidate : candidates.subspan(1)) {
            if (is_better_victim(candidate, *victim))
                victim = &candidate;
        }
        return victim->id;
    }
};
