#pragma once
// 分层对象存储：无 block/page 概念，仅按 StorageId 管理 K/V 对象的内存分配、
// 跨介质搬运（CPU / GPU / Disk）以及驱逐与预取策略

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include "../kvstorage.hpp"
#include "kvEvictionPolicy.hpp"
#include "kvPrefetchPolicy.hpp"

struct KVDeviceBudget {
    Backend* backend = nullptr;     // 非拥有；一个物理设备不能重复登记独立预算
    std::size_t resident_bytes = 0; // 硬上限，0 表示不允许设备驻留
    std::size_t prefetch_bytes = 0; // 上述总预算的子集，0 表示禁用预取
};

struct OffloadKVStorageConfig {
    // 通用多副本模式：指定 CPU backend 和各计算设备预算
    Backend *host_backend = nullptr;
    std::vector<KVDeviceBudget> device_budgets;
    KVFristAllocPlacement first_alloc = KVFristAllocPlacement::LayerBackend;

    // 三级缓存包含策略（Inclusive / Exclusive / Hybrid）
    KVInclusionMode inclusion_mode = KVInclusionMode::Hybrid;

    // CPU 内存预算与磁盘卸载配置
    std::size_t cpu_bytes = 448ULL << 20;   // CPU 内存预算（字节）
    std::string disk_directory;             // 预留：磁盘卸载目录
};

class OffloadKVStorage final : public KVStorage {
public:
    // 统一构造入口：策略所有权移交 Storage，默认使用 LRU 驱逐 + 禁用预取
    explicit OffloadKVStorage(
        OffloadKVStorageConfig config = {},
        std::unique_ptr<KVEvictionPolicy> eviction = std::make_unique<LRUKVEvictionPolicy>(),
        std::unique_ptr<KVPrefetchPolicy> prefetch = std::make_unique<NoKVPrefetchPolicy>()
    );

    OffloadKVStorage(const OffloadKVStorage&) = delete;
    OffloadKVStorage& operator=(const OffloadKVStorage&) = delete;

    // 调用方必须先完成计算并归还所有访问；释放所有副本，无须保存待销毁数据
    ~OffloadKVStorage() override;

    // 校验各层的 K/V 布局和计算 backend，保存后续分配需要的信息
    std::expected<void, std::error_code> init(std::span<const KVLayerSpec> layers,std::span<Backend *const> backend_layer) override;

    // 为一层申请 capacity_tokens 个位置，返回稳定的 StorageId
    std::expected<StorageId, std::error_code> alloc(std::size_t layer, std::size_t capacity_tokens) override;

    // 显式驱逐 GPU 副本（有下层备份直接丢弃，唯一副本先写回 CPU 再释放）
    std::expected<void, std::error_code> evict(StorageId id);

    // 消费预取策略建议，投机加载对象到计算设备（预取阶段不删源副本，避免误猜触发双倍写回）
    std::expected<std::size_t, std::error_code> prefetch(const KVPrefetchContext& context);
private:
    friend struct OffloadKVStorageTestAccess;
    std::expected<StorageId, std::error_code> alloc_on(std::size_t layer, std::size_t capacity_tokens, Backend& backend);
    std::expected<StorageId, std::error_code> alloc_cpu(std::size_t layer, std::size_t capacity_tokens);
    std::expected<StorageId, std::error_code> alloc_layerBackend(std::size_t layer, std::size_t capacity_tokens);

    // 搬运入口：speculative=true 时为投机预取（不更新访问次序、不按 Exclusive 删源）
    std::expected<void, std::error_code> prepare_object_impl(const KVObjectAccessRequest& request, bool speculative);
    std::expected<void, std::error_code> prepare_object(const KVObjectAccessRequest& request) override;

    // 基类保证 active_users == 0；销毁所有副本资源及策略元信息
    void destroy_object(StorageId id) noexcept override;

    // 按策略和预算驱逐非活跃 GPU 副本；唯一副本先写回 CPU 再释放
    std::expected<void, std::error_code> make_room(Backend& backend, std::size_t required_bytes, StorageId protected_id);
    std::expected<void, std::error_code> writeback(StorageId id);

    // 一份连续 K/V 内存。只保留一个类型，不再区分 Location 和 ReplicaState
    // allocation_base 是唯一释放入口，k_base/v_base 是其内部视图
    // 此结构不自动释放内存；释放由 Storage 统一执行，禁止复制出第二个资源所有者
    struct KVMemoryCopy {
        Backend* backend = nullptr; // 非拥有，必须比本 Storage 活得更久
        void* allocation_base = nullptr;
        void* k_base = nullptr;
        void* v_base = nullptr;
        std::size_t allocated_bytes = 0;
        // K/V 均已完成写入或复制的共同有效前缀 [0, valid_tokens)
        // 新分配为 0；不表示 Manager 已 commit，不允许超过 object.capacity_tokens
        std::size_t valid_tokens = 0;
    };

    // 一份磁盘 K/V，不属于计算 Backend，与内存副本使用相同的 token 布局
    // 用文件区域表示资源；K/V 可以在同一个共享文件的不同区域
    // Storage 负责归还所分配的区域，不能因为释放一个对象就删除整个共享文件
    struct KVDiskCopy {
        std::string file_path;
        std::uint64_t k_offset_bytes = 0;
        std::uint64_t v_offset_bytes = 0;
        std::size_t k_capacity_bytes = 0;
        std::size_t v_capacity_bytes = 0;
        // K/V 均成功写入文件的共同有效前缀；不表示事务提交或断电持久化
        // 部分写入失败不能推进该值；失败区间不得作为后续读取的数据源
        std::size_t valid_tokens = 0;
    };

    struct OffloadObjectState {
        // nullopt 表示没有这份物理存储；存在但 valid_tokens=0 表示空缓存
        std::optional<KVMemoryCopy> cpu;
        std::optional<KVMemoryCopy> gpu;
        std::optional<KVDiskCopy> disk;
        // CPU 计算层不使用 gpu，但可以有 disk；gpu.backend 必须等于该层计算 backend
        // 不额外维护 current_location/dirty，避免与指针和长度重复记录
        std::uint64_t last_access_order = 0;  // 最近一次真实访问序号
        std::uint64_t admission_order = 0;    // 入池序号 （访问是访问，入池是入池，入池不代表访问，可能是预取进来的）
    };

    // 状态约束（串行、仅追加，已提交历史不可修改）：
    // - 稳定状态至少存在一份存储，并保留覆盖所需历史的有效源；
    //   任意副本重叠的有效前缀内容相同，不能由“有分配”推断“数据已就绪”
    // - GPU 驻留时是 GPU 层的写入目标；保留的 CPU 副本只读，可以落后
    // - cpu=100、gpu=108 时仅写回 [100,108)；cpu 不存在时写回 [0,108)
    // - disk=80、cpu=100、gpu=108 是合法状态；磁盘不要求始终包含全部数据
    //   单份驻留或多份驻留均可表达，是否保留源副本由搬运规则决定
    // - disk-only 获取到 GPU 时，经 CPU 暂存上传；暂存区不必登记成长期 cpu 副本
    // - 重试/截断前先将所有副本 valid_tokens 缩至保留的历史，不能只修改 Manager 长度
    // - 同步/计算失败不得推进有效长度；迁移成功前不得释放唯一有效源
    // - 删除副本前，必须确认其他副本覆盖其仍需保存的数据；否则先同步再释放
    //   prefetch 若迁移唯一源，也必须遵守同样的成功/失败约束
    // - 这里只固定三个存储位置，不支持多个 GPU 副本或任意历史区间改写
    //
    // 与 _states 使用同一个稳定 ID；不重复维护 layer、active_users、pending_free
    // alloc 同时登记两张表（失败回滚）；destroy_object 清理本表及物理资源，
    // 基类随后删除 _states。object 仅描述当前计算视图，不是所有副本的资源所有者
    // 迁出后应清空失效的计算地址；已 acquire 的视图存活期间禁止迁移
    // 读取仍受 request.history_tokens 限制
    std::unordered_map<StorageId, OffloadObjectState> _offload_states;
    std::uint64_t _access_clock = 0;
    std::uint64_t _admission_clock = 0;

    OffloadKVStorageConfig _config;
    std::unique_ptr<KVEvictionPolicy> _eviction;
    std::unique_ptr<KVPrefetchPolicy> _prefetch;
};
