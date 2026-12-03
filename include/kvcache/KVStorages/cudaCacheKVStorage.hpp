#pragma once
// CUDA 共享对象缓存存储：无 block/page 概念，按 StorageId 管理 GPU 连续槽位缓存、
// CPU 页锁定内存与磁盘 mmap 卸载，配合 Quest 分页稀疏注意力使用。

#include <cstddef>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <system_error>

#include "../kvstorage.hpp"
#include "kvEvictionPolicy.hpp"
#include "kvPrefetchPolicy.hpp"
#include "kvObjectCache.hpp"

struct CudaCacheKVStorageConfig {
    Backend *host_backend = nullptr;                                        // CPU backend（优先通过 alloc_pinned 分配页锁定内存）
    std::size_t gpu_bytes = 448ULL << 20;                                   // 各层共享的 GPU K/V 对象缓存容量（字节）
    std::size_t cpu_bytes = 448ULL << 20;                                   // CPU 锁页后备内存预算（字节）；配了 disk_directory 且超限时按驱逐策略将已封口冷对象落盘（0 表示写回/封口即落盘）
    std::string disk_directory;                                             // 非空时作为 L3 磁盘卸载目录（CPU 预算超限或显式 persist 时回写）
    KVFristAllocPlacement first_alloc = KVFristAllocPlacement::LayerBackend;// 首次 alloc 默认分配位置（LayerBackend 优先直接占 GPU 槽位）
    KVInclusionMode inclusion_mode = KVInclusionMode::Hybrid;               // 三级缓存包含策略
    bool split_kv_heads = true;                                             // true=按 kv_head 竖切（默认，单槽 64 KiB 仅 1 个 KV head）；false=整层打包（单槽 512 KiB）
};

class CudaCacheKVStorage final : public KVStorage {
public:
    explicit CudaCacheKVStorage(CudaCacheKVStorageConfig config = {},
        std::unique_ptr<KVEvictionPolicy> eviction = std::make_unique<LayerDistKVEvictionPolicy>(),
        std::unique_ptr<KVPrefetchPolicy> prefetch = std::make_unique<NoKVPrefetchPolicy>());

    CudaCacheKVStorage(const CudaCacheKVStorage&) = delete;
    CudaCacheKVStorage& operator=(const CudaCacheKVStorage&) = delete;
    ~CudaCacheKVStorage() override;

    // 校验各层的 K/V 布局和计算 backend（要求同设备、等宽 F32 布局）
    std::expected<void, std::error_code> init(std::span<const KVLayerSpec> layers, std::span<Backend *const> backend_layer) override;

    // 分配对象初始 CPU 页锁定内存，并向 GPU 对象缓存登记 StorageId
    std::expected<StorageId, std::error_code> alloc(std::size_t layer, std::size_t capacity_tokens) override;

    // 通知底层该对象已写满封口（只读不可变）；若配置了磁盘目录且 CPU 超预算则按驱逐策略淘汰冷对象落盘
    std::expected<void, std::error_code> seal(StorageId id) override;

    // 显式按 ID 回写完整对象到磁盘（Inclusive 保留 CPU 副本；Hybrid/Exclusive 释放 CPU 副本）
    std::expected<void, std::error_code> persist(StorageId id) override;

    // 显式驱逐对象占用的 GPU 槽位（Exclusive 唯一副本先写回 CPU，保留源登记）
    std::expected<void, std::error_code> evict(StorageId id);

    // 消费预取策略建议，投机加载对象到 GPU 槽位（不删源副本、不刷访问次序）
    std::expected<std::size_t, std::error_code> prefetch(const KVPrefetchContext &context);

    // 提供共享的物理对象缓存与累计搬运统计
    CUDA_F32::ObjectCache *object_cache() const noexcept override;
    std::size_t objects_per_page(std::size_t layer) const noexcept override;
    KVTransferStats stats() const noexcept;

private:
    // 共享对象缓存在 Attention 选出对象后按需加载，acquire 阶段只做 L2 CPU 预算巡检（非超限时 O(1) 返回）
    std::expected<void, std::error_code> prepare_object(const KVObjectAccessRequest &request) override;
    void destroy_object(StorageId id) noexcept override;

    // 将对象写盘并按 drop_cpu_copy 决定是否切换后备地址并释放 CPU 锁页内存
    std::expected<void, std::error_code> persist_impl(StorageId id, bool drop_cpu_copy);
    // 若开启了磁盘卸载且 CPU 锁页占用超出 cpu_bytes，按驱逐策略把已封口且空闲的冷对象卸载到磁盘
    std::expected<void, std::error_code> enforce_cpu_budget(StorageId protected_id = kInvalidStorageId, std::size_t extra_bytes = 0, std::size_t current_layer = 0);


    // std::unordered_map<StorageId, StorageState> _states;
    // std::vector<KVLayerSpec> _layers;
    // std::vector<Backend *> _backend_layer;
    // StorageId _next_storage_id = 1;

    // Pimpl 隔离磁盘 mmap 与 CUDA 缓存内部状态
    struct Impl;
    std::unique_ptr<Impl> _impl;

    CudaCacheKVStorageConfig _config;
    std::unique_ptr<KVEvictionPolicy> _eviction;
    std::unique_ptr<KVPrefetchPolicy> _prefetch;
};
