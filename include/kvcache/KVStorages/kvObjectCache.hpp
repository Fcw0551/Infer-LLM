#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "kvEvictionPolicy.hpp"
#include "kvPrefetchPolicy.hpp"

#ifdef INFERLLM_WITH_CUDA
#include <cuda_runtime_api.h>
#include <list>
#include <unordered_map>
#include <unordered_set>
#endif

// 统计此缓存从主机向 GPU 搬运的 K/V 数据量，以及计算等待复制完成的时间
struct KVTransferStats
{
    std::uint64_t demand_bytes = 0;    // 按需加载的 K 和 V 字节数之和
    std::uint64_t prefetch_bytes = 0;  // 提前加载的 K 和 V 字节数之和
    double copy_wait_seconds = 0;      // 计算路径等待复制流的累计秒数
};

namespace CUDA_F32
{
    // 内存分配接口。自定义时成对提供 alloc/free，两者接收同一个 ctx
    struct MemoryAllocator
    {
        void *ctx = nullptr;
        void *(*alloc)(void *ctx, std::size_t bytes) = nullptr;
        void (*free)(void *ctx, void *ptr) = nullptr;
    };

    // 当前常驻 CPU 锁页后备内存的对象快照（供 L2 CPU->Disk 预算驱逐选 victim）
    struct HostBackingInfo
    {
        std::uint64_t id = 0;
        std::size_t bytes = 0;
        bool gpu_resident = false;
        std::uint64_t last_access_order = 0;
        std::uint64_t admission_order = 0;
    };

#ifdef INFERLLM_WITH_CUDA
    // CUDA API 错误检查：失败时抛 cudaError_t，由外层入口统一捕获并清理现场
    inline void checked(cudaError_t status)
    {
        if (status != cudaSuccess)
            throw status;
    }

    // GPU 共享缓存中的一个物理槽位元数据
    struct Slot
    {
        std::uint64_t id = 0;           // 当前驻留对象的 StorageId；0 表示空槽位
        std::size_t layer = 0;          // 所属 Transformer 层号（供 Layer-Dist 驱逐策略使用）
        int valid = 0;                  // K 和 V 共同有效的 token 数 min(valid_k, valid_v)
        int valid_k = 0;                // K 已写入 GPU 槽位的有效 token 数（供 D2D 分两次写 K/V 时跟踪）
        int valid_v = 0;                // V 已写入 GPU 槽位的有效 token 数
        unsigned long long touched = 0; // 最近一次真实访问逻辑序号（投机预取不更新，保持为 0）
        unsigned long long admitted = 0;// 入池逻辑序号（供 FIFO 或 LRU 平局兜底）
        bool exclusive_owner = false;   // true 表示全系统仅此 GPU 槽位存有数据（驱逐/落盘前必须 D2H 写回 CPU）
        std::list<int>::iterator global_it{}; // O(1) 全局驱逐链表节点
        std::list<int>::iterator layer_it{};  // O(1) 按层分桶驱逐链表节点
        bool in_hit_list = false;             // true=位于 hit 链表，false=位于 unhit 链表
        bool in_evict_lists = false;          // true=当前已挂入驱逐索引链表
    };

    // 各层共享的物理对象缓存：按 StorageId 寻址，不感知 token 坐标或逻辑页号
    // 内部核心 = 1 块连续大显存 kv_ptr（每槽内部 [K | V] 紧挨排布）+ 3 张表（objects / slots / resident）
    struct ObjectCache
    {
        using Id = std::uint64_t;
        // 对象在主机侧（CPU 锁页内存或磁盘 mmap）的后备地址；k==nullptr 表示目前仅驻留 GPU
        struct Backing
        {
            float *k = nullptr;
            float *v = nullptr;
            bool is_disk = false;               // true 表示指向 DiskPool 的 mmap 映射区（注销时不走 host free）
            unsigned long long last_access = 0; // 最近一次真实访问逻辑序号（供 L2 CPU->Disk 驱逐策略）
            unsigned long long admitted = 0;    // 进入主机侧逻辑序号（供 L2 CPU->Disk 驱逐策略）
            std::size_t layer = 0;              // 所属 Transformer 层号（跨写回/落盘持久保留）
        };

        size_t byte_limit = 0;                                // GPU 槽位 K+V 总字节硬上限
        MemoryAllocator allocator{};                          // GPU 显存分配回调（对接 CUDABackend::alloc(KVCACHE)）
        MemoryAllocator host_allocator{};                     // CPU 锁页内存分配回调（对接 CPUBackend::alloc_pinned）
        KVInclusionMode inclusion = KVInclusionMode::Hybrid;  // 三级缓存包含策略（Inclusive / Exclusive / Hybrid）
        const KVEvictionPolicy *eviction = nullptr;           // 注入的驱逐策略（非拥有，由 CudaCacheKVStorage 持有）
        KVPrefetchPolicy *prefetch = nullptr;                 // 注入的预取策略（非拥有，由 CudaCacheKVStorage 持有；接收 observe/forget）
        std::size_t total_layers = 0;                         // 模型总层数（供 Layer-Dist 计算循环层距）
        size_t slot_elements = 0;                             // 单个槽位单份 K（或 V）的 float 元素数 = block_tokens * width
        size_t host_bytes = 0;                                // 当前所有 CPU 锁页后备对象占用的总字节数（不含纯 GPU 与磁盘 mmap）
        std::unordered_map<Id, Backing> objects{};            // 表 1：StorageId -> CPU/磁盘后备地址（O(1) 哈希表）
        std::unordered_map<Id, int> resident{};               // 表 2：StorageId -> 当前驻留的 GPU 槽位下标（O(1) 反查表）
        std::vector<Slot> slots{};                            // 表 3：GPU 槽位数组 [0 .. slot_count-1]
        std::vector<int> free_slots{};                        // O(1) 空槽栈
        std::list<int> global_unhit{};                        // O(1) 全局未命中投机预取槽队列（FIFO）
        std::list<int> global_hit{};                          // O(1) 全局已命中槽队列（LRU）
        std::vector<std::list<int>> layer_unhit{};            // O(1) 按层分桶未命中队列（供 Layer-Dist 快速驱逐）
        std::vector<std::list<int>> layer_hit{};              // O(1) 按层分桶已命中队列（供 Layer-Dist 快速驱逐）
        float *kv_ptr = nullptr;                              // 连续 GPU 显存，按槽交错存放 [Slot0: K|V, Slot1: K|V, ...]
        cudaStream_t copy_stream = nullptr;                   // 独立异步复制流（用于 H2D/D2H 与主计算流并发重叠）
        KVTransferStats stats{};                              // 累计按需/预取 H2D 字节数与复制流等待时间
        unsigned long long clock = 0;                         // 真实访问逻辑时钟（供 last_access_order）
        unsigned long long admit_clock = 0;                   // 入池逻辑时钟（供 admission_order）

        size_t slot_bytes() const noexcept { return 2 * sizeof(float) * slot_elements; }
        float *slot_keys(int index) const noexcept { return kv_ptr + size_t(index) * 2 * slot_elements; }
        float *slot_values(int index) const noexcept { return kv_ptr + (size_t(index) * 2 + 1) * slot_elements; }
        void set_backing(Backing &dst, Backing next) noexcept;

        // 1. 建池与销毁
        // 按总字节预算与单槽 K（或 V）元素数一次性分配 GPU 槽位大数组与复制流；失败或不足一槽时返回 nullptr
        static std::unique_ptr<ObjectCache> create(std::size_t bytes,
                                                   std::size_t slot_elements,
                                                   MemoryAllocator device_alloc = {},
                                                   MemoryAllocator host_alloc = {},
                                                   KVInclusionMode inclusion = KVInclusionMode::Hybrid,
                                                   const KVEvictionPolicy *eviction = nullptr,
                                                   KVPrefetchPolicy *prefetch = nullptr,
                                                   std::size_t total_layers = 0);
        void init_slots(size_t elements);
        void release_kv_buffers() noexcept;
        ~ObjectCache();

        // 2. 对象登记 / 首次 GPU 开槽及其子函数
        // 首次直接在 GPU 槽位开辟对象（不预先开辟 CPU 锁页内存）；槽位满时按驱逐策略写回旧对象到 CPU
        bool register_gpu_object(Id id, void **out_k, void **out_v, std::size_t layer = 0) noexcept;
        // 登记一个新 StorageId 和它的 CPU K/V 源地址，后续按需加载或预取时使用
        void register_host_object(Id id, void *k, void *v, std::size_t layer = 0);
        int select_eviction_slot(const std::unordered_set<Id> &pinned, std::size_t current_layer = 0) const;
        void track_slot_insert(int index, bool is_hit);
        void track_slot_touch(int index) noexcept;
        void track_slot_remove(int index) noexcept;
        void writeback_slot(int index);
        void *alloc_host_buf(size_t bytes);
        void free_host_buf(void *p) noexcept;

        // 3. 运行期按需加载与投机预取
        void load(Id id, int tokens, int width, const std::unordered_set<Id> &pinned, bool speculative);
        void observe_access(const KVAccessObservation &observation);
        // active_pinned：当前计算流仍在读取的槽位集合（如第 L 层），只要总容量装得下就合并锁定、避免阻塞等待 compute_stream
        std::size_t run_prefetch(const KVPrefetchContext &context, int width,
                                 const std::unordered_set<Id> *active_pinned = nullptr,
                                 cudaStream_t compute_stream = nullptr);

        // 4. 复制流同步、后备地址管理与 L2 预算查询
        void wait_copies() noexcept;
        // 如果对象当前仅驻留 GPU，则先写回主机内存以便持久化等操作读取
        void *ensure_host_backing(Id id);
        // 更新已登记对象的 K/V 源地址（例如写盘后改用文件映射地址）；返回被替换掉的旧 CPU 锁页指针
        void *replace_backing(Id id, void *k, void *v, bool is_disk = false) noexcept;
        // 查询当前常驻 CPU 锁页内存的总字节数（O(1)，不含纯 GPU 与已落盘对象）
        std::size_t host_backing_bytes() const noexcept { return host_bytes; }
        // 列出当前常驻 CPU 锁页内存的对象快照（不含纯 GPU 与已落盘对象），供 L2 CPU->Disk 驱逐策略使用
        std::vector<HostBackingInfo> list_host_backings() const;

        // 5. 显式驱逐与注销归还槽位
        bool evict(Id id) noexcept;
        // 等待复制完成，归还对象占用的 GPU 槽位并移除登记；返回当前仍存活的主机内存指针（磁盘或已释放时返回 nullptr）
        void *unregister(Id id) noexcept;
        void forget(Id id) noexcept;
    };
#else
    struct ObjectCache;
#endif
} // namespace CUDA_F32
