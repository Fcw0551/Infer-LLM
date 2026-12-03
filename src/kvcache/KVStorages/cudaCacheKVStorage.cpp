#include "../../../include/kvcache/KVStorages/cudaCacheKVStorage.hpp"

#include <cassert>
#include <cstring>
#ifdef INFERLLM_WITH_CUDA
#include <cerrno>
#include <climits>
#include <unordered_map>
#include "diskSlotPool.hpp"
#endif

namespace
{
    auto error(std::errc code) {
        return std::unexpected(std::make_error_code(code));
    }
}

struct CudaCacheKVStorage::Impl {
    KVTransferStats last_stats;
#ifdef INFERLLM_WITH_CUDA
    std::unique_ptr<CUDA_F32::ObjectCache> pool;
    std::size_t slot_tokens = 0;                                // 首次建池时锁定的单对象 token 规格，后续 alloc 必须严格一致
    std::unordered_map<size_t, kv_backing::DiskPool> disk_pools;
    std::unordered_map<StorageId, kv_backing::DiskSlot> disk_slots;
#endif
};

// 构造函数
CudaCacheKVStorage::CudaCacheKVStorage(
    CudaCacheKVStorageConfig config,
    std::unique_ptr<KVEvictionPolicy> eviction,
    std::unique_ptr<KVPrefetchPolicy> prefetch)
    : _impl(std::make_unique<Impl>())
    , _config(std::move(config))
    , _eviction(std::move(eviction))
    , _prefetch(std::move(prefetch))
{}

CudaCacheKVStorage::~CudaCacheKVStorage()
{
    while (!_states.empty()) {
        auto it = _states.begin();
        assert(!it->second.active_users && "release KV accesses before destroying storage");
        destroy_object(it->first);
        _states.erase(it);
    }
}

#ifdef INFERLLM_WITH_CUDA
// 开启 CUDA 编译：完整共享对象缓存 + 磁盘回写实现

// 校验各层的 K/V 布局和计算 backend（要求同设备、等宽 F32 布局）
std::expected<void, std::error_code> CudaCacheKVStorage::init(std::span<const KVLayerSpec> layers, std::span<Backend *const> backends){
    if (!_states.empty())
        return error(std::errc::device_or_resource_busy);
    if (!_eviction || !_prefetch || layers.empty() || layers.size() > INT_MAX || layers.size() != backends.size() || !_config.gpu_bytes)
        return error(std::errc::invalid_argument);

    // 先取第0层的layer，后续校验所有层要跟第0层对齐（ObjectCache 是 28 层共用同一个等宽槽位数组，要求所有层的 KV 布局完全一致）
    const auto &first = layers.front();
    if (!first.k_head_dim || !first.n_kv_heads || first.k_head_dim > INT_MAX / first.n_kv_heads)
        return error(std::errc::invalid_argument);
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &spec = layers[i];
        // 校验每一层和第0层对齐 TODO，这里只是更新了cuda算子，cpu算子还不支持block
        if (!backends[i] || backends[i] != backends.front() || backends[i]->device_type() != DeviceType::CUDA ||
            spec.k_type != GGML_TYPE_F32 || spec.v_type != GGML_TYPE_F32 ||
            spec.n_kv_heads != first.n_kv_heads || spec.k_head_dim != first.k_head_dim ||
            spec.v_head_dim != first.k_head_dim)
            return error(std::errc::not_supported);
    }
    // 全部清空信息
    _impl->pool.reset();
    _impl->slot_tokens = 0;                                     // 池子还没建
    _layers.assign(layers.begin(), layers.end());
    _backend_layer.assign(backends.begin(), backends.end());
    return {};
}

// 分配对象初始 CPU 页锁定内存，并向 GPU 对象缓存登记 StorageId
std::expected<StorageId, std::error_code> CudaCacheKVStorage::alloc(std::size_t layer, std::size_t tokens){
    if (layer >= _layers.size() || !tokens || tokens > INT_MAX)
        return error(std::errc::invalid_argument);
    // 池子建好后单对象 token 规格已锁死，传错大小直接报错，绝不静默清空重建
    if (_impl->slot_tokens && tokens != _impl->slot_tokens)
        return error(std::errc::invalid_argument);
    const size_t width = _config.split_kv_heads
        ? _layers[layer].k_head_dim
        : _layers[layer].n_kv_heads * _layers[layer].k_head_dim; // 单个对象内单个 token 有多大（竖切时仅 1 个 KV head）
    if (tokens > INT_MAX / width || !_next_storage_id)
        return error(std::errc::value_too_large);
    // 计算单槽元素数与需要多少字节
    const size_t elements = tokens * width;
    const size_t bytes = 2 * elements * sizeof(float);

    // 如果pool为空，首次建池并按 gpu_bytes 与单槽元素数一次性初始化全部 GPU 槽位
    if (!_impl->pool) {
        // 构建 dev端 内存分配接口
        CUDA_F32::MemoryAllocator dev_alloc{
            .ctx = _backend_layer[layer],
            .alloc = [](void *ctx, std::size_t n) -> void *
            {
                auto r = static_cast<Backend *>(ctx)->alloc(BufferKind::KVCACHE, n);
                return r ? *r : nullptr;
            },
            .free = [](void *ctx, void *p)
            { static_cast<Backend *>(ctx)->free(BufferKind::KVCACHE, p); },
        };
        // 构建 host端 内存分配接口（页锁分配内存）
        CUDA_F32::MemoryAllocator host_alloc{};
        if (_config.host_backend){
            host_alloc = {
                .ctx = _config.host_backend,
                .alloc = [](void *ctx, std::size_t n) -> void *
                {
                    auto r = static_cast<Backend *>(ctx)->alloc_pinned(n);
                    return r ? *r : nullptr;
                },
                .free = [](void *ctx, void *p)
                { static_cast<Backend *>(ctx)->free_pinned(p); },
            };
        }
        // 初始化共享池子
        _impl->pool = CUDA_F32::ObjectCache::create(_config.gpu_bytes, elements, dev_alloc, host_alloc, _config.inclusion_mode, _eviction.get(), _prefetch.get(), _layers.size());
        if (!_impl->pool)
            return error(std::errc::not_enough_memory);
        _impl->slot_tokens = tokens;                    // 确定共享池子一个槽有多少token
    }

    // pool 一定存在
    // 按 first_alloc 决定首次开辟位置：LayerBackend 优先直接占 GPU 槽位（零锁页内存），CPU 先占锁页后备内存
    if (_config.first_alloc == KVFristAllocPlacement::LayerBackend) {
        const auto id = _next_storage_id++;     // 取出来存储层的id标识
        void *k = nullptr;
        void *v = nullptr;
        if (!_impl->pool->register_gpu_object(id, &k, &v, layer))
            return error(std::errc::not_enough_memory);
        try {
            _states.emplace(id, StorageState{.object = {id, _backend_layer[layer], tokens, k, v}, .layer = layer});
        } catch (...) {
            _states.erase(id);
            _impl->pool->unregister(id);
            throw;
        }
        // 若上面 GPU 槽位满并把旧块写回了 CPU，检查 L2 CPU 预算并按需淘汰已封口冷块落盘
        if (auto r = enforce_cpu_budget(id, 0, layer); !r) {
            destroy_object(id);
            _states.erase(id);
            return std::unexpected(r.error());
        }
        return id;
    }

    // cpu分配前先尝试腾出 L2 预算，避免无谓的峰值内存抖动
    if (auto r = enforce_cpu_budget(kInvalidStorageId, bytes, layer); !r)
        return std::unexpected(r.error());

    // cpu分配
    auto alloc_host = [&](std::size_t n) -> std::expected<void *, std::error_code> {
        if (_config.host_backend)
            return _config.host_backend->alloc_pinned(n);
        void *p = nullptr;
        if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess)
            return error(std::errc::not_enough_memory);
        return p;
    };
    auto free_host = [&](void *p) noexcept {
        if (!p)
            return;
        if (_config.host_backend)
            _config.host_backend->free_pinned(p);
        else
            cudaFreeHost(p);
    };

    auto cpu = alloc_host(bytes);
    if (!cpu)
        return std::unexpected(cpu.error());
    void *data = *cpu;
    const auto id = _next_storage_id++;
    void *v = static_cast<char *>(data) + bytes / 2;
    auto rollback = [&] {
        _states.erase(id);
        free_host(data);
    };
    try {
        _states.emplace(id, StorageState{.object = {id, _backend_layer[layer], tokens, data, v}, .layer = layer});
        _impl->pool->register_host_object(id, data, v, layer);
    } catch (...) {
        rollback();
        throw;
    }
    return id;
}

// 通知底层该对象已写满封口（只读不可变）；仅当开启了磁盘目录且 CPU 超预算时才淘汰冷块落盘
std::expected<void, std::error_code> CudaCacheKVStorage::seal(StorageId id){
    auto r = KVStorage::seal(id);
    if (!r)
        return r;
    const auto st = _states.find(id);
    return enforce_cpu_budget(kInvalidStorageId, 0, st != _states.end() ? st->second.layer : 0);
}

// 若开启了磁盘卸载且 CPU 锁页占用超出 cpu_bytes，按驱逐策略把已封口且空闲的冷对象卸载到磁盘
std::expected<void, std::error_code> CudaCacheKVStorage::enforce_cpu_budget(StorageId protected_id, std::size_t extra_bytes, std::size_t current_layer){
    if (_config.disk_directory.empty() || !_impl->pool)
        return {};
    // 查询当前常驻 CPU 锁页内存的总字节数（O(1)，不含纯 GPU 与已落盘对象）
    while (_impl->pool->host_backing_bytes() + extra_bytes > _config.cpu_bytes){

        // 列出当前常驻 CPU 锁页内存的对象快照（不含纯 GPU 与已落盘对象），供 L2 CPU->Disk 驱逐策略使用
        const auto host_objs = _impl->pool->list_host_backings();
        std::vector<KVEvictionCandidate> candidates;
        candidates.reserve(host_objs.size());
        for (const auto &info : host_objs)
        {
            if (info.id == protected_id)
                continue;
            auto st = _states.find(info.id);
            // 仅淘汰已封口（写满只读）且当前无使用者的对象
            if (st == _states.end() || !st->second.sealed || st->second.active_users != 0)
                continue;
            // Inclusive 模式下保持 GPU ⊆ CPU：不剥离仍驻留 GPU 的对象的 CPU 副本
            if (_config.inclusion_mode == KVInclusionMode::Inclusive && info.gpu_resident)
                continue;
            const bool already_on_disk = _impl->disk_slots.contains(info.id);
            candidates.push_back(KVEvictionCandidate{
                .id = info.id,
                .resident_bytes = info.bytes,
                .writeback_bytes = already_on_disk ? 0 : info.bytes,
                .last_access_order = info.last_access_order,
                .admission_order = info.admission_order,
                .layer = st->second.layer,
            });
        }
        if (candidates.empty())
            break;
        auto victim = _eviction->select_victim(
            candidates, KVEvictionContext{.current_layer = current_layer, .total_layers = _layers.size()});
        if (!victim)
            break;
        if (auto r = persist_impl(*victim, /*drop_cpu_copy=*/true); !r)
            return r;
    }
    return {};
}

// 按 ID 显式回写完整对象到磁盘（Inclusive 保留 CPU 副本；Hybrid/Exclusive 释放 CPU 副本）
std::expected<void, std::error_code> CudaCacheKVStorage::persist(StorageId id){
    return persist_impl(id, _config.inclusion_mode != KVInclusionMode::Inclusive);
}
// 将对象写盘并按 drop_cpu_copy 决定是否切换后备地址并释放 CPU 锁页内存
std::expected<void, std::error_code> CudaCacheKVStorage::persist_impl(StorageId id, bool drop_cpu_copy){
    // 如果磁盘那边没有传入路径，直接返回即可
    if (_config.disk_directory.empty())
        return {};
    auto it = _states.find(id);
    if (it == _states.end())
        return error(std::errc::invalid_argument);
    auto &state = it->second;
    // 一定没有活跃对象才能persist
    if (state.active_users)
        return error(std::errc::device_or_resource_busy);
    auto &object = state.object;
    _impl->pool->wait_copies();// 等待此缓存复制流中已提交的搬运完成

    const size_t width = _config.split_kv_heads
        ? _layers[state.layer].k_head_dim
        : _layers[state.layer].n_kv_heads * _layers[state.layer].k_head_dim;
    const size_t half = object.capacity_tokens * width * sizeof(float);
    auto disk_it = _impl->disk_slots.find(id);
    const bool already_on_disk = (disk_it != _impl->disk_slots.end());

    // 如果disk没有准备好
    if (!already_on_disk){
        // 如果对象当前在 Exclusive 模式下仅驻留 GPU，则先写回主机内存以便持久化等操作读取
        void *src_host = _impl->pool->ensure_host_backing(id);
        if (!src_host)
            return error(std::errc::no_message_available);

        auto &disk_pool = _impl->disk_pools[object.capacity_tokens];
        auto dest = disk_pool.take(_config.disk_directory, 2 * half);
        if (!dest)
            return std::unexpected(dest.error());
        std::memcpy(dest->address, src_host, 2 * half);
        // msync 同步内存与文件 MS_SYNC :等待回写完成后返回   madivse: MADV_DONTNEED 提示可以回收这些页；再次访问会重新缺页
        if (msync(dest->address, dest->length, MS_SYNC) || madvise(dest->address, dest->length, MADV_DONTNEED)){
            std::error_code e(errno, std::generic_category());
            disk_pool.release(*dest);
            return std::unexpected(e);
        }
        disk_it = _impl->disk_slots.emplace(id, *dest).first;
    }

    // 是否要保留cpu侧
    if (drop_cpu_copy){
        auto *v = static_cast<char *>(disk_it->second.address) + half;

        // 更新已登记对象的 K/V 源地址（例如写盘后改用文件映射地址）；返回被替换掉的旧 CPU 锁页指针（若原本在磁盘或仅在 GPU 则返回 nullptr）
        // 调用方先等待使用旧地址的复制完成，再切换地址并归还原空间
        void *old_host = _impl->pool->replace_backing(id, disk_it->second.address, v, true);
        // host侧有值，那么就释放
        if (old_host){
            if (_config.host_backend)
                _config.host_backend->free_pinned(old_host);
            else
                cudaFreeHost(old_host);
        }
        // 统一更新
        object.k_base = disk_it->second.address;
        object.v_base = v;
    }
    return {};
}


// 共享对象缓存在 Attention 选出对象后按需加载，acquire 阶段只做 L2 CPU 预算巡检（非超限时 O(1) 返回）
std::expected<void, std::error_code> CudaCacheKVStorage::prepare_object(const KVObjectAccessRequest &request){
    const auto st = _states.find(request.id);
    return enforce_cpu_budget(request.id, 0, st != _states.end() ? st->second.layer : 0);
}


// 显式驱逐对象占用的 GPU 槽位（Exclusive 唯一副本先写回 CPU，保留源登记）
std::expected<void, std::error_code> CudaCacheKVStorage::evict(StorageId id){
    auto st = _states.find(id);
    if (st == _states.end())
        return error(std::errc::invalid_argument);
    if (st->second.active_users)
        return error(std::errc::device_or_resource_busy);
    const std::size_t layer = st->second.layer;
    if (_impl->pool && !_impl->pool->evict(id))
        return error(std::errc::io_error);
    return enforce_cpu_budget(kInvalidStorageId, 0, layer);
}


// 消费预取策略建议，投机加载对象到 GPU 槽位（不删源副本、不刷访问次序）
std::expected<std::size_t, std::error_code> CudaCacheKVStorage::prefetch(const KVPrefetchContext &context){
    if (!_impl->pool || !_prefetch || _layers.empty())
        return 0;
    const int width = static_cast<int>(_config.split_kv_heads
        ? _layers.front().k_head_dim
        : _layers.front().n_kv_heads * _layers.front().k_head_dim);
    try {
        return _impl->pool->run_prefetch(context, width);
    } catch (...) {
        return error(std::errc::io_error);
    }
}

void CudaCacheKVStorage::destroy_object(StorageId id) noexcept{
    const auto &state = _states.at(id);
    void *live_host = _impl->pool->unregister(id);
    if (live_host) {
        if (_config.host_backend)
            _config.host_backend->free_pinned(live_host);
        else
            cudaFreeHost(live_host);
    }
    if (auto disk_it = _impl->disk_slots.find(id); disk_it != _impl->disk_slots.end()) {
        _impl->disk_pools.at(state.object.capacity_tokens).release(disk_it->second);
        _impl->disk_slots.erase(disk_it);
    }
    if (_states.size() == 1) {
        _impl->last_stats = stats();
        _impl->pool.reset();
        _impl->slot_tokens = 0;
        _impl->disk_pools.clear();
    }
}

CUDA_F32::ObjectCache *CudaCacheKVStorage::object_cache() const noexcept{
    return _impl->pool.get();
}

std::size_t CudaCacheKVStorage::objects_per_page(std::size_t layer) const noexcept{
    return (_config.split_kv_heads && layer < _layers.size()) ? _layers[layer].n_kv_heads : 1;
}

KVTransferStats CudaCacheKVStorage::stats() const noexcept{
    return _impl->pool ? _impl->pool->stats : _impl->last_stats;
}

#else
// 关闭 CUDA（纯 CPU 编译）

std::expected<void, std::error_code> CudaCacheKVStorage::init(std::span<const KVLayerSpec>, std::span<Backend *const>){
    return error(std::errc::not_supported);
}
std::expected<StorageId, std::error_code> CudaCacheKVStorage::alloc(std::size_t, std::size_t){
    return error(std::errc::not_supported);
}
std::expected<void, std::error_code> CudaCacheKVStorage::seal(StorageId id) {
    return KVStorage::seal(id);
}
std::expected<void, std::error_code> CudaCacheKVStorage::persist(StorageId) { 
    return {}; 
}
std::expected<void, std::error_code> CudaCacheKVStorage::persist_impl(StorageId, bool) {
    return {};
}
std::expected<void, std::error_code> CudaCacheKVStorage::enforce_cpu_budget(StorageId, std::size_t, std::size_t) {
    return {};
}
std::expected<void, std::error_code> CudaCacheKVStorage::prepare_object(const KVObjectAccessRequest &) {
    return {};
}
std::expected<void, std::error_code> CudaCacheKVStorage::evict(StorageId) { 
    return error(std::errc::not_supported); 
}
std::expected<std::size_t, std::error_code> CudaCacheKVStorage::prefetch(const KVPrefetchContext &) { 
    return 0; 
}
void CudaCacheKVStorage::destroy_object(StorageId) noexcept {}
CUDA_F32::ObjectCache *CudaCacheKVStorage::object_cache() const noexcept { 
    return nullptr; 
}
std::size_t CudaCacheKVStorage::objects_per_page(std::size_t) const noexcept {
    return 1;
}
KVTransferStats CudaCacheKVStorage::stats() const noexcept { 
    return {}; 
}

#endif
