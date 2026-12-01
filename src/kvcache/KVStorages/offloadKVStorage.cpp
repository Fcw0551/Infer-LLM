#include "../../../include/kvcache/KVStorages/offloadKVStorage.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_set>

namespace
{
    auto error(std::errc code) {
        return std::unexpected(std::make_error_code(code));
    }

    struct Layout
    {
        std::size_t k_token, v_token, k_bytes, v_bytes;
        std::size_t bytes() const { return k_bytes + v_bytes; }
        std::size_t token_bytes() const { return k_token + v_token; }
    };

    // 计算capacity 个 token 占用的大小
    std::expected<Layout, std::error_code> layout(const KVLayerSpec &spec, std::size_t capacity)
    {
        auto scalar = [](DataType type)
        {
            return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F64;
        };
        if (!scalar(spec.k_type) || !scalar(spec.v_type))
            return error(std::errc::not_supported);
        const auto limit = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
        auto size = [&](std::size_t dim, DataType type) -> std::expected<std::size_t, std::error_code> 
        {
            const auto element = dataType_size(type);
            if (!capacity || !dim || !spec.n_kv_heads || !element)
                return error(std::errc::invalid_argument);
            if (dim > limit / element || spec.n_kv_heads > limit / (dim * element))
                return error(std::errc::value_too_large);
            return dim * element * spec.n_kv_heads;
        };
        auto k = size(spec.k_head_dim, spec.k_type);
        auto v = size(spec.v_head_dim, spec.v_type);
        if (!k)
            return std::unexpected(k.error());
        if (!v)
            return std::unexpected(v.error());
        if (*k > limit - *v || capacity > limit / (*k + *v))
            return error(std::errc::value_too_large);
        return Layout{*k, *v, *k * capacity, *v * capacity};
    }

    Tensor byte_view(void *data, std::size_t bytes, Backend &backend)
    {
        Tensor view("kv_transfer", GGML_TYPE_I8, {static_cast<std::int64_t>(bytes)});
        view.data = data;
        view.backend = &backend;
        view.device = backend.device_type();
        view.offset = 0;
        return view;
    }
}

OffloadKVStorage::OffloadKVStorage(
    OffloadKVStorageConfig config,
    std::unique_ptr<KVEvictionPolicy> eviction,
    std::unique_ptr<KVPrefetchPolicy> prefetch)
    : _config(std::move(config))
    , _eviction(std::move(eviction))
    , _prefetch(std::move(prefetch))
{}

OffloadKVStorage::~OffloadKVStorage()
{
    while (!_states.empty()) {
        auto it = _states.begin();
        assert(!it->second.active_users && "release KV accesses before destroying storage");
        destroy_object(it->first);
        _states.erase(it);
    }
}

std::expected<void, std::error_code> OffloadKVStorage::init(std::span<const KVLayerSpec> layers, std::span<Backend *const> backends){
    if (!_states.empty())
        return error(std::errc::device_or_resource_busy);
    if (!_eviction || !_prefetch)
        return error(std::errc::invalid_argument);
    if (layers.size() != backends.size() || !_config.host_backend || !_config.host_backend->is_host())
        return error(std::errc::invalid_argument);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (!backends[i])
            return error(std::errc::invalid_argument);
        if (auto sizes = layout(layers[i], 1); !sizes)
            return std::unexpected(sizes.error());
    }
    for (std::size_t i = 0; i < _config.device_budgets.size(); ++i) {
        const auto &b = _config.device_budgets[i];
        if (!b.backend || b.backend->is_host() || b.prefetch_bytes > b.resident_bytes)
            return error(std::errc::invalid_argument);
        // 不能重复的占用预算，一个backend只能计算一次
        for (std::size_t j = 0; j < i; ++j)
            if (_config.device_budgets[j].backend == b.backend)
                return error(std::errc::invalid_argument);
    }
    for (auto *backend : backends) {
        if (!backend->is_host() && std::none_of(_config.device_budgets.begin(), _config.device_budgets.end(),
                                                [&](const auto &b) { return b.backend == backend; }))
            return error(std::errc::invalid_argument);
    }
    _layers.assign(layers.begin(), layers.end());
    _backend_layer.assign(backends.begin(), backends.end());
    return {};
}

std::expected<StorageId, std::error_code> OffloadKVStorage::alloc(std::size_t layer, std::size_t capacity){
    if (layer >= _layers.size())
        return error(std::errc::invalid_argument);
    switch (_config.first_alloc) {
    case KVFristAllocPlacement::CPU:
        return alloc_cpu(layer, capacity);
    case KVFristAllocPlacement::LayerBackend:
        return alloc_layerBackend(layer, capacity);
    }
    return error(std::errc::invalid_argument);
}


std::expected<StorageId, std::error_code> OffloadKVStorage::alloc_cpu(std::size_t layer, std::size_t capacity){
    Backend *backend = _backend_layer[layer]->is_host() ? _backend_layer[layer] : _config.host_backend;
    return alloc_on(layer, capacity, *backend);
}

std::expected<StorageId, std::error_code> OffloadKVStorage::alloc_layerBackend(std::size_t layer, std::size_t capacity){
    return alloc_on(layer, capacity, *_backend_layer[layer]);
}

std::expected<StorageId, std::error_code> OffloadKVStorage::alloc_on(std::size_t layer, std::size_t capacity, Backend &backend){
    if (_next_storage_id == kInvalidStorageId)
        return error(std::errc::value_too_large);
    // 计算需要多大
    auto sizes = layout(_layers[layer], capacity);
    if (!sizes)
        return std::unexpected(sizes.error());
    // 如果是非host，先去腾空间，然后再往下
    if (!backend.is_host()){
        if (auto room = make_room(backend, sizes->bytes(), kInvalidStorageId); !room)
            return std::unexpected(room.error());
    }
    // 开始分配空间，这里肯定有空间
    auto pointer = backend.alloc(BufferKind::KVCACHE, sizes->bytes());
    if (!pointer)
        return std::unexpected(pointer.error());
    if (!*pointer)
        return error(std::errc::not_enough_memory);

    // --------------------- 把分配的内存记录信息 ----------------------
    // 取一个合法的id
    const auto id = _next_storage_id++;
    
    // TODO：这里暂时分配的是 kkkkkk …… | vvvvvvv……
    KVMemoryCopy copy{&backend, *pointer, *pointer,static_cast<std::byte *>(*pointer) + sizes->k_bytes, sizes->bytes(), 0};

    OffloadObjectState extra;
    extra.admission_order = ++_admission_clock;
    // 把 copy 放到对应的位置
    (backend.is_host() ? extra.cpu : extra.gpu) = copy;
    try
    {
        _states.emplace(id, StorageState{.object = {id, &backend, capacity, copy.k_base, copy.v_base}, .layer = layer});
        _offload_states.emplace(id, std::move(extra));
    }
    catch (...)
    {
        _states.erase(id);
        _offload_states.erase(id);
        backend.free(BufferKind::KVCACHE, *pointer);
        throw;
    }
    return id;
}


// 搬运入口：speculative=true 时为投机预取（不更新访问次序、不按 Exclusive 删源）
std::expected<void, std::error_code> OffloadKVStorage::prepare_object(const KVObjectAccessRequest &request){
    return prepare_object_impl(request, false);
}

std::expected<void, std::error_code> OffloadKVStorage::prepare_object_impl(const KVObjectAccessRequest &request, bool speculative){
    // 找到状态信息
    auto it = _states.find(request.id);
    auto extra = _offload_states.find(request.id);
    if (it == _states.end() || extra == _offload_states.end() || request.layer >= _layers.size() ||
        it->second.layer != request.layer || it->second.pending_free)
        return error(std::errc::invalid_argument);
    // state
    auto &state = it->second;
    // active_users==0 的时候才会要求prepare
    if (state.active_users)
        return error(std::errc::device_or_resource_busy);
    
    const auto capacity = state.object.capacity_tokens;
    if (request.history_tokens > capacity || request.writable.begin > capacity || 
        request.writable.count > capacity - request.writable.begin ||
        (!request.writable.empty() && request.writable.begin != request.history_tokens))
        return error(std::errc::invalid_argument);
    auto sizes = layout(_layers[request.layer], capacity);
    if (!sizes)
        return std::unexpected(sizes.error());
    // 找到目标的backend
    Backend *target = _backend_layer[request.layer];
    if (!target)
        return error(std::errc::invalid_argument);
    auto &copies = extra->second;
    auto &destination = target->is_host() ? copies.cpu : copies.gpu;    // 目标设备是cpu还是gpu，如果副本存在则有值，不存在则没有值

    auto valid_memory = [&](const KVMemoryCopy &copy)
    {
        return copy.backend && copy.allocation_base && copy.k_base && copy.v_base &&
               copy.allocated_bytes >= sizes->bytes() && copy.valid_tokens <= capacity;
    };
    // 如果这个destination存在，就去检查这块内存副本，理应不能是坏的
    if (destination && (!valid_memory(*destination) || destination->backend != target))
        return error(std::errc::invalid_argument);

    auto finish_promote = [&]()
    {
        state.object.backend = target;
        state.object.k_base = destination->k_base;
        state.object.v_base = destination->v_base;
        // 如果不是投机预取的
        if (!speculative)
        {
            copies.last_access_order = ++_access_clock;     // 增加它的一个最后访问序号
            // Exclusive 模式（且非投机预取）：晋升到 GPU 且不落后于 CPU 时，释放 CPU 源副本
            if (_config.inclusion_mode == KVInclusionMode::Exclusive &&
                !target->is_host() && copies.cpu && copies.gpu &&
                copies.gpu->valid_tokens >= copies.cpu->valid_tokens)
            {
                copies.cpu->backend->free(BufferKind::KVCACHE, copies.cpu->allocation_base);
                copies.cpu.reset();
            }
        }
    };
    // 如果destination存在，看一下它的合法token是否大于需求的，如果大，那就直接取就行
    if (destination && destination->valid_tokens >= request.history_tokens) {
        finish_promote();
        return {};
    }

    // 目标设备上还没分配副本（!destination），或者目标设备上虽有副本但数据落后了
    const KVMemoryCopy *source = nullptr;       // 寻找内存源
    const KVDiskCopy *disk = nullptr;
    if (request.history_tokens) {
        for (const auto *candidate : {&copies.cpu, &copies.gpu}) {
            // 跳过目标自己和空副本
            if (candidate == &destination || !*candidate)
                continue;
            // 校验源副本的指针和字节数元信息没损坏
            if (!valid_memory(**candidate))
                return error(std::errc::invalid_argument);
            // 够新就选中它作为 source
            if ((*candidate)->valid_tokens >= request.history_tokens) {
                source = &**candidate;
                break;
            }
        }
        // 内存源没有，降级寻找disk有没有
        if (!source && copies.disk && copies.disk->valid_tokens >= request.history_tokens) {
            disk = &*copies.disk;
            const auto limit = static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max());
            if (disk->valid_tokens > capacity || disk->file_path.empty() ||
                disk->k_capacity_bytes < request.history_tokens * sizes->k_token ||
                disk->v_capacity_bytes < request.history_tokens * sizes->v_token ||
                disk->k_offset_bytes > limit || disk->v_offset_bytes > limit ||
                request.history_tokens * sizes->k_token > limit - disk->k_offset_bytes ||
                request.history_tokens * sizes->v_token > limit - disk->v_offset_bytes)
                return error(std::errc::invalid_argument);
        }
        // 内存和磁盘都找不到 → 报错
        if (!source && !disk)
            return error(std::errc::no_message_available);
    }

    // 准备目标内存work
    KVMemoryCopy work;
    bool newly_allocated = !destination;
    if (destination) {
        work = *destination;    //如果目标设备已有旧副本（只是落后了），那么直接复用
    } 
    else {
        // /如果目标设备没有旧副本
        
        // 如果目标是非host的，那就需要先准备空间
        if (!target->is_host()) {
            if (auto room = make_room(*target, sizes->bytes(), request.id); !room)
                return std::unexpected(room.error());
        }
        auto pointer = target->alloc(BufferKind::KVCACHE, sizes->bytes());
        if (!pointer)
            return std::unexpected(pointer.error());
        if (!*pointer)
            return error(std::errc::not_enough_memory);
        work = {target, *pointer, *pointer, static_cast<std::byte *>(*pointer) + sizes->k_bytes, sizes->bytes(), 0};
    }

    auto cleanup = [&]() {
        if (newly_allocated)
            target->free(BufferKind::KVCACHE, work.allocation_base);
    };

    // 增量搬运 [begin, history_tokens)
    try {
        const auto begin = work.valid_tokens;
        const auto count = request.history_tokens - begin;
        std::ifstream file;
        // 如果数据源是磁盘
        if (disk && count) {
            file.open(disk->file_path, std::ios::binary);
            if (!file) {
                cleanup();
                return error(std::errc::io_error);
            }
        }
        // 创建一个有界的暂存区
        std::vector<std::byte> staging;
        if (disk && count)
            staging.resize(std::min<std::size_t>(1024 * 1024, count * std::max(sizes->k_token, sizes->v_token)));
        
        
        // 负责单份 K 或 V 的搬运  
        auto transfer = [&](bool is_k) -> std::expected<void, std::error_code> {
            if (!count)
                return {};
            const auto token_bytes = is_k ? sizes->k_token : sizes->v_token;    // 传输多少个token
            const auto offset = begin * token_bytes;                            // 传输的起始位置
            const auto bytes = count * token_bytes;                             // 传输的字节数
            void *dest_base = is_k ? work.k_base : work.v_base;
            auto dest_view = byte_view(dest_base, is_k ? sizes->k_bytes : sizes->v_bytes, *target);
            auto *dest = static_cast<std::byte *>(dest_base) + offset;
            // 是不是内存源
            if (source) {
                void *src_base = is_k ? source->k_base : source->v_base;
                const auto *src = static_cast<const std::byte *>(src_base) + offset;
               
                if (source->backend->is_host()) {
                     // cpu -> cpu 直接memcpy
                    if (target->is_host()) {
                        std::memcpy(dest, src, bytes);
                        return {};
                    }
                    // cpu -> gpu （h2d）
                    return target->copy_tensor_set(&dest_view, src, offset, bytes);
                }
                if (!target->is_host())
                    return error(std::errc::not_supported);
                
                // gpu -> cpu （d2h）
                auto src_view = byte_view(src_base, is_k ? sizes->k_bytes : sizes->v_bytes, *source->backend);
                return source->backend->copy_tensor_get(&src_view, dest, offset, bytes);
            }
            // 如果是磁盘源
            // seekg 定位到对应 K/V 的文件偏移 + offset，按 staging 大小循环 file.read() 读一块、往目标拷一块
            file.seekg(static_cast<std::streamoff>((is_k ? disk->k_offset_bytes : disk->v_offset_bytes) + offset));
            if (!file)
                return error(std::errc::io_error);
            for (std::size_t done = 0; done < bytes;) {
                const auto chunk = std::min(staging.size(), bytes - done);
                file.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(chunk));
                if (!file || file.gcount() != static_cast<std::streamsize>(chunk))
                    return error(std::errc::io_error);
                if (target->is_host()) {
                    std::memcpy(dest + done, staging.data(), chunk);
                } else {
                    if (auto copied = target->copy_tensor_set(&dest_view, staging.data(), offset + done, chunk); !copied)
                        return copied;
                }
                done += chunk;
            }
            return {};
        };

        if (auto k = transfer(true); !k) {
            cleanup();
            return k;
        }
        if (auto v = transfer(false); !v) {
            cleanup();
            return v;
        }
        work.valid_tokens = request.history_tokens;
        destination = work;
        if (newly_allocated)
            copies.admission_order = ++_admission_clock;
        finish_promote();
        return {};
    } catch (...) {
        cleanup();
        throw;
    }
}

// 负责把 GPU 上比 CPU 更新的那一段 KV 数据写回（D2H）到 CPU
std::expected<void, std::error_code> OffloadKVStorage::writeback(StorageId id){
    auto st = _states.find(id);
    auto ex = _offload_states.find(id);
    if (st == _states.end() || ex == _offload_states.end())
        return error(std::errc::invalid_argument);
    auto &copies = ex->second;
    // 足够新了，直接return即可
    if (!copies.gpu || copies.gpu->valid_tokens == 0)
        return {};
    if (copies.cpu && copies.cpu->valid_tokens >= copies.gpu->valid_tokens)
        return {};

    // 先创建大小
    const auto capacity = st->second.object.capacity_tokens;
    auto sizes = layout(_layers[st->second.layer], capacity);
    if (!sizes)
        return std::unexpected(sizes.error());

    KVMemoryCopy host_work;
    bool newly_allocated = !copies.cpu;
    if (copies.cpu) {
        host_work = *copies.cpu;
    } 
    else {
        if (!_config.host_backend)
            return error(std::errc::invalid_argument);
        auto ptr = _config.host_backend->alloc(BufferKind::KVCACHE, sizes->bytes());
        if (!ptr)
            return std::unexpected(ptr.error());
        if (!*ptr)
            return error(std::errc::not_enough_memory);
        host_work = {_config.host_backend, *ptr, *ptr,static_cast<std::byte *>(*ptr) + sizes->k_bytes, sizes->bytes(), 0};
    }

    const auto begin = host_work.valid_tokens;
    const auto count = copies.gpu->valid_tokens - begin;
    auto copy_half = [&](bool is_k) -> std::expected<void, std::error_code> {
        const auto token_bytes = is_k ? sizes->k_token : sizes->v_token;
        const auto offset = begin * token_bytes;
        const auto bytes = count * token_bytes;
        void *src_base = is_k ? copies.gpu->k_base : copies.gpu->v_base;
        void *dst_base = is_k ? host_work.k_base : host_work.v_base;
        auto src_view = byte_view(src_base, is_k ? sizes->k_bytes : sizes->v_bytes, *copies.gpu->backend);
        return copies.gpu->backend->copy_tensor_get(&src_view, static_cast<std::byte *>(dst_base) + offset, offset, bytes);
    };

    if (auto k = copy_half(true); !k) {
        if (newly_allocated)
            _config.host_backend->free(BufferKind::KVCACHE, host_work.allocation_base);
        return k;
    }
    if (auto v = copy_half(false); !v) {
        if (newly_allocated)
            _config.host_backend->free(BufferKind::KVCACHE, host_work.allocation_base);
        return v;
    }
    host_work.valid_tokens = copies.gpu->valid_tokens;
    copies.cpu = host_work;
    return {};
}


// 显式驱逐 GPU 副本（有下层备份直接丢弃，唯一副本先写回 CPU 再释放）
std::expected<void, std::error_code> OffloadKVStorage::evict(StorageId id){
    auto st = _states.find(id);
    auto ex = _offload_states.find(id);
    if (st == _states.end() || ex == _offload_states.end())
        return error(std::errc::invalid_argument);
    // 之前make_room都是一个没有活跃使用者的，当然这里肯定也要校验，因为这个evict是public接口，外层也要调用的
    if (st->second.active_users)
        return error(std::errc::device_or_resource_busy);
    auto &copies = ex->second;
    // 如果gpu没有，直接返回即可
    if (!copies.gpu)
        return {};

    // 统一防丢铁律：有其他层覆盖 valid_tokens 直接释放，否则先写回 CPU 再释放
    const bool has_backup = copies.gpu->valid_tokens == 0 ||
        (copies.cpu && copies.cpu->valid_tokens >= copies.gpu->valid_tokens) ||
        (copies.disk && copies.disk->valid_tokens >= copies.gpu->valid_tokens);
    if (!has_backup)
    {
        if (auto wb = writeback(id); !wb)
            return wb;
    }

    Backend *gpu_backend = copies.gpu->backend;
    gpu_backend->free(BufferKind::KVCACHE, copies.gpu->allocation_base);
    copies.gpu.reset();
    if (st->second.object.backend == gpu_backend)
    {
        st->second.object.backend = nullptr;
        st->second.object.k_base = nullptr;
        st->second.object.v_base = nullptr;
    }
    return {};
}

std::expected<std::size_t, std::error_code> OffloadKVStorage::prefetch(const KVPrefetchContext &context)
{
    if (!_prefetch)
        return 0;
    auto plan = _prefetch->plan(context);
    std::size_t completed = 0;
    std::unordered_set<StorageId> seen;
    for (const auto &req : plan) {
        if (!seen.insert(req.id).second)
            continue;
        auto st = _states.find(req.id);
        auto ex = _offload_states.find(req.id);
        if (st == _states.end() || ex == _offload_states.end() || st->second.active_users || st->second.pending_free)
            continue;
        Backend *target = _backend_layer[st->second.layer];
        if (!target || target->is_host())
            continue;
        if (ex->second.gpu && ex->second.gpu->valid_tokens >= req.history_tokens)
            continue;
        auto budget = std::find_if(_config.device_budgets.begin(), _config.device_budgets.end(),
                                   [&](const auto &b) { return b.backend == target; });
        if (budget == _config.device_budgets.end() || budget->prefetch_bytes == 0)
            continue;
        auto sizes = layout(_layers[st->second.layer], st->second.object.capacity_tokens);
        if (!sizes)
            continue;
        std::size_t used = 0;
        for (const auto &[oid, ocopy] : _offload_states) {
            if (ocopy.gpu && ocopy.gpu->backend == target)
                used += ocopy.gpu->allocated_bytes;
        }
        const std::size_t needed = ex->second.gpu ? 0 : sizes->bytes();
        // 投机预取不触发驱逐，预算不足直接跳过
        if (needed > budget->resident_bytes - used || needed > budget->prefetch_bytes)
            continue;
        auto loaded = prepare_object_impl({req.id, st->second.layer, req.history_tokens, {}}, true);
        if (!loaded)
            return std::unexpected(loaded.error());
        ++completed;
    }
    return completed;
}


// 负责在往 GPU（或其它非 CPU 设备）新分配 required 字节前，检查预算够不够；不够就按驱逐策略循环“腾地方”，直到腾够为止
std::expected<void, std::error_code> OffloadKVStorage::make_room(Backend &backend, std::size_t required, StorageId protected_id){
    // 先找到该设备
    auto budget = std::find_if(_config.device_budgets.begin(), _config.device_budgets.end(),
                               [&](const auto &b)
                               { return b.backend == &backend; });
    if (budget == _config.device_budgets.end())
        return error(std::errc::invalid_argument);
    // 如果超过该设备允许驻留的总上限，直接error
    if (required > budget->resident_bytes)
        return error(std::errc::not_enough_memory);

    // 1. 单次扫描统计当前设备已用字节数，并收集可安全驱逐的候选对象
    std::size_t used = 0;
    std::vector<KVEvictionCandidate> candidates;
    for (const auto &[id, copies] : _offload_states){
        if (!copies.gpu || copies.gpu->backend != &backend)
            continue;
        if (copies.gpu->allocated_bytes > budget->resident_bytes - used)
            return error(std::errc::not_enough_memory);
        used += copies.gpu->allocated_bytes;

        auto st = _states.find(id);
        //不是本次受保护的 protected_id、且 active_users == 0、未标记 pending_free
        if (id == protected_id || st == _states.end() || st->second.active_users != 0 || st->second.pending_free)
            continue;

        std::size_t wb_bytes = 0;
        const std::size_t backed = std::max(copies.cpu ? copies.cpu->valid_tokens : 0,
                                            copies.disk ? copies.disk->valid_tokens : 0);
        if (copies.gpu->valid_tokens > backed)
        {
            if (auto sizes = layout(_layers[st->second.layer], st->second.object.capacity_tokens))
                wb_bytes = (copies.gpu->valid_tokens - backed) * sizes->token_bytes();
        }
        candidates.push_back(KVEvictionCandidate{
            .id = id,
            .resident_bytes = copies.gpu->allocated_bytes,
            .writeback_bytes = wb_bytes,
            .last_access_order = copies.last_access_order,
            .admission_order = copies.admission_order,
            .layer = st->second.layer,
        });
    }

    const std::size_t current_layer =
        (protected_id != kInvalidStorageId && _states.contains(protected_id)) ? _states.at(protected_id).layer : 0;
    const KVEvictionContext evict_ctx{.current_layer = current_layer, .total_layers = _layers.size()};

    // 2. 空间不够时逐个按策略驱逐，每次减少 used 后立即复查是否够用
    while (required > budget->resident_bytes - used)
    {
        if (!_eviction || candidates.empty())
            return error(std::errc::not_enough_memory);
        // 从候选者当中挑选一个应该被驱逐掉的
        auto victim = _eviction->select_victim(candidates, evict_ctx);
        if (!victim)
            return error(std::errc::not_enough_memory);
        auto cit = std::find_if(candidates.begin(), candidates.end(),
                                [&](const auto &c) { return c.id == *victim; });
        if (cit == candidates.end())
            return error(std::errc::invalid_argument);
        // 开始驱逐
        if (auto evicted = evict(*victim); !evicted)
            return std::unexpected(evicted.error());
        used -= cit->resident_bytes;
        *cit = candidates.back();
        candidates.pop_back();
    }
    return {};
}

void OffloadKVStorage::destroy_object(StorageId id) noexcept{
    auto it = _offload_states.find(id);
    if (it == _offload_states.end())
        return;
    for (auto *copy : {&it->second.cpu, &it->second.gpu}) {
        if (*copy)
            (*copy)->backend->free(BufferKind::KVCACHE, (*copy)->allocation_base);
    }
    // TODO：暂时没有实现一个磁盘的区域分配器/写出器等
    _offload_states.erase(it);
}
