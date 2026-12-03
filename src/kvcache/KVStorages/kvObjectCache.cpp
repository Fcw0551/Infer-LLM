#ifdef INFERLLM_WITH_CUDA
// 跨层共享 GPU 对象缓存实现（与 include/kvcache/KVStorages/kvObjectCache.hpp 一一对应）
#include "../../../include/kvcache/KVStorages/kvObjectCache.hpp"
#include <limits>

namespace CUDA_F32
{
    // 统一更新 objects 中的 Backing 并精确维护 host_bytes（避免 CPU 字节统计漂移）
    void ObjectCache::set_backing(Backing &dst, Backing next) noexcept{
        const bool was_host = dst.k != nullptr && !dst.is_disk;
        const bool is_host = next.k != nullptr && !next.is_disk;
        if (was_host && !is_host)
            host_bytes -= slot_bytes();
        else if (!was_host && is_host)
            host_bytes += slot_bytes();
        dst = next;
    }

    // ---------------- 1. 建池与销毁（首次 alloc 建池 → 析构释放） ----------------

    // 创建缓存对象并一次性切分 GPU 槽位大数组与异步复制流
    std::unique_ptr<ObjectCache> ObjectCache::create(size_t bytes, size_t slot_elements, MemoryAllocator device_alloc, MemoryAllocator host_alloc,
                                                     KVInclusionMode inclusion, const KVEvictionPolicy *eviction,
                                                     KVPrefetchPolicy *prefetch, std::size_t total_layers){
        std::unique_ptr<ObjectCache> pool(new ObjectCache{
            .byte_limit = bytes,                // 能够用多少上限字节
            .allocator = device_alloc,
            .host_allocator = host_alloc,
            .inclusion = inclusion,
            .eviction = eviction,
            .prefetch = prefetch,
            .total_layers = total_layers,
        });
        try
        {
            pool->init_slots(slot_elements);
            return pool;
        }
        catch (...)
        {
            return nullptr;
        }
    }

    // 按总字节上限与单槽元素数 elements 一次性初始化 GPU 槽位大数组与异步复制流（仅建池时调用一次）
    void ObjectCache::init_slots(size_t elements){
        if (!elements || elements > std::numeric_limits<size_t>::max() / (2 * sizeof(float)))
            throw cudaErrorInvalidValue;
        const size_t count = byte_limit / (2 * sizeof(float) * elements);   // 计算可以开多少个槽位 TODO：直接用float了
        if (!count)
            throw cudaErrorMemoryAllocation;
        // 创建独立异步复制流，不会与默认流同步
        checked(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
        // 一次性申请单块 GPU 连续槽位大数组（每槽内部 [K | V] 紧挨，满页可单次 512 KiB H2D/D2H 搬运）
        const size_t total_bytes = count * 2 * elements * sizeof(float);
        if (allocator.alloc){
            kv_ptr = static_cast<float *>(allocator.alloc(allocator.ctx, total_bytes));
            if (!kv_ptr){
                release_kv_buffers();
                throw cudaErrorMemoryAllocation;
            }
        }
        else{
            // TODO，是否有多设备的隐患呢？没有指定device id
            checked(cudaMalloc(reinterpret_cast<void **>(&kv_ptr), total_bytes));
        }
        slots.assign(count, {});    // 初始化槽位
        free_slots.clear();
        free_slots.reserve(count);
        for (size_t i = count; i > 0; --i)
            free_slots.push_back(static_cast<int>(i - 1));
        global_unhit.clear();
        global_hit.clear();
        layer_unhit.assign(total_layers, {});
        layer_hit.assign(total_layers, {});
        resident.reserve(count * 2 + 16);
        slot_elements = elements;   // 初始化一个槽的单份 K（或 V）元素个数
    }

    // 释放 GPU 连续槽位大数组（走注入的 CUDABackend::free(KVCACHE)）
    void ObjectCache::release_kv_buffers() noexcept{
        if (kv_ptr){
            if (allocator.free)
                allocator.free(allocator.ctx, kv_ptr);
            else
                cudaFree(kv_ptr);
            kv_ptr = nullptr;
        }
    }

    ObjectCache::~ObjectCache()
    {
        if (copy_stream)
        {
            cudaStreamSynchronize(copy_stream);
            cudaStreamDestroy(copy_stream);
        }
        release_kv_buffers();
    }

    // ---------------- 2. 对象登记 / 首次 GPU 开槽及其子函数（register_gpu_object → select_eviction_slot → writeback_slot → alloc/free_host_buf） ----------------

    void ObjectCache::track_slot_insert(int index, bool is_hit){
        auto &slot = slots[index];
        auto &glist = is_hit ? global_hit : global_unhit;
        glist.push_back(index);
        slot.global_it = std::prev(glist.end());
        if (slot.layer < layer_hit.size()) {
            auto &llist = is_hit ? layer_hit[slot.layer] : layer_unhit[slot.layer];
            llist.push_back(index);
            slot.layer_it = std::prev(llist.end());
        }
        slot.in_hit_list = is_hit;
        slot.in_evict_lists = true;
    }

    void ObjectCache::track_slot_touch(int index) noexcept{
        auto &slot = slots[index];
        if (!slot.in_evict_lists)
            return;
        if (slot.in_hit_list) {
            global_hit.splice(global_hit.end(), global_hit, slot.global_it);
            if (slot.layer < layer_hit.size())
                layer_hit[slot.layer].splice(layer_hit[slot.layer].end(), layer_hit[slot.layer], slot.layer_it);
        } else {
            global_hit.splice(global_hit.end(), global_unhit, slot.global_it);
            if (slot.layer < layer_hit.size())
                layer_hit[slot.layer].splice(layer_hit[slot.layer].end(), layer_unhit[slot.layer], slot.layer_it);
            slot.in_hit_list = true;
        }
    }

    void ObjectCache::track_slot_remove(int index) noexcept{
        auto &slot = slots[index];
        if (!slot.in_evict_lists)
            return;
        (slot.in_hit_list ? global_hit : global_unhit).erase(slot.global_it);
        if (slot.layer < layer_hit.size())
            (slot.in_hit_list ? layer_hit[slot.layer] : layer_unhit[slot.layer]).erase(slot.layer_it);
        slot.in_evict_lists = false;
    }

    // 【首次】 直接在 GPU 槽位开辟对象（供 first_alloc=LayerBackend 调用，不预先申请 CPU 锁页内存）
    bool ObjectCache::register_gpu_object(Id id, void **out_k, void **out_v, std::size_t layer) noexcept{
        try{
            if (slots.empty() || !slot_elements)
                return false;
            int index = -1;
            // O(1) 从空槽栈弹出空槽位
            if (!free_slots.empty()){
                index = free_slots.back();
                free_slots.pop_back();
            }
            // 如果 i<0 说明没找到空槽
            if (index < 0){
                // 按照驱逐策略把一个槽踢出去
                static const std::unordered_set<Id> empty_pinned;
                index = select_eviction_slot(empty_pinned, layer);
            }
            // 如果还是小于0，还是没有空位置能够让出来，交给上层处理
            if (index < 0)
                return false;

            // 槽位
            if (slots[index].id){
                // 如果只有gpu常驻，那就写回cpu
                if (slots[index].exclusive_owner)
                    writeback_slot(index);
                track_slot_remove(index);
                resident.erase(slots[index].id);
            }
            // 更新信息即可
            const auto now = ++clock;
            const auto adm = ++admit_clock;
            objects.emplace(id, Backing{nullptr, nullptr, false, now, adm, layer});
            slots[index] = Slot{.id = id, .layer = layer, .valid = 0, .valid_k = 0, .valid_v = 0, .touched = now, .admitted = adm, .exclusive_owner = true}; // 首次所以为true
            resident.emplace(id, index);
            track_slot_insert(index, /*is_hit=*/true);
            *out_k = slot_keys(index);
            *out_v = slot_values(index);
            return true;
        }
        catch (...){
            return false;
        }
    }

    // 只把 CPU 地址登记到 objects 表
    void ObjectCache::register_host_object(Id id, void *k, void *v, std::size_t layer){
        const auto now = ++clock;
        const auto adm = ++admit_clock;
        auto it = objects.emplace(id, Backing{}).first;
        set_backing(it->second, Backing{static_cast<float *>(k), static_cast<float *>(v), false, now, adm, layer});
    }

    // 槽位满时构造非 pinned 候选快照，委托注入的 KVEvictionPolicy 选择淘汰槽位
    // 对内置 LayerDistKVEvictionPolicy 与 LRUKVEvictionPolicy 使用等价的 O(1) 分桶链表快路径（支撑 64 KiB 竖切 7,168+ 槽位）
    int ObjectCache::select_eviction_slot(const std::unordered_set<Id> &pinned, std::size_t current_layer) const{
        auto first_unpinned = [&](const std::list<int> &lst) -> int {
            for (int idx : lst)
                if (!pinned.contains(slots[idx].id))
                    return idx;
            return -1;
        };

        // 快路径 1：Layer-Dist 循环层距驱逐（与 LayerDistKVEvictionPolicy::select_victim 严格等价）
        if (total_layers > 0 && eviction && dynamic_cast<const LayerDistKVEvictionPolicy *>(eviction)){
            const std::size_t cur = current_layer % total_layers;
            for (std::size_t step = 0; step < total_layers; ++step){
                const std::size_t cl = (cur + total_layers - step) % total_layers;
                if (!layer_unhit[cl].empty()){
                    if (int idx = first_unpinned(layer_unhit[cl]); idx >= 0)
                        return idx;
                }
                if (!layer_hit[cl].empty()){
                    if (int idx = first_unpinned(layer_hit[cl]); idx >= 0)
                        return idx;
                }
            }
            return -1;
        }

        // 快路径 2：LRU 驱逐（与 LRUKVEvictionPolicy::select_victim 严格等价）
        if (!eviction || dynamic_cast<const LRUKVEvictionPolicy *>(eviction)){
            if (int idx = first_unpinned(global_unhit); idx >= 0)
                return idx;
            return first_unpinned(global_hit);
        }

        // 通用兜底路径：支持任意自定义 KVEvictionPolicy 子类
        std::vector<KVEvictionCandidate> candidates;
        candidates.reserve(slots.size());
        const std::size_t slot_bytes = 2 * sizeof(float) * slot_elements; //计算单槽总字节数（包含kv）

        // 挑选候选者
        for (const auto &slot : slots){
            // 不是空槽，且没有被pinned
            if (slot.id && !pinned.contains(slot.id)){
                candidates.push_back(KVEvictionCandidate{
                    .id = slot.id,
                    .resident_bytes = slot_bytes,
                    .writeback_bytes = slot.exclusive_owner ? slot_bytes : 0, // 唯一副本需写回，有备份则为 0
                    .last_access_order = slot.touched,
                    .admission_order = slot.admitted,
                    .layer = slot.layer,
                });
            }
        }
        // 把候选者与当前层上下文传入驱逐策略，挑选出来一个
        const KVEvictionContext ctx{.current_layer = current_layer, .total_layers = total_layers};
        if (auto victim = eviction->select_victim(candidates, ctx)){
            auto it = resident.find(*victim);
            if (it != resident.end())
                return it->second;  // 返回槽位下标
        }
        return -1;
    }

    // 将仅驻留 GPU 的 exclusive_owner 槽位写回 CPU 锁页内存（驱逐或 persist 落盘前调用）
    void ObjectCache::writeback_slot(int index){
        // 先找到对应的槽位
        auto &slot = slots[index];
        // 检查是否要写回，exclusive_owner=true的时候只有gpu才有
        if (!slot.id || !slot.exclusive_owner)
            return;
        // 找到当前是否有后备地址
        auto &source = objects.at(slot.id);
        const size_t half_bytes = slot_elements * sizeof(float);
        // 申请 cpu 锁页内存 此时是一份完整64token kkkk……vvvv……
        void *buf = alloc_host_buf(2 * half_bytes);
        auto *k = static_cast<float *>(buf);
        auto *v = k + slot_elements;

        // 仅当槽位内已有写入数据时才做 D2H 拷贝；单槽 [K | V] 连续排布，一次整槽写回
        if (slot.valid_k > 0 || slot.valid_v > 0 || slot.valid > 0){
            checked(cudaMemcpyAsync(k, slot_keys(index), 2 * half_bytes, cudaMemcpyDeviceToHost, copy_stream));
            checked(cudaStreamSynchronize(copy_stream));
        }
        set_backing(source, Backing{k, v, false, slot.touched, ++admit_clock, source.layer});
        slot.exclusive_owner = false;
    }

    // 通过注入的 CPUBackend::alloc_pinned 申请页锁定主机内存
    void *ObjectCache::alloc_host_buf(size_t bytes){
        if (host_allocator.alloc)
        {
            void *p = host_allocator.alloc(host_allocator.ctx, bytes);
            if (!p)
                throw cudaErrorMemoryAllocation;
            return p;
        }
        void *p = nullptr;
        checked(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
        return p;
    }

    void ObjectCache::free_host_buf(void *p) noexcept{
        if (!p)
            return;
        if (host_allocator.free)
            host_allocator.free(host_allocator.ctx, p);
        else
            cudaFreeHost(p);
    }

    // ---------------- 3. 运行期按需加载与投机预取（load → run_prefetch） ----------------

    // 将指定 StorageId 的前 tokens 个 token 加载进 GPU 槽位（pinned 集合内对象本次禁止驱逐）
    // speculative=false 表示真实按需加载；true 表示后台投机预取
    void ObjectCache::load(Id id, int tokens, int width, const std::unordered_set<Id> &pinned, bool speculative){
        auto &source = objects.at(id);
        auto found = resident.find(id);
        int index = -1;
        bool newly_inserted = false;
        if (found != resident.end())
            index = found->second; // 已驻留 GPU：直接复用原槽位
        else
        {
            // 1. O(1) 优先从空槽栈取空槽位
            if (!free_slots.empty())
            {
                index = free_slots.back();
                free_slots.pop_back();
            }
            // 2. 无空槽则按驱逐策略选受害者（以本次加载对象所属层作为 current_layer）
            if (index < 0)
                index = select_eviction_slot(pinned, source.layer);  // 根据传入的pinned，防止驱逐出去
            if (index < 0)
                throw cudaErrorMemoryAllocation;
            // 3. 若被踢槽位是唯一副本，先 D2H 写回 CPU 再覆盖
            if (slots[index].id)
            {
                if (slots[index].exclusive_owner)
                    writeback_slot(index);
                track_slot_remove(index);
                resident.erase(slots[index].id);
            }
            slots[index] = Slot{.id = id, .layer = source.layer, .valid = 0, .valid_k = 0, .valid_v = 0, .touched = 0, .admitted = ++admit_clock, .exclusive_owner = false};
            resident.emplace(id, index);
            newly_inserted = true;
        }
        auto &slot = slots[index];
        // 只有真实按需访问才推进 LRU 访问次序；投机预取保持 touched=0，猜错时最先淘汰
        if (!speculative)
        {
            slot.touched = ++clock;
            source.last_access = slot.touched;
        }
        if (newly_inserted)
            track_slot_insert(index, /*is_hit=*/!speculative);
        else if (!speculative)
            track_slot_touch(index);
        // 仅增量拷贝 [slot.valid, tokens) 到 GPU 槽位（GPU-only 且已写入时 source.k==nullptr，跳过）
        if (tokens > slot.valid && source.k != nullptr)
        {
            const bool full_contiguous = (slot.valid == 0 &&
                                          size_t(tokens) * size_t(width) == slot_elements &&
                                          source.v == source.k + slot_elements);
            if (full_contiguous)
            {
                // 满页且主/设备侧 [K | V] 均连续：合并为单次 512 KiB H2D 拷贝，减半提交开销
                const size_t total_bytes = 2 * slot_elements * sizeof(float);
                checked(cudaMemcpyAsync(slot_keys(index), source.k, total_bytes, cudaMemcpyHostToDevice, copy_stream));
                (speculative ? stats.prefetch_bytes : stats.demand_bytes) += total_bytes;
            }
            else
            {
                const size_t offset = size_t(slot.valid) * width;             // 计算gpu已经有的
                const size_t bytes = size_t(tokens - slot.valid) * width * sizeof(float); // 计算要传输多少字节
                checked(cudaMemcpyAsync(slot_keys(index) + offset, source.k + offset, bytes, cudaMemcpyHostToDevice, copy_stream));
                checked(cudaMemcpyAsync(slot_values(index) + offset, source.v + offset, bytes, cudaMemcpyHostToDevice, copy_stream));
                (speculative ? stats.prefetch_bytes : stats.demand_bytes) += 2 * bytes;
            }
            slot.valid = slot.valid_k = slot.valid_v = tokens;
        }
        // Exclusive 协调规则：投机预取不删源副本；仅当完整对象被真实访问命中后才释放 CPU 副本
        if (!speculative && inclusion == KVInclusionMode::Exclusive &&
            !source.is_disk && source.k != nullptr &&
            size_t(slot.valid) * size_t(width) == slot_elements)
        {
            checked(cudaStreamSynchronize(copy_stream));
            free_host_buf(source.k);
            set_backing(source, Backing{nullptr, nullptr, false, source.last_access, source.admitted, source.layer});
            slot.exclusive_owner = true;
        }
    }

    // 上报算子的真实选块观测给注入的 KVPrefetchPolicy
    void ObjectCache::observe_access(const KVAccessObservation &observation){
        if (prefetch)
            prefetch->observe(observation);
    }

    // 消费注入的 KVPrefetchPolicy 建议，在 copy_stream 上投机加载对象（speculative=true）
    // 当传入 active_pinned（如第 L 层仍在读的槽位）且槽位池能同时装下两层集合时，免去 cudaStreamSynchronize(compute_stream)
    std::size_t ObjectCache::run_prefetch(const KVPrefetchContext &context, int width,
                                          const std::unordered_set<Id> *active_pinned, cudaStream_t compute_stream){
        if (!prefetch || !slot_elements || width <= 0)
            return 0;
        auto planned = prefetch->plan(context);
        if (planned.empty())
            return 0;

        // 去重并过滤非法对象；同时记录哪些块已在 GPU 且有效，避免无谓拷贝与同步
        std::vector<KVPrefetchRequest> valid_planned;
        valid_planned.reserve(planned.size());
        std::unordered_set<Id> planned_ids;
        planned_ids.reserve(planned.size() * 2 + 8);
        bool has_missing = false;
        for (const auto &req : planned)
        {
            if (!req.history_tokens || !objects.contains(req.id) || !planned_ids.insert(req.id).second)
                continue;
            valid_planned.push_back(req);
            if (auto it = resident.find(req.id); it == resident.end() ||
                slots[it->second].valid < static_cast<int>(req.history_tokens))
                has_missing = true;
        }
        if (!has_missing)
            return 0;

        // 极端小池连本批高优先级目标自身都装不下时，只截取前 slots.size() 个（策略已按优先级排序）
        if (valid_planned.size() > slots.size())
        {
            valid_planned.resize(slots.size());
            planned_ids.clear();
            for (const auto &req : valid_planned)
                planned_ids.insert(req.id);
        }

        // 优先合并锁定「下一层计划集 ∪ 当前层正在读的 active_pinned」，驱逐时天然只踢已算完的 L-1 / L-2 等旧层
        std::unordered_set<Id> pinned = std::move(planned_ids);
        if (active_pinned && !active_pinned->empty())
        {
            // 先估算并集规模：若放得下则直接原地并入，避免二次拷贝
            std::size_t extra = 0;
            for (Id id : *active_pinned)
                if (!pinned.contains(id))
                    ++extra;
            if (pinned.size() + extra <= slots.size())
            {
                pinned.reserve(pinned.size() + extra);
                pinned.insert(active_pinned->begin(), active_pinned->end());
            }
            else if (compute_stream)
            {
                // 极端小池放不下两层并集时，先同步 compute_stream 等本层算完，再释放 active_pinned
                checked(cudaStreamSynchronize(compute_stream));
            }
        }

        std::size_t completed = 0;
        for (const auto &req : valid_planned)
        {
            if (auto it = resident.find(req.id); it != resident.end() &&
                slots[it->second].valid >= static_cast<int>(req.history_tokens))
                continue;
            load(req.id, static_cast<int>(req.history_tokens), width, pinned, true);
            ++completed;
        }
        return completed;
    }

    // ---------------- 4. 复制流同步、后备地址管理与 L2 预算查询 ----------------

    void ObjectCache::wait_copies() noexcept{
        if (copy_stream)
            cudaStreamSynchronize(copy_stream);
    }

    void *ObjectCache::ensure_host_backing(Id id){
        auto it = objects.find(id);
        if (it == objects.end())
            return nullptr;
        if (!it->second.k){
            auto slot = resident.find(id);
            if (slot != resident.end())
                writeback_slot(slot->second);
        }
        return it->second.k;
    }

    // 更新已登记对象的 K/V 源地址（例如写盘后改用文件映射地址）；返回被替换掉的旧 CPU 锁页指针（若原本在磁盘或仅在 GPU 则返回 nullptr）
    // 调用方先等待使用旧地址的复制完成，再切换地址并归还原空间
    void *ObjectCache::replace_backing(Id id, void *k, void *v, bool is_disk) noexcept{
        auto &source = objects.at(id);
        void *old_host = (!source.is_disk) ? static_cast<void *>(source.k) : nullptr;   // 若原本在磁盘或仅在 GPU 则返回 nullptr

        // 统一更新 objects 中的 Backing 并精确维护 host_bytes（避免 CPU 字节统计漂移）
        set_backing(source, Backing{
            static_cast<float *>(k), static_cast<float *>(v), is_disk, source.last_access, source.admitted, source.layer});
        return old_host;
    }

    // 列出当前常驻 CPU 锁页内存的对象快照（不含纯 GPU 与已落盘对象），供 L2 CPU->Disk 驱逐策略使用
    std::vector<HostBackingInfo> ObjectCache::list_host_backings() const{
        std::vector<HostBackingInfo> result;
        if (!host_bytes)
            return result;

        const std::size_t bytes = slot_bytes();           // 计算单个槽，是kv占的大小
        result.reserve(bytes ? host_bytes / bytes : 0);
        // 遍历每个后备容量
        for (const auto &[id, backing] : objects){
            // 如果有且不是磁盘
            if (backing.k != nullptr && !backing.is_disk){
                result.push_back(HostBackingInfo{
                    .id = id,
                    .bytes = bytes,
                    .gpu_resident = resident.contains(id),
                    .last_access_order = backing.last_access,
                    .admission_order = backing.admitted,
                });
            }
        }
        return result;
    }

    // ---------------- 5. 显式驱逐与注销归还槽位 ----------------

    bool ObjectCache::evict(Id id) noexcept{
        try
        {
            wait_copies();                          // 复制流同步，可能有些会在传给gpu的路上
            auto slot = resident.find(id);
            if (slot == resident.end())
                return true;
            if (slots[slot->second].exclusive_owner){
                // 是只有GPU一份，那就写回 CPU 锁页内存
                writeback_slot(slot->second);
            }
            forget(id);
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    // 等待复制完成，归还对象占用的 GPU 槽位并移除登记；返回当前仍存活的主机内存指针（磁盘或已释放时返回 nullptr）
    void *ObjectCache::unregister(Id id) noexcept{
        wait_copies();
        forget(id);
        if (prefetch)
            prefetch->forget(id);
        void *host_k = nullptr;
        if (auto it = objects.find(id); it != objects.end())
        {
            if (!it->second.is_disk)
                host_k = it->second.k;
            set_backing(it->second, Backing{});
            objects.erase(it);
        }
        return host_k;
    }

    // 清空某个 StorageId 占用的 GPU 槽位（仅清除驻留，不删除 objects 中的源地址登记）
    void ObjectCache::forget(Id id) noexcept
    {
        auto it = resident.find(id);
        if (it != resident.end())
        {
            const int idx = it->second;
            track_slot_remove(idx);
            slots[idx] = {};
            free_slots.push_back(idx);
            resident.erase(it);
        }
    }
} // namespace CUDA_F32

#endif // INFERLLM_WITH_CUDA
