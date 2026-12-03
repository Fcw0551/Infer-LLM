# Infer-LLM 分页 KV Cache 架构与数据流向全景图

本文基于当前代码结构，从 **模块分层**、**一次 Decode 的双流同步时序**、**单个 KV 对象的三层数据流向**、**两级驱逐 + 异步预取闭环** 以及 **全链路 CUDA 同步点** 五个视角梳理整体运行机制。

---

## 1. 整体模块分层与职责边界

核心原则：**上层管逻辑页、中层管策略与存储、底层管连续显存槽位和核函数**，三层各司其职、零越权。

```mermaid
flowchart TD
    subgraph App["上层推理与建图"]
        Main["main.cpp / bench.cpp"]
        Model["Qwen3Model::build_graph"]
        Sched["Scheduler (plan + alloc + execute)"]
        KVMgr["KVCacheManager (事务: reserve / acquire / commit / abort)"]
    end

    subgraph Strategy["逻辑分页层 (唯一感知 block / page)"]
        BlockStrat["BlockKVStrategy (页表: Seq -> Layer -> ids[page * kv_heads + h])"]
        AttnState["KVAttentionState (Quest 摘要 low/high + Scatter/算子缓冲)"]
        PageView["KVPageTableView (单层借用视图, 含 kv_heads 竖切维)"]
    end

    subgraph Storage["存储与策略层 (零 block 概念, 只管 StorageId)"]
        CudaStore["CudaCacheKVStorage (L1/L2/L3 协调, 默认 split_kv_heads=true 64 KiB)"]
        EvictPol["KVEvictionPolicy (默认 Layer-Dist 循环层距 / LRU, L1 与 L2 共用)"]
        PrefPol["KVPrefetchPolicy (HistoryWindow / NextAccess / NoPrefetch)"]
        DiskPool["DiskPool (匿名临时文件 mmap 槽位池)"]
    end

    subgraph Runtime["物理对象池与 F32 CUDA 算子"]
        ObjCache["ObjectCache (单块连续 kv_ptr [Slot: K|V] + O(1) 28层分桶驱逐 + copy_stream)"]
        DenseOp["kernel_f32.cu 全量算子 (compute_cpy / compute_flash_attn)"]
        QuestOp["kernel_f32.cu Quest 算子 (scatter_kv_heads + score/softmax_quest)"]
    end

    subgraph Hardware["三层硬件介质 (全由 Backend / DiskPool 分配)"]
        L1["L1 GPU 显存 (CUDABackend::alloc KVCACHE, 受 gpu_bytes 限制)"]
        L2["L2 CPU 锁页内存 (CPUBackend::alloc_pinned, 受 cpu_bytes 限制)"]
        L3["L3 Disk 临时文件 (DiskPool mmap, 配 disk_directory 时启用)"]
    end

    Main --> Model
    Main --> Sched
    Main --> KVMgr
    Model -->|"acquire_kv_layer"| KVMgr
    KVMgr --> BlockStrat
    BlockStrat -->|"alloc / acquire / seal / free"| CudaStore
    BlockStrat -->|"组装"| PageView
    BlockStrat -->|"持有每序列"| AttnState
    Model -->|"ap.pages 非空"| QuestOp
    Model -->|"ap.pages 为空"| DenseOp
    Sched -->|"CUDABackend::dispatch"| QuestOp
    Sched -->|"CUDABackend::dispatch"| DenseOp

    CudaStore -->|"独占持有 unique_ptr"| ObjCache
    CudaStore -->|"注入策略指针"| EvictPol
    CudaStore -->|"注入策略指针"| PrefPol
    CudaStore -->|"L2 超 cpu_bytes 时落盘"| DiskPool

    QuestOp -->|"借用 KVPageTableView"| ObjCache
    QuestOp -->|"读写摘要与历史"| AttnState
    ObjCache -->|"L1 显存池"| L1
    ObjCache -->|"L2 锁页后备"| L2
    CudaStore -->|"L2 初始锁页"| L2
    DiskPool -->|"L3 磁盘映射"| L3
```

> **核心代码入口**：
> - 事务协调：[src/kvcache/kvcacheManager.cpp](../src/kvcache/kvcacheManager.cpp)
> - 分页与视图：[src/kvcache/KVStrategys/blockKVStrategy.cpp](../src/kvcache/KVStrategys/blockKVStrategy.cpp)
> - 三级存储协调：[src/kvcache/KVStorages/cudaCacheKVStorage.cpp](../src/kvcache/KVStorages/cudaCacheKVStorage.cpp)
> - 物理槽位与异步拷贝：[src/kvcache/KVStorages/kvObjectCache.cpp](../src/kvcache/KVStorages/kvObjectCache.cpp)
> - 全量与 Quest 算子：[src/kernels/cuda/kernel_f32.cu](../src/kernels/cuda/kernel_f32.cu)

---

## 2. 一次 Decode 步的全链路执行与双 CUDA 流同步时序

核心并发技巧：**用一条独立非阻塞 `copy_stream` 把“下一层的历史 KV 搬运”隐藏在“本层 FFN + 下一层 QKV 投影计算”的耗时背后**。

```mermaid
sequenceDiagram
    participant App as Caller (main/bench)
    participant Mgr as BlockKVStrategy & CudaCacheKVStorage
    participant MainS as Compute Stream (stream)
    participant CopyS as Async Copy Stream (copy_stream)

    App->>Mgr: 1. reserve_append(seq, 1)
    Note over Mgr: 仅在跨 64-token 页边界时 alloc 新页; GPU 满写回 CPU, CPU 超预算则落盘

    App->>Mgr: 2. build_graph: 每层 acquire_layer(L)
    Note over Mgr: 组装 KVPageTableView 并挂入 CPY_QUEST 与 FLASH_ATTN_QUEST; prepare_object O(1) 巡检 L2 预算

    rect rgb(235, 245, 255)
        Note over MainS,CopyS: 3. Scheduler::execute 逐层执行 (以第 L 层为例)
        MainS->>MainS: Q/K/V 投影 + RoPE
        MainS->>MainS: compute_cpy_quest: 写入新 K/V (GPU-only D2D; 有 CPU D2H 写穿) + 写 K 时原地 summarize 更新 low/high
        MainS->>MainS: decode 第 1~2 步: ensure_summaries (正常直跳) + select_pages (rank_pages 打分与 D2H 拷回)
        MainS-->>App: 同步点 1: cudaStreamSynchronize(stream) (等新 KV 写稳且 ranks 到 CPU)

        Note over App,CopyS: decode 第 3 步: CPU 选 Top-K 页取并集 required, 加 pinned 锁
        App->>CopyS: cache.load(page, speculative=false) 异步提交缺页 H2D
        Note over CopyS: 槽位满 -> select_eviction_slot -> 唯一副本 writeback_slot (D2H+sync)
        CopyS-->>App: 同步点 2: wait_copy_stream (cudaStreamSynchronize(copy_stream), 计入 copy_wait_seconds)

        MainS->>MainS: decode 第 4 步: launch_paged_attention (异步发射 score_quest + softmax_quest, 不阻塞同步 stream!)
        App->>CopyS: decode 第 5 步: report_and_prefetch -> observe + run_prefetch(active_pinned=第 L 层) 异步提交第 L+1 层预取
        par 双流并行重叠窗口 (含第 L 层 Attention!)
            MainS->>MainS: 第 L 层 Attention / O-proj / FFN + 第 L+1 层 QKV-proj / RoPE
        and
            CopyS->>CopyS: 后台 PCIe DMA 搬运第 L+1 层历史块 (驱逐时自动避开第 L 层 active_pinned)
        end
    end

    App->>Mgr: 4. release_layer (归还 active_users) + commit_append
    Note over Mgr: 仅当本步凑满 64 token 时调 storage->seal(id); 若配了磁盘且 CPU 超 cpu_bytes 则驱逐冷块落盘
```

> **Prefill（`n_tokens_q > 1`）说明**：
> 在 [compute_flash_attn_quest](../src/kernels/cuda/kernel_f32.cu#L1364-L1434) 中，当 `n_tokens_q > 1` 时走 [KVAttentionState::prefill](../src/kernels/cuda/kernel_f32.cu#L1090-L1157)：在 `compute_cpy_quest` 写 K 时已通过 `summarize_on_write` 原地建好 Quest 摘要，Prefill 阶段直接通过 `cache.load()` 就位缺页、构造 1D 槽位页表（`map_stride = 0`）并调用 `launch_paged_attention()` 在 `ObjectCache` 槽位池上做全量分页 Attention（零 `dense_k / dense_v` 拼接；单层超槽位上限时退回作用域临时缓冲 `prefill_dense_fallback()`），算完后通知 `KVPrefetchPolicy`（由策略决定在末层预热第 0 层热块）。

---

## 3. 单个 KV 对象在三层介质间的数据流向（状态机）

一个 `StorageId` 在整个生命周期内只在下面 5 种驻留状态之间流转，**永远不会出现“CPU 有旧数据而 GPU 有更多新数据”的脏页中间态**。

```mermaid
stateDiagram-v2
    [*] --> GPU_Only: first_alloc=LayerBackend (register_gpu_object, 0 PCIe)
    [*] --> CPU_Only: first_alloc=CPU (alloc_pinned + register_host_object)

    GPU_Only --> GPU_Only: 读写新 KV 全部 GPU 内部 D2D (0 PCIe)
    GPU_Only --> CPU_Only: GPU 槽满驱逐或 evict -> writeback_slot (D2H 同步写回)
    GPU_Only --> GPU_And_CPU: ensure_host_backing (显式 persist 前 D2H 写回)

    CPU_Only --> GPU_And_CPU: load / prefetch 缺页 (copy_stream 异步 H2D)
    CPU_Only --> Disk_Only: sealed 且 CPU 超 cpu_bytes -> persist_impl (memcpy + msync + free_pinned)

    GPU_And_CPU --> GPU_And_CPU: 新 KV 写入走 D2H 写穿 CPU (CPU 永远 >= GPU)
    GPU_And_CPU --> CPU_Only: GPU 槽满驱逐 (干净副本, 直接丢弃槽位, 0 写回)
    GPU_And_CPU --> GPU_Only: Exclusive 模式真实命中满页 -> 释放 CPU 副本 (exclusive_owner=true)
    GPU_And_CPU --> GPU_And_Disk: Hybrid/Exclusive 写盘并释放 CPU (replace_backing is_disk=true)

    Disk_Only --> GPU_And_Disk: load / prefetch 缺页 (mmap 缺页 + copy_stream 异步 H2D)
    GPU_And_Disk --> Disk_Only: GPU 槽满驱逐 (磁盘已有完整只读副本, 直接丢弃槽位, 0 写回)

    GPU_Only --> [*]: unregister / free
    CPU_Only --> [*]: unregister / free
    GPU_And_CPU --> [*]: unregister / free
    Disk_Only --> [*]: unregister / free (归还 DiskPool 下标)
    GPU_And_Disk --> [*]: unregister / free (归还 DiskPool 下标)
```

> **为什么写回逻辑这么简单？**
> - 处于 `GPU_Only` 时，`exclusive_owner == true`，CPU 还没分配内存（CPU 同步量 = 0），写回时刚申请一块全新锁页内存并完整 D2H 拷过去；
> - 一旦拥有 CPU 后备（`GPU_And_CPU`），[`transfer()`](../src/kernels/cuda/kernel_f32.cu#L744-L804) 对新 KV 走 **Write-Through（写穿到 CPU）**，所以 GPU 槽位永远干净，驱逐时 0 字节写回。

---

## 4. 两级驱逐与异步预取协同闭环

同一套 `KVEvictionPolicy` 同时服务 **L1 GPU 驱逐** 和 **L2 CPU 驱逐**，并与 `KVPrefetchPolicy` 通过三条铁律协同，防止“预取踩踏”和“误猜双倍写回”。

```mermaid
flowchart LR
    subgraph L1_Evict["L1 驱逐: GPU 槽位 -> CPU 锁页"]
        T1["触发: register_gpu_object 或 load 槽位满"]
        F1["过滤: 排除本层 required / 本批预取 pinned 集合"]
        C1["构造快照: resident_bytes / writeback_bytes / touched / admitted / layer"]
        P1["KVEvictionPolicy::select_victim(candidates, KVEvictionContext{cur_layer, total_layers})"]
        A1["exclusive_owner 才 writeback_slot 单次连续 D2H, 否则直接覆盖"]
        T1 --> F1 --> C1 --> P1 --> A1
    end

    subgraph L2_Evict["L2 驱逐: CPU 锁页 -> Disk mmap"]
        T2["触发: alloc / seal / evict / prepare_object 且 host_bytes > cpu_bytes"]
        F2["过滤: 必须 sealed=true 且 active_users=0; Inclusive 再排除 gpu_resident"]
        C2["构造快照: list_host_backings (last_access / admitted / writeback_bytes)"]
        P2["复用同一 KVEvictionPolicy::select_victim"]
        A2["wait_copies -> memcpy+msync -> replace_backing -> free_pinned"]
        T2 --> F2 --> C2 --> P2 --> A2
    end

    subgraph Prefetch["层间异步预取: CPU/Disk -> GPU 槽位"]
        PR1["decode 第 5 步: report_and_prefetch 上报选块与多头投票给 KVPrefetchPolicy::observe"]
        PR2["KVPrefetchPolicy::plan 按滑动窗口权重与多头投票排序输出目标层预取清单"]
        PR3["run_prefetch 合并锁定 预取目标 ∪ 当前层 active_pinned (免同步 stream, 只踢已算完旧层)"]
        PR4["load(speculative=true): 保持 touched=0 (猜错最先淘汰)"]
        PR5["Exclusive 保护: 投机预取绝不删 CPU 源副本 (等真实命中才删)"]
        PR1 --> PR2 --> PR3 --> PR4 --> PR5
    end

    A1 -->|"writeback 增加 host_bytes"| T2
    PR4 -->|"槽位满时借用"| T1
```

---

## 5. 全链路 CUDA 同步点速查表

所有显式 `cudaStreamSynchronize` 只有下面几处，各自承担明确的并发屏障职责：

| 位置 | 同步哪条流 | 为什么必须同步（不省的理由） |
|---|---|---|
| [`select_pages()` / `prefill()` 加载前](../src/kernels/cuda/kernel_f32.cu#L1285) | `stream` | 保证前一层 Attention 读完、`compute_cpy_quest` 写入与写时 `summarize` 完成，且 `rank_pages` 拷回 CPU 的 `ranks` 分数可读，随后才能排序与让 `copy_stream` 安全驱逐/加载 |
| [`wait_copy_stream()`](../src/kernels/cuda/kernel_f32.cu#L733) | `copy_stream` | 跨流屏障：等 `load()`（含上一步预取 + 本步补缺）在 `copy_stream` 上提交的 H2D 全部到位，`stream` 上的 `score_quest / softmax_quest` 才能读显存槽位（耗时计入 `copy_wait_seconds`） |
| [`prefill()` 执行后](../src/kernels/cuda/kernel_f32.cu#L1153) 与 [`run_prefetch()` 极小池兜底](../src/kvcache/KVStorages/kvObjectCache.cpp#L384) | `stream` | Prefill 释放临时 `temp_scores` 前等待完成；Decode 正常路径已去掉此处同步（靠合并锁定 `active_pinned` 保护本层槽位），仅当极小池装不下两层并集时兜底同步 |
| [`writeback_slot()` D2H 后](../src/kvcache/KVStorages/kvObjectCache.cpp#L232) | `copy_stream` | 等旧槽位数据完整拷回 CPU 锁页内存，防止紧接着覆盖该 GPU 槽位或 `persist` 读到半截数据 |
| [`load()` Exclusive 删 CPU 前](../src/kvcache/KVStorages/kvObjectCache.cpp#L323) | `copy_stream` | 等 H2D 拷贝读完 CPU 锁页内存后，才能安全 `free_host_buf(source.k)`（防 DMA Use-After-Free） |
| [`persist_impl()` / `evict()` / `unregister()`](../src/kvcache/KVStorages/cudaCacheKVStorage.cpp#L263) | `copy_stream` | 防止后台异步预取正在通过 DMA 读取这块 CPU 锁页内存时，主机侧提前释放或替换它的后备内存 |
| [`transfer()` 写穿重叠区间前](../src/kernels/cuda/kernel_f32.cu#L789) | `copy_stream` | 若被覆写的 CPU 区间刚好与 GPU 槽位有效前缀重叠，先等在途 H2D 结束再回退 `slot.valid` |
| [`run_dense_flash_attn()` 末尾](../src/kernels/cuda/kernel_f32.cu#L504) | `stream` | 等 `score / softmax` 用完临时 `scores` 显存后再 `cudaFree(scores)` |
