# CPU 连续 KV 与 GPU 块缓存的实机对照

使用 Qwen3-0.6B F32 的单序列 teacher-forced 回放。CPU 保存完整的连续 K/V，GPU 直接把新增 K/V 写入映射的页锁定主机内存。GPU 另有跨层共享的定容量块池，块键为（层编号，序列内块号），K 和 V 一起搬运。测量入口在 SWE 回放 worker 的实验构建中。

- **reference** 使用原有 GPU 连续 KV 和全驻留的 Quest 掩码路径。
- **demand** 在 decode 前更新每层 K 的逐块最小值、最大值摘要，每个 query head 独立选块，强制包含当前块。把同层各头选块的并集装入 GPU，按 head 自己的映射读取块。容量不足时按实际需求访问的次序执行全局 LRU，本次需求集合在该层 attention 完成前受保护。
- **prefetch** 使用同一个块池、选块和计算 kernel。每层 attention 完成后，在独立 CUDA stream 上提前装入下一层上一次选中的完整块。最后一层提示下一 token 的第一层。跨工具返回时沿用前一轮最后一个回复 token 的各层选块。这里只复现工具返回的文本，工具执行耗时为零。尾块只按需补齐有效增量。

GPU 容量参数仅计入块池的 K/V。dense prefill 仍需逐层完整暂存，单层的 K/V 暂存、Quest 摘要、scores、模型权重和计算用内存单独占用显存。当前 score/softmax 保留按上下文长度的索引空间，未选位置跳过 K/V 读取。

## Astropy 前两轮实测

RTX 4060 Laptop GPU，448 MiB 共享块池，每块 64 token，每个 query head 预算 2048 token。两轮分别输入 1331 / 2434 个 token，回复 34 / 170 个 token。三次独立进程计时取中位数。两种块池模式分别核对了 31,298,816 个 logits，最大绝对差均为 0。

| 指标 | 按需 | 上一 token + 工具边界 |
|---|---:|---:|
| 两轮 decode（token/s） | 4.927 | 5.105 |
| 第二轮 decode（token/s） | 4.438 | 4.624 |
| 两轮按需 H2D（GiB） | 129.96 | 5.66 |
| 两轮预取 H2D（GiB） | 0 | 128.00 |
| 两轮在复制流同步处等待（秒） | 9.47 | 0.51 |
| 第二轮输入到首个 logits（秒） | 23.16 | 23.40 |

两轮合计吞吐的中位数提高 3.6%。三次分别配对计算，增幅约为 2.8%、2.7%、4.1%。第二轮输入到首个 logits 未观察到改善。该前缀只包含一次工具返回，不能从组合策略的结果单独估算工具边界预测的贡献。[逐次实测数据](astropy-b64-t2048.json)

## 复现

在仓库根目录执行。需要 CUDA、g++-13、NumPy、该题原始轨迹，以及已配置的 benchmarks/cuda/build。

```bash
bash experiments/agent-kv-prefetch/runtime/build.sh /tmp/kv-runtime
python experiments/agent-kv-prefetch/runtime/compare.py \
    /tmp/kv-runtime/worker models/Qwen3-0.6B-F32.gguf \
    /tmp/infer-opus-replay/astropy__astropy-12907.json \
    /tmp/astropy-b64-t2048.json --mib 448 --calls 2 --context 4096 --repeats 3
```

校验运行逐项比较每个边界与每个回复位置的完整词表 logits。计时运行关闭 logits 导出与选块日志，交替运行 demand/prefetch。每次以相同的空池开始。decode token/s 等于回复 token 总数除以各轮回复前向总耗时，包含建图、调度、同步与提交。input_to_first_logits_seconds 从编码完成后开始，包含 dense prefill 和末输入 token 的前向；boundary_seconds 仅计末输入 token。cumulative_wait_seconds 是 CPU 在复制流同步处实际等待的累计时间。字节列只累计块池 H2D，不含 prefill 暂存、摘要读取及图的其他传输。
