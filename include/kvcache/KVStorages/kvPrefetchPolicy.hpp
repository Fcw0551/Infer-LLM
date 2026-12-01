#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../kvutil.hpp"

// 预取建议：Storage 负责去重、范围检查、预算准入与异步搬运
// history_tokens 是已提交、需要上传的前缀长度；不包含尚未生成的尾部
struct KVPrefetchRequest {
    StorageId id = kInvalidStorageId;   // 想要提前搬到计算平台的存储对象 id
    std::size_t history_tokens = 0;
};

// 单页选块观测项：记录本步本层被选中的完整历史页及其多头投票数
struct KVBlockSelection {
    StorageId id = kInvalidStorageId;
    std::uint16_t head_votes = 1;       // 本层有多少个 query head 同时选中了该页
};

// 算子上报给预取策略的单层访问观测（算子只上报事实，不写死预测规则）
struct KVAccessObservation {
    std::uint64_t sequence_key = 0;     // 序列唯一标识（同一条序列各层共享，多序列隔离）
    std::size_t layer = 0;              // 当前刚算完的层号 [0, total_layers)
    std::size_t total_layers = 0;       // 模型总层数
    std::size_t page_tokens = 0;        // 单页 token 容量（如 64）
    bool is_prefill = false;            // true=Prefill 全量，false=Decode 稀疏
    std::span<const KVBlockSelection> full_blocks; // 本层选中的完整历史页（不含未写满尾页）
};

// 预取规划上下文：同时兼容显式 upcoming 提示（OffloadKVStorage）与有状态分层预测（Quest）
struct KVPrefetchContext {
    StorageId current = kInvalidStorageId;          // 兼容通用按对象调用方
    std::span<const KVPrefetchRequest> upcoming;    // 可选：上层显式给出的候选列表
    std::uint64_t sequence_key = 0;                 // 分页模式：序列标识
    std::size_t current_layer = 0;                  // 当前刚算完的层号
    std::size_t total_layers = 0;                   // 模型总层数
    bool is_prefill = false;                        // true 表示刚算完 Prefill 阶段
};

class KVPrefetchPolicy {
public:
    virtual ~KVPrefetchPolicy() = default;

    // 接收算子上报的真实选块观测（有状态策略在此更新历史窗口，无状态策略默认忽略）
    virtual void observe(const KVAccessObservation&) {}

    // 返回按优先级排列的预取建议；Storage 负责去重、范围检查和预算准入
    virtual std::vector<KVPrefetchRequest> plan(const KVPrefetchContext& context) const = 0;

    // 存储对象注销时清理历史引用，避免多轮/多序列长期运行残留失效 ID
    virtual void forget(StorageId) noexcept {}
};

class NoKVPrefetchPolicy final : public KVPrefetchPolicy {
public:
    std::string name() const {
        return "None";
    }
    std::vector<KVPrefetchRequest> plan(const KVPrefetchContext&) const override {
        return {};
    }
};

// 显式提示截断策略（主要服务于 OffloadKVStorage 等直接传入 upcoming 列表的场景）
class NextAccessKVPrefetchPolicy final : public KVPrefetchPolicy {
public:
    std::string name() const {
        return "NextAccess";
    }
    explicit NextAccessKVPrefetchPolicy(std::size_t lookahead = std::numeric_limits<std::size_t>::max())
    : _lookahead(lookahead)
    {}

    std::vector<KVPrefetchRequest> plan(const KVPrefetchContext& context) const override {
        std::vector<KVPrefetchRequest> result;
        const std::size_t n = _lookahead < context.upcoming.size() ? _lookahead : context.upcoming.size();
        result.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            result.push_back(context.upcoming[i]);
        }
        return result;
    }

private:
    std::size_t _lookahead;
};

// 基于历史窗口与多头投票的分层预取策略（统一覆盖「上一 token / 最近 N token + 跨轮边界 + Prefill 末层预热第 0 层」）
// - window_tokens=1, max_blocks=unlimited：等价于“上一 token + 跨轮边界全并集”，且按多头投票高置信度优先排序
// - window_tokens=8, max_blocks=32       ：按最近 8 步 1..8 递增权重 + 多头投票筛选高置信度 Top-32 核心块
class HistoryWindowKVPrefetchPolicy final : public KVPrefetchPolicy {
public:
    explicit HistoryWindowKVPrefetchPolicy(
        std::size_t window_tokens = 1,
        std::size_t max_blocks = std::numeric_limits<std::size_t>::max(),
        bool prefetch_layer0_after_prefill = true)
        : _window_tokens(window_tokens ? window_tokens : 1),
          _max_blocks(max_blocks),
          _prefetch_layer0_after_prefill(prefetch_layer0_after_prefill)
    {}

    std::string name() const {
        return "HistoryWindow";
    }

    void observe(const KVAccessObservation& obs) override {
        // Prefill 为全量访问，不覆盖上次 Decode 选块记录，从而天然保留跨轮/工具边界预取历史
        if (obs.is_prefill || !obs.sequence_key || !obs.page_tokens)
            return;
        auto& window = _history[obs.sequence_key][obs.layer];
        StepRecord record;
        record.page_tokens = obs.page_tokens;
        record.blocks.assign(obs.full_blocks.begin(), obs.full_blocks.end());
        window.push_back(std::move(record));
        while (window.size() > _window_tokens)
            window.pop_front();
    }

    std::vector<KVPrefetchRequest> plan(const KVPrefetchContext& context) const override {
        if (_max_blocks == 0)
            return {};
        // 若调用方显式传入 upcoming，则直接按上限截断返回
        if (!context.upcoming.empty()) {
            const std::size_t n = std::min(_max_blocks, context.upcoming.size());
            return std::vector<KVPrefetchRequest>(context.upcoming.begin(), context.upcoming.begin() + n);
        }
        if (!context.sequence_key || !context.total_layers)
            return {};

        std::size_t target_layer = 0;
        if (context.is_prefill) {
            // Prefill 仅在最后一层算完后预热第 0 层，利用 final_norm / logits / 采样窗口隐藏搬运延迟
            if (!_prefetch_layer0_after_prefill || context.current_layer + 1 != context.total_layers)
                return {};
            target_layer = 0;
        } else {
            target_layer = (context.current_layer + 1) % context.total_layers;
        }

        auto seq_it = _history.find(context.sequence_key);
        if (seq_it == _history.end())
            return {};
        auto layer_it = seq_it->second.find(target_layer);
        if (layer_it == seq_it->second.end() || layer_it->second.empty())
            return {};

        // 汇总滑动窗口内各块得分：越近的 token 权重越高（1..W），同频次按多头投票总和排序
        struct Score {
            std::uint64_t weighted_freq = 0;
            std::uint64_t weighted_votes = 0;
            std::size_t history_tokens = 0;
        };
        std::unordered_map<StorageId, Score> scores;
        const auto& window = layer_it->second;
        for (std::size_t i = 0; i < window.size(); ++i) {
            const std::uint64_t w = static_cast<std::uint64_t>(i + 1);
            const auto& step = window[i];
            for (const auto& blk : step.blocks) {
                auto& s = scores[blk.id];
                s.weighted_freq += w;
                s.weighted_votes += w * static_cast<std::uint64_t>(blk.head_votes);
                s.history_tokens = step.page_tokens;
            }
        }
        if (scores.empty())
            return {};

        struct Ranked {
            StorageId id;
            Score score;
        };
        std::vector<Ranked> ranked;
        ranked.reserve(scores.size());
        for (const auto& [id, score] : scores)
            ranked.push_back(Ranked{id, score});

        auto better = [](const Ranked& a, const Ranked& b) {
            return std::tie(a.score.weighted_freq, a.score.weighted_votes, b.id) >
                   std::tie(b.score.weighted_freq, b.score.weighted_votes, a.id);
        };
        const std::size_t limit = std::min(_max_blocks, ranked.size());
        if (limit < ranked.size())
            std::partial_sort(ranked.begin(), ranked.begin() + limit, ranked.end(), better);
        else
            std::sort(ranked.begin(), ranked.end(), better);

        std::vector<KVPrefetchRequest> result;
        result.reserve(limit);
        for (std::size_t i = 0; i < limit; ++i)
            result.push_back(KVPrefetchRequest{ranked[i].id, ranked[i].score.history_tokens});
        return result;
    }

    void forget(StorageId id) noexcept override {
        for (auto seq_it = _history.begin(); seq_it != _history.end();) {
            auto& layers = seq_it->second;
            for (auto layer_it = layers.begin(); layer_it != layers.end();) {
                auto& window = layer_it->second;
                for (auto step_it = window.begin(); step_it != window.end();) {
                    std::erase_if(step_it->blocks, [id](const KVBlockSelection& b) { return b.id == id; });
                    if (step_it->blocks.empty())
                        step_it = window.erase(step_it);
                    else
                        ++step_it;
                }
                if (window.empty())
                    layer_it = layers.erase(layer_it);
                else
                    ++layer_it;
            }
            if (layers.empty())
                seq_it = _history.erase(seq_it);
            else
                ++seq_it;
        }
    }

private:
    struct StepRecord {
        std::size_t page_tokens = 0;
        std::vector<KVBlockSelection> blocks;
    };

    std::size_t _window_tokens = 1;
    std::size_t _max_blocks = std::numeric_limits<std::size_t>::max();
    bool _prefetch_layer0_after_prefill = true;
    std::unordered_map<std::uint64_t, std::unordered_map<std::size_t, std::deque<StepRecord>>> _history;
};
