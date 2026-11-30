#pragma once

#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "../kvutil.hpp"

// 上层将执行顺序解析成存储对象提示，不向策略暴露模型或计算图
// history_tokens 是已提交、需要上传的前缀长度；不包含尚未生成的尾部
struct KVPrefetchRequest {
    StorageId id = kInvalidStorageId;   // 想要提前搬到计算平台的id
    std::size_t history_tokens = 0;
};

struct KVPrefetchContext {
    StorageId current = kInvalidStorageId;
    std::span<const KVPrefetchRequest> upcoming;
};

class KVPrefetchPolicy {
public:
    virtual ~KVPrefetchPolicy() = default;

    // 返回按优先级排列的建议；Storage 负责去重、范围检查和预算准入
    // 第一版仅允许从 upcoming 选取；不持有 span，不执行搬运
    virtual std::vector<KVPrefetchRequest> plan(const KVPrefetchContext& context) const = 0;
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
