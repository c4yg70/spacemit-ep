// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::operators {

// A semantic-neutral route from each logical Q task to the physical K/V tensor
// slice it consumes. q_task = q_batch * Hq + q_head and
// kv_key = kv_batch * Hkv + kv_head. Attention lowering may construct this
// from an identity mapping, a batch permutation, KV broadcast, GQA/MQA
// grouping, or a future routing policy. Compute dispatches consume only the
// normalized route.
struct AttentionKVRoute {
    std::vector<int64_t> kv_key_by_q_task{};

    int64_t QTaskCount() const { return static_cast<int64_t>(kv_key_by_q_task.size()); }

    int64_t KVKey(int64_t q_task) const { return kv_key_by_q_task[static_cast<size_t>(q_task)]; }
};

inline bool IsValidAttentionKVRoute(const AttentionKVRoute & route, int64_t q_task_count, int64_t kv_key_count) {
    if (q_task_count <= 0 || kv_key_count <= 0 || route.QTaskCount() != q_task_count) {
        return false;
    }
    for (int64_t kv_key : route.kv_key_by_q_task) {
        if (kv_key < 0 || kv_key >= kv_key_count) {
            return false;
        }
    }
    return true;
}

inline bool IsIdentityAttentionKVRoute(const AttentionKVRoute & route) {
    for (int64_t q_task = 0; q_task < route.QTaskCount(); ++q_task) {
        if (route.KVKey(q_task) != q_task) {
            return false;
        }
    }
    return route.QTaskCount() > 0;
}

// Adapter for the standard Attention batch/head metadata. This is intentionally
// kept outside the head-parallel scheduler: once built, the scheduler does not
// know whether the source graph represented self-attention, cross-attention,
// GQA, MQA, KV broadcast, or another compatible routing pattern.
inline bool TryBuildStandardAttentionKVRoute(int64_t                      q_batch,
                                             int64_t                      kv_batch,
                                             int64_t                      q_heads,
                                             int64_t                      kv_heads,
                                             const std::vector<int64_t> & q_batch_to_kv_batch,
                                             AttentionKVRoute &           route) {
    route = {};
    if (q_batch <= 0 || kv_batch <= 0 || q_heads <= 0 || kv_heads <= 0 || q_heads < kv_heads ||
        q_heads % kv_heads != 0) {
        return false;
    }

    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    if (q_batch > kMax / q_heads || kv_batch > kMax / kv_heads) {
        return false;
    }

    if (q_batch_to_kv_batch.empty()) {
        if (q_batch != kv_batch && kv_batch != 1) {
            return false;
        }
    } else {
        if (q_batch_to_kv_batch.size() != static_cast<size_t>(q_batch)) {
            return false;
        }
        for (int64_t kv_batch_index : q_batch_to_kv_batch) {
            if (kv_batch_index < 0 || kv_batch_index >= kv_batch) {
                return false;
            }
        }
    }

    const int64_t q_task_count        = q_batch * q_heads;
    const int64_t q_heads_per_kv_head = q_heads / kv_heads;
    route.kv_key_by_q_task.resize(static_cast<size_t>(q_task_count));

    for (int64_t q_batch_index = 0; q_batch_index < q_batch; ++q_batch_index) {
        const int64_t kv_batch_index = q_batch_to_kv_batch.empty() ?
                                           (kv_batch == 1 ? 0 : q_batch_index) :
                                           q_batch_to_kv_batch[static_cast<size_t>(q_batch_index)];
        for (int64_t q_head = 0; q_head < q_heads; ++q_head) {
            const int64_t q_task                                = q_batch_index * q_heads + q_head;
            const int64_t kv_head                               = q_head / q_heads_per_kv_head;
            route.kv_key_by_q_task[static_cast<size_t>(q_task)] = kv_batch_index * kv_heads + kv_head;
        }
    }

    return true;
}

}  // namespace spacemit::operators
