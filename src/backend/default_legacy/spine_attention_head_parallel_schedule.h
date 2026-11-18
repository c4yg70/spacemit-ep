// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "backend/default_legacy/spine_attention_route.h"

namespace spacemit::operators {

// Keep the dynamic search inside the M range already exercised by the A100
// Attention path. Capacity remains a hard limit below this upper bound.
inline constexpr int64_t kHeadParallelAttentionMaxMTile = 128;

// The measured A100 sweet spot keeps one f16 [M,Skv] Score tile close to
// 64 KiB. This is only a tie-break after per-thread critical-row balancing.
inline constexpr int64_t kHeadParallelAttentionTargetScoreTileBytes = 64 * 1024;

struct HeadParallelAttentionKernelConfig {
    int64_t kv_sequence{ 0 };
    int64_t m_block{ 0 };
    int64_t n_block{ 0 };
    int64_t k_block{ 0 };
    int64_t packed_a_element_bytes{ 0 };
    int64_t packed_b_element_bytes{ 0 };
    int64_t score_element_bytes{ 0 };
    int64_t softmax_workspace_bytes{ 0 };
    int64_t scratch_alignment_bytes{ 0 };
};

struct HeadParallelAttentionPlanRequest {
    int64_t q_sequence{ 0 };
    int64_t kv_sequence{ 0 };
    int64_t qk_head_size{ 0 };
    int64_t value_head_size{ 0 };
    int64_t max_m_tile{ 0 };
    int64_t capacity_bytes{ 0 };
};

struct HeadParallelAttentionScratchPlan {
    int64_t m_tile{ 0 };
    int64_t packed_k_offset{ 0 };
    int64_t packed_v_offset{ 0 };
    int64_t score_offset{ 0 };
    int64_t reuse_offset{ 0 };
    int64_t softmax_cache_bytes{ 0 };
    int64_t scratch_bytes{ 0 };
};

namespace head_parallel_attention_detail {

inline bool CheckedAdd(int64_t lhs, int64_t rhs, int64_t & result) {
    if (lhs < 0 || rhs < 0 || lhs > std::numeric_limits<int64_t>::max() - rhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

inline bool CheckedMultiply(int64_t lhs, int64_t rhs, int64_t & result) {
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

inline bool CheckedCeilDivide(int64_t value, int64_t divisor, int64_t & result) {
    if (value <= 0 || divisor <= 0) {
        return false;
    }
    result = value / divisor + static_cast<int64_t>(value % divisor != 0);
    return true;
}

inline bool CheckedAlign(int64_t value, int64_t alignment, int64_t & result) {
    if (value < 0 || alignment <= 0) {
        return false;
    }
    const int64_t remainder = value % alignment;
    if (remainder == 0) {
        result = value;
        return true;
    }
    return CheckedAdd(value, alignment - remainder, result);
}

inline bool CheckedMultiply3(int64_t lhs, int64_t middle, int64_t rhs, int64_t & result) {
    int64_t partial = 0;
    return CheckedMultiply(lhs, middle, partial) && CheckedMultiply(partial, rhs, result);
}

inline bool AdvanceAligned(int64_t offset, int64_t size, int64_t alignment, int64_t & next_offset) {
    int64_t end = 0;
    return CheckedAdd(offset, size, end) && CheckedAlign(end, alignment, next_offset);
}

}  // namespace head_parallel_attention_detail

inline bool TryGetAlignedHeadParallelAttentionBufferBytes(int64_t   element_count,
                                                          int64_t   element_bytes,
                                                          int64_t   alignment_bytes,
                                                          int64_t & buffer_bytes) {
    using namespace head_parallel_attention_detail;

    int64_t raw_bytes = 0;
    return element_count >= 0 && element_bytes > 0 && CheckedMultiply(element_count, element_bytes, raw_bytes) &&
           CheckedAlign(raw_bytes, alignment_bytes, buffer_bytes);
}

inline bool TryGetHeadParallelAttentionKernelConfig(int64_t kv_sequence, HeadParallelAttentionKernelConfig & config) {
    config                                       = {};
    constexpr int64_t kMBlock                    = 16;
    constexpr int64_t kNBlock                    = 32;
    constexpr int64_t kKBlock                    = 8;
    constexpr int64_t kElementBytes              = 2;
    constexpr int64_t kSoftmaxCacheExtraElements = 8;
    constexpr int64_t kScratchAlignmentBytes     = 64;

    if (kv_sequence <= 0 || kv_sequence > std::numeric_limits<int64_t>::max() - kSoftmaxCacheExtraElements) {
        return false;
    }

    int64_t softmax_workspace_bytes = 0;
    if (!TryGetAlignedHeadParallelAttentionBufferBytes(kv_sequence + kSoftmaxCacheExtraElements,
                                                       static_cast<int64_t>(sizeof(float)), kScratchAlignmentBytes,
                                                       softmax_workspace_bytes)) {
        return false;
    }

    config = {
        kv_sequence,
        kMBlock,
        kNBlock,
        kKBlock,
        kElementBytes,
        kElementBytes,
        kElementBytes,
        softmax_workspace_bytes,
        kScratchAlignmentBytes,
    };
    return true;
}

inline bool TryPlanHeadParallelAttentionScratch(const HeadParallelAttentionKernelConfig & config,
                                                int64_t                                   q_sequence,
                                                int64_t                                   kv_sequence,
                                                int64_t                                   qk_head_size,
                                                int64_t                                   value_head_size,
                                                int64_t                                   m_tile,
                                                HeadParallelAttentionScratchPlan &        plan) {
    using namespace head_parallel_attention_detail;

    plan = {};
    if (config.kv_sequence != kv_sequence || config.m_block <= 0 || config.n_block <= 0 || config.k_block <= 0 ||
        config.packed_a_element_bytes <= 0 || config.packed_b_element_bytes <= 0 || config.score_element_bytes <= 0 ||
        config.softmax_workspace_bytes < 0 || config.scratch_alignment_bytes <= 0 || q_sequence <= 0 ||
        kv_sequence <= 0 || qk_head_size <= 0 || value_head_size <= 0 || m_tile <= 0 || m_tile % config.m_block != 0) {
        return false;
    }

    int64_t mc    = 0;
    int64_t qk_kc = 0;
    int64_t qk_nc = 0;
    int64_t pv_kc = 0;
    int64_t pv_nc = 0;
    if (!CheckedCeilDivide(m_tile, config.m_block, mc) || !CheckedCeilDivide(qk_head_size, config.k_block, qk_kc) ||
        !CheckedCeilDivide(kv_sequence, config.n_block, qk_nc) ||
        !CheckedCeilDivide(kv_sequence, config.k_block, pv_kc) ||
        !CheckedCeilDivide(value_head_size, config.n_block, pv_nc)) {
        return false;
    }

    int64_t packed_a_block_bytes = 0;
    int64_t packed_b_block_bytes = 0;
    if (!CheckedMultiply3(config.packed_a_element_bytes, config.m_block, config.k_block, packed_a_block_bytes) ||
        !CheckedMultiply3(config.packed_b_element_bytes, config.n_block, config.k_block, packed_b_block_bytes)) {
        return false;
    }

    int64_t packed_k_bytes = 0;
    int64_t packed_v_bytes = 0;
    int64_t packed_q_bytes = 0;
    int64_t packed_p_bytes = 0;
    int64_t score_bytes    = 0;
    if (!CheckedMultiply3(qk_nc, qk_kc, packed_b_block_bytes, packed_k_bytes) ||
        !CheckedMultiply3(pv_nc, pv_kc, packed_b_block_bytes, packed_v_bytes) ||
        !CheckedMultiply3(mc, qk_kc, packed_a_block_bytes, packed_q_bytes) ||
        !CheckedMultiply3(mc, pv_kc, packed_a_block_bytes, packed_p_bytes) ||
        !CheckedMultiply3(m_tile, kv_sequence, config.score_element_bytes, score_bytes)) {
        return false;
    }

    int64_t softmax_cache_bytes = 0;
    if (!CheckedAlign(config.softmax_workspace_bytes, config.scratch_alignment_bytes, softmax_cache_bytes)) {
        return false;
    }

    const int64_t reuse_bytes     = std::max({ packed_q_bytes, packed_p_bytes, softmax_cache_bytes });
    int64_t       packed_v_offset = 0;
    int64_t       score_offset    = 0;
    int64_t       reuse_offset    = 0;
    int64_t       scratch_bytes   = 0;
    if (!AdvanceAligned(0, packed_k_bytes, config.scratch_alignment_bytes, packed_v_offset) ||
        !AdvanceAligned(packed_v_offset, packed_v_bytes, config.scratch_alignment_bytes, score_offset) ||
        !AdvanceAligned(score_offset, score_bytes, config.scratch_alignment_bytes, reuse_offset) ||
        !AdvanceAligned(reuse_offset, reuse_bytes, config.scratch_alignment_bytes, scratch_bytes)) {
        return false;
    }

    plan.m_tile              = m_tile;
    plan.packed_k_offset     = 0;
    plan.packed_v_offset     = packed_v_offset;
    plan.score_offset        = score_offset;
    plan.reuse_offset        = reuse_offset;
    plan.softmax_cache_bytes = softmax_cache_bytes;
    plan.scratch_bytes       = scratch_bytes;
    return true;
}

inline bool TrySelectHeadParallelAttentionScratchPlan(const HeadParallelAttentionKernelConfig & config,
                                                      const HeadParallelAttentionPlanRequest &  request,
                                                      HeadParallelAttentionScratchPlan &        plan) {
    using namespace head_parallel_attention_detail;

    plan = {};
    if (config.m_block <= 0 || request.q_sequence <= 0 || request.kv_sequence <= 0 || request.qk_head_size <= 0 ||
        request.value_head_size <= 0 || request.max_m_tile <= 0 || request.max_m_tile % config.m_block != 0 ||
        request.capacity_bytes <= 0) {
        return false;
    }

    // Scratch grows monotonically with M. Capacity selection first finds the
    // largest legal candidate; schedule scoring may choose a smaller one.
    int64_t candidate = std::min(request.q_sequence, request.max_m_tile);
    if (!CheckedAlign(candidate, config.m_block, candidate)) {
        return false;
    }
    candidate = std::max(candidate, config.m_block);

    HeadParallelAttentionScratchPlan minimum_plan;
    if (!TryPlanHeadParallelAttentionScratch(config, request.q_sequence, request.kv_sequence, request.qk_head_size,
                                             request.value_head_size, config.m_block, minimum_plan) ||
        minimum_plan.scratch_bytes > request.capacity_bytes) {
        return false;
    }

    int64_t low       = 1;
    int64_t high      = candidate / config.m_block;
    auto    best_plan = minimum_plan;
    while (low <= high) {
        const int64_t middle      = low + (high - low) / 2;
        const int64_t middle_tile = middle * config.m_block;

        HeadParallelAttentionScratchPlan candidate_plan;
        if (TryPlanHeadParallelAttentionScratch(config, request.q_sequence, request.kv_sequence, request.qk_head_size,
                                                request.value_head_size, middle_tile, candidate_plan) &&
            candidate_plan.scratch_bytes <= request.capacity_bytes) {
            best_plan = candidate_plan;
            low       = middle + 1;
        } else {
            high = middle - 1;
        }
    }

    plan = best_plan;
    return true;
}

inline bool TryGetHeadParallelAttentionWorkspaceBytes(int64_t   scratch_bytes,
                                                      int64_t   thread_count,
                                                      int64_t & workspace_bytes) {
    return scratch_bytes >= 0 && thread_count > 0 &&
           head_parallel_attention_detail::CheckedMultiply(scratch_bytes, thread_count, workspace_bytes);
}

struct HeadParallelAttentionProblem {
    int64_t q_batch{ 0 };
    int64_t kv_batch{ 0 };
    int64_t q_heads{ 0 };
    int64_t kv_heads{ 0 };
    int64_t q_sequence{ 0 };
    int64_t kv_sequence{ 0 };
    int64_t qk_head_size{ 0 };
    int64_t value_head_size{ 0 };
    int64_t q_hidden_size{ 0 };
    int64_t k_hidden_size{ 0 };
    int64_t v_hidden_size{ 0 };
    int64_t output_hidden_size{ 0 };
    int64_t thread_count{ 0 };
    int64_t max_tensor_element_bytes{ 0 };
};

struct HeadParallelQTaskRange {
    int64_t begin{ 0 };
    int64_t end{ 0 };
};

struct HeadParallelQRowTileRange {
    int64_t begin{ 0 };
    int64_t end{ 0 };
};

struct HeadParallelQRowSplitWork {
    HeadParallelQTaskRange    whole_q_tasks{};
    int64_t                   remainder_q_task_begin{ 0 };
    int64_t                   tiles_per_q_task{ 0 };
    HeadParallelQRowTileRange remainder_tiles{};
};

inline bool CanRunHeadParallelAttentionProblem(const HeadParallelAttentionProblem & problem) {
    if (problem.q_batch <= 0 || problem.kv_batch <= 0 || problem.q_heads <= 0 || problem.kv_heads <= 0 ||
        problem.q_sequence <= 0 || problem.kv_sequence <= 0 || problem.qk_head_size <= 0 ||
        problem.value_head_size <= 0 || problem.q_hidden_size <= 0 || problem.k_hidden_size <= 0 ||
        problem.v_hidden_size <= 0 || problem.output_hidden_size <= 0 || problem.thread_count <= 0 ||
        problem.max_tensor_element_bytes <= 0) {
        return false;
    }

    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    if (problem.q_heads > kMax / problem.qk_head_size ||
        problem.q_hidden_size != problem.q_heads * problem.qk_head_size ||
        problem.kv_heads > kMax / problem.qk_head_size ||
        problem.k_hidden_size != problem.kv_heads * problem.qk_head_size ||
        problem.kv_heads > kMax / problem.value_head_size ||
        problem.v_hidden_size != problem.kv_heads * problem.value_head_size ||
        problem.q_heads > kMax / problem.value_head_size ||
        problem.output_hidden_size != problem.q_heads * problem.value_head_size ||
        problem.q_batch > kMax / problem.q_heads) {
        return false;
    }

    const auto tensor_fits = [=](int64_t batch, int64_t sequence, int64_t hidden_size) {
        return sequence <= kMax / hidden_size && batch <= kMax / (sequence * hidden_size) &&
               batch * sequence * hidden_size <= kMax / problem.max_tensor_element_bytes;
    };
    return tensor_fits(problem.q_batch, problem.q_sequence, problem.q_hidden_size) &&
           tensor_fits(problem.kv_batch, problem.kv_sequence, problem.k_hidden_size) &&
           tensor_fits(problem.kv_batch, problem.kv_sequence, problem.v_hidden_size) &&
           tensor_fits(problem.q_batch, problem.q_sequence, problem.output_hidden_size);
}

inline bool CanUseHeadParallelAttention(const HeadParallelAttentionProblem & problem,
                                        const AttentionKVRoute &             kv_route) {
    if (!CanRunHeadParallelAttentionProblem(problem) ||
        problem.kv_batch > std::numeric_limits<int64_t>::max() / problem.kv_heads) {
        return false;
    }
    return IsValidAttentionKVRoute(kv_route, problem.q_batch * problem.q_heads, problem.kv_batch * problem.kv_heads);
}

inline int64_t GetHeadParallelQTaskCount(const HeadParallelAttentionProblem & problem) {
    if (problem.q_batch <= 0 || problem.q_heads <= 0 ||
        problem.q_batch > std::numeric_limits<int64_t>::max() / problem.q_heads) {
        return 0;
    }
    return problem.q_batch * problem.q_heads;
}

// Returns a KV-grouped permutation only when multiple Q tasks share a KV
// slice. An empty result means the route is injective and natural Q-task order
// should be used.
inline std::vector<int64_t> BuildHeadParallelKVGroupedQTaskOrder(const AttentionKVRoute & kv_route) {
    const int64_t        q_task_count = kv_route.QTaskCount();
    std::vector<int64_t> q_task_order(static_cast<size_t>(q_task_count));
    std::iota(q_task_order.begin(), q_task_order.end(), int64_t{ 0 });
    std::stable_sort(q_task_order.begin(), q_task_order.end(),
                     [&](int64_t lhs, int64_t rhs) { return kv_route.KVKey(lhs) < kv_route.KVKey(rhs); });
    if (std::adjacent_find(q_task_order.begin(), q_task_order.end(), [&](int64_t lhs, int64_t rhs) {
            return kv_route.KVKey(lhs) == kv_route.KVKey(rhs);
        }) == q_task_order.end()) {
        q_task_order.clear();
    }
    return q_task_order;
}

inline HeadParallelQTaskRange GetHeadParallelQTaskRange(const HeadParallelAttentionProblem & problem,
                                                        int64_t                              thread_id) {
    if (problem.thread_count <= 0 || thread_id < 0 || thread_id >= problem.thread_count) {
        return { 0, 0 };
    }

    const int64_t task_count  = GetHeadParallelQTaskCount(problem);
    const int64_t base_tasks  = task_count / problem.thread_count;
    const int64_t extra_tasks = task_count % problem.thread_count;
    const int64_t begin       = thread_id * base_tasks + std::min<int64_t>(thread_id, extra_tasks);
    const int64_t end         = begin + base_tasks + static_cast<int64_t>(thread_id < extra_tasks);
    return { begin, end };
}

inline int64_t GetHeadParallelQRowTileCount(const HeadParallelAttentionProblem & problem, int64_t m_tile) {
    if (m_tile <= 0 || problem.q_sequence <= 0) {
        return 0;
    }
    return problem.q_sequence / m_tile + static_cast<int64_t>(problem.q_sequence % m_tile != 0);
}

inline bool CanUseHeadParallelQRowSplit(const HeadParallelAttentionProblem & problem, int64_t m_tile) {
    if (problem.thread_count <= 0) {
        return false;
    }

    const int64_t q_task_count      = GetHeadParallelQTaskCount(problem);
    const int64_t remainder_q_tasks = q_task_count % problem.thread_count;
    const int64_t tiles_per_q_task  = GetHeadParallelQRowTileCount(problem, m_tile);
    if (q_task_count <= 0 || remainder_q_tasks <= 0 || tiles_per_q_task <= 1 ||
        remainder_q_tasks > std::numeric_limits<int64_t>::max() / tiles_per_q_task) {
        return false;
    }

    // Splitting only helps when it lowers the maximum number of remainder
    // tiles on the critical worker. Otherwise it merely duplicates PackK/V.
    const int64_t total_remainder_tiles = remainder_q_tasks * tiles_per_q_task;
    const int64_t max_tiles_per_thread  = total_remainder_tiles / problem.thread_count +
                                         static_cast<int64_t>(total_remainder_tiles % problem.thread_count != 0);
    return max_tiles_per_thread < tiles_per_q_task;
}

inline int64_t GetHeadParallelQRowSplitActiveThreadCount(const HeadParallelAttentionProblem & problem, int64_t m_tile) {
    if (m_tile <= 0 || problem.q_sequence <= 0 || problem.thread_count <= 0) {
        return 0;
    }
    const int64_t q_task_count = GetHeadParallelQTaskCount(problem);
    if (q_task_count <= 0) {
        return 0;
    }

    if (!CanUseHeadParallelQRowSplit(problem, m_tile)) {
        return std::min(problem.thread_count, q_task_count);
    }

    if (q_task_count >= problem.thread_count) {
        return problem.thread_count;
    }

    const int64_t tiles_per_q_task = GetHeadParallelQRowTileCount(problem, m_tile);
    return std::min(problem.thread_count, q_task_count * tiles_per_q_task);
}

inline bool TryResolveHeadParallelQRowSplitWork(const HeadParallelAttentionProblem & problem,
                                                int64_t                              m_tile,
                                                int64_t                              thread_id,
                                                HeadParallelQRowSplitWork &          work) {
    work = {};
    if (!CanUseHeadParallelQRowSplit(problem, m_tile) || thread_id < 0 || thread_id >= problem.thread_count) {
        return false;
    }

    const int64_t q_task_count      = GetHeadParallelQTaskCount(problem);
    const int64_t whole_q_tasks     = q_task_count / problem.thread_count;
    const int64_t remainder_q_tasks = q_task_count % problem.thread_count;

    work.whole_q_tasks.begin    = thread_id * whole_q_tasks;
    work.whole_q_tasks.end      = work.whole_q_tasks.begin + whole_q_tasks;
    work.remainder_q_task_begin = whole_q_tasks * problem.thread_count;
    work.tiles_per_q_task       = GetHeadParallelQRowTileCount(problem, m_tile);

    const int64_t total_remainder_tiles = remainder_q_tasks * work.tiles_per_q_task;
    const int64_t base_tiles            = total_remainder_tiles / problem.thread_count;
    const int64_t extra_tiles           = total_remainder_tiles % problem.thread_count;
    work.remainder_tiles.begin          = thread_id * base_tiles + std::min(thread_id, extra_tiles);
    work.remainder_tiles.end = work.remainder_tiles.begin + base_tiles + static_cast<int64_t>(thread_id < extra_tiles);
    return work.whole_q_tasks.begin >= 0 && work.whole_q_tasks.end <= work.remainder_q_task_begin &&
           work.remainder_q_task_begin + remainder_q_tasks == q_task_count && work.remainder_tiles.begin >= 0 &&
           work.remainder_tiles.begin <= work.remainder_tiles.end && work.remainder_tiles.end <= total_remainder_tiles;
}

struct HeadParallelAttentionScheduleCost {
    int64_t critical_rows{ 0 };
    int64_t critical_tile_calls{ 0 };
    int64_t total_tile_calls{ 0 };
    int64_t score_tile_bytes{ 0 };
    int64_t scratch_bytes{ 0 };
};

inline bool TryEstimateHeadParallelAttentionScheduleCost(const HeadParallelAttentionKernelConfig & config,
                                                         const HeadParallelAttentionProblem &      problem,
                                                         int64_t                                   m_tile,
                                                         int64_t                                   scratch_bytes,
                                                         HeadParallelAttentionScheduleCost &       cost) {
    using namespace head_parallel_attention_detail;

    cost = {};
    if (!CanRunHeadParallelAttentionProblem(problem) || config.m_block <= 0 || config.score_element_bytes <= 0 ||
        m_tile <= 0 || m_tile % config.m_block != 0 || scratch_bytes <= 0) {
        return false;
    }

    const int64_t q_task_count     = GetHeadParallelQTaskCount(problem);
    const int64_t tiles_per_q_task = GetHeadParallelQRowTileCount(problem, m_tile);
    if (q_task_count <= 0 || tiles_per_q_task <= 0 ||
        !CheckedMultiply(q_task_count, tiles_per_q_task, cost.total_tile_calls) ||
        !CheckedMultiply3(m_tile, problem.kv_sequence, config.score_element_bytes, cost.score_tile_bytes)) {
        return false;
    }
    cost.scratch_bytes = scratch_bytes;

    if (CanUseHeadParallelQRowSplit(problem, m_tile)) {
        // Mirror the row ownership policy without duplicating the execution
        // loop or inspecting KV routing. The prefix gives the exact number of
        // logical Q rows covered by a flattened remainder-tile interval.
        const auto rows_before_flat_tile = [&](int64_t flat_tile, int64_t & rows) {
            if (flat_tile < 0) {
                return false;
            }
            const int64_t complete_q_tasks = flat_tile / tiles_per_q_task;
            const int64_t tile_in_q_task   = flat_tile % tiles_per_q_task;
            int64_t       complete_rows    = 0;
            int64_t       current_rows     = 0;
            return CheckedMultiply(complete_q_tasks, problem.q_sequence, complete_rows) &&
                   CheckedMultiply(tile_in_q_task, m_tile, current_rows) &&
                   CheckedAdd(complete_rows, std::min(current_rows, problem.q_sequence), rows);
        };

        for (int64_t thread_id = 0; thread_id < problem.thread_count; ++thread_id) {
            HeadParallelQRowSplitWork work;
            if (!TryResolveHeadParallelQRowSplitWork(problem, m_tile, thread_id, work)) {
                return false;
            }

            const int64_t whole_q_tasks        = work.whole_q_tasks.end - work.whole_q_tasks.begin;
            int64_t       thread_rows          = 0;
            int64_t       thread_calls         = 0;
            int64_t       remainder_rows_begin = 0;
            int64_t       remainder_rows_end   = 0;
            if (!CheckedMultiply(whole_q_tasks, problem.q_sequence, thread_rows) ||
                !CheckedMultiply(whole_q_tasks, tiles_per_q_task, thread_calls) ||
                !rows_before_flat_tile(work.remainder_tiles.begin, remainder_rows_begin) ||
                !rows_before_flat_tile(work.remainder_tiles.end, remainder_rows_end) ||
                !CheckedAdd(thread_rows, remainder_rows_end - remainder_rows_begin, thread_rows) ||
                !CheckedAdd(thread_calls, work.remainder_tiles.end - work.remainder_tiles.begin, thread_calls)) {
                return false;
            }

            cost.critical_rows       = std::max(cost.critical_rows, thread_rows);
            cost.critical_tile_calls = std::max(cost.critical_tile_calls, thread_calls);
        }
    } else {
        int64_t critical_q_tasks = 0;
        if (!CheckedCeilDivide(q_task_count, problem.thread_count, critical_q_tasks) ||
            !CheckedMultiply(critical_q_tasks, problem.q_sequence, cost.critical_rows) ||
            !CheckedMultiply(critical_q_tasks, tiles_per_q_task, cost.critical_tile_calls)) {
            return false;
        }
    }
    return cost.critical_rows > 0;
}

inline bool IsBetterHeadParallelAttentionSchedule(const HeadParallelAttentionScheduleCost & candidate,
                                                  int64_t                                   candidate_m_tile,
                                                  const HeadParallelAttentionScheduleCost & current,
                                                  int64_t                                   current_m_tile) {
    if (candidate.critical_rows != current.critical_rows) {
        return candidate.critical_rows < current.critical_rows;
    }
    const auto score_tile_distance = [](int64_t score_tile_bytes) {
        return score_tile_bytes >= kHeadParallelAttentionTargetScoreTileBytes ?
                   score_tile_bytes - kHeadParallelAttentionTargetScoreTileBytes :
                   kHeadParallelAttentionTargetScoreTileBytes - score_tile_bytes;
    };
    const int64_t candidate_score_distance = score_tile_distance(candidate.score_tile_bytes);
    const int64_t current_score_distance   = score_tile_distance(current.score_tile_bytes);
    if (candidate_score_distance != current_score_distance) {
        return candidate_score_distance < current_score_distance;
    }
    if (candidate.critical_tile_calls != current.critical_tile_calls) {
        return candidate.critical_tile_calls < current.critical_tile_calls;
    }
    if (candidate.total_tile_calls != current.total_tile_calls) {
        return candidate.total_tile_calls < current.total_tile_calls;
    }
    if (candidate.scratch_bytes != current.scratch_bytes) {
        return candidate.scratch_bytes < current.scratch_bytes;
    }
    return candidate_m_tile > current_m_tile;
}

inline bool TrySelectHeadParallelAttentionTilingPlan(const HeadParallelAttentionKernelConfig & config,
                                                     const HeadParallelAttentionProblem &      problem,
                                                     int64_t                                   capacity_bytes,
                                                     HeadParallelAttentionScratchPlan &        plan) {
    using namespace head_parallel_attention_detail;

    plan = {};
    if (!CanRunHeadParallelAttentionProblem(problem)) {
        return false;
    }

    const HeadParallelAttentionPlanRequest request{
        problem.q_sequence,
        problem.kv_sequence,
        problem.qk_head_size,
        problem.value_head_size,
        kHeadParallelAttentionMaxMTile,
        capacity_bytes,
    };
    HeadParallelAttentionScratchPlan capacity_plan;
    if (!TrySelectHeadParallelAttentionScratchPlan(config, request, capacity_plan)) {
        return false;
    }

    bool                              found = false;
    HeadParallelAttentionScheduleCost best_cost;
    HeadParallelAttentionScratchPlan  best_plan;
    for (int64_t m_tile = config.m_block; m_tile <= capacity_plan.m_tile;) {
        HeadParallelAttentionScratchPlan  candidate_plan;
        HeadParallelAttentionScheduleCost candidate_cost;
        if (!TryPlanHeadParallelAttentionScratch(config, request.q_sequence, request.kv_sequence, request.qk_head_size,
                                                 request.value_head_size, m_tile, candidate_plan) ||
            candidate_plan.scratch_bytes > request.capacity_bytes ||
            !TryEstimateHeadParallelAttentionScheduleCost(config, problem, m_tile, candidate_plan.scratch_bytes,
                                                          candidate_cost)) {
            return false;
        }

        if (!found || IsBetterHeadParallelAttentionSchedule(candidate_cost, m_tile, best_cost, best_plan.m_tile)) {
            found     = true;
            best_cost = candidate_cost;
            best_plan = candidate_plan;
        }

        if (m_tile == capacity_plan.m_tile) {
            break;
        }
        int64_t next_m_tile = 0;
        if (!CheckedAdd(m_tile, config.m_block, next_m_tile)) {
            return false;
        }
        m_tile = next_m_tile;
    }

    if (!found) {
        return false;
    }
    plan = best_plan;
    return true;
}

}  // namespace spacemit::operators
