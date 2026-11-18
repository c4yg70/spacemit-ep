// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "framework/spine_graph_partitioning.h"
#include "utils/utils.h"

namespace spacemit::framework {

std::vector<std::vector<size_t>> GraphPartitioning(
    const SpineGraph &                                                                      graph,
    const std::function<std::pair<bool, int64_t>(const SpineNode *, const SpineGraph &)> && IsNodeSupported,
    bool                                                                                    prefer_whole_graph) {
    constexpr int64_t                                      max_fusion_depth                   = 512;
    constexpr int64_t                                      max_check_depth                    = 32;
    constexpr int64_t                                      min_score_threshold                = 10;
    constexpr int64_t                                      fuse_node_set_max_iterations       = 8;
    constexpr int64_t                                      fuse_node_set_max_downstream_nodes = 8;
    const auto &                                           node_indices = graph.GetSpineNodesInTopologicalOrder();
    std::vector<absl::InlinedVector<size_t, 32>>           supported_node_vecs;
    std::vector<::spacemit::utils::spine_hash_set<size_t>> supported_node_set_vecs;
    std::vector<size_t>                                    supported_node_vecs_scores;
    std::vector<std::vector<size_t>>                       final_supported_node_vecs;
    ::spacemit::utils::spine_hash_set<size_t>              non_control_node_set;
    ::spacemit::utils::spine_hash_set<size_t>              not_support_node_set;
    ::spacemit::utils::spine_hash_map<size_t, int64_t>     node_to_depth_map;

    supported_node_vecs.reserve(node_indices.size());
    supported_node_set_vecs.reserve(node_indices.size());
    supported_node_vecs_scores.reserve(node_indices.size());
    node_to_depth_map.reserve(node_indices.size());
    int64_t max_depth = 0;

    auto find_top_related_index = [&](const SpineNode * node, int64_t last_related_index) {
        if (last_related_index >= 0) {
            auto & current_node_set = supported_node_set_vecs[last_related_index];
            bool   check_related    = !node->GetInputNodes().empty();
            for (const auto * input_node : node->GetInputNodes()) {
                auto input_node_idx = input_node->Index();
                if (current_node_set.count(input_node_idx) || non_control_node_set.count(input_node_idx)) {
                    //
                } else {
                    check_related = false;
                    break;
                }
            }
            if (check_related) {
                return last_related_index;
            }
        }

        int64_t cur_related_index = 0;
        for (; cur_related_index < supported_node_set_vecs.size(); cur_related_index++) {
            auto & current_node_set = supported_node_set_vecs[cur_related_index];
            bool   check_related    = !node->GetInputNodes().empty();
            for (const auto * input_node : node->GetInputNodes()) {
                auto input_node_idx = input_node->Index();
                if (current_node_set.count(input_node_idx) || non_control_node_set.count(input_node_idx)) {
                    //
                } else {
                    check_related = false;
                    break;
                }
            }
            if (check_related) {
                break;
            }
        }
        return cur_related_index;
    };

    auto check_constant_node = [&](const SpineNode * node) {
        bool is_constant_node = true;
        for (auto input_def : node->Inputs()) {
            if (input_def && !graph.IsConstantInitializer(input_def->Name())) {
                is_constant_node = false;
                break;
            }
        }
        return is_constant_node;
    };

    auto get_node_depth = [&](const SpineNode * node) {
        int64_t depth = -1;
        for (const auto * input_node : node->GetInputNodes()) {
            auto input_node_idx = input_node->Index();
            depth               = std::max(node_to_depth_map[input_node_idx], depth);
        }
        return depth + 1;
    };

    auto downstream_check = std::function<bool(::spacemit::utils::spine_hash_set<size_t> &, size_t, int64_t)>(nullptr);
    downstream_check      = [&](::spacemit::utils::spine_hash_set<size_t> & temp_fusion_set, size_t downstream_node_idx,
                           int64_t downstream_max_depth) {
        const auto * node(graph.GetSpineNode(downstream_node_idx));
        bool         check_acyclic = true;
        for (const auto * output_node : node->GetOutputNodes()) {
            auto output_node_idx = output_node->Index();
            if (temp_fusion_set.count(output_node_idx)) {
                return false;
            } else if (node_to_depth_map[output_node_idx] <= downstream_max_depth) {
                check_acyclic =
                    check_acyclic && downstream_check(temp_fusion_set, output_node_idx, downstream_max_depth);
            }
        }
        return check_acyclic;
    };

    int64_t last_related_index = -1;
    for (size_t i = 0; i < node_indices.size(); i++) {
        auto         node_idx = node_indices[i];
        const auto * node(graph.GetSpineNode(node_idx));

        node_to_depth_map[node_idx] = get_node_depth(node);
        max_depth                   = std::max(max_depth, node_to_depth_map[node_idx]);

        if (check_constant_node(node)) {
            // A constant-only predecessor still needs a representable operator.
            // Otherwise attaching it later would bypass the frontend's rejection.
            if (IsNodeSupported(node, graph).first) {
                non_control_node_set.insert(node_idx);
            } else {
                not_support_node_set.insert(node_idx);
            }
        } else {
            bool    supported = false;
            int64_t score     = 0;

            std::tie(supported, score) = IsNodeSupported(node, graph);

            if (supported) {
                last_related_index = find_top_related_index(node, last_related_index);

                if (supported_node_set_vecs.size() > last_related_index) {
                    supported_node_set_vecs[last_related_index].insert(node_idx);
                    supported_node_vecs[last_related_index].push_back(node_idx);
                    supported_node_vecs_scores[last_related_index] += score;
                } else {
                    supported_node_set_vecs.push_back(::spacemit::utils::spine_hash_set<size_t>());
                    supported_node_set_vecs.back().insert(node_idx);
                    supported_node_vecs.push_back(absl::InlinedVector<size_t, 32>());
                    supported_node_vecs.back().push_back(node_idx);
                    supported_node_vecs_scores.push_back(score);
                }
            } else {
                not_support_node_set.insert(node_idx);
            }
        }
    }

    // EPC needs one executable graph. If every node is supported, the entire
    // graph is convex regardless of shared-cache fanout or depth. Constant-only
    // nodes were checked above, but do not contribute to the admission score.
    bool all_nodes_supported = prefer_whole_graph && !node_indices.empty() && not_support_node_set.empty();
    if (all_nodes_supported) {
        size_t total_score = 0;
        for (const auto score : supported_node_vecs_scores) {
            total_score += std::min(score, static_cast<size_t>(min_score_threshold) - total_score);
            if (total_score >= min_score_threshold) {
                return { node_indices };
            }
        }
    }

    for (size_t fused_loop = 0; fused_loop < fuse_node_set_max_iterations; fused_loop++) {
        bool early_stop = true;
        for (size_t i = 0; i < supported_node_vecs.size(); i++) {
            auto & current_node_set = supported_node_set_vecs[i];
            if (current_node_set.size() == 0) {
                continue;
            }
            ::spacemit::utils::spine_hash_set<size_t> upstream_node_set;

            for (auto node_idx : current_node_set) {
                const auto * node(graph.GetSpineNode(node_idx));
                for (const auto * input_node : node->GetInputNodes()) {
                    auto input_node_idx = input_node->Index();
                    if (current_node_set.count(input_node_idx)) {
                        continue;
                    }
                    upstream_node_set.insert(input_node_idx);
                }
            }

            ::spacemit::utils::spine_hash_set<size_t> fusion_set_idx;
            ::spacemit::utils::spine_hash_set<size_t> dependtent_node_set;
            int64_t                                   upstream_min_depth = std::numeric_limits<int64_t>::max();
            int64_t                                   upstream_max_depth = std::numeric_limits<int64_t>::min();
            for (auto node_idx : upstream_node_set) {
                if (non_control_node_set.count(node_idx)) {
                    continue;
                }
                upstream_min_depth = std::min(upstream_min_depth, node_to_depth_map[node_idx]);
                upstream_max_depth = std::max(upstream_max_depth, node_to_depth_map[node_idx]);
                const auto * node(graph.GetSpineNode(node_idx));
                size_t       node_downstream_nodes = 0;
                bool         check_dependtent      = true;

                for (const auto * output_node : node->GetOutputNodes()) {
                    auto output_node_idx = output_node->Index();
                    node_downstream_nodes++;
                }
                if (node_downstream_nodes <= fuse_node_set_max_downstream_nodes) {
                    for (size_t j = 0; j < i; j++) {
                        auto & check_node_set = supported_node_set_vecs[j];
                        if (check_node_set.size() == 0) {
                            continue;
                        }
                        if (check_node_set.count(node_idx)) {
                            fusion_set_idx.insert(j);
                            check_dependtent = false;
                            break;
                        }
                    }
                }
                if (check_dependtent) {
                    dependtent_node_set.insert(node_idx);
                }
            }

            bool check_fused = fusion_set_idx.size() == 1 && dependtent_node_set.size() == 0;

            if (!check_fused && fusion_set_idx.size() >= 1 &&
                (upstream_max_depth - upstream_min_depth) <= max_fusion_depth) {
                ::spacemit::utils::spine_hash_set<size_t> temp_fusion_set(current_node_set.begin(),
                                                                          current_node_set.end());
                for (auto fusion_idx : fusion_set_idx) {
                    auto & check_node_set = supported_node_set_vecs[fusion_idx];
                    temp_fusion_set.insert(check_node_set.begin(), check_node_set.end());
                }

                for (auto node_idx : dependtent_node_set) {
                    upstream_max_depth = std::max(upstream_max_depth, node_to_depth_map[node_idx]);
                }

                for (auto node_idx : temp_fusion_set) {
                    const auto * node(graph.GetSpineNode(node_idx));
                    for (const auto * input_node : node->GetInputNodes()) {
                        auto input_node_idx = input_node->Index();
                        if (temp_fusion_set.count(input_node_idx)) {
                            //
                        } else {
                            upstream_max_depth = std::max(upstream_max_depth, node_to_depth_map[input_node_idx]);
                        }
                    }
                }

                check_fused = true;
                for (auto node_idx : temp_fusion_set) {
                    const auto * node(graph.GetSpineNode(node_idx));
                    for (const auto * output_node : node->GetOutputNodes()) {
                        auto output_node_idx = output_node->Index();
                        if (temp_fusion_set.count(output_node_idx)) {
                            //
                        } else {
                            auto output_node_depth = node_to_depth_map[output_node_idx];
                            if ((upstream_max_depth - output_node_depth) >= max_check_depth) {
                                check_fused = false;
                                break;
                            } else if (output_node_depth <= upstream_max_depth) {
                                check_fused = check_fused &&
                                              downstream_check(temp_fusion_set, output_node_idx, upstream_max_depth);
                            }
                        }
                    }

                    if (!check_fused) {
                        break;
                    }
                }
            }

            if (check_fused) {
                early_stop = false;
                fusion_set_idx.insert(i);
                std::vector<size_t> fusion_set_idx_ordered(fusion_set_idx.begin(), fusion_set_idx.end());
                std::sort(fusion_set_idx_ordered.begin(), fusion_set_idx_ordered.end());
                auto sel_fusion_idx = fusion_set_idx_ordered[0];
                for (auto fusion_idx : fusion_set_idx_ordered) {
                    if (fusion_idx == sel_fusion_idx) {
                        continue;
                    }
                    supported_node_set_vecs[sel_fusion_idx].insert(supported_node_set_vecs[fusion_idx].begin(),
                                                                   supported_node_set_vecs[fusion_idx].end());
                    supported_node_vecs[sel_fusion_idx].insert(supported_node_vecs[sel_fusion_idx].end(),
                                                               supported_node_vecs[fusion_idx].begin(),
                                                               supported_node_vecs[fusion_idx].end());
                    supported_node_vecs_scores[sel_fusion_idx] += supported_node_vecs_scores[fusion_idx];

                    supported_node_set_vecs[fusion_idx].clear();
                    supported_node_vecs[fusion_idx].clear();
                    supported_node_vecs_scores[fusion_idx] = 0;
                }
                continue;
            }
        }

        if (early_stop) {
            break;
        }
    }

    for (size_t i = 0; i < supported_node_vecs.size(); i++) {
        if (supported_node_vecs_scores[i] >= min_score_threshold) {
            auto & cur_supported_node_set         = supported_node_set_vecs[i];
            auto & cur_supported_node_vec         = supported_node_vecs[i];
            auto & cur_supported_node_vecs_scores = supported_node_vecs_scores[i];

            ::spacemit::utils::spine_hash_set<size_t> del_output_node_set;
            for (auto node_idx : cur_supported_node_set) {
                const auto * node(graph.GetSpineNode(node_idx));
                for (const auto * output_node : node->GetOutputNodes()) {
                    auto output_node_idx = output_node->Index();
                    if (cur_supported_node_set.count(output_node_idx)) {
                    } else if (node->OpType() == "Shape") {
                        del_output_node_set.insert(node_idx);
                    }
                }
            }

            final_supported_node_vecs.push_back(std::vector<size_t>());
            for (auto node_idx : cur_supported_node_vec) {
                const auto * node(graph.GetSpineNode(node_idx));
                for (const auto * input_node : node->GetInputNodes()) {
                    auto input_node_idx = input_node->Index();
                    if (non_control_node_set.count(input_node_idx)) {
                        final_supported_node_vecs.back().push_back(input_node_idx);
                        non_control_node_set.erase(input_node_idx);
                    }
                }
            }

            for (auto node_idx : cur_supported_node_vec) {
                if (del_output_node_set.count(node_idx)) {
                } else {
                    final_supported_node_vecs.back().push_back(node_idx);
                }
            }
        }
    }

    return final_supported_node_vecs;
}

}  // namespace spacemit::framework
