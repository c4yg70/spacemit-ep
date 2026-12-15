// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "framework/spine_graph_partitioning.h"
#include "utils/utils.h"

namespace spacemit::framework {

namespace {

// Build the exact induced subgraph for one candidate partition, sharing immutable
// initializer payloads without copying tensor bytes. Used to verify that
// neighbor-dependent predicates still hold once partition boundaries sever
// external producer/consumer edges.
std::unique_ptr<SpineGraph> ExtractPartitionSubgraph(const SpineGraph &          source,
                                                     const std::vector<size_t> & partition,
                                                     std::vector<size_t> &       orig_indices) {
    ::spacemit::utils::spine_hash_set<size_t> member_set(partition.begin(), partition.end());
    orig_indices.clear();
    orig_indices.reserve(member_set.size());
    for (size_t idx : source.GetSpineNodesInTopologicalOrder()) {
        if (member_set.count(idx)) {
            orig_indices.push_back(idx);
        }
    }

    auto sub      = std::make_unique<SpineGraph>();
    sub->Source() = source.Source();
    sub->SetName(source.Name());

    ::spacemit::utils::spine_hash_map<const SpineTensor *, SpineTensor *> tensor_map;
    ::spacemit::utils::spine_hash_set<const SpineTensor *>                added_inputs;
    ::spacemit::utils::spine_hash_set<const SpineTensor *>                added_outputs;

    auto clone_tensor = [&](const SpineTensor * src) -> SpineTensor * {
        if (!src || !src->Exists()) {
            return nullptr;
        }
        if (auto it = tensor_map.find(src); it != tensor_map.end()) {
            return it->second;
        }
        auto owned = std::make_unique<SpineTensor>(src->Name());
        if (src->GetDeclaredType()) {
            owned->CopyDeclaredTypeFrom(*src);
        } else {
            if (src->HasKnownRank()) {
                owned->SetDim(src->Dim());
            }
            try {
                owned->SetType(src->Type());
            } catch (const std::runtime_error &) {
            }
        }
        auto * dst = owned.get();
        sub->AddTensor(std::move(owned));
        tensor_map.emplace(src, dst);
        if (source.HasInitializer(src->Name()) || source.IsConstantInitializer(src->Name())) {
            sub->CopyInitializerFrom(source, src->Name());
        }
        return dst;
    };

    for (size_t sub_idx = 0; sub_idx < orig_indices.size(); ++sub_idx) {
        const auto * src_node = source.GetSpineNode(orig_indices[sub_idx]);
        auto         dst_node = std::make_unique<SpineNode>();
        dst_node->Name()      = src_node->Name();
        dst_node->OpType()    = src_node->OpType();
        dst_node->OpDomain()  = src_node->OpDomain();
        dst_node->SetSinceVersion(src_node->SinceVersion());
        dst_node->Attributes() = src_node->Attributes();

        dst_node->Inputs().reserve(src_node->Inputs().size());
        for (size_t i = 0; i < src_node->Inputs().size(); ++i) {
            const auto * src_tensor = src_node->Inputs()[i];
            auto *       dst_tensor = clone_tensor(src_tensor);
            dst_node->Inputs().push_back(dst_tensor);
            if (!dst_tensor) {
                continue;
            }
            dst_tensor->AddConsumer(SpineNodeArg(dst_node.get(), i, false));
            const auto * prod = src_tensor->GetProducer().GetNode();
            if (!source.IsConstantInitializer(src_tensor->Name()) && (!prod || !member_set.count(prod->Index()))) {
                if (added_inputs.insert(src_tensor).second) {
                    sub->AddGraphInputs(dst_tensor);
                }
            }
        }

        dst_node->Outputs().reserve(src_node->Outputs().size());
        for (size_t i = 0; i < src_node->Outputs().size(); ++i) {
            const auto * src_tensor = src_node->Outputs()[i];
            auto *       dst_tensor = clone_tensor(src_tensor);
            dst_node->Outputs().push_back(dst_tensor);
            if (!dst_tensor) {
                continue;
            }
            dst_tensor->SetProducer(SpineNodeArg(dst_node.get(), i, true));
            bool exported = const_cast<SpineTensor *>(src_tensor)->IsGraphOutput();
            if (!exported) {
                for (const auto & consumer : const_cast<SpineTensor *>(src_tensor)->GetConsumers()) {
                    if (consumer.GetNode() && !member_set.count(consumer.GetNode()->Index())) {
                        exported = true;
                        break;
                    }
                }
            }
            if (exported && added_outputs.insert(src_tensor).second) {
                sub->AddGraphOutputs(dst_tensor);
            }
        }

        sub->AddNode(std::move(dst_node));
    }
    return sub;
}

std::vector<std::vector<size_t>> RunGraphPartitioningPass(
    const SpineGraph &                                                                     graph,
    const std::function<std::pair<bool, int64_t>(const SpineNode *, const SpineGraph &)> & IsNodeSupported,
    bool                                                                                   prefer_whole_graph) {
    constexpr int64_t min_score_threshold                = 10;
    constexpr int64_t fuse_node_set_max_iterations       = 8;
    constexpr int64_t fuse_node_set_max_downstream_nodes = 8;
    const auto &      node_indices                       = graph.GetSpineNodesInTopologicalOrder();
    size_t            node_id_bound                      = 0;
    for (auto idx : node_indices) {
        node_id_bound = std::max(node_id_bound, idx + 1);
    }
    std::vector<int64_t>                                   node_owner(node_id_bound, -1);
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

    // Verify that contracting `merge_parts` into a single supernode preserves
    // acyclicity of the entire quotient DAG (no self-cycles or cross-partition cycles).
    auto is_quotient_merge_acyclic = [&](const ::spacemit::utils::spine_hash_set<size_t> & merge_parts) {
        std::vector<uint8_t> visited_part(supported_node_set_vecs.size(), 0);
        std::vector<uint8_t> visited_node(node_id_bound, 0);
        std::vector<size_t>  part_stack;
        std::vector<size_t>  node_stack;

        auto visit_target = [&](size_t out_idx, bool reject_merged) {
            const int64_t out_part = node_owner[out_idx];
            if (out_part >= 0) {
                const auto p = static_cast<size_t>(out_part);
                if (merge_parts.count(p)) {
                    return !reject_merged;
                }
                if (!visited_part[p]) {
                    visited_part[p] = 1;
                    part_stack.push_back(p);
                }
            } else if (!visited_node[out_idx]) {
                visited_node[out_idx] = 1;
                node_stack.push_back(out_idx);
            }
            return true;
        };

        for (auto p : merge_parts) {
            for (auto node_idx : supported_node_vecs[p]) {
                const auto * node = graph.GetSpineNode(node_idx);
                for (const auto * output_node : node->GetOutputNodes()) {
                    visit_target(output_node->Index(), /*reject_merged=*/false);
                }
            }
        }

        while (!part_stack.empty() || !node_stack.empty()) {
            while (!part_stack.empty()) {
                const auto p = part_stack.back();
                part_stack.pop_back();
                for (auto node_idx : supported_node_vecs[p]) {
                    const auto * node = graph.GetSpineNode(node_idx);
                    for (const auto * output_node : node->GetOutputNodes()) {
                        if (!visit_target(output_node->Index(), /*reject_merged=*/true)) {
                            return false;
                        }
                    }
                }
            }
            while (!node_stack.empty()) {
                const auto u = node_stack.back();
                node_stack.pop_back();
                const auto * node = graph.GetSpineNode(u);
                for (const auto * output_node : node->GetOutputNodes()) {
                    if (!visit_target(output_node->Index(), /*reject_merged=*/true)) {
                        return false;
                    }
                }
            }
        }
        return true;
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
                    node_owner[node_idx] = last_related_index;
                } else {
                    supported_node_set_vecs.push_back(::spacemit::utils::spine_hash_set<size_t>());
                    supported_node_set_vecs.back().insert(node_idx);
                    supported_node_vecs.push_back(absl::InlinedVector<size_t, 32>());
                    supported_node_vecs.back().push_back(node_idx);
                    supported_node_vecs_scores.push_back(score);
                    node_owner[node_idx] = static_cast<int64_t>(supported_node_set_vecs.size() - 1);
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

    // Compute per-node CPU-barrier reachability so we avoid pulling a
    // non-CPU-ancestor branch into an upstream partition that must run before
    // a CPU op whose output later reconverges with that branch.
    const size_t                       cpu_count = not_support_node_set.size();
    const size_t                       cpu_words = (cpu_count + 63) / 64;
    std::vector<std::vector<uint64_t>> part_reaches_cpu;
    std::vector<std::vector<uint64_t>> part_desc_reached_by_cpu;
    if (cpu_words > 0) {
        std::vector<int64_t> cpu_bit(node_id_bound, -1);
        size_t               next_bit = 0;
        for (auto node_idx : node_indices) {
            if (not_support_node_set.count(node_idx)) {
                cpu_bit[node_idx] = static_cast<int64_t>(next_bit++);
            }
        }
        auto or_words = [&](std::vector<uint64_t> & dst, const std::vector<uint64_t> & src) {
            for (size_t w = 0; w < cpu_words; ++w) {
                dst[w] |= src[w];
            }
        };
        std::vector<std::vector<uint64_t>> reaches_cpu(node_id_bound, std::vector<uint64_t>(cpu_words, 0));
        std::vector<std::vector<uint64_t>> reached_by_cpu(node_id_bound, std::vector<uint64_t>(cpu_words, 0));
        std::vector<std::vector<uint64_t>> desc_reached_by_cpu(node_id_bound, std::vector<uint64_t>(cpu_words, 0));

        for (auto it = node_indices.rbegin(); it != node_indices.rend(); ++it) {
            const auto   u    = *it;
            const auto * node = graph.GetSpineNode(u);
            for (const auto * out : node->GetOutputNodes()) {
                const auto v = out->Index();
                if (cpu_bit[v] >= 0) {
                    const auto b = static_cast<size_t>(cpu_bit[v]);
                    reaches_cpu[u][b / 64] |= (uint64_t{ 1 } << (b % 64));
                }
                or_words(reaches_cpu[u], reaches_cpu[v]);
            }
        }
        for (auto u : node_indices) {
            const auto * node = graph.GetSpineNode(u);
            for (const auto * in : node->GetInputNodes()) {
                const auto p = in->Index();
                if (cpu_bit[p] >= 0) {
                    const auto b = static_cast<size_t>(cpu_bit[p]);
                    reached_by_cpu[u][b / 64] |= (uint64_t{ 1 } << (b % 64));
                }
                or_words(reached_by_cpu[u], reached_by_cpu[p]);
            }
        }
        for (auto it = node_indices.rbegin(); it != node_indices.rend(); ++it) {
            const auto   u    = *it;
            const auto * node = graph.GetSpineNode(u);
            or_words(desc_reached_by_cpu[u], reached_by_cpu[u]);
            for (const auto * out : node->GetOutputNodes()) {
                or_words(desc_reached_by_cpu[u], desc_reached_by_cpu[out->Index()]);
            }
        }

        part_reaches_cpu.assign(supported_node_vecs.size(), std::vector<uint64_t>(cpu_words, 0));
        part_desc_reached_by_cpu.assign(supported_node_vecs.size(), std::vector<uint64_t>(cpu_words, 0));
        for (size_t p = 0; p < supported_node_vecs.size(); ++p) {
            for (auto u : supported_node_vecs[p]) {
                or_words(part_reaches_cpu[p], reaches_cpu[u]);
                or_words(part_desc_reached_by_cpu[p], desc_reached_by_cpu[u]);
            }
        }
    }

    auto has_cpu_reconvergence_conflict = [&](size_t upstream_part, size_t downstream_part) {
        for (size_t w = 0; w < cpu_words; ++w) {
            const uint64_t extra_cpu = part_reaches_cpu[upstream_part][w] & ~part_reaches_cpu[downstream_part][w];
            if ((extra_cpu & part_desc_reached_by_cpu[downstream_part][w]) != 0) {
                return true;
            }
        }
        return false;
    };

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
                            if (!has_cpu_reconvergence_conflict(j, i)) {
                                fusion_set_idx.insert(j);
                                check_dependtent = false;
                            }
                            break;
                        }
                    }
                }
                if (check_dependtent) {
                    dependtent_node_set.insert(node_idx);
                }
            }

            ::spacemit::utils::spine_hash_set<size_t> selected_fusion_idx;
            bool                                      check_fused = false;
            if (!fusion_set_idx.empty()) {
                ::spacemit::utils::spine_hash_set<size_t> all_parts = fusion_set_idx;
                all_parts.insert(i);
                if (is_quotient_merge_acyclic(all_parts)) {
                    selected_fusion_idx = fusion_set_idx;
                    check_fused         = true;
                } else if (fusion_set_idx.size() > 1) {
                    // When one upstream cluster (e.g. a shared mask) cannot merge
                    // acyclically, still greedily merge the maximal acyclic subset,
                    // preferring closer (deeper) producers first.
                    std::vector<std::pair<int64_t, size_t>> ordered_candidates;
                    ordered_candidates.reserve(fusion_set_idx.size());
                    for (auto cand : fusion_set_idx) {
                        int64_t cand_max_depth = std::numeric_limits<int64_t>::min();
                        for (auto nidx : supported_node_vecs[cand]) {
                            cand_max_depth = std::max(cand_max_depth, node_to_depth_map[nidx]);
                        }
                        ordered_candidates.emplace_back(cand_max_depth, cand);
                    }
                    std::sort(ordered_candidates.begin(), ordered_candidates.end(),
                              [](const auto & lhs, const auto & rhs) {
                                  return lhs.first != rhs.first ? lhs.first > rhs.first : lhs.second > rhs.second;
                              });
                    ::spacemit::utils::spine_hash_set<size_t> trial_parts;
                    trial_parts.insert(i);
                    for (const auto & [depth_val, cand] : ordered_candidates) {
                        (void) depth_val;
                        trial_parts.insert(cand);
                        if (is_quotient_merge_acyclic(trial_parts)) {
                            selected_fusion_idx.insert(cand);
                        } else {
                            trial_parts.erase(cand);
                        }
                    }
                    check_fused = !selected_fusion_idx.empty();
                }
            }

            if (check_fused) {
                early_stop = false;
                selected_fusion_idx.insert(i);
                std::vector<size_t> fusion_set_idx_ordered(selected_fusion_idx.begin(), selected_fusion_idx.end());
                std::sort(fusion_set_idx_ordered.begin(), fusion_set_idx_ordered.end());
                auto sel_fusion_idx = fusion_set_idx_ordered[0];
                for (auto fusion_idx : fusion_set_idx_ordered) {
                    if (fusion_idx == sel_fusion_idx) {
                        continue;
                    }
                    for (auto nidx : supported_node_vecs[fusion_idx]) {
                        node_owner[nidx] = static_cast<int64_t>(sel_fusion_idx);
                    }
                    for (size_t w = 0; w < cpu_words; ++w) {
                        part_reaches_cpu[sel_fusion_idx][w] |= part_reaches_cpu[fusion_idx][w];
                        part_desc_reached_by_cpu[sel_fusion_idx][w] |= part_desc_reached_by_cpu[fusion_idx][w];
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

    // Clear ownership for partitions below the admission threshold before
    // attaching constant-only predecessors, so quotient reachability reflects
    // the exact partitions handed to ORT.
    for (size_t i = 0; i < supported_node_vecs.size(); i++) {
        if (supported_node_vecs_scores[i] < min_score_threshold) {
            for (auto node_idx : supported_node_vecs[i]) {
                node_owner[node_idx] = -1;
            }
        }
    }

    auto can_attach_constant_to_partition = [&](size_t const_idx, size_t part_idx) {
        std::vector<uint8_t> visited_part(supported_node_set_vecs.size(), 0);
        std::vector<uint8_t> visited_node(node_id_bound, 0);
        std::vector<size_t>  part_stack;
        std::vector<size_t>  node_stack;

        auto visit_target = [&](size_t out_idx, bool reject_part) {
            const int64_t out_part = node_owner[out_idx];
            if (out_part >= 0) {
                const auto p = static_cast<size_t>(out_part);
                if (p == part_idx) {
                    return !reject_part;
                }
                if (!visited_part[p]) {
                    visited_part[p] = 1;
                    part_stack.push_back(p);
                }
            } else if (!visited_node[out_idx]) {
                visited_node[out_idx] = 1;
                node_stack.push_back(out_idx);
            }
            return true;
        };

        const auto * const_node = graph.GetSpineNode(const_idx);
        for (const auto * output_node : const_node->GetOutputNodes()) {
            visit_target(output_node->Index(), /*reject_part=*/false);
        }

        while (!part_stack.empty() || !node_stack.empty()) {
            while (!part_stack.empty()) {
                const auto p = part_stack.back();
                part_stack.pop_back();
                for (auto node_idx : supported_node_vecs[p]) {
                    const auto * node = graph.GetSpineNode(node_idx);
                    for (const auto * output_node : node->GetOutputNodes()) {
                        if (!visit_target(output_node->Index(), /*reject_part=*/true)) {
                            return false;
                        }
                    }
                }
            }
            while (!node_stack.empty()) {
                const auto u = node_stack.back();
                node_stack.pop_back();
                const auto * node = graph.GetSpineNode(u);
                for (const auto * output_node : node->GetOutputNodes()) {
                    if (!visit_target(output_node->Index(), /*reject_part=*/true)) {
                        return false;
                    }
                }
            }
        }
        return true;
    };

    for (size_t i = 0; i < supported_node_vecs.size(); i++) {
        if (supported_node_vecs_scores[i] >= min_score_threshold) {
            auto & cur_supported_node_set         = supported_node_set_vecs[i];
            auto & cur_supported_node_vec         = supported_node_vecs[i];
            auto & cur_supported_node_vecs_scores = supported_node_vecs_scores[i];

            ::spacemit::utils::spine_hash_set<size_t> del_output_node_set;
            for (auto node_idx : cur_supported_node_set) {
                const auto * node(graph.GetSpineNode(node_idx));
                if (node->OpType() != "Shape") {
                    continue;
                }
                bool has_internal_consumer = false;
                bool has_external_consumer = false;
                for (const auto * output_node : node->GetOutputNodes()) {
                    if (cur_supported_node_set.count(output_node->Index())) {
                        has_internal_consumer = true;
                    } else {
                        has_external_consumer = true;
                    }
                }
                if (has_external_consumer && !has_internal_consumer) {
                    del_output_node_set.insert(node_idx);
                    node_owner[node_idx] = -1;
                }
            }

            final_supported_node_vecs.push_back(std::vector<size_t>());
            std::vector<size_t> attached_constants;
            for (auto node_idx : cur_supported_node_vec) {
                if (del_output_node_set.count(node_idx)) {
                    continue;
                }
                const auto * node(graph.GetSpineNode(node_idx));
                for (const auto * input_node : node->GetInputNodes()) {
                    auto input_node_idx = input_node->Index();
                    if (non_control_node_set.count(input_node_idx) &&
                        can_attach_constant_to_partition(input_node_idx, i)) {
                        final_supported_node_vecs.back().push_back(input_node_idx);
                        attached_constants.push_back(input_node_idx);
                        node_owner[input_node_idx] = static_cast<int64_t>(i);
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
            cur_supported_node_vec.insert(cur_supported_node_vec.end(), attached_constants.begin(),
                                          attached_constants.end());
        }
    }

    return final_supported_node_vecs;
}

}  // namespace

std::vector<std::vector<size_t>> GraphPartitioning(
    const SpineGraph &                                                                      graph,
    const std::function<std::pair<bool, int64_t>(const SpineNode *, const SpineGraph &)> && IsNodeSupported,
    bool                                                                                    prefer_whole_graph) {
    const size_t                              total_nodes = graph.GetSpineNodes().size();
    ::spacemit::utils::spine_hash_set<size_t> excluded_nodes;
    while (true) {
        auto partitions = RunGraphPartitioningPass(
            graph,
            [&](const SpineNode * node, const SpineGraph & current) {
                if (excluded_nodes.count(node->Index())) {
                    return std::make_pair(false, int64_t{ 0 });
                }
                return IsNodeSupported(node, current);
            },
            prefer_whole_graph);
        bool found_invalid = false;
        for (const auto & partition : partitions) {
            if (partition.size() == total_nodes) {
                continue;
            }
            std::vector<size_t> orig_indices;
            auto                sub = ExtractPartitionSubgraph(graph, partition, orig_indices);
            for (size_t sub_idx = 0; sub_idx < orig_indices.size(); ++sub_idx) {
                const auto * sub_node = sub->GetSpineNode(sub_idx);
                if (!IsNodeSupported(sub_node, *sub).first) {
                    if (excluded_nodes.insert(orig_indices[sub_idx]).second) {
                        found_invalid = true;
                    }
                }
            }
        }
        if (!found_invalid) {
            return partitions;
        }
    }
}

}  // namespace spacemit::framework
