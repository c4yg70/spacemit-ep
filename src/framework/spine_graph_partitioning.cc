// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "framework/spine_graph_partitioning.h"
#include "utils/utils.h"

namespace spacemit::framework {

namespace {

// Indexed by original node ID, including gaps left by removed nodes. The graph
// is immutable during one capability query, even if verification forces retries.
struct PartitionNode {
    size_t                         rank;
    int64_t                        depth = 0;
    absl::InlinedVector<size_t, 2> inputs;
    absl::InlinedVector<size_t, 2> outputs;
};

struct PartitionGraphView {
    explicit PartitionGraphView(const SpineGraph & graph) : order(graph.GetSpineNodesInTopologicalOrder()) {
        if (order.empty()) {
            return;
        }
        nodes.resize(*std::max_element(order.begin(), order.end()) + 1);
        for (size_t rank = 0; rank < order.size(); ++rank) {
            const auto   id    = order[rank];
            const auto * node  = graph.GetSpineNode(id);
            auto &       entry = nodes[id];
            entry.rank         = rank;
            for (const auto * input : node->GetInputNodes()) {
                entry.inputs.push_back(input->Index());
                entry.depth = std::max(entry.depth, nodes[input->Index()].depth + 1);
            }
            for (const auto * output : node->GetOutputNodes()) {
                entry.outputs.push_back(output->Index());
            }
        }
    }

    std::vector<size_t>        order;
    std::vector<PartitionNode> nodes;
};

// The member list is already in source topological order. Share immutable
// initializer payloads while severing external producer/consumer edges.
std::unique_ptr<SpineGraph> ExtractPartitionSubgraph(const SpineGraph &          source,
                                                     const std::vector<size_t> & orig_indices) {
    ::spacemit::utils::spine_hash_set<size_t> member_set(orig_indices.begin(), orig_indices.end());
    auto                                      sub = std::make_unique<SpineGraph>();
    sub->Source()                                 = source.Source();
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

std::vector<std::vector<size_t>> RunGraphPartitioningPass(const SpineGraph &                            graph,
                                                          const PartitionGraphView &                    view,
                                                          const std::vector<std::pair<bool, int64_t>> & support,
                                                          bool prefer_whole_graph) {
    constexpr int64_t                                      min_score_threshold                = 10;
    constexpr int64_t                                      fuse_node_set_max_iterations       = 8;
    constexpr int64_t                                      fuse_node_set_max_downstream_nodes = 8;
    const auto &                                           node_indices                       = view.order;
    const auto                                             node_id_bound                      = view.nodes.size();
    std::vector<int64_t>                                   node_owner(node_id_bound, -1);
    std::vector<absl::InlinedVector<size_t, 32>>           supported_node_vecs;
    std::vector<::spacemit::utils::spine_hash_set<size_t>> supported_node_set_vecs;
    std::vector<size_t>                                    supported_node_vecs_scores;
    std::vector<std::vector<size_t>>                       final_supported_node_vecs;
    ::spacemit::utils::spine_hash_set<size_t>              non_control_node_set;
    ::spacemit::utils::spine_hash_set<size_t>              not_support_node_set;

    supported_node_vecs.reserve(node_indices.size());
    supported_node_set_vecs.reserve(node_indices.size());
    supported_node_vecs_scores.reserve(node_indices.size());

    auto find_top_related_index = [&](size_t id, int64_t last_related_index) -> int64_t {
        const auto &  inputs        = view.nodes[id].inputs;
        const int64_t new_partition = supported_node_vecs.size();
        if (inputs.empty()) {
            return new_partition;
        }
        int64_t owner = -1;
        for (auto input : inputs) {
            if (non_control_node_set.count(input)) {
                continue;
            }
            const auto current = node_owner[input];
            if (current < 0 || (owner >= 0 && current != owner)) {
                return new_partition;
            }
            owner = current;
        }
        // With only constant predecessors every partition matches. Preserve
        // the previous last-partition preference (or start at partition 0).
        return owner >= 0 ? owner : std::max<int64_t>(last_related_index, 0);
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

    int64_t last_related_index = -1;
    for (size_t i = 0; i < node_indices.size(); i++) {
        auto         node_idx = node_indices[i];
        const auto * node(graph.GetSpineNode(node_idx));

        const auto [supported, score] = support[node_idx];
        if (!supported) {
            not_support_node_set.insert(node_idx);
            continue;
        }
        if (check_constant_node(node)) {
            non_control_node_set.insert(node_idx);
            continue;
        }

        last_related_index = find_top_related_index(node_idx, last_related_index);
        if (static_cast<size_t>(last_related_index) == supported_node_vecs.size()) {
            supported_node_set_vecs.emplace_back();
            supported_node_vecs.emplace_back();
            supported_node_vecs_scores.push_back(0);
        }
        supported_node_set_vecs[last_related_index].insert(node_idx);
        supported_node_vecs[last_related_index].push_back(node_idx);
        supported_node_vecs_scores[last_related_index] += score;
        node_owner[node_idx] = last_related_index;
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
            const auto u = *it;
            for (auto v : view.nodes[u].outputs) {
                if (cpu_bit[v] >= 0) {
                    const auto b = static_cast<size_t>(cpu_bit[v]);
                    reaches_cpu[u][b / 64] |= (uint64_t{ 1 } << (b % 64));
                }
                or_words(reaches_cpu[u], reaches_cpu[v]);
            }
        }
        for (auto u : node_indices) {
            for (auto p : view.nodes[u].inputs) {
                if (cpu_bit[p] >= 0) {
                    const auto b = static_cast<size_t>(cpu_bit[p]);
                    reached_by_cpu[u][b / 64] |= (uint64_t{ 1 } << (b % 64));
                }
                or_words(reached_by_cpu[u], reached_by_cpu[p]);
            }
        }
        for (auto it = node_indices.rbegin(); it != node_indices.rend(); ++it) {
            const auto u = *it;
            or_words(desc_reached_by_cpu[u], reached_by_cpu[u]);
            for (auto v : view.nodes[u].outputs) {
                or_words(desc_reached_by_cpu[u], desc_reached_by_cpu[v]);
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

    // Each DFS vertex is either a partition or an unowned node. Keep a node
    // as its representative and look up ownership at the time of the search.
    std::vector<uint32_t> seen_parts(supported_node_vecs.size()), seen_nodes(node_id_bound);
    std::vector<size_t>   pending;
    uint32_t              generation   = 0;
    auto                  begin_search = [&]() {
        pending.clear();
        if (++generation == 0) {
            std::fill(seen_parts.begin(), seen_parts.end(), 0);
            std::fill(seen_nodes.begin(), seen_nodes.end(), 0);
            ++generation;
        }
    };
    auto enqueue = [&](size_t id) {
        const auto owner = node_owner[id];
        auto &     seen  = owner < 0 ? seen_nodes[id] : seen_parts[owner];
        if (seen != generation) {
            seen = generation;
            pending.push_back(id);
        }
    };

    // Only indirect returns to the contracted group make a cycle. Direct
    // internal edges are discarded by the caller when seeding the search.
    auto acyclic = [&](const auto & in_group, const auto & visit_partition) {
        auto visit = [&](const auto & targets) {
            for (auto id : targets) {
                const auto owner = node_owner[id];
                if (owner >= 0 && in_group(static_cast<size_t>(owner))) {
                    return false;
                }
                enqueue(id);
            }
            return true;
        };
        while (!pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            const auto owner = node_owner[id];
            const bool ok    = owner < 0 ? visit(view.nodes[id].outputs) : visit_partition(owner, visit);
            if (!ok) {
                return false;
            }
        }
        return true;
    };

    // Partitions only grow during fusion. Store destination nodes rather
    // than partition numbers so merging a downstream partition is cheap.
    std::vector<std::vector<size_t>> exits(supported_node_vecs.size());
    auto                             update_exits = [&](size_t p) {
        auto &     targets  = exits[p];
        const auto internal = [&](size_t v) {
            return node_owner[v] == static_cast<int64_t>(p);
        };
        targets.erase(std::remove_if(targets.begin(), targets.end(), internal), targets.end());
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    };
    for (size_t p = 0; p < supported_node_vecs.size(); ++p) {
        for (auto id : supported_node_vecs[p]) {
            const auto & out = view.nodes[id].outputs;
            exits[p].insert(exits[p].end(), out.begin(), out.end());
        }
        update_exits(p);
    }

    auto is_quotient_merge_acyclic = [&](const ::spacemit::utils::spine_hash_set<size_t> & merge_parts) {
        begin_search();
        auto in_group = [&](size_t p) {
            return merge_parts.count(p) != 0;
        };
        for (auto p : merge_parts) {
            for (auto id : exits[p]) {
                const auto owner = node_owner[id];
                if (owner < 0 || !in_group(owner)) {
                    enqueue(id);
                }
            }
        }
        return acyclic(in_group, [&](size_t p, const auto & visit) { return visit(exits[p]); });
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
                for (auto input_node_idx : view.nodes[node_idx].inputs) {
                    if (current_node_set.count(input_node_idx)) {
                        continue;
                    }
                    upstream_node_set.insert(input_node_idx);
                }
            }

            ::spacemit::utils::spine_hash_set<size_t> fusion_set_idx;
            for (auto node_idx : upstream_node_set) {
                const auto owner = node_owner[node_idx];
                if (owner < 0 || static_cast<size_t>(owner) >= i ||
                    view.nodes[node_idx].outputs.size() > fuse_node_set_max_downstream_nodes) {
                    continue;
                }
                const auto j = static_cast<size_t>(owner);
                if (!has_cpu_reconvergence_conflict(j, i)) {
                    fusion_set_idx.insert(j);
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
                            cand_max_depth = std::max(cand_max_depth, view.nodes[nidx].depth);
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

                    auto & targets = exits[sel_fusion_idx];
                    targets.insert(targets.end(), exits[fusion_idx].begin(), exits[fusion_idx].end());
                    exits[fusion_idx].clear();
                    supported_node_set_vecs[fusion_idx].clear();
                    supported_node_vecs[fusion_idx].clear();
                    supported_node_vecs_scores[fusion_idx] = 0;
                }
                update_exits(sel_fusion_idx);
            }
        }

        if (early_stop) {
            break;
        }
    }

    // Releasing nodes and attaching constants can introduce new exits.
    // Discard the merge-only index and traverse current members below.
    exits.clear();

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
        begin_search();
        for (auto id : view.nodes[const_idx].outputs) {
            if (node_owner[id] != static_cast<int64_t>(part_idx)) {
                enqueue(id);
            }
        }
        return acyclic([&](size_t p) { return p == part_idx; },
                       [&](size_t p, const auto & visit) {
                           for (auto id : supported_node_vecs[p]) {
                               if (!visit(view.nodes[id].outputs)) {
                                   return false;
                               }
                           }
                           return true;
                       });
    };

    for (size_t i = 0; i < supported_node_vecs.size(); i++) {
        if (supported_node_vecs_scores[i] >= min_score_threshold) {
            auto & cur_supported_node_set = supported_node_set_vecs[i];
            auto & cur_supported_node_vec = supported_node_vecs[i];

            ::spacemit::utils::spine_hash_set<size_t> del_output_node_set;
            for (auto node_idx : cur_supported_node_set) {
                const auto * node(graph.GetSpineNode(node_idx));
                if (node->OpType() != "Shape") {
                    continue;
                }
                bool has_internal_consumer = false;
                bool has_external_consumer = false;
                for (auto target : view.nodes[node_idx].outputs) {
                    if (cur_supported_node_set.count(target)) {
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
                for (auto input_node_idx : view.nodes[node_idx].inputs) {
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
    const PartitionGraphView              view(graph);
    // Only the full-graph verdict is reusable by node ID. A subgraph can
    // sever a dependency, so its verdict applies to exactly that member set.
    std::vector<std::pair<bool, int64_t>> support(view.nodes.size());
    for (auto id : view.order) {
        support[id] = IsNodeSupported(graph.GetSpineNode(id), graph);
    }
    ::spacemit::utils::spine_hash_set<std::vector<size_t>> verified;
    while (true) {
        auto partitions    = RunGraphPartitioningPass(graph, view, support, prefer_whole_graph);
        bool found_invalid = false;
        for (const auto & partition : partitions) {
            if (partition.size() == view.order.size()) {
                continue;
            }

            auto members = partition;
            std::sort(members.begin(), members.end(),
                      [&](auto a, auto b) { return view.nodes[a].rank < view.nodes[b].rank; });
            members.erase(std::unique(members.begin(), members.end()), members.end());
            if (verified.count(members)) {
                continue;
            }

            auto sub   = ExtractPartitionSubgraph(graph, members);
            bool valid = true;
            for (size_t i = 0; i < members.size(); ++i) {
                if (!IsNodeSupported(sub->GetSpineNode(i), *sub).first) {
                    // Exclusions are monotone within this call. A rejected node
                    // will be treated as a CPU barrier on every subsequent pass.
                    support[members[i]] = { false, 0 };
                    valid               = false;
                }
            }
            if (valid) {
                verified.insert(std::move(members));
            } else {
                found_invalid = true;
            }
        }
        if (!found_invalid) {
            return partitions;
        }
    }
}

}  // namespace spacemit::framework
