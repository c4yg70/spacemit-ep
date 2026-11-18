// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"
#include "utils/spine_node_attributes.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;
using ::spacemit::utils::SpineNodeAttributes;

using ::spacemit::core::SpineDType;

namespace {

bool SingleConsumerIs(SpineTensor & tensor, SpineNode * node, size_t input_index) {
    auto & consumers = tensor.GetConsumers();
    return consumers.size() == 1 && consumers[0].GetNode() == node && consumers[0].GetIndex() == input_index;
}

bool IsStaticF16Tensor(SpineTensor & tensor) {
    return tensor.Exists() && !tensor.IsDynamic() && tensor.Type() == SpineDType::kFloat16;
}

bool HasSupportedGemmAttributes(SpineNode * gemm) {
    if (gemm->Attributes().find("activation") != gemm->Attributes().end() ||
        gemm->Attributes().find("activation_params") != gemm->Attributes().end() ||
        gemm->Attributes().find("pre_minmax_params") != gemm->Attributes().end()) {
        return false;
    }

    for (const auto & attr : gemm->Attributes()) {
        if (attr.first != "alpha" && attr.first != "beta" && attr.first != "transA" && attr.first != "transB") {
            return false;
        }
    }

    const auto alpha  = SpineNodeAttributes::GetAttributes(gemm, "alpha", std::optional<float>(1.0f));
    const auto beta   = SpineNodeAttributes::GetAttributes(gemm, "beta", std::optional<float>(1.0f));
    const auto transA = SpineNodeAttributes::GetAttributes(gemm, "transA", std::optional<int64_t>(0));
    const auto transB = SpineNodeAttributes::GetAttributes(gemm, "transB", std::optional<int64_t>(0));
    return alpha == 1.0f && beta == 1.0f && transA == 0 && transB == 0;
}

bool HasSupportedReshapeAttributes(SpineNode * reshape) {
    for (const auto & attr : reshape->Attributes()) {
        if (attr.first != "allowzero" || attr.second.type() != ONNX_NAMESPACE::AttributeProto_AttributeType_INT ||
            attr.second.i() != 0) {
            return false;
        }
    }
    return true;
}

bool HasSupportedGemmShape(SpineNode * gemm) {
    const auto a_shape    = gemm->Input(0).Dim();
    const auto b_shape    = gemm->Input(1).Dim();
    const auto bias_shape = gemm->Input(2).Dim();
    const auto out_shape  = gemm->Output(0).Dim();

    if (a_shape.size() != 2 || b_shape.size() != 2 || bias_shape.size() != 1 || out_shape.size() != 2 ||
        !gemm->Input(1).IsConstant() || !gemm->Input(2).IsConstant()) {
        return false;
    }

    return a_shape[0] > 0 && a_shape[1] > 0 && b_shape[0] > 0 && b_shape[1] > 0 && bias_shape[0] > 0 &&
           out_shape[0] > 0 && out_shape[1] > 0 && a_shape[1] == b_shape[0] && bias_shape[0] == b_shape[1] &&
           out_shape[0] == a_shape[0] && out_shape[1] == b_shape[1];
}

bool HasSupportedBatchGemmShape(SpineNode * gemm) {
    const auto a_shape    = gemm->Input(0).Dim();
    const auto b_shape    = gemm->Input(1).Dim();
    const auto bias_shape = gemm->Input(2).Dim();
    const auto out_shape  = gemm->Output(0).Dim();

    if (a_shape.size() < 3 || b_shape.size() != 2 || bias_shape.size() != 1 || out_shape.size() != a_shape.size() ||
        !gemm->Input(1).IsConstant() || !gemm->Input(2).IsConstant()) {
        return false;
    }

    const bool positive_dims = std::all_of(a_shape.begin(), a_shape.end(), [](int64_t dim) { return dim > 0; }) &&
                               std::all_of(b_shape.begin(), b_shape.end(), [](int64_t dim) { return dim > 0; }) &&
                               bias_shape[0] > 0 &&
                               std::all_of(out_shape.begin(), out_shape.end(), [](int64_t dim) { return dim > 0; });
    if (!positive_dims) {
        return false;
    }

    return a_shape.back() == b_shape[0] && bias_shape[0] == b_shape[1] && out_shape.back() == b_shape[1] &&
           std::equal(a_shape.begin(), a_shape.end() - 1, out_shape.begin());
}

bool HasSafeResidualStorageProducer(SpineTensor & residual) {
    auto * producer = residual.GetProducer().GetNode();
    if (!producer) {
        return false;
    }

    const auto & op_type = producer->OpType();
    // Add and Cast materialize their output. The fused Gemm operators are safe
    // by induction because this same overwrite/liveness check emitted them.
    return op_type == "Add" || op_type == "Cast" || op_type == "GemmWithBinary" || op_type == "BatchGemmWithBinary" ||
           op_type == "BatchGemm";
}

void CollectAncestors(SpineNode * node, ::spacemit::utils::spine_hash_set<size_t> & ancestors) {
    std::vector<SpineNode *> stack{ node };
    while (!stack.empty()) {
        auto * current = stack.back();
        stack.pop_back();
        for (auto * input : current->Inputs()) {
            if (!input || !input->Exists()) {
                continue;
            }
            auto * producer = input->GetProducer().GetNode();
            if (producer && ancestors.insert(producer->Index()).second) {
                stack.push_back(producer);
            }
        }
    }
}

bool MayAliasInputToOutputs(SpineNode * node, size_t input_index) {
    const auto & op_type = node->OpType();
    if (input_index == 0 && (op_type == "Reshape" || op_type == "Flatten" || op_type == "Squeeze" ||
                             op_type == "Unsqueeze" || op_type == "Transpose" || op_type == "Split")) {
        return true;
    }

    // Concat may place every input directly into a slice of its output buffer.
    if (op_type == "Concat") {
        return true;
    }

    // These internal fused operators overwrite their binary input in place.
    return input_index == 3 &&
           (op_type == "GemmWithBinary" || op_type == "BatchGemmWithBinary" || op_type == "ConvWithBinary");
}

bool AliasClosureIsDeadAtGemm(SpineTensor *                                     tensor,
                              SpineNode *                                       add,
                              SpineNode *                                       gemm,
                              const ::spacemit::utils::spine_hash_set<size_t> & gemm_ancestors,
                              ::spacemit::utils::spine_hash_set<std::string> &  visited_tensors) {
    if (!tensor || !visited_tensors.insert(tensor->Name()).second) {
        return true;
    }

    for (auto & consumer : tensor->GetConsumers()) {
        auto * node = consumer.GetNode();
        if (node == add) {
            continue;
        }

        // The fused output shares the residual buffer, so no aliased view may
        // still be read by Gemm or by a node scheduled after it.
        if (!node || node == gemm || gemm_ancestors.find(node->Index()) == gemm_ancestors.end()) {
            return false;
        }

        if (!MayAliasInputToOutputs(node, consumer.GetIndex())) {
            continue;
        }
        for (auto * output : node->Outputs()) {
            if (!output || !output->Exists() || output->IsGraphOutput() ||
                !AliasClosureIsDeadAtGemm(output, add, gemm, gemm_ancestors, visited_tensors)) {
                return false;
            }
        }
    }
    return true;
}

bool CanOverwriteResidualAtGemm(SpineTensor & residual, SpineNode * add, SpineNode * gemm) {
    ::spacemit::utils::spine_hash_set<size_t> gemm_ancestors;
    CollectAncestors(gemm, gemm_ancestors);

    ::spacemit::utils::spine_hash_set<std::string> visited_tensors;
    return AliasClosureIsDeadAtGemm(&residual, add, gemm, gemm_ancestors, visited_tensors);
}

void PopulateWithBinaryNode(SpineNode & source, SpineNode & add, SpineTensor & residual, SpineNode & fused) {
    fused.Name()     = source.Name() + "_FuseWithBinary";
    fused.OpType()   = source.OpType() + "WithBinary";
    fused.OpDomain() = source.OpDomain();
    for (const auto & attr : source.Attributes()) {
        fused.Attributes()[attr.first] = attr.second;
    }
    for (auto * input : source.Inputs()) {
        fused.Inputs().push_back(input);
    }
    fused.Inputs().push_back(&residual);
    fused.Outputs().push_back(add.Outputs()[0]);
}

bool TryFuseDenseAddWithBinary(SpineGraph & graph, SpineNode * gemm, std::vector<size_t> old_indices) {
    auto & gemm_output = gemm->Output(0);
    if (gemm_output.GetConsumers().size() != 1 || gemm_output.IsGraphOutput()) {
        return false;
    }

    auto * add = gemm_output.GetConsumers()[0].GetNode();
    if (!add || add->OpType() != "Add" || add->InputCount() != 2 || add->OutputCount() != 1 ||
        add->Output(0).IsGraphOutput() || !IsStaticF16Tensor(add->Output(0)) || !add->Attributes().empty()) {
        return false;
    }

    const size_t add_input_index = gemm_output.GetConsumers()[0].GetIndex();
    if (add_input_index > 1 || !SingleConsumerIs(gemm_output, add, add_input_index)) {
        return false;
    }

    auto & residual           = add->Input(1 - add_input_index);
    bool   aliases_gemm_input = false;
    for (auto * input : gemm->Inputs()) {
        aliases_gemm_input = aliases_gemm_input || input == &residual;
    }
    if (!IsStaticF16Tensor(residual) || residual.IsConstant() || residual.IsGraphOutput() ||
        !HasSafeResidualStorageProducer(residual) || residual.Dim() != gemm_output.Dim() ||
        add->Output(0).Dim() != gemm_output.Dim() || aliases_gemm_input ||
        !CanOverwriteResidualAtGemm(residual, add, gemm)) {
        return false;
    }

    auto new_node = std::make_unique<SpineNode>();
    PopulateWithBinaryNode(*gemm, *add, residual, *new_node);
    new_node->SetSinceVersion(gemm->SinceVersion());
    old_indices.push_back(add->Index());
    SpineGraphTransformer::ResolveFusion(graph, old_indices, std::move(new_node));
    return true;
}

}  // namespace

void SpineGraphTransformer::ConvBinaryFusion(  //
    SpineGraph & subgraph) {
    if (IsPassDisabled("ConvBinaryFusion")) {
        return;
    }

    size_t max_index = subgraph.GetMaxNodeIndex();

    // 预计算每个节点的拓扑序号, 用于 inplace 安全性的 liveness 判断。
    // addend inplace 安全的充要条件: addend 的所有消费者中, Add 节点的拓扑序最大,
    // 即其他消费者(如 ResNet conv1 分支)都在 Add 之前执行完毕, inplace 覆写不会踩到它们。
    ::spacemit::utils::spine_hash_map<size_t, size_t> topo_rank;
    {
        auto topo = subgraph.GetSpineNodesInTopologicalOrder();
        for (size_t i = 0; i < topo.size(); ++i) {
            topo_rank[topo[i]] = i;
        }
    }

    for (size_t index = 0; index < max_index; index++) {
        std::vector<size_t> conv_binary_indices;
        auto                node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node->OpType() != "Conv") {
            continue;
        }

        // TODO Remove this
        if (node->InputCount() != 3) {
            continue;
        }

        auto kernel_shape = SpineNodeAttributes::GetKernelShape(node);
        auto group        = SpineNodeAttributes::GetGroup(node);
        if (kernel_shape.size() != 2 || group != 1) {
            continue;
        }

        auto strides   = SpineNodeAttributes::GetStrides(node, size_t{ 2 });
        auto pads      = SpineNodeAttributes::GetPads(node, size_t{ 2 });
        auto dilations = SpineNodeAttributes::GetDilations(node, size_t{ 2 });

        if (strides.size() != 2) {
            continue;
        }

        if (kernel_shape[0] != 1 || kernel_shape[1] != 1 ||               //
            strides[0] != 1 || strides[1] != 1 ||                         //
            dilations[0] != 1 || dilations[1] != 1 ||                     //
            pads[0] != 0 || pads[1] != 0 || pads[2] != 0 || pads[3] != 0  //
        ) {
            continue;
        }

        auto & conv_node_input  = node->Input(0);
        auto & conv_node_output = node->Output(0);

        auto & consumers = conv_node_output.GetConsumers();
        if (consumers.size() != 1) {
            continue;
        }

        if (conv_node_output.IsGraphOutput()) {
            continue;
        }

        conv_binary_indices.push_back(index);

        auto * post_tensor = &(conv_node_output);
        auto * post_node   = consumers[0].GetNode();
        for (size_t i = 0; i < 2; i++) {
            if (CheckQDQPost(post_node)) {
                conv_binary_indices.push_back(post_node->Index());
                post_tensor = &(post_node->Output(0));
                post_node   = post_tensor->GetConsumers()[0].GetNode();
            } else {
                break;
            }
        }

        if (post_node->OpType() != "Add") {
            continue;
        }

        conv_binary_indices.push_back(post_node->Index());

        if (conv_binary_indices.size() != 4) {
            continue;
        }

        int64_t binary_index = post_tensor->GetConsumers()[0].GetIndex();

        if (post_node->Input(1 - binary_index).IsGraphOutput()) {
            continue;
        }

        // inplace 安全判断: addend 的所有消费者中, Add 节点的拓扑序必须最大。
        // 这意味着其他消费者(如 ResNet identity 分支的 conv1)都在 Add 之前执行,
        // 等 Add 运行时它们已读完 addend, inplace 覆写 buffer 不会踩任何人。
        // 反例(yolo12n): addend 还被下一个 block 的节点消费, 其拓扑序 > Add → 跳过。
        auto & addend           = post_node->Input(1 - binary_index);
        size_t add_rank         = topo_rank.count(post_node->Index()) ? topo_rank.at(post_node->Index()) : 0;
        bool   add_is_last_user = true;
        for (auto & consumer : addend.GetConsumers()) {
            auto * cnode = consumer.GetNode();
            if (cnode && cnode != post_node) {
                size_t rank = topo_rank.count(cnode->Index()) ? topo_rank.at(cnode->Index()) : SIZE_MAX;
                if (rank > add_rank) {
                    add_is_last_user = false;
                    break;
                }
            }
        }
        if (!add_is_last_user) {
            continue;
        }

        bool check_shape_match = true;
        auto conv_dims         = post_node->Input(binary_index).Dim();
        auto binary_dims       = post_node->Input(1 - binary_index).Dim();

        if (conv_dims.size() != binary_dims.size()) {
            continue;
        }

        for (size_t i = 0; i < conv_dims.size(); i++) {
            if (conv_dims[i] != binary_dims[i] || conv_dims[i] <= 0) {
                check_shape_match = false;
            }
        }

        if (!check_shape_match) {
            continue;
        }

        // conv_binary_indices[0] for conv
        // conv_binary_indices[-1] for add
        // conv_binary_indices[1:-1] for inner_node
        auto new_node = std::make_unique<SpineNode>();

        if (!AddQDQPreMinmaxParams(subgraph, conv_binary_indices, new_node.get())) {
            continue;
        }

        auto * fused_conv_node   = subgraph.GetSpineNode(conv_binary_indices[0]);
        auto * fused_binary_node = subgraph.GetSpineNode(conv_binary_indices[conv_binary_indices.size() - 1]);
        PopulateWithBinaryNode(*fused_conv_node, *fused_binary_node, fused_binary_node->Input(1 - binary_index),
                               *new_node);

        ResolveFusion(subgraph, conv_binary_indices, std::move(new_node));
    }

    // Conv and Gemm share the dense pack/mmt4d InplaceADD epilogue. Keep their
    // pattern-specific legality checks in one binary-fusion pass and emit the
    // same WithBinary operator form for the common execution path.
    if (GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        subgraph.TopoSort();
        return;
    }

    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();
    for (size_t idx : node_indices) {
        auto * gemm = subgraph.GetSpineNode(idx);
        if (!gemm || gemm->OpType() != "Gemm" || gemm->InputCount() != 3 || gemm->OutputCount() != 1 ||
            !HasSupportedGemmAttributes(gemm) || !HasSupportedGemmShape(gemm)) {
            continue;
        }

        if (!IsStaticF16Tensor(gemm->Input(0)) || !IsStaticF16Tensor(gemm->Input(1)) ||
            !IsStaticF16Tensor(gemm->Input(2)) || !IsStaticF16Tensor(gemm->Output(0))) {
            continue;
        }

        TryFuseDenseAddWithBinary(subgraph, gemm, { gemm->Index() });
    }

    for (size_t idx : node_indices) {
        auto * gemm = subgraph.GetSpineNode(idx);
        if (!gemm || gemm->OpType() != "BatchGemm" || gemm->InputCount() < 3 || gemm->OutputCount() != 1 ||
            !HasSupportedGemmAttributes(gemm) || !HasSupportedBatchGemmShape(gemm)) {
            continue;
        }

        if (!IsStaticF16Tensor(gemm->Input(0)) || !IsStaticF16Tensor(gemm->Input(1)) ||
            !IsStaticF16Tensor(gemm->Input(2)) || !IsStaticF16Tensor(gemm->Output(0))) {
            continue;
        }

        TryFuseDenseAddWithBinary(subgraph, gemm, { gemm->Index() });
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
