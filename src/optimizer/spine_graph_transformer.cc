// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;

using ::spacemit::core::SpineDType;

void SpineGraphTransformer::Apply(SpineGraph & subgraph) {
    DecomposeDynamicQuantizeMatMul(subgraph);
    DecomposeDynamicQuantizeLSTM(subgraph);
    DecomposeSum(subgraph);
    NanGuardElimination(subgraph);
    FoldShapeOpConstantAttrs(subgraph);

    MatMulIntegerFusion(subgraph);
    CSELeaglization(subgraph);
    SwishFusion(subgraph);
    ActivationFusion(subgraph);
    SimplifyPool(subgraph);
    TransposeOptimization(subgraph);
    TransposeLeaglized(subgraph);
    AttentionFusion(subgraph);

    TransposeConvExpand(subgraph);

    ConvBinaryFusion(subgraph);

    DynamicQuantizationLeaglization(subgraph);
    QLinearLeaglization(subgraph);
    CastMovement(subgraph);
    MatMulTransposeFusion(subgraph);
    GatherMatMulOptimization(subgraph);
    PackedAttentionFusion(subgraph);
    TransposeMatMulOptimization(subgraph);
    IdentityTransposeOptimization(subgraph);
    BatchGemmFusion(subgraph);
    RedundantQDQElimination(subgraph);
    MarkDQBiasFoldConstant(subgraph);
}

bool SpineGraphTransformer::IsPassDisabled(const std::string & pass_name) const {
    return disable_passes_.find(pass_name) != disable_passes_.end();
}

bool SpineGraphTransformer::GetIntInitializerData(const SpineGraph &     view,
                                                  const std::string &    initializer_name,
                                                  std::vector<int64_t> & out) {
    out.clear();
    if (!view.IsConstantInitializer(initializer_name)) {
        return false;
    }
    const auto * init = view.GetConstantInitializer(initializer_name);
    if (init == nullptr) {
        return false;
    }

    if (init->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT64) {
        if (init->int64_data_size() > 0) {
            out.reserve(init->int64_data_size());
            for (int i = 0; i < init->int64_data_size(); ++i) {
                out.push_back(init->int64_data(i));
            }
        } else if (init->has_raw_data()) {
            const auto * data = reinterpret_cast<const int64_t *>(init->raw_data().data());
            size_t       n    = init->raw_data().size() / sizeof(int64_t);
            out.assign(data, data + n);
        }
    } else if (init->data_type() == ONNX_NAMESPACE::TensorProto_DataType_INT32) {
        if (init->int32_data_size() > 0) {
            out.reserve(init->int32_data_size());
            for (int i = 0; i < init->int32_data_size(); ++i) {
                out.push_back(static_cast<int64_t>(init->int32_data(i)));
            }
        } else if (init->has_raw_data()) {
            const auto * data = reinterpret_cast<const int32_t *>(init->raw_data().data());
            size_t       n    = init->raw_data().size() / sizeof(int32_t);
            out.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                out.push_back(static_cast<int64_t>(data[i]));
            }
        }
    } else {
        return false;
    }

    return true;
}

void SpineGraphTransformer::FoldShapeOpConstantAttrs(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();

    for (size_t idx : node_indices) {
        auto * node = subgraph.GetSpineNode(idx);
        if (!node) {
            continue;
        }
        const std::string & op = node->OpType();

        const char * attr_name   = nullptr;
        size_t       param_index = 1;
        if (op == "Reshape") {
            attr_name = "shape";
        } else if (op == "Slice") {
            attr_name   = "steps";
            param_index = 4;
        } else if (op == "Squeeze" || op == "Unsqueeze" || op == "ReduceMean") {
            attr_name = "axes";
        } else {
            continue;
        }

        // Already materialised as an attribute (older ONNX exports spell
        // shape/axes inline) — nothing to fold.
        if (node->Attributes().find(attr_name) != node->Attributes().end()) {
            continue;
        }
        // The shape/axes operand must exist and be a constant initializer;
        // a runtime-computed shape stays an operand (the tile compiler is
        // static-shape only, but we do not silently drop a dynamic one here).
        if (node->InputCount() <= param_index) {
            continue;
        }
        auto & param = node->Input(param_index);
        if (!param.Exists() || !param.IsConstant()) {
            continue;
        }
        std::vector<int64_t> values;
        if (!GetIntInitializerData(subgraph, param.Name(), values)) {
            continue;
        }
        ONNX_NAMESPACE::AttributeProto attribute;
        attribute.set_name(attr_name);
        attribute.set_type(ONNX_NAMESPACE::AttributeProto::INTS);
        for (int64_t v : values) {
            attribute.add_ints(v);
        }
        node->Attributes().emplace(attr_name, std::move(attribute));
    }
}

bool SpineGraphTransformer::CheckNodeEqual(SpineNode * lhs_node, SpineNode * rhs_node) {
    if (lhs_node->OpType() != rhs_node->OpType()) {
        return false;
    }
    if (lhs_node->InputCount() != rhs_node->InputCount()) {
        return false;
    }
    for (size_t i = 0; i < lhs_node->InputCount(); i++) {
        // An absent optional input is a null pointer on both sides; compare the slots as such.
        if (lhs_node->Inputs()[i] == nullptr || rhs_node->Inputs()[i] == nullptr) {
            if (lhs_node->Inputs()[i] != rhs_node->Inputs()[i]) {
                return false;
            }
            continue;
        }
        if ((lhs_node->Input(i)) != (rhs_node->Input(i))) {
            return false;
        }
    }

    if (lhs_node->OpType() == "QuantizeLinear" || lhs_node->OpType() == "DequantizeLinear" ||
        lhs_node->OpType() == "DynamicQuantizeLinear") {
        return true;
    }

    for (auto & attr : lhs_node->Attributes()) {
        auto rhs_attr = rhs_node->Attributes().find(attr.first);
        if (rhs_attr == rhs_node->Attributes().end()) {
            return false;
        }
        auto & lhs_attr_proto = attr.second;
        auto & rhs_attr_proto = rhs_attr->second;
        if (lhs_attr_proto.type() != rhs_attr_proto.type()) {
            return false;
        }
        switch (lhs_attr_proto.type()) {
            case ONNX_NAMESPACE::AttributeProto_AttributeType_FLOAT:
                if (lhs_attr_proto.f() != rhs_attr_proto.f()) {
                    return false;
                }
                break;
            case ONNX_NAMESPACE::AttributeProto_AttributeType_INT:
                if (lhs_attr_proto.i() != rhs_attr_proto.i()) {
                    return false;
                }
                break;
            case ONNX_NAMESPACE::AttributeProto_AttributeType_STRING:
                if (lhs_attr_proto.s() != rhs_attr_proto.s()) {
                    return false;
                }
                break;
            case ONNX_NAMESPACE::AttributeProto_AttributeType_INTS:
                if (lhs_attr_proto.ints_size() != rhs_attr_proto.ints_size()) {
                    return false;
                }
                for (int i = 0; i < lhs_attr_proto.ints_size(); i++) {
                    if (lhs_attr_proto.ints(i) != rhs_attr_proto.ints(i)) {
                        return false;
                    }
                }
                break;
            default:
                break;
        }
    }

    return true;
}

// resolve a fusion by replacing old_indices nodes with a new_node
// unneeded tensors will be deleted, old news' edges will be cleared
// new_node will be set with new edges and inserted to subgraph
void SpineGraphTransformer::ResolveFusion(SpineGraph &               subgraph,
                                          std::vector<size_t>        old_indices,
                                          std::unique_ptr<SpineNode> new_node) {
    // the tensors to keep
    ::spacemit::utils::spine_hash_set<std::string> keep_tensors;

    // get keep tensors from new_node
    // all tensors related to new_node needs to be kept
    for (auto input : new_node->Inputs()) {
        if (input && input->Exists()) {
            keep_tensors.insert(input->Name());
        }
    }

    for (auto output : new_node->Outputs()) {
        if (output && output->Exists()) {
            keep_tensors.insert(output->Name());
        }
    }

    // find out tensors to remove, cleanup tensor consumers and producer
    ::spacemit::utils::spine_hash_set<std::string> tensors_to_remove;
    for (auto index : old_indices) {
        auto cur_node = subgraph.GetSpineNode(index);
        {
            int input_index = 0;
            for (auto input : cur_node->Inputs()) {
                if (input && input->Exists()) {
                    input->RemoveConsumer(SpineNodeArg(cur_node, input_index, false));
                    if (!keep_tensors.count(input->Name())) {
                        tensors_to_remove.insert(input->Name());
                    }
                }
                input_index++;
            }
        }
        for (auto output : cur_node->Outputs()) {
            if (output && output->Exists()) {
                output->ResetProducer();
                if (!keep_tensors.count(output->Name())) {
                    tensors_to_remove.insert(output->Name());
                }
            }
        }
    }

    // remove unused tensors
    for (const auto & tensor_name : tensors_to_remove) {
        auto tensor = subgraph.GetSpineTensor(tensor_name);
        if (tensor) {
            // has consumer and producer
            if (tensor->GetConsumers().size() || tensor->GetProducer().Exists()) {
                continue;
            } else {
                subgraph.RemoveTensor(tensor_name);
            }
        }
        // subgraph.RemoveTensor(tensor_name);
    }
    // remove unused nodes
    for (auto index : old_indices) {
        subgraph.RemoveNode(index);
    }

    // reestablish producer and consumer for tensors related to new node
    // such tensors should not get deleted
    {
        size_t input_index = 0;
        for (auto input : new_node->Inputs()) {
            if (input) {
                input->AddConsumer(SpineNodeArg(new_node.get(), input_index, false));
            }

            input_index++;
        }

        size_t output_index = 0;
        for (auto output : new_node->Outputs()) {
            if (output) {
                output->SetProducer(SpineNodeArg(new_node.get(), output_index, true));
            }
            output_index++;
        }
    }

    // new node now has correct input output tensors as well as tensor connections
    // subgraph now owns the new node
    subgraph.AddNode(std::move(new_node));
}

bool SpineGraphTransformer::CheckQDQPost(SpineNode * post_node) {
    if (post_node == nullptr) {
        return false;
    }

    if (post_node->OpType() != "QuantizeLinear" && post_node->OpType() != "DequantizeLinear") {
        return false;
    }

    if (post_node->Output(0).GetConsumers().size() != 1) {
        return false;
    }

    if (post_node->Output(0).IsGraphOutput()) {
        return false;
    }

    return true;
}

int64_t SpineGraphTransformer::GetDownStreamNodes(SpineGraph &               subgraph,
                                                  SpineNode *                node,
                                                  std::vector<SpineNode *> & down_stream_nodes,
                                                  std::vector<int64_t> &     down_stream_nodes_input_index,
                                                  int64_t                    index) {
    auto    output_consumers = node->Output(0).GetConsumers();
    int64_t next_node_space  = 0;
    for (auto & consumer : output_consumers) {
        auto * post_node  = consumer.GetNode();
        auto   post_index = consumer.GetIndex();
        while (CheckQDQPost(post_node)) {
            auto post_consumer = post_node->Output(0).GetConsumers()[0];
            post_node          = post_consumer.GetNode();
            post_index         = post_consumer.GetIndex();
            next_node_space++;
        }

        if (post_node->OpType() == "QuantizeLinear" || post_node->OpType() == "DequantizeLinear") {
            next_node_space++;
            for (auto & q_consumer : post_node->Output(0).GetConsumers()) {
                down_stream_nodes.push_back(q_consumer.GetNode());
                down_stream_nodes_input_index.push_back(q_consumer.GetIndex());
            }
        } else {
            down_stream_nodes.push_back(post_node);
            down_stream_nodes_input_index.push_back(post_index);
        }
    }
    return next_node_space;
}

SpineNode * SpineGraphTransformer::GetUpStreamNode(SpineGraph & subgraph, SpineNode * node, int64_t index) {
    auto    producer       = node->Input(index).GetProducer();
    auto *  producer_node  = producer.GetNode();
    int64_t pre_node_space = 0;
    while (producer_node != nullptr &&
           (producer_node->OpType() == "QuantizeLinear" || producer_node->OpType() == "DequantizeLinear")) {
        auto q_producer = producer_node->Input(0).GetProducer();
        producer_node   = q_producer.GetNode();
        pre_node_space++;
    }
    return producer_node;
}

bool SpineGraphTransformer::AddQDQPreMinmaxParams(SpineGraph &                subgraph,
                                                  const std::vector<size_t> & fusion_indices,
                                                  SpineNode *                 new_node) {
    if (fusion_indices.size() <= 2) {
        return true;
    }

    if (new_node == nullptr) {
        return false;
    }

    auto * qlinear_node = subgraph.GetSpineNode(fusion_indices[1]);
    if (qlinear_node == nullptr || qlinear_node->OpType() != "QuantizeLinear") {
        return false;
    }

    const auto qlinear_num_inputs = qlinear_node->InputCount();
    if (!subgraph.IsConstantInitializer(qlinear_node->Input(1).Name())) {
        return false;
    }

    float   q_out_scale      = GetTensorValue<float>(subgraph, qlinear_node->Input(1).Name());
    int32_t q_out_zero_point = 0;
    auto    zp_data_type     = SpineDType::kInt8;
    if (qlinear_num_inputs == 3) {
        if (!subgraph.IsConstantInitializer(qlinear_node->Input(2).Name())) {
            return false;
        }
        zp_data_type = qlinear_node->Input(2).Type();
        if (zp_data_type == SpineDType::kInt8) {
            q_out_zero_point = GetTensorValue<int8_t>(subgraph, qlinear_node->Input(2).Name());
        } else if (zp_data_type == SpineDType::kUInt8) {
            q_out_zero_point = GetTensorValue<uint8_t>(subgraph, qlinear_node->Input(2).Name());
        }
    }

    float temp_min = -INFINITY;
    float temp_max = INFINITY;
    if (zp_data_type == SpineDType::kInt8) {
        temp_min = std::numeric_limits<int8_t>::min();
        temp_max = std::numeric_limits<int8_t>::max();
    } else if (zp_data_type == SpineDType::kUInt8) {
        temp_min = std::numeric_limits<uint8_t>::min();
        temp_max = std::numeric_limits<uint8_t>::max();
    }

    temp_min = (temp_min - q_out_zero_point) * q_out_scale;
    temp_max = (temp_max - q_out_zero_point) * q_out_scale;

    std::vector<float> temp_minmax_params{ temp_min, temp_max };
    new_node->AddAttribute("pre_minmax_params", temp_minmax_params);

    return true;
}

}  // namespace spacemit::optimizer
