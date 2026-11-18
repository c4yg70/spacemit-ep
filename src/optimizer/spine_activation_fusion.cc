// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"
#include "utils/node_helper.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;

using ::spacemit::core::SpineDType;

void SpineGraphTransformer::ActivationFusion(  //
    SpineGraph & subgraph) {
    static const std::unordered_set<std::string> node_to_be_fuse     = { "Conv", "Gemm", "MatMul", "ConvTranspose" };
    // TODO: Add "PRelu" back after unified prelu integration test.
    // TODO: Need conv-tcm-activation in the feture.
    static const std::unordered_set<std::string> act_node_to_be_fuse = { "Relu", "Clip" };
    size_t                                       max_index           = subgraph.GetMaxNodeIndex();
    for (size_t index = 0; index < max_index; index++) {
        std::vector<size_t> activation_fusion_indices;
        auto                node = subgraph.GetSpineNode(index);

        if (node == nullptr) {
            continue;
        }

        if (node_to_be_fuse.count(node->OpType()) == 0) {
            continue;
        }

        auto & node_output = node->Output(0);

        auto & consumers = node_output.GetConsumers();
        if (consumers.size() != 1) {
            continue;
        }

        if (node_output.IsGraphOutput()) {
            continue;
        }

        activation_fusion_indices.push_back(index);

        auto * post_tensor = &(node_output);
        auto * post_node   = consumers[0].GetNode();
        for (size_t i = 0; i < 2; i++) {
            if (CheckQDQPost(post_node)) {
                activation_fusion_indices.push_back(post_node->Index());
                post_tensor = &(post_node->Output(0));
                post_node   = post_tensor->GetConsumers()[0].GetNode();
            } else {
                break;
            }
        }

        if (act_node_to_be_fuse.count(post_node->OpType()) == 0) {
            continue;
        }

        activation_fusion_indices.push_back(post_node->Index());

        auto new_node = std::make_unique<SpineNode>();

        for (auto & attr : node->Attributes()) {
            new_node->Attributes()[attr.first] = attr.second;
        }

        auto * fused_conv_node = subgraph.GetSpineNode(activation_fusion_indices[0]);
        auto * fused_act_node  = subgraph.GetSpineNode(activation_fusion_indices[activation_fusion_indices.size() - 1]);

        if (!AddQDQPreMinmaxParams(subgraph, activation_fusion_indices, new_node.get())) {
            continue;
        }

        if (fused_act_node->OpType() == "Clip" || fused_act_node->OpType() == "Relu") {
            float min = -INFINITY;
            float max = INFINITY;

            const auto num_inputs = fused_act_node->InputCount();
            if (num_inputs >= 2) {
                if (!subgraph.IsConstantInitializer(fused_act_node->Input(1).Name())) {
                    continue;
                }
            }

            if (num_inputs == 3) {
                if (!subgraph.IsConstantInitializer(fused_act_node->Input(2).Name())) {
                    continue;
                }
            }

            const auto update_value = [&](size_t idx, float & value_to_set) {
                if (num_inputs > idx) {
                    if (fused_act_node->Input(idx).Exists()) {
                        const auto input_type = fused_act_node->Input(idx).Type();
                        if (input_type == SpineDType::kFloat32) {
                            value_to_set = GetTensorValue<float>(subgraph, fused_act_node->Input(idx).Name());
                        } else if (input_type == SpineDType::kFloat16) {
                            value_to_set = static_cast<float>(
                                GetTensorValue<_spe_fp16_>(subgraph, fused_act_node->Input(idx).Name()));
                        }
                    }
                }
            };

            if (fused_act_node->OpType() == "Relu") {
                min = 0.0f;
            } else {
                update_value(1, min);
                update_value(2, max);
                // opset < 11 Clip carries min/max as ATTRIBUTES, not inputs. For
                // such a node the input-form reads above are no-ops and min/max
                // keep their -inf/+inf defaults — silently collapsing a ReLU6
                // into an identity clip. Fall back to the attribute form
                // (relu6 == clip(0, 6)); a missing bound stays infinite.
                const auto read_attr_bound = [&](const std::string & name, float & dst) {
                    const auto it = fused_act_node->Attributes().find(name);
                    if (it == fused_act_node->Attributes().end()) {
                        return;
                    }
                    const auto & p = it->second;
                    if (p.type() == ONNX_NAMESPACE::AttributeProto::FLOAT) {
                        dst = p.f();
                    } else if (p.type() == ONNX_NAMESPACE::AttributeProto::INT) {
                        dst = static_cast<float>(p.i());
                    }
                };
                read_attr_bound("min", min);
                read_attr_bound("max", max);
            }

            std::vector<float> activation_params{ min, max };
            new_node->AddAttribute("activation", "Clip");
            new_node->AddAttribute("activation_params", activation_params);
        } else if (fused_act_node->OpType() == "PRelu") {
            // PReLU fusion: only support fp16 with scalar slope (size == 1).
            // PReLU(x) = x > 0 ? x : slope * x, equivalent to LeakyRelu(x, slope).
            if (fused_act_node->InputCount() < 2) {
                continue;
            }
            if (!subgraph.IsConstantInitializer(fused_act_node->Input(1).Name())) {
                continue;
            }
            const auto slope_type = fused_act_node->Input(1).Type();
            if (slope_type != SpineDType::kFloat16) {
                continue;
            }
            // Verify slope is scalar (1 element).
            if (fused_act_node->Input(1).IsDynamic()) {
                continue;
            }
            int64_t slope_elem_count = 1;
            for (auto d : fused_act_node->Input(1).Dim()) {
                slope_elem_count *= d;
            }
            if (slope_elem_count != 1) {
                continue;
            }

            float slope_value =
                static_cast<float>(GetTensorValue<_spe_fp16_>(subgraph, fused_act_node->Input(1).Name()));

            std::vector<float> activation_params{ slope_value };
            new_node->AddAttribute("activation", "LeakyRelu");
            new_node->AddAttribute("activation_params", activation_params);
        } else if (fused_act_node->OpType() == "Swish") {
            new_node->AddAttribute("activation", fused_act_node->OpType());
        }

        new_node->Name()     = fused_conv_node->Name();
        new_node->OpType()   = fused_conv_node->OpType();
        new_node->OpDomain() = fused_conv_node->OpDomain();
        for (size_t i = 0; i < fused_conv_node->InputCount(); i++) {
            new_node->Inputs().push_back(&(fused_conv_node->Input(i)));
        }

        new_node->Outputs().push_back(fused_act_node->Outputs()[0]);
        ResolveFusion(subgraph, activation_fusion_indices, std::move(new_node));
    }
}

}  // namespace spacemit::optimizer
