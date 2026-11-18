#include "spine_graph_test_builder.h"
// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include "frontend/spacemit_node_capability.h"

namespace onnxruntime::spacemit {
namespace {

TEST(ConvTransposeCapabilityTest, OptionalKernelShapeIsInferredFromConstantIOHW) {
    for (const auto dtype : { type_float32, type_float16 }) {
        for (const bool constant : { true, false }) {
            ONNX_NAMESPACE::ModelProto proto;
            proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
            proto.add_opset_import()->set_version(13);
            auto * graph = proto.mutable_graph();
            graph->set_name("conv_transpose_optional_kernel");
            const auto value = [dtype](ONNX_NAMESPACE::ValueInfoProto * result, const char * name,
                                       std::initializer_list<int64_t> shape) {
                result->set_name(name);
                auto * type = result->mutable_type()->mutable_tensor_type();
                type->set_elem_type(dtype);
                for (auto dim : shape) {
                    type->mutable_shape()->add_dim()->set_dim_value(dim);
                }
            };
            value(graph->add_input(), "x", { 1, 3, 2, 3 });
            value(graph->add_output(), "y", { 1, 2, 3, 4 });
            if (constant) {
                auto * weight = graph->add_initializer();
                weight->set_name("w");
                weight->set_data_type(dtype);
                for (auto dim : { 3, 2, 2, 2 }) {
                    weight->add_dims(dim);
                }
                weight->set_raw_data(std::string(24 * (dtype == type_float16 ? 2 : 4), '\0'));
            } else {
                value(graph->add_input(), "w", { 3, 2, 2, 2 });
            }
            auto * node = graph->add_node();
            node->set_name("transpose");
            node->set_op_type("ConvTranspose");
            node->add_input("x");
            node->add_input("w");
            node->add_output("y");
            SpineGraphTestBuilder model(proto);
            const auto &          viewer   = model.Graph();
            const auto &          resolved = *viewer.GetSpineNode(0);
            ASSERT_EQ(resolved.Attributes().count("kernel_shape"), 0U);
            SpineConvNodeCapability capability({ type_float32, type_float16 });
            EXPECT_EQ(capability.Supported(&resolved, viewer).first, constant)
                << "valid ONNX must reach backend admission without a redundant kernel_shape attribute";
        }
    }
}
}  // namespace
}  // namespace onnxruntime::spacemit
