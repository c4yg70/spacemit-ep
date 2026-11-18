#include "spine_graph_test_builder.h"
// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <utility>

#include "framework/spine_graph.h"

namespace onnxruntime::spacemit {
namespace {

TEST(MatMulAttributes, OnnxGemmRoundTripUsesCanonicalInternalFlags) {
    for (int transA : { 0, 1 }) {
        for (int transB : { 0, 1 }) {
            ONNX_NAMESPACE::ModelProto proto;
            proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
            proto.add_opset_import()->set_version(13);
            auto * graph = proto.mutable_graph();
            graph->set_name("gemm_attributes");
            const auto tensor = [](ONNX_NAMESPACE::ValueInfoProto * value, const char * name, int64_t first,
                                   int64_t second) {
                value->set_name(name);
                auto * type = value->mutable_type()->mutable_tensor_type();
                type->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
                type->mutable_shape()->add_dim()->set_dim_value(first);
                type->mutable_shape()->add_dim()->set_dim_value(second);
            };
            tensor(graph->add_input(), "x", transA ? 3 : 2, transA ? 2 : 3);
            tensor(graph->add_input(), "y", transB ? 5 : 3, transB ? 3 : 5);
            tensor(graph->add_output(), "out", 2, 5);
            auto * node = graph->add_node();
            node->set_name("gemm");
            node->set_op_type("Gemm");
            node->add_input("x");
            node->add_input("y");
            node->add_output("out");
            for (const auto & flag : { std::make_pair("transA", transA), std::make_pair("transB", transB) }) {
                auto * attr = node->add_attribute();
                attr->set_name(flag.first);
                attr->set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_INT);
                attr->set_i(flag.second);
            }
            SpineGraphTestBuilder             model(proto);
            ::spacemit::framework::SpineGraph internal{ model.Graph() };
            ASSERT_EQ(internal.GetSpineNodes().size(), 1u);
            const auto & attrs = internal.GetSpineNodes()[0]->Attributes();
            ASSERT_EQ(attrs.count("transA"), 1u);
            ASSERT_EQ(attrs.count("transB"), 1u);
            EXPECT_EQ(attrs.at("transA").i(), transA);
            EXPECT_EQ(attrs.at("transB").i(), transB);
            EXPECT_EQ(attrs.count("transpose_x"), 0u);
            EXPECT_EQ(attrs.count("transpose_y"), 0u);
            ONNX_NAMESPACE::ModelProto exported;
            exported.set_ir_version(proto.ir_version());
            exported.add_opset_import()->set_version(13);
            internal.ToProto(*exported.mutable_graph());
            SpineGraphTestBuilder restored(exported);
            const auto &          restored_attrs = restored.Graph().GetSpineNode(0)->Attributes();
            EXPECT_EQ(restored_attrs.at("transA").i(), transA);
            EXPECT_EQ(restored_attrs.at("transB").i(), transB);
            EXPECT_EQ(restored_attrs.count("transpose_x"), 0u);
            EXPECT_EQ(restored_attrs.count("transpose_y"), 0u);
        }
    }
}
}  // namespace
}  // namespace onnxruntime::spacemit
