// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "paddle/frontend/tensor_movement.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

void AttachInitializers(framework::SpineGraph & graph, const TensorMap & initializers) {
    for (const auto & [name, tensor] : initializers) {
        auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        data->set_name(name);
        const auto onnx_dtype = [&] {
            switch (core::DTypeKey(tensor.dtype)) {
                case core::DTypeKey(core::dtype::kFloat32):
                    return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
                case core::DTypeKey(core::dtype::kFloat16):
                    return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
                case core::DTypeKey(core::dtype::kInt32):
                    return ONNX_NAMESPACE::TensorProto_DataType_INT32;
                case core::DTypeKey(core::dtype::kInt64):
                    return ONNX_NAMESPACE::TensorProto_DataType_INT64;
                default:
                    SPINE_THROW_INVALID_ARGUMENT("unsupported pad test initializer dtype");
            }
        }();
        data->set_data_type(onnx_dtype);
        for (auto dim : tensor.shape) {
            data->add_dims(dim);
        }
        data->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
        graph.AddInitializerData(std::move(data), true);
    }
}

TEST(OperatorPad, OmittedConstantValueDefaultsToZeroAcrossOptionalPortLayouts) {
    // Covers 2-input Pad, 3-input Pad with omitted constant_value (""),
    // 4-input Pad with omitted constant_value ("") and INT64/INT32 axes,
    // and 4-input Pad with explicit constant_value and omitted axes ("").
    struct Case {
        std::string         label;
        std::vector<double> pads;
        bool                has_value_slot;
        bool                explicit_value;
        double              fill;
        bool                has_axes_slot;
        bool                explicit_axes;
        DType               axes_dtype;
        std::vector<double> axes;
        Dims                out_shape;
        std::vector<double> expected;
    };

    const std::vector<Case> cases{
        { "two_inputs",
         { 0, 1, 0, 2 },
         false, false,
         0.0,  false,
         false,              core::dtype::kInt64,
         {},
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "three_inputs_omitted_constant_value",
         { 0, 1, 0, 2 },
         true,  false,
         0.0,  false,
         false,              core::dtype::kInt64,
         {},
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_omitted_value_int64_axes",
         { 1, 2 },
         true,  false,
         0.0,  true,
         true,               core::dtype::kInt64,
         { -1 },
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_omitted_value_int32_axes",
         { 1, 2 },
         true,  false,
         0.0,  true,
         true,               core::dtype::kInt32,
         { 1 },
         { 2, 6 },
         { 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0 }       },
        { "four_inputs_explicit_value_omitted_axes",
         { 0, 1, 0, 1 },
         true,  true,
         -2.5,
         true,        false,
         core::dtype::kInt64,
         {},
         { 2, 5 },
         { -2.5, 1, 2, 3, -2.5, -2.5, 4, 5, 6, -2.5 } },
    };

    const auto input = MakeTensor(core::dtype::kFloat32, { 2, 3 }, { 1, 2, 3, 4, 5, 6 });
    for (const auto & test : cases) {
        SCOPED_TRACE(test.label);
        GraphBuilder builder("pad_" + test.label);
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { int64_t(test.pads.size()) }, test.pads);
        std::vector<std::string> node_inputs{ "x", "pads" };
        if (test.has_value_slot) {
            if (test.explicit_value) {
                AddInitializer(builder, initializers, "val", core::dtype::kFloat32, {}, { test.fill });
                node_inputs.push_back("val");
            } else {
                node_inputs.push_back("");
            }
        }
        if (test.has_axes_slot) {
            if (test.explicit_axes) {
                AddInitializer(builder, initializers, "axes", test.axes_dtype, { int64_t(test.axes.size()) },
                               test.axes);
                node_inputs.push_back("axes");
            } else {
                node_inputs.push_back("");
            }
        }
        builder.AddOutput("y", test.out_shape, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", node_inputs, { "y" });
        node.SetSinceVersion(test.explicit_axes ? 18 : 11);
        node.AddAttribute("mode", std::string("constant"));

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto outputs = RunGraph(std::move(graph),
                                      {
                                          { "x", input }
        },
                                      {});
        ExpectTensorNear(outputs.at("y"), core::dtype::kFloat32, test.out_shape, test.expected, 0);
    }
}

TEST(OperatorPad, EdgeAndReflectModesAcceptOmittedConstantValueAndDynamicLengths) {
    for (const std::string mode : { "edge", "reflect" }) {
        SCOPED_TRACE(mode);
        GraphBuilder builder("pad_" + mode);
        TensorMap    initializers;
        builder.AddInput("x", { 1, 2, core::kSpineDynamicDim }, core::dtype::kFloat16);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 6 }, { 0, 0, 1, 0, 0, 2 });
        builder.AddOutput("y", { 1, 2, core::kSpineDynamicDim }, core::dtype::kFloat16);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", mode);

        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto frame0 = MakeTensor(core::dtype::kFloat16, { 1, 2, 3 }, { 1, 2, 3, 4, 5, 6 });
        const auto frame1 = MakeTensor(core::dtype::kFloat16, { 1, 2, 4 }, { 10, 20, 30, 40, 50, 60, 70, 80 });
        const auto frames = RunGraphSequence(std::move(graph),
                                             {
                                                 { { "x", frame0 } },
                                                 { { "x", frame1 } },
                                             },
                                             {});
        const std::vector<double> expected0 = mode == "edge" ?
                                                  std::vector<double>{ 1, 1, 2, 3, 3, 3, 4, 4, 5, 6, 6, 6 } :
                                                  std::vector<double>{ 2, 1, 2, 3, 2, 1, 5, 4, 5, 6, 5, 4 };
        const std::vector<double> expected1 =
            mode == "edge" ? std::vector<double>{ 10, 10, 20, 30, 40, 40, 40, 50, 50, 60, 70, 80, 80, 80 } :
                             std::vector<double>{ 20, 10, 20, 30, 40, 30, 20, 60, 50, 60, 70, 80, 70, 60 };
        ExpectTensorNear(frames[0].at("y"), core::dtype::kFloat16, { 1, 2, 6 }, expected0, 0);
        ExpectTensorNear(frames[1].at("y"), core::dtype::kFloat16, { 1, 2, 7 }, expected1, 0);
    }
}

TEST(OperatorPad, RejectsUnsupportedModesAndNonConstantControlInputs) {
    // Unsupported mode ("wrap") must be rejected.
    {
        GraphBuilder builder("pad_wrap");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 4 }, { 0, 1, 0, 1 });
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", std::string("wrap"));
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }

    // Non-constant constant_value in constant mode must be rejected.
    {
        GraphBuilder builder("pad_runtime_val");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 4 }, { 0, 1, 0, 1 });
        builder.AddInput("val", {}, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "val" }, { "y" });
        node.SetSinceVersion(11);
        node.AddAttribute("mode", std::string("constant"));
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }

    // Invalid axes dtype (float) must be rejected.
    {
        GraphBuilder builder("pad_float_axes");
        TensorMap    initializers;
        builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
        AddInitializer(builder, initializers, "pads", core::dtype::kInt64, { 2 }, { 1, 1 });
        AddInitializer(builder, initializers, "axes", core::dtype::kFloat32, { 1 }, { 1.0 });
        builder.AddOutput("y", { 2, 5 }, core::dtype::kFloat32);
        auto & node = builder.AddNode("pad", "Pad", { "x", "pads", "", "axes" }, { "y" });
        node.SetSinceVersion(18);
        auto graph = builder.Build();
        AttachInitializers(*graph, initializers);
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNode(0), *graph));
    }
}

}  // namespace
}  // namespace spacemit::test
