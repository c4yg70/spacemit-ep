// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "spine_graph_test_builder.h"

#include <gtest/gtest.h>
#include <optional>

namespace spacemit::test {
namespace {
using core::SpineDims;
using core::SpineDType;
using onnxruntime::spacemit::SpineGraphTestBuilder;

TEST(DefaultFlattenCapability, RejectsUnknownRankBeforeImport) {
    for (const int axis : { 0, 2 }) {
        SCOPED_TRACE(axis);
        SpineGraphTestBuilder     builder("flatten_unknown_rank");
        auto &                    input = builder.AddInput("x", {}, SpineDType::kFloat32);
        ONNX_NAMESPACE::TypeProto type;
        type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        input.SetDeclaredType(std::move(type));  // No shape: this is not a declared scalar.
        builder.AddOutput("y", { 1, 1 }, SpineDType::kFloat32);
        auto & node = builder.AddNode("flatten", "Flatten", { "x" }, { "y" });
        node.AddAttribute("axis", axis);
        auto graph = builder.Build();
        ASSERT_EQ(input.GetShape(), nullptr);
        ASSERT_TRUE(input.Dim().empty());
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(node, *graph));
        // The direct importer must enforce the same boundary even when a caller
        // bypasses partitioning. Axis zero must not turn unknown rank into scalar.
        EXPECT_ANY_THROW(cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}));
    }
}

TEST(DefaultFlattenCapability, SharesAxisBoundsWithoutRequiringConcreteExtents) {
    struct Case {
        SpineDims              input;
        bool                   declared_scalar;
        std::optional<int64_t> axis;
        bool                   accepted;
        SpineDims              output;
    };

    const auto dynamic = core::kSpineDynamicDim;
    const Case cases[]{
        { { dynamic, 3, dynamic }, false, -3, true,  { 1, dynamic }       },
        { { dynamic, 3, dynamic }, false, -1, true,  { dynamic, dynamic } },
        { { dynamic, 3, dynamic }, false, 0,  true,  { 1, dynamic }       },
        { { dynamic, 3, dynamic }, false, 3,  true,  { dynamic, 1 }       },
        { { dynamic, 3, dynamic }, false, {}, true,  { dynamic, dynamic } },
        { { dynamic, 3, dynamic }, false, -4, false, { 1, 1 }             },
        { { dynamic, 3, dynamic }, false, 4,  false, { 1, 1 }             },
        { { 1 },                   true,  0,  true,  { 1, 1 }             },
        { { 1 },                   true,  1,  false, { 1, 1 }             },
        { { 1 },                   true,  {}, false, { 1, 1 }             },
        { { 1 },                   false, 1,  true,  { 1, 1 }             },
    };
    for (size_t index = 0; index < std::size(cases); ++index) {
        SCOPED_TRACE(index);
        const auto &          test = cases[index];
        SpineGraphTestBuilder builder("flatten_known_rank");
        auto &                input = builder.AddInput("x", test.input, SpineDType::kFloat32);
        if (test.declared_scalar) {
            ONNX_NAMESPACE::TypeProto type;
            type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
            type.mutable_tensor_type()->mutable_shape();
            input.SetDeclaredType(std::move(type));
        }
        builder.AddOutput("y", test.output, SpineDType::kFloat32);
        auto & node = builder.AddNode("flatten", "Flatten", { "x" }, { "y" });
        if (test.axis) {
            auto & attribute = node.Attributes()["axis"];
            attribute.set_type(ONNX_NAMESPACE::AttributeProto::INT);
            attribute.set_i(*test.axis);
        }
        auto graph = builder.Build();
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(node, *graph), test.accepted);
        cinn::tile_compiler::SpineGraphImportOptions options;
        options.preserve_logical_scalar = true;
        if (test.accepted) {
            auto imported = cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}, options);
            ASSERT_EQ(imported.outputs.size(), 1U);
            const auto actual = pir::ValueDims(imported.outputs.front());
            ASSERT_EQ(actual.size(), test.output.size());
            for (size_t axis = 0; axis < actual.size(); ++axis) {
                if (test.output[axis] < 0) {
                    EXPECT_LT(actual[axis], 0);
                } else {
                    EXPECT_EQ(actual[axis], test.output[axis]);
                }
            }
        } else {
            EXPECT_ANY_THROW(cinn::tile_compiler::SpineGraphImporter::Import(*graph, {}, options));
        }
    }
}
}  // namespace
}  // namespace spacemit::test
