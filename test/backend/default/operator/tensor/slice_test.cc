// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/spine_default_capability.h"
#include "backend/spine_executor_factory.h"
#include "operator_test_utils.h"
#include "paddle/frontend/op_utils.h"
#include "spert_arch_info.h"
#include <gtest/gtest.h>

namespace spacemit::test {
namespace {
struct SliceCase {
    DType       dtype;
    Dims        shape, starts, ends, axes, steps;
    std::string name;
    bool        attributes;
};

class OperatorSlice : public ::testing::TestWithParam<SliceCase> {};

TEST_P(OperatorSlice, PreservesSelectedCoordinatesAndStorageBits) {
    const auto                        test  = GetParam();
    const auto                        input = MakeBytePatternTensor(test.dtype, test.shape);
    std::vector<std::vector<int64_t>> indices(test.shape.size());
    for (size_t d = 0; d < test.shape.size(); ++d) {
        indices[d].resize(test.shape[d]);
        std::iota(indices[d].begin(), indices[d].end(), 0);
    }
    // Reference builds explicit selected coordinates, independently of native
    // row scheduling and production shape-inference helpers.
    for (size_t i = 0; i < test.starts.size(); ++i) {
        auto axis = test.axes.empty() ? static_cast<int64_t>(i) : test.axes[i];
        if (axis < 0) {
            axis += test.shape.size();
        }
        const auto dim = test.shape[axis], step = test.steps.empty() ? 1 : test.steps[i];
        auto       start = test.starts[i], end = test.ends[i];
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }
        start = std::clamp<int64_t>(start, 0, step > 0 ? dim : dim - 1);
        end   = std::clamp<int64_t>(end, step > 0 ? 0 : -1, step > 0 ? dim : dim - 1);
        indices[axis].clear();
        for (auto x = start; step > 0 ? x < end : x > end; x += step) {
            indices[axis].push_back(x);
        }
    }
    Dims shape;
    for (const auto & selected : indices) {
        shape.push_back(selected.size());
    }
    const auto bytes = core::DTypeBytes(test.dtype);
    Tensor     expected{ test.dtype, shape, std::vector<uint8_t>(core::ShapeSize(shape) * bytes) };
    for (int64_t linear = 0; linear < core::ShapeSize(shape); ++linear) {
        auto    remaining = linear;
        int64_t source = 0, pitch = 1;
        for (size_t d = shape.size(); d-- > 0;) {
            source += indices[d][remaining % shape[d]] * pitch;
            remaining /= shape[d];
            pitch *= test.shape[d];
        }
        std::copy_n(input.bytes.begin() + source * bytes, bytes, expected.bytes.begin() + linear * bytes);
    }
    GraphBuilder builder("operator_slice");
    auto         declared_input = test.shape, declared_output = shape;
    if (test.name == "ClampedDefaults") {
        declared_input[1] = declared_output[1] = -1;
    }
    builder.AddInput("x", declared_input, test.dtype);
    builder.AddOutput("y", declared_output, test.dtype);
    TensorMap                initializers;
    std::vector<std::string> operands{ "x" };
    if (!test.attributes) {
        const auto add = [&](const char * name, const Dims & values) {
            builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, core::dtype::kInt64);
            Tensor tensor{ core::dtype::kInt64,
                           { static_cast<int64_t>(values.size()) },
                           std::vector<uint8_t>(values.size() * 8) };
            std::memcpy(tensor.bytes.data(), values.data(), tensor.bytes.size());
            initializers.emplace(name, std::move(tensor));
            operands.push_back(name);
        };
        add("starts", test.starts);
        add("ends", test.ends);
        if (!test.axes.empty()) {
            add("axes", test.axes);
        }
        if (!test.steps.empty()) {
            if (test.axes.empty()) {
                operands.push_back("");
            }
            add("steps", test.steps);
        }
    }
    auto & op = builder.AddNode("slice", "Slice", operands, { "y" });
    if (test.attributes) {
        op.AddAttribute("starts", test.starts);
        op.AddAttribute("ends", test.ends);
        op.AddAttribute("axes", test.axes);
    }
    const auto outputs = RunGraph(builder.Build(),
                                  {
                                      { "x", input }
    },
                                  initializers);
    EXPECT_EQ(outputs.at("y").dtype, test.dtype);
    EXPECT_EQ(outputs.at("y").shape, shape);
    EXPECT_EQ(outputs.at("y").bytes, expected.bytes);
}

std::vector<SliceCase> SliceCases() {
    std::vector<SliceCase> cases;
    for (auto dtype : kDataMovementTypes) {
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 3, 5 },
             { 29, 61 },
             { 1, 2 },
             {},
             "Rectangle", false
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             { 1 },
             { 27 },
             { 1 },
             { 3 },
             "Rows", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 2 },
             { 64 },
             { -1 },
             { 3 },
             "Elements", false
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             { -1, -2 },
             { INT64_MIN, INT64_MIN },
             { 1, -1 },
             { -2, -3 },
             "Reverse", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 0, -9 },
             { INT64_MAX, INT64_MAX },
             {},
             {},
             "ClampedDefaults", false
        });
        cases.push_back({
            dtype, { 4, 27, 31 },
             { 12 },
             { 4 },
             { 1 },
             {},
             "Empty", false
        });
        cases.push_back({
            dtype, { 2, 32, 67 },
             { 5 },
             { 19 },
             { 1 },
             {},
             "Attribute", true
        });
    }
    return cases;
}

TEST(OperatorSliceShapeDerived, RefusesLossyNarrowingBeforeResolvingBounds) {
    using namespace core::dtype;
    for (int64_t start : { int64_t{ 1 }, INT64_C(4294967297) }) {
        GraphBuilder builder("slice_narrow_bound");
        builder.AddInput("x", { 6 }, kFloat32);
        builder.AddInitializer("wide", { 1 }, kInt64);
        builder.AddTensor("start", { 1 }, kInt32);
        builder.AddInitializer("end", { 1 }, kInt32);
        builder.AddOutput("y", { -1 }, kFloat32);
        builder.AddNode("narrow", "Cast", { "wide" }, { "start" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto_DataType_INT32));
        builder.AddNode("slice", "Slice", { "x", "start", "end" }, { "y" }).SetSinceVersion(13);
        auto       graph = builder.Build();
        const auto add   = [&](const char * name, auto value, int dtype) {
            auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            data->set_name(name);
            data->set_data_type(dtype);
            data->add_dims(1);
            data->set_raw_data(&value, sizeof(value));
            graph->AddInitializerData(std::move(data), true);
        };
        add("wide", start, ONNX_NAMESPACE::TensorProto::INT64);
        add("end", int32_t{ 4 }, ONNX_NAMESPACE::TensorProto::INT32);
        auto * slice = graph->GetSpineTensor("y")->GetProducer().GetNode();
        ASSERT_NE(slice, nullptr);
        Dims       starts;
        const bool known = ::onnxruntime::spacemit::ResolveShapeDerivedSlice(*slice, *graph, &starts);
        if (start == 1) {
            ASSERT_TRUE(known);
            EXPECT_EQ(starts, (Dims{ 1 }));
            auto out = RunGraph(std::move(graph),
                                {
                                    { "x", MakeTensor(kFloat32, { 6 }, { 0, 1, 2, 3, 4, 5 }) }
            },
                                {});
            ExpectTensorNear(out.at("y"), kFloat32, { 3 }, { 1, 2, 3 }, 0);
        } else {
            // Inferring directly from the I64 source would silently make
            // this Slice empty. Keep conversion semantics with the provider.
            EXPECT_FALSE(known);
            EXPECT_TRUE(starts.empty());
        }
    }
}

std::shared_ptr<ONNX_NAMESPACE::TensorProto> ShapeVector(const char * name, const Dims & values) {
    auto data = std::make_shared<ONNX_NAMESPACE::TensorProto>();
    data->set_name(name);
    data->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
    data->add_dims(values.size());
    for (auto value : values) {
        data->add_int64_data(value);
    }
    return data;
}

TEST(OperatorReshapeShapeDerived, OnlyStaticProofReadsTheDataAxis) {
    using namespace core::dtype;
    GraphBuilder builder("reshape_admission");
    builder.AddInput("x", { -1, 1 }, kFloat32);
    for (auto name : { "start", "end", "axes" }) {
        builder.AddInitializer(name, { 1 }, kInt64);
    }
    builder.AddTensor("view", { -1, 1 }, kFloat32);
    builder.AddTensor("target", { 1 }, kInt64);
    builder.AddOutput("y", { -1 }, kFloat32);
    builder.AddNode("slice", "Slice", { "x", "start", "end", "axes" }, { "view" });
    builder.AddNode("shape", "Shape", { "x" }, { "target" }).AddAttribute("end", 1);
    auto & reshape = builder.AddNode("reshape", "Reshape", { "view", "target" }, { "y" });
    auto   graph   = builder.Build();
    graph->AddInitializerData(ShapeVector("start", { 0 }), true);
    graph->AddInitializerData(ShapeVector("end", { 1 }), true);
    auto axes  = ShapeVector("axes", { 1 });
    int  reads = 0;
    graph->AddDeferredInitializer(*graph->GetSpineTensor("axes"), [&] {
        ++reads;
        return axes.get();
    });

    // Admission accepts either a runtime or a static target. Only producing
    // the zero marker needs proof that Slice preserved the original axis.
    EXPECT_TRUE(operator_impl::IsDefaultNodeSupported(reshape, *graph));
    EXPECT_EQ(reads, 0);
    Dims target;
    ASSERT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target, true));
    EXPECT_EQ(target, (Dims{ 0 }));
    EXPECT_GT(reads, 0);
    EXPECT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph));
}

TEST(OperatorReshapeShapeDerived, RuntimeAdmissionStillChecksTheTailAfterAnUnknownAxis) {
    using namespace core::dtype;
    const auto check = [](const Dims & tail, bool allowzero, bool valid) {
        SCOPED_TRACE(::testing::PrintToString(tail));
        GraphBuilder builder("reshape_dynamic_prefix");
        const auto   rank = static_cast<int64_t>(tail.size() + 1);
        builder.AddInput("x", { -1 }, kFloat32);
        builder.AddInput("data", { -1 }, kFloat32);
        builder.AddInitializer("tail", { rank - 1 }, kInt64);
        builder.AddTensor("prefix", { 1 }, kInt64);
        builder.AddTensor("target", { rank }, kInt64);
        builder.AddOutput("y", Dims(rank, -1), kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "prefix" });
        builder.AddNode("concat", "Concat", { "prefix", "tail" }, { "target" }).AddAttribute("axis", 0);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        reshape.AddAttribute("allowzero", static_cast<int>(allowzero));
        auto graph = builder.Build();
        graph->AddInitializerData(ShapeVector("tail", tail), true);

        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), valid);
        // Independent dynamic inputs cannot justify replacing the first axis with zero.
        Dims target{ 17 };
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target, true), valid);
        EXPECT_EQ(target, (Dims{ 17 }));
        EXPECT_FALSE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph));
    };
    check({ -1 }, false, true);
    check({ -2 }, false, false);
    check({ -1, -1 }, false, false);
    check({ 0 }, false, false);  // no corresponding axis to copy
    check({ 0, -1 }, true, false);
}

TEST(OperatorReshapeShapeDerived, ShapeSelectionsDoNotResolveDiscardedAxes) {
    using namespace core::dtype;
    const auto check = [](bool gather, bool valid) {
        SCOPED_TRACE(gather);
        SCOPED_TRACE(valid);
        GraphBuilder builder("selected_shape_axes");
        builder.AddInput("x", { 1, -1, 3, 4 }, kFloat32);
        builder.AddInput("data", { 12 }, kFloat32);
        builder.AddTensor("view", { 1, -1, 3, 4 }, kFloat32);
        builder.AddTensor("shape", { 3 }, kInt64);
        builder.AddTensor("target", { 2 }, kInt64);
        builder.AddOutput("y", { 4, 3 }, kFloat32);
        for (auto name : { "lo", "hi", "axes" }) {
            builder.AddInitializer(name, { 1 }, kInt64);
        }
        builder.AddNode("view", "Slice", { "x", "lo", "hi", "axes" }, { "view" });
        builder.AddNode("shape", "Shape", { "view" }, { "shape" }).AddAttribute("start", -3);
        if (gather) {
            builder.AddInitializer("indices", { 2 }, kInt64);
            builder.AddNode("select", "Gather", { "shape", "indices" }, { "target" }).AddAttribute("axis", -1);
        } else {
            for (auto name : { "start", "end", "step" }) {
                builder.AddInitializer(name, { 1 }, kInt64);
            }
            builder.AddNode("select", "Slice", { "shape", "start", "end", "", "step" }, { "target" });
        }
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();
        graph->AddInitializerData(ShapeVector("lo", { 0 }), true);
        graph->AddInitializerData(ShapeVector("hi", { 1 }), true);
        if (gather) {
            graph->AddInitializerData(ShapeVector("indices", { valid ? -1 : -4, 1 }), true);
        } else {
            graph->AddInitializerData(ShapeVector("start", { -1 }), true);
            graph->AddInitializerData(ShapeVector("end", { 0 }), true);
            graph->AddInitializerData(ShapeVector("step", { valid ? -1 : 0 }), true);
        }
        // Resolving the omitted dynamic axis would fetch this unrelated parameter.
        int  reads = 0;
        auto axes  = ShapeVector("axes", { 0 });
        graph->AddDeferredInitializer(*graph->GetSpineTensor("axes"), [&] {
            ++reads;
            return axes.get();
        });
        Dims target;
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), valid);
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), valid);
        EXPECT_EQ(target, (valid ? Dims{ 4, 3 } : Dims{}));
        EXPECT_EQ(reads, 0);
    };
    for (bool gather : { false, true }) {
        check(gather, true);
        check(gather, false);  // out-of-range index or zero step
    }
}

TEST(OperatorReshapeShapeDerived, SelectionCannotBypassANarrowingCast) {
    using namespace core::dtype;
    for (int64_t extent : { int64_t{ 3 }, INT64_C(4294967297) }) {
        SCOPED_TRACE(extent);
        GraphBuilder builder("shape_cast_then_select");
        builder.AddInput("x", { 2, extent }, kFloat32);
        builder.AddInput("data", { 2 }, kFloat32);
        builder.AddInitializer("index", { 1 }, kInt64);
        builder.AddTensor("shape", { 2 }, kInt64);
        builder.AddTensor("narrow", { 2 }, kInt32);
        builder.AddTensor("selected", { 1 }, kInt32);
        builder.AddTensor("target", { 1 }, kInt64);
        builder.AddOutput("y", { 2 }, kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "shape" });
        builder.AddNode("narrow", "Cast", { "shape" }, { "narrow" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::INT32));
        builder.AddNode("select", "Gather", { "narrow", "index" }, { "selected" });
        builder.AddNode("widen", "Cast", { "selected" }, { "target" })
            .AddAttribute("to", static_cast<int>(ONNX_NAMESPACE::TensorProto::INT64));
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();
        graph->AddInitializerData(ShapeVector("index", { 0 }), true);

        // The cast still applies to the second axis before Gather discards it.
        Dims target;
        EXPECT_EQ(operator_impl::IsDefaultNodeSupported(reshape, *graph), extent == 3);
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), extent == 3);
        EXPECT_EQ(target, extent == 3 ? Dims{ 2 } : Dims{});
    }
}

TEST(OperatorReshapeShapeDerived, SelectedAxisKeepsTheOriginalRecursionBudget) {
    using namespace core::dtype;
    // Gather and Shape use two levels before the first producer. A known
    // extent can still be read at the limit, but no further op may be traced.
    for (int identities : { 22, 23 }) {
        SCOPED_TRACE(identities);
        GraphBuilder builder("selected_axis_depth");
        builder.AddInput("x", { 4, 2 }, kFloat32);
        builder.AddInput("data", { 4 }, kFloat32);
        builder.AddTensor("transposed", { -1, -1 }, kFloat32);
        builder.AddNode("transpose", "Transpose", { "x" }, { "transposed" });
        std::string last = "transposed";
        for (int i = 0; i < identities; ++i) {
            const auto name = "id" + std::to_string(i);
            builder.AddTensor(name, { -1, -1 }, kFloat32);
            builder.AddNode(name, "Identity", { last }, { name });
            last = name;
        }
        builder.AddInitializer("index", { 1 }, kInt64);
        builder.AddTensor("shape", { 2 }, kInt64);
        builder.AddTensor("target", { 1 }, kInt64);
        builder.AddOutput("y", { 4 }, kFloat32);
        builder.AddNode("shape", "Shape", { last }, { "shape" });
        builder.AddNode("select", "Gather", { "shape", "index" }, { "target" });
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        reshape.AddAttribute("allowzero", 1);
        auto graph = builder.Build();
        graph->AddInitializerData(ShapeVector("index", { -1 }), true);
        Dims target;
        EXPECT_EQ(::onnxruntime::spacemit::ResolveShapeDerivedReshape(reshape, *graph, &target), identities == 22);
        EXPECT_EQ(target, identities == 22 ? Dims{ 4 } : Dims{});
    }
}

TEST(OperatorReshapeShapeDerived, AxisProofCannotChangeLaterTargetValues) {
    using namespace core::dtype;
    using ::onnxruntime::spacemit::ResolveShapeDerivedReshape;
    for (int64_t extent : { 0, 4 }) {
        SCOPED_TRACE(extent);
        GraphBuilder builder("reshape_proof_isolation");
        builder.AddInput("x", { extent }, kFloat32);
        builder.AddInput("mask", { -1 }, kFloat32);
        std::string last = "x";
        for (int i = 0; i < 24; ++i) {
            const auto name = "relu" + std::to_string(i);
            builder.AddTensor(name, { -1 }, kFloat32);
            builder.AddNode(name, "Relu", { last }, { name });
            last = name;
        }
        builder.AddTensor("data", { -1 }, kFloat32);
        builder.AddNode("data", "Add", { last, "mask" }, { "data" });
        builder.AddTensor("first", { 1 }, kInt64);
        builder.AddTensor("second", { 1 }, kInt64);
        builder.AddNode("first", "Shape", { "data" }, { "first" });
        builder.AddNode("second", "Shape", { last }, { "second" });
        builder.AddTensor("target", { 2 }, kInt64);
        builder.AddNode("concat", "Concat", { "first", "second" }, { "target" }).AddAttribute("axis", 0);
        builder.AddOutput("y", { -1, -1 }, kFloat32);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "data", "target" }, { "y" });
        auto   graph   = builder.Build();

        // Tracing the first term through Add reaches x one level earlier
        // than evaluating the second term. The latter must remain dynamic.
        Dims target{ 17 };
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, nullptr, true));
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, &target, true));
        EXPECT_EQ(target, (Dims{ 17 }));
        EXPECT_FALSE(ResolveShapeDerivedReshape(reshape, *graph));
        EXPECT_TRUE(ResolveShapeDerivedReshape(reshape, *graph, nullptr, true));
    }
}

TEST(OperatorReshapeShapeDerived, ScalarShapeAndUnitBroadcastHaveAnEmptyTarget) {
    using namespace core::dtype;
    for (bool reverse : { false, true }) {
        GraphBuilder builder("source_empty_shape");
        builder.AddInput("x", {}, kFloat32);
        builder.AddTensor("shape", { 0 }, kInt64);
        builder.AddInitializer("one", { 1 }, kInt64);
        builder.AddTensor("target", { 0 }, kInt64);
        builder.AddOutput("y", {}, kFloat32);
        builder.AddNode("shape", "Shape", { "x" }, { "shape" }).SetSinceVersion(19);
        std::vector<std::string> operands{ "one", "shape" };
        if (reverse) {
            std::reverse(operands.begin(), operands.end());
        }
        builder.AddNode("add", "Add", operands, { "target" });
        builder.AddNode("reshape", "Reshape", { "x", "target" }, { "y" });
        auto graph = builder.Build();
        auto one   = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        one->set_name("one");
        one->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
        one->add_dims(1);
        one->add_int64_data(1);
        graph->AddInitializerData(std::move(one), true);
        const auto * reshape = graph->GetSpineTensor("y")->GetProducer().GetNode();
        ASSERT_NE(reshape, nullptr);
        Dims target{ 1 };
        EXPECT_TRUE(::onnxruntime::spacemit::ResolveShapeDerivedReshape(*reshape, *graph, &target));
        EXPECT_TRUE(target.empty());
    }
}

TEST(OperatorSliceShapeDerived, FoldsRoPEAndMlpShapeExpressionsAcrossDynamicInputs) {
    using namespace core::dtype;
    const auto add_i64 = [](GraphBuilder & builder, TensorMap & inits, const char * name, const Dims & shape,
                            const std::vector<int64_t> & values) {
        builder.AddInitializer(name, shape, kInt64);
        Tensor t{ kInt64, shape, std::vector<uint8_t>(values.size() * sizeof(int64_t)) };
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
        inits.emplace(name, std::move(t));
    };

    // 1. RoPE half-head Slice: Unsqueeze(Div(Gather(Shape(x), 3), 2), [0])
    {
        GraphBuilder builder("rope_shape_derived_slice");
        TensorMap    inits;
        builder.AddInput("x", { -1, 4, -1, 8 }, kFloat16);
        builder.AddTensor("sh", { 4 }, kInt64);
        builder.AddTensor("d", {}, kInt64);
        builder.AddTensor("half", {}, kInt64);
        builder.AddTensor("half1d", { 1 }, kInt64);
        builder.AddOutput("lo", { -1, 4, -1, 4 }, kFloat16);
        builder.AddOutput("hi", { -1, 4, -1, 4 }, kFloat16);

        add_i64(builder, inits, "idx3", {}, { 3 });
        add_i64(builder, inits, "two", {}, { 2 });
        add_i64(builder, inits, "zero", { 1 }, { 0 });
        add_i64(builder, inits, "inf", { 1 }, { INT64_MAX });
        add_i64(builder, inits, "axis3", { 1 }, { 3 });
        add_i64(builder, inits, "step1", { 1 }, { 1 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "idx3" }, { "d" }).SetSinceVersion(13);
        builder.AddNode("div", "Div", { "d", "two" }, { "half" }).SetSinceVersion(14);
        builder.AddNode("unsq", "Unsqueeze", { "half", "zero" }, { "half1d" }).SetSinceVersion(13);
        builder.AddNode("slice_lo", "Slice", { "x", "zero", "half1d", "axis3", "step1" }, { "lo" }).SetSinceVersion(13);
        builder.AddNode("slice_hi", "Slice", { "x", "half1d", "inf", "axis3", "step1" }, { "hi" }).SetSinceVersion(13);

        auto graph = builder.Build();
        for (const auto & [name, tensor] : inits) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(name);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
            for (auto d : tensor.shape) {
                proto->add_dims(d);
            }
            proto->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            graph->AddInitializerData(std::move(proto), true);
        }
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap> frames;
        std::vector<Dims>      shapes{
                 { 1, 4, 5, 8 },
                 { 2, 4, 3, 8 },
                 { 1, 4, 5, 8 }
        };
        for (size_t f = 0; f < shapes.size(); ++f) {
            frames.push_back({
                { "x", MakeBytePatternTensor(kFloat16, shapes[f], static_cast<uint8_t>(f * 7)) }
            });
        }
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), shapes.size());
        for (size_t f = 0; f < shapes.size(); ++f) {
            const auto & x    = frames[f].at("x");
            const Dims   half = { shapes[f][0], shapes[f][1], shapes[f][2], 4 };
            EXPECT_EQ(results[f].at("lo").shape, half);
            EXPECT_EQ(results[f].at("hi").shape, half);
            const int64_t rows = shapes[f][0] * shapes[f][1] * shapes[f][2];
            for (int64_t r = 0; r < rows; ++r) {
                EXPECT_EQ(std::memcmp(results[f].at("lo").bytes.data() + r * 8, x.bytes.data() + r * 16, 8), 0);
                EXPECT_EQ(std::memcmp(results[f].at("hi").bytes.data() + r * 8, x.bytes.data() + r * 16 + 8, 8), 0);
            }
        }
    }

    // 2. GeGLU MLP Slice: Div(Add(Gather(Shape(x), [-1]), [1]), [2]) and Mul(..., [2])
    {
        GraphBuilder builder("mlp_shape_derived_slice");
        TensorMap    inits;
        builder.AddInput("x", { -1, -1, 12 }, kFloat16);
        builder.AddTensor("sh", { 3 }, kInt64);
        builder.AddTensor("last", { 1 }, kInt64);
        builder.AddTensor("plus1", { 1 }, kInt64);
        builder.AddTensor("mid", { 1 }, kInt64);
        builder.AddTensor("end", { 1 }, kInt64);
        builder.AddOutput("a", { -1, -1, 6 }, kFloat16);
        builder.AddOutput("b", { -1, -1, 6 }, kFloat16);

        add_i64(builder, inits, "idx_m1", { 1 }, { -1 });
        add_i64(builder, inits, "one", { 1 }, { 1 });
        add_i64(builder, inits, "two", { 1 }, { 2 });
        add_i64(builder, inits, "zero", { 1 }, { 0 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "idx_m1" }, { "last" }).SetSinceVersion(13);
        builder.AddNode("add", "Add", { "last", "one" }, { "plus1" }).SetSinceVersion(14);
        builder.AddNode("div", "Div", { "plus1", "two" }, { "mid" }).SetSinceVersion(14);
        builder.AddNode("mul", "Mul", { "mid", "two" }, { "end" }).SetSinceVersion(14);
        builder.AddNode("sl_a", "Slice", { "x", "zero", "mid", "idx_m1", "one" }, { "a" }).SetSinceVersion(13);
        builder.AddNode("sl_b", "Slice", { "x", "mid", "end", "idx_m1", "one" }, { "b" }).SetSinceVersion(13);

        auto graph = builder.Build();
        for (const auto & [name, tensor] : inits) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(name);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
            for (auto d : tensor.shape) {
                proto->add_dims(d);
            }
            proto->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            graph->AddInitializerData(std::move(proto), true);
        }
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto x   = MakeBytePatternTensor(kFloat16, { 2, 5, 12 }, 3);
        const auto out = RunGraph(std::move(graph),
                                  {
                                      { "x", x }
        },
                                  {}, 3);
        EXPECT_EQ(out.at("a").shape, (Dims{ 2, 5, 6 }));
        EXPECT_EQ(out.at("b").shape, (Dims{ 2, 5, 6 }));
        for (int64_t r = 0; r < 10; ++r) {
            EXPECT_EQ(std::memcmp(out.at("a").bytes.data() + r * 12, x.bytes.data() + r * 24, 12), 0);
            EXPECT_EQ(std::memcmp(out.at("b").bytes.data() + r * 12, x.bytes.data() + r * 24 + 12, 12), 0);
        }
    }
}

TEST(OperatorReshapeShapeDerived, PreservesTrailingAxesThroughRank16) {
    using namespace core::dtype;
    const auto input = MakeBytePatternTensor(kFloat16, { 6 });
    for (int64_t rank = 10; rank <= 16; ++rank) {
        SCOPED_TRACE(rank);
        GraphBuilder builder("high_rank_reshape");
        builder.AddInput("x", { 6 }, kFloat16);
        builder.AddInput("dims", { rank }, kInt64);
        builder.AddOutput("y", Dims(rank, -1), kFloat16);
        auto & reshape = builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" });
        reshape.SetSinceVersion(14);
        ASSERT_TRUE(operator_impl::IsDefaultNodeSupported(reshape, builder.Graph()));

        // Both non-unit extents must survive shape inference, including the last slot.
        Dims target(rank, 1);
        target[rank - 2]     = 2;
        target[rank - 1]     = 3;
        const auto      dims = MakeTensor(kInt64, { rank }, std::vector<double>(target.begin(), target.end()));
        const TensorMap inputs{
            { "x",    input },
            { "dims", dims  }
        };
        const auto out = RunGraph(builder.Build(), inputs, {});
        EXPECT_EQ(out.at("y").dtype, kFloat16);
        EXPECT_EQ(out.at("y").shape, target);
        EXPECT_EQ(out.at("y").bytes, input.bytes);
    }
}

TEST(OperatorReshapeShapeDerived, RejectsRuntimeTargetBeyondRank16BeforeImport) {
    GraphBuilder builder("oversized_reshape");
    builder.AddInput("x", { 6 }, core::dtype::kFloat16);
    builder.AddInput("dims", { 17 }, core::dtype::kInt64);
    builder.AddOutput("y", Dims(17, -1), core::dtype::kFloat16);
    auto & reshape = builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" });
    reshape.SetSinceVersion(14);
    EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(reshape, builder.Graph()));
}

TEST(OperatorReshapeShapeDerived, RejectsInvalidTargetAndRebuildsOnTheSameExecutor) {
    GraphBuilder builder("runtime_shape_recovery");
    builder.AddInput("x", { 2, 12 }, core::dtype::kFloat32);
    builder.AddInput("dims", { 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddNode("reshape", "Reshape", { "x", "dims" }, { "y" }).SetSinceVersion(14);
    backend::SpineExecutorConfiguration config;
    config.kind                = backend::SpineImplBackendKind::kDefaultImpl;
    config.runtime.num_threads = 2;
    const auto arch            = SpineCoreArchID(spert::backend_info(config.runtime.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(config.runtime.core_arch_info, arch);
    auto executor = backend::CreateSpineGraphExecutor(builder.Build(), config);
    executor->Compile();
    std::array<float, 24>         data{};
    std::array<int64_t, 3>        target{ 3, 2, 4 };
    framework::SpineGraphIOTensor x(
        {
            core::dtype::kFloat32, { 2, 12 }
    },
        data.data());
    framework::SpineGraphIOTensor dims({ core::dtype::kInt64, { 3 } }, target.data());
    executor->BindInputs({ &x.View(), &dims.View() });
    executor->PrepareForRun();
    EXPECT_EQ(executor->GetOutputInfo("y").shape, (Dims{ 3, 2, 4 }));
    // Keep both descriptors and addresses identical. Only their contents change.
    target[0] = 5;
    EXPECT_ANY_THROW(executor->PrepareForRun());
    EXPECT_ANY_THROW(executor->GetOutputInfo("y"));
    target = { 4, 3, 2 };
    executor->PrepareForRun();
    EXPECT_EQ(executor->GetOutputInfo("y").shape, (Dims{ 4, 3, 2 }));
}

TEST(OperatorReshapeShapeDerived, ExecutesRuntimeShapeExpressionsAndDynamicShapeInputs) {
    using namespace core::dtype;
    const auto add_i64 = [](GraphBuilder & builder, TensorMap & inits, const char * name, const Dims & shape,
                            const std::vector<int64_t> & values) {
        builder.AddInitializer(name, shape, kInt64);
        Tensor t{ kInt64, shape, std::vector<uint8_t>(values.size() * sizeof(int64_t)) };
        std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
        inits.emplace(name, std::move(t));
    };

    // 1. Runtime Reshape after broadcast Add with an independent mask input
    //    (cannot fold statically because data.dim[0] mixes x and mask).
    {
        GraphBuilder builder("runtime_shape_derived_reshape");
        TensorMap    inits;
        builder.AddInput("x", { -1, -1, 12 }, kFloat16);
        builder.AddInput("mask", { -1, -1, 12 }, kFloat16);
        builder.AddTensor("sh", { 3 }, kInt64);
        builder.AddTensor("b0", {}, kInt64);
        builder.AddTensor("b1", { 1 }, kInt64);
        builder.AddTensor("tgt", { 3 }, kInt64);
        builder.AddTensor("added", { -1, -1, 12 }, kFloat16);
        builder.AddOutput("y", { -1, -1, 6 }, kFloat16);

        add_i64(builder, inits, "zero_s", {}, { 0 });
        add_i64(builder, inits, "zero_1d", { 1 }, { 0 });
        add_i64(builder, inits, "m1", { 1 }, { -1 });
        add_i64(builder, inits, "six", { 1 }, { 6 });

        builder.AddNode("shape", "Shape", { "x" }, { "sh" }).SetSinceVersion(19);
        builder.AddNode("gather", "Gather", { "sh", "zero_s" }, { "b0" }).SetSinceVersion(13);
        builder.AddNode("unsq", "Unsqueeze", { "b0", "zero_1d" }, { "b1" }).SetSinceVersion(13);
        builder.AddNode("concat", "Concat", { "b1", "m1", "six" }, { "tgt" }).AddAttribute("axis", 0);
        builder.AddNode("add", "Add", { "x", "mask" }, { "added" }).SetSinceVersion(14);
        builder.AddNode("reshape", "Reshape", { "added", "tgt" }, { "y" }).SetSinceVersion(19);

        auto graph = builder.Build();
        for (const auto & [name, tensor] : inits) {
            auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
            proto->set_name(name);
            proto->set_data_type(ONNX_NAMESPACE::TensorProto::INT64);
            for (auto d : tensor.shape) {
                proto->add_dims(d);
            }
            proto->set_raw_data(tensor.bytes.data(), tensor.bytes.size());
            graph->AddInitializerData(std::move(proto), true);
        }
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap> frames;
        std::vector<Dims>      in_shapes{
                 { 1, 3, 12 },
                 { 2, 5, 12 },
                 { 1, 3, 12 }
        };
        for (const auto & s : in_shapes) {
            const auto n = static_cast<size_t>(core::ShapeSize(s));
            frames.push_back({
                { "x",    MakeTensor(kFloat16, s, std::vector<double>(n, 1.5)) },
                { "mask", MakeTensor(kFloat16, s, std::vector<double>(n, 0.5)) }
            });
        }
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), in_shapes.size());
        for (size_t i = 0; i < in_shapes.size(); ++i) {
            const Dims expected_shape{ in_shapes[i][0], in_shapes[i][1] * 2, 6 };
            ExpectTensorNear(results[i].at("y"), kFloat16, expected_shape,
                             std::vector<double>(static_cast<size_t>(core::ShapeSize(expected_shape)), 2.0), 1e-3);
        }
    }

    // 2. Runtime 1D INT64 subgraph input whose VALUES change while its shape [3]
    //    stays identical must recompile and reshape accurately.
    {
        GraphBuilder builder("runtime_input_reshape");
        builder.AddInput("x", { -1, -1 }, kFloat32);
        builder.AddInput("shape_in", { 3 }, kInt64);
        builder.AddOutput("y", { -1, -1, -1 }, kFloat32);
        builder.AddNode("reshape", "Reshape", { "x", "shape_in" }, { "y" }).SetSinceVersion(19);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        const auto make_shape = [](const std::vector<int64_t> & vals) {
            Tensor t{ kInt64, { 3 }, std::vector<uint8_t>(3 * sizeof(int64_t)) };
            std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
            return t;
        };
        const auto             data = MakeBytePatternTensor(kFloat32, { 4, 6 }, 11);
        std::vector<TensorMap> frames{
            { { "x", data }, { "shape_in", make_shape({ 1, -1, 6 }) } },
            { { "x", data }, { "shape_in", make_shape({ 2, 3, 4 }) }  },
            { { "x", data }, { "shape_in", make_shape({ 1, -1, 6 }) } },
        };
        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), 3u);
        EXPECT_EQ(results[0].at("y").shape, (Dims{ 1, 4, 6 }));
        EXPECT_EQ(results[0].at("y").bytes, data.bytes);
        EXPECT_EQ(results[1].at("y").shape, (Dims{ 2, 3, 4 }));
        EXPECT_EQ(results[1].at("y").bytes, data.bytes);
        EXPECT_EQ(results[2].at("y").shape, (Dims{ 1, 4, 6 }));
        EXPECT_EQ(results[2].at("y").bytes, data.bytes);
    }
}

INSTANTIATE_TEST_SUITE_P(StorageWidths,
                         OperatorSlice,
                         ::testing::ValuesIn(SliceCases()),
                         [](const ::testing::TestParamInfo<SliceCase> & info) {
                             return core::DTypeName(info.param.dtype) + "_" + info.param.name;
                         });
}  // namespace
}  // namespace spacemit::test
