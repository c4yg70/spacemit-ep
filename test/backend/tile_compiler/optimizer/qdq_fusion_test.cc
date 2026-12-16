// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "optimizer_test_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/frontend/frontend_optimize.h"
#include <limits>

namespace spacemit::optimizer_test {
namespace {
void AddEncoding(SpineGraphTestBuilder & builder,
                 InitializerData &       data,
                 const std::string &     name,
                 float                   scale,
                 int8_t                  zero) {
    builder.AddInitializer(name + "_scale", { 1 }, core::dtype::kFloat32);
    builder.AddInitializer(name + "_zero", { 1 }, core::dtype::kInt8);
    data[name + "_scale"] = Bytes<float>({ scale });
    data[name + "_zero"]  = Bytes<int8_t>({ zero });
}

void ExpectEncoding(const OptimizedGraph & graph, pir::Operation * operation, size_t slot, float scale, int8_t zero) {
    ASSERT_TRUE(OptimizedGraph::OwnedByInit(operation->operand_source(slot)));
    ASSERT_TRUE(OptimizedGraph::OwnedByInit(operation->operand_source(slot + 1)));
    EXPECT_EQ(graph.PreparedData(operation->operand_source(slot)), (std::vector<double>{ scale }));
    EXPECT_EQ(graph.PreparedData(operation->operand_source(slot + 1)), (std::vector<double>{ double(zero) }));
}
}  // namespace

TEST(OptimizerWeightProof, UsesTheLogicalReductionBeforeReadingCodes) {
    pir::TensorDataContext    constants;
    auto *                    context = pir::IrContext::Instance();
    pir::Program              program(context);
    // K=65793 admits every signed byte. With one more row a sparse
    // matrix still fits, but a column of -128 must be rejected.
    constexpr int64_t         limit = INT32_MAX / 255 / 128;
    const std::vector<int8_t> worst((limit + 1) * 2, -128);
    const auto                weight = [&](int64_t k) {
        auto type = pir::DenseTensorType::get(context, pir::Int8Type::get(context), common::make_ddim({ k, 2 }));
        return constants.RegisterBuffer(
            *program.block(), type,
            pir::TensorDataContext::ByteView(reinterpret_cast<const uint8_t *>(worst.data()),
                                                            static_cast<size_t>(k * 2)));
    };
    const auto bounded = weight(limit);
    EXPECT_TRUE(pir::MatmulInt32AccumulationSafe(bounded, false, constants));
    EXPECT_FALSE(constants.FindInt8Statistics(bounded, 1));
    const auto dense = weight(limit + 1);
    EXPECT_FALSE(pir::MatmulInt32AccumulationSafe(dense, false, constants));
    const auto stats = constants.FindInt8Statistics(dense, 1);
    ASSERT_TRUE(stats);
    EXPECT_EQ((*stats)[0].l1, 128 * (limit + 1));
    EXPECT_EQ(constants.ReduceInt8(dense, 1), stats);
    constants.RemoveInitializer(dense);
    EXPECT_FALSE(constants.FindInt8Statistics(dense, 1));

    auto type = pir::DenseTensorType::get(context, pir::Int8Type::get(context), common::make_ddim({ 2, limit + 1 }));
    std::vector<uint8_t> sparse(worst.size());
    sparse.back()  = 128;
    const auto rhs = constants.RegisterConstant(*program.block(), type, std::move(sparse));
    EXPECT_TRUE(pir::MatmulInt32AccumulationSafe(rhs, true, constants));
    // Replacing even an equal-size value must invalidate the old proof.
    ASSERT_TRUE(constants.FindInt8Statistics(rhs, 0));
    std::vector<uint8_t> replacement(worst.size());
    std::fill(replacement.begin() + limit + 1, replacement.end(), 128);
    constants.ReplaceConstant(rhs, std::move(replacement));
    EXPECT_FALSE(constants.FindInt8Statistics(rhs, 0));
    EXPECT_FALSE(pir::MatmulInt32AccumulationSafe(rhs, true, constants));
}

namespace {
OptimizedGraph QuantizedConvForProof(int64_t reduction, int8_t code, float scale, float bias) {
    SpineGraphTestBuilder builder("conv_weight_proof");
    InitializerData       data;
    // The Conv1D QDQ binder validates the requantization range before fusion.
    const SpineDims       x{ 1, 4, reduction / 4 }, w{ 2, reduction / 4, 4 }, y{ 1, 1, 2 };
    builder.AddInput("x", x, core::dtype::kInt8);
    builder.AddInitializer("w", w, core::dtype::kInt8);
    builder.AddInitializer("b", { 2 }, core::dtype::kFloat32);
    data["w"] = Bytes(std::vector<int8_t>(2 * reduction, code));
    data["b"] = Bytes<float>({ bias, bias });
    AddEncoding(builder, data, "x", 1.f, -128);
    AddEncoding(builder, data, "w", scale, 0);
    AddEncoding(builder, data, "y", 1.f, 0);
    builder.AddTensor("dx", x, core::dtype::kFloat32);
    builder.AddTensor("dw", w, core::dtype::kFloat32);
    builder.AddTensor("out", y, core::dtype::kFloat32);
    builder.AddOutput("y", y, core::dtype::kInt8);
    builder.AddNode("dx", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "dx" });
    builder.AddNode("dw", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "dw" });
    builder.AddNode("conv", "Conv", { "dx", "dw", "b" }, { "out" }).OpDomain() = framework::kMSInternalNHWCDomain;
    builder.AddNode("q", "QuantizeLinear", { "out", "y_scale", "y_zero" }, { "y" });
    return OptimizedGraph(builder.Build(), data);
}
}  // namespace

TEST(OptimizerWeightProof, InconclusiveConvRangeRetainsSafeSparseRequantization) {
    for (const int8_t code : { 0, -128 }) {
        auto graph = QuantizedConvForProof(2304, code, 64.f, 0.f);
        // 64 * 256 * 128 * 2304 exceeds INT32_MAX. Only the sparse
        // instance can remove the original output quantization.
        EXPECT_EQ(graph.Forward("pd_op.quantize_linear").empty(), code == 0);
    }
}

TEST(OptimizerWeightProof, HpFallsBackOnlyWhenActualFoldedBiasOverflows) {
    const auto caps = DefaultTestCapabilities();
    for (const int8_t code : { 0, 127 }) {
        auto       graph = QuantizedConvForProof(1024, code, 1.f / 256.f, 10000.f);
        const auto convs = graph.Forward("pd_op.conv1d_im2col_mmt4d");
        ASSERT_EQ(convs.size(), 1u);
        // Scale alone is eligible. The correction raises the dense bias
        // to 75024, whereas zero weights leave the FP16 bias finite.
        const bool hp = caps.HasIme2() && caps.VlenBits() == 1024 && code == 0;
        EXPECT_EQ(graph.Prepared("pd_op.colsum_colscale_hp").size(), hp ? 1u : 0u);
        EXPECT_EQ(graph.Prepared("pd_op.col_sum").size(), hp ? 0u : 1u);
    }
}

TEST(OptimizerQdqImport, RejectsExplicitUnsupportedDivisionPrecisionBeforePirNormalization) {
    for (const int precision :
         { int(ONNX_NAMESPACE::TensorProto_DataType_BFLOAT16), int(ONNX_NAMESPACE::TensorProto_DataType_DOUBLE) }) {
        SpineGraphTestBuilder builder("qdq_precision");
        InitializerData       data;
        builder.AddInput("x", { 2, 7 }, core::dtype::kFloat16);
        builder.AddOutput("y", { 2, 7 }, core::dtype::kInt8);
        AddEncoding(builder, data, "out", .125f, 3);
        auto & node = builder.AddNode("quantize", "QuantizeLinear", { "x", "out_scale", "out_zero" }, { "y" });
        node.SetSinceVersion(23);
        node.AddAttribute("precision", precision);
        auto graph = builder.Build();
        EXPECT_THROW(cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data), std::exception);
    }
}

// Arithmetic and storage are separate: omitted/zero ONNX23 precision uses
// the scale dtype; an explicit override survives import as independent metadata.
TEST(OptimizerQdqImport, ResolvesDivisionPrecisionWithoutOverwritingPirComputationMode) {
    for (const auto scale_type : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
        for (const int version : { 0, 19, 21, 23 }) {
            for (const int precision : { -1, 0, int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT),
                                         int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) }) {
                if (version < 23 && precision > 0) {
                    continue;  // The attribute did not exist in that schema.
                }
                SCOPED_TRACE(::testing::Message() << core::DTypeName(scale_type) << ":" << version << ":" << precision);
                SpineGraphTestBuilder builder("qdq_division_import");
                InitializerData       data;
                builder.AddInput("x", { 2, 7 }, version >= 19 && version < 23 ? scale_type : core::dtype::kFloat32);
                builder.AddOutput("y", { 2, 7 }, core::dtype::kInt8);
                builder.AddInitializer("s", {}, scale_type);
                builder.AddInitializer("z", {}, core::dtype::kInt8);
                data["s"] = scale_type == core::dtype::kFloat16 ?
                                Bytes<phi::dtype::float16>({ phi::dtype::float16(.1f) }) :
                                Bytes<float>({ .1f });
                data["z"] = Bytes<int8_t>({ 0 });
                auto & q  = builder.AddNode("q", "QuantizeLinear", { "x", "s", "z" }, { "y" });
                q.SetSinceVersion(version);
                if (precision >= 0) {
                    q.AddAttribute("precision", precision);
                }
                auto   graph    = builder.Build();
                auto   imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
                auto * op       = imported.outputs[0].defining_op();
                ASSERT_EQ(op->name(), "pd_op.quantize_linear");
                EXPECT_FALSE(op->HasAttribute("precision"));
                const bool legacy =
                    precision <= 0 && (version < 19 || (version < 23 && scale_type == core::dtype::kFloat32));
                if (legacy) {
                    EXPECT_FALSE(op->HasAttribute("quantize_dtype"));
                } else {
                    const bool half = precision > 0 ? precision == ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                                                      scale_type == core::dtype::kFloat16;
                    EXPECT_EQ(op->attribute<pir::StrAttribute>("quantize_dtype").AsString(),
                              half ? "float16" : "float32");
                }
            }
        }
    }
}

TEST(OptimizerQdqImport, DequantizeDefaultOutputTypeMustMatchScaleButExplicitOverrideSurvives) {
    for (const int output_dtype : { 0, int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16) }) {
        SpineGraphTestBuilder builder("dq_output_type");
        InitializerData       data;
        builder.AddInput("x", { 2, 7 }, core::dtype::kInt8);
        builder.AddOutput("y", { 2, 7 }, core::dtype::kFloat16);
        AddEncoding(builder, data, "in", .125f, 0);
        auto & dq = builder.AddNode("dq", "DequantizeLinear", { "x", "in_scale", "in_zero" }, { "y" });
        dq.SetSinceVersion(23);
        dq.AddAttribute("output_dtype", output_dtype);
        auto graph = builder.Build();
        if (!output_dtype) {
            EXPECT_THROW(cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data), std::exception);
        } else {
            const auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            EXPECT_TRUE(pir::ValueDtype(imported.outputs[0]).isa<pir::Float16Type>());
        }
    }
}

TEST(OptimizerQdqFusion, ExplicitDivisionOnlyFusesIntoSupportingDefaultPointwise) {
    for (const auto * kind : { "Relu", "Add", "ReduceMean", "Identity" }) {
        for (const bool native : { false, true }) {
            SpineGraphTestBuilder builder("quantize_division_consumer");
            InitializerData       data;
            builder.AddInput("x", { 2, 7 }, core::dtype::kInt8);
            builder.AddTensor("xr", { 2, 7 }, core::dtype::kFloat32);
            const bool      reduce = std::string(kind) == "ReduceMean", binary = std::string(kind) == "Add";
            const SpineDims shape = reduce ? SpineDims{ 2, 1 } : SpineDims{ 2, 7 };
            builder.AddTensor("real", shape, core::dtype::kFloat32);
            builder.AddOutput("y", shape, core::dtype::kInt8);
            AddEncoding(builder, data, "in", .125f, 0);
            AddEncoding(builder, data, "out", .125f, 0);
            builder.AddNode("dq", "DequantizeLinear", { "x", "in_scale", "in_zero" }, { "xr" });
            auto & op = builder.AddNode(
                "compute", kind, binary ? std::vector<std::string>{ "xr", "xr" } : std::vector<std::string>{ "xr" },
                { "real" });
            if (reduce) {
                op.AddAttribute("axes", std::vector<int64_t>{ 1 });
            }
            auto & q = builder.AddNode("q", "QuantizeLinear", { "real", "out_scale", "out_zero" }, { "y" });
            q.SetSinceVersion(23);
            q.AddAttribute("precision", int(ONNX_NAMESPACE::TensorProto_DataType_FLOAT16));
            OptimizedGraph optimized(builder.Build(), data, native);
            auto *         result = optimized.imported.outputs[0].defining_op();
            const bool     fused  = native && !reduce && std::string(kind) != "Identity";
            EXPECT_EQ(result->name(), fused ? (binary ? "pd_op.add" : "pd_op.relu") : "pd_op.quantize_linear");
            EXPECT_EQ(result->attribute<pir::StrAttribute>("quantize_dtype").AsString(), "float16");
            if (fused) {
                EXPECT_EQ(result->attribute<pir::StrAttribute>("precision").AsString(), "int8");
            }
            EXPECT_TRUE(optimized.Forward("pd_op.requantize_linear").empty());
        }
    }
}

TEST(OptimizerQdqFusion, DefaultPointwiseConsumesProvenanceWithoutLosingObservedDecode) {
    for (const auto * kind : { "Sigmoid", "Gelu" }) {
        SCOPED_TRACE(kind);
        SpineGraphTestBuilder builder("default_pointwise_provenance");
        InitializerData       data;
        builder.AddInput("x", { 2, 7 }, core::dtype::kInt8);
        AddEncoding(builder, data, "input", .125f, -3);
        AddEncoding(builder, data, "output", .0625f, 7);
        builder.AddTensor("decoded", { 2, 7 }, core::dtype::kFloat32);
        builder.AddTensor("real", { 2, 7 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 7 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
        auto & node = builder.AddNode("pointwise", kind, { "decoded" }, { "real" });
        node.AddAttribute("source_name", std::string("pointwise"));
        node.AddAttribute("source_domain", std::string(""));
        node.AddAttribute("source_opset", 13);
        builder.AddNode("encode", "QuantizeLinear", { "real", "output_scale", "output_zero" }, { "y" });
        builder.MarkOutput("decoded");
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
        const std::string expected  = std::string(kind) == "Sigmoid" ? "pd_op.sigmoid" : "pd_op.gelu";
        pir::Operation *  pointwise = nullptr;
        pir::Operation *  decode    = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == expected) {
                pointwise = &op;
            }
            if (op.name() == "pd_op.dequantize_linear") {
                decode = &op;
            }
            EXPECT_NE(op.name(), "pd_op.quantize_linear");
        }
        ASSERT_NE(pointwise, nullptr);
        ASSERT_EQ(pointwise->num_operands(), 5u);
        EXPECT_EQ(pointwise->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_EQ(pointwise->attribute<pir::StrAttribute>("compute_dtype").AsString(), "float32");
        const auto provenance = pointwise->attribute<pir::StrAttribute>("source_name");
        ASSERT_TRUE(provenance);
        EXPECT_EQ(provenance.AsString(), "pointwise");
        EXPECT_EQ(pointwise->operand_source(0), imported.inputs[0]);
        EXPECT_EQ(imported.outputs[0], pointwise->result(0));
        // The observed floating decode remains independent of the integer consumer.
        ASSERT_NE(decode, nullptr);
        EXPECT_EQ(imported.outputs[1], decode->result(0));
    }
}

TEST(OptimizerQdqFusion, DefaultPointwiseKeepsUnsupportedBoundariesAndSharedConsumerScope) {
    for (int mode : { 0, 1, 2, 3 }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder builder("default_pointwise_boundary");
        InitializerData       data;
        builder.AddInput("x", { 3, 5 }, core::dtype::kInt8);
        AddEncoding(builder, data, "input", .125f, 3);
        AddEncoding(builder, data, "output", mode == 1 ? 1.0e-40f : .0625f, -7);
        if (mode == 0) {
            builder.AddInput("runtime_scale", { 1 }, core::dtype::kFloat32);
        }
        builder.AddTensor("decoded", { 3, 5 }, core::dtype::kFloat32);
        builder.AddTensor("real", { 3, 5 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 3, 5 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear",
                        { "x", mode == 0 ? "runtime_scale" : "input_scale", "input_zero" }, { "decoded" });
        builder.AddNode("pointwise", "Sigmoid", { "decoded" }, { "real" });
        builder.AddNode("encode", "QuantizeLinear", { "real", "output_scale", "output_zero" }, { "y" });
        auto graph    = builder.Build();
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        if (mode == 2) {
            for (auto & op : *imported.program->block()) {
                if (op.name() == "pd_op.sigmoid") {
                    op.set_attribute("unknown_semantic", pir::BoolAttribute::get(op.ir_context(), true));
                }
            }
        }
        if (mode == 3) {
            // TileCompiler's shared binder must retain its own capability set.
            cinn::tile_compiler::RunPassesFrontendCommon(imported);
        } else {
            cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
        }
        int decode = 0, encode = 0;
        for (auto & op : *imported.program->block()) {
            decode += op.name() == "pd_op.dequantize_linear";
            encode += op.name() == "pd_op.quantize_linear";
            if (op.name() == "pd_op.sigmoid") {
                EXPECT_TRUE(pir::ValueDtype(op.result(0)).isa<pir::Float32Type>());
            }
        }
        EXPECT_EQ(decode, 1);
        EXPECT_EQ(encode, 1);
    }
}

TEST(OptimizerQdqFusion, BackendPointwiseCapabilitiesAreIndependent) {
    struct Case {
        const char * onnx;
        const char * pd;
        bool         binary;
        bool         tile_compiler;
        float        output_scale{ .0625f };
    };

    const Case cases[] = {
        { "Relu", "relu", false, false },
        { "LeakyRelu", "leaky_relu", false, false },
        { "HardSigmoid", "hard_sigmoid", false, false },
        { "HardSwish", "hard_swish", false, true },
        { "Sigmoid", "sigmoid", false, false },
        { "Swish", "swish", false, true },
        { "Gelu", "gelu", false, true },
        { "Elu", "elu", false, false },
        { "Celu", "celu", false, false },
        { "Selu", "selu", false, false },
        { "Clip", "clip", false, true },
        { "Sqrt", "sqrt", false, false },
        { "RSqrt", "rsqrt", false, false },
        { "Abs", "abs", false, false },
        { "Neg", "neg", false, false },
        { "Log", "log", false, false },
        { "Erf", "erf", false, false },
        { "Reciprocal", "reciprocal", false, false },
        { "Softplus", "softplus", false, false },
        { "Softsign", "softsign", false, false },
        { "Sin", "sin", false, false },
        { "Cos", "cos", false, false },
        { "Tan", "tan", false, false },
        { "Sinh", "sinh", false, false },
        { "Cosh", "cosh", false, false },
        { "Tanh", "tanh", false, false },
        { "Floor", "floor", false, false },
        { "Ceil", "ceil", false, false },
        { "Add", "add", true, true },
        { "Sub", "subtract", true, false },
        { "Mul", "multiply", true, true },
        { "Div", "divide", true, false },
        { "Pow", "pow", true, false },
        { "PRelu", "prelu", true, false },
        // Valid public Q/DQ encoding outside the native Add fixed-point range.
        { "Add", "add", true, false, 0x1p-24f }
    };
    for (const auto & test : cases) {
        for (bool use_default : { true, false }) {
            SCOPED_TRACE(std::string(test.onnx) + (use_default ? " Default" : " TileCompiler"));
            SpineGraphTestBuilder builder("backend_pointwise_qdq");
            InitializerData       data;
            builder.AddInput("x", { 2, 7 }, core::dtype::kInt8);
            AddEncoding(builder, data, "input", .125f, -3);
            AddEncoding(builder, data, "output", test.output_scale, 7);
            builder.AddTensor("decoded", { 2, 7 }, core::dtype::kFloat32);
            builder.AddTensor("real", { 2, 7 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 2, 7 }, core::dtype::kInt8);
            builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
            std::vector<std::string> operands{ "decoded" };
            if (test.binary) {
                builder.AddInput("rhs", { 2, 7 }, core::dtype::kInt8);
                AddEncoding(builder, data, "rhs", .25f, 5);
                builder.AddTensor("rhs_real", { 2, 7 }, core::dtype::kFloat32);
                builder.AddNode("rhs_decode", "DequantizeLinear", { "rhs", "rhs_scale", "rhs_zero" }, { "rhs_real" });
                operands.push_back("rhs_real");
            }
            builder.AddNode("pointwise", test.onnx, operands, { "real" });
            builder.AddNode("encode", "QuantizeLinear", { "real", "output_scale", "output_zero" }, { "y" });
            auto graph    = builder.Build();
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
            if (use_default) {
                cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
            } else {
                cinn::tile_compiler::RunPassesFrontendCommon(imported);
            }
            auto * compute = imported.outputs[0].defining_op();
            ASSERT_NE(compute, nullptr);
            if (use_default || test.tile_compiler) {
                ASSERT_EQ(compute->name(), "pd_op." + std::string(test.pd));
                EXPECT_EQ(compute->num_operands(), test.binary ? 8u : 5u);
                EXPECT_EQ(compute->attribute<pir::StrAttribute>("precision").AsString(), "int8");
                EXPECT_EQ(compute->operand_source(0), imported.inputs[0]);
                EXPECT_TRUE(pir::ValueDtype(compute->result(0)).isa<pir::Int8Type>());
            } else {
                // Schema availability must never imply TileCompiler lowering support.
                EXPECT_EQ(compute->name(), "pd_op.quantize_linear");
                EXPECT_TRUE(pir::ValueDtype(compute->operand_source(0)).isa<pir::Float32Type>());
            }
        }
    }
}

TEST(OptimizerQdqFusion, UnarySwishConsumesIntegerBoundaryAndPreparedEncoding) {
    SpineGraphTestBuilder builder("optimizer_quantized_swish");
    InitializerData       data;
    builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
    AddEncoding(builder, data, "input", .5f, 3);
    AddEncoding(builder, data, "output", .25f, -127);
    builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("swish", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
    builder.AddNode("swish", "Swish", { "decoded" }, { "swish" });
    builder.AddNode("encode", "QuantizeLinear", { "swish", "output_scale", "output_zero" }, { "y" });
    OptimizedGraph optimized(builder.Build(), data);
    const auto     swishs = optimized.Forward("pd_op.swish");
    ASSERT_EQ(swishs.size(), 1u);
    auto * swish = swishs.front();
    ASSERT_EQ(swish->num_operands(), 5u);
    EXPECT_EQ(swish->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    EXPECT_EQ(swish->attribute<pir::StrAttribute>("quantize_type_0").AsString(), "pertensor");
    EXPECT_EQ(swish->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_TRUE(pir::ValueDtype(swish->result(0)).isa<pir::Int8Type>());
    ExpectEncoding(optimized, swish, 1, .5f, 3);
    ExpectEncoding(optimized, swish, 3, .25f, -127);
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
    EXPECT_EQ(optimized.imported.outputs[0], swish->result(0));
    optimized.ExpectInitIndependentOfInputs();
}

TEST(OptimizerQdqFusion, ConstantBoundClipHasFiveEncodingOperandsAndRealAttributes) {
    SpineGraphTestBuilder builder("optimizer_quantized_clip");
    InitializerData       data;
    builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
    AddEncoding(builder, data, "input", .5f, -2);
    AddEncoding(builder, data, "output", 1.0f, 3);
    builder.AddInitializer("minimum", {}, core::dtype::kFloat32);
    builder.AddInitializer("maximum", { 1 }, core::dtype::kFloat32);
    data["minimum"] = Bytes<float>({ -.5f });
    data["maximum"] = Bytes<float>({ 1.5f });
    builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("clipped", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
    auto & clip_node = builder.AddNode("clip", "Clip", { "decoded", "minimum", "maximum" }, { "clipped" });
    clip_node.AddAttribute("min", -10.0f);
    clip_node.AddAttribute("max", 10.0f);
    builder.AddNode("encode", "QuantizeLinear", { "clipped", "output_scale", "output_zero" }, { "y" });
    OptimizedGraph optimized(builder.Build(), data);
    const auto     clips = optimized.Forward("pd_op.clip");
    ASSERT_EQ(clips.size(), 1u);
    auto * clip = clips.front();
    ASSERT_EQ(clip->num_operands(), 5u);
    EXPECT_EQ(clip->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    EXPECT_EQ(clip->attribute<pir::FloatAttribute>("min").data(), -.5f);
    EXPECT_EQ(clip->attribute<pir::FloatAttribute>("max").data(), 1.5f);
    EXPECT_EQ(clip->operand_source(0), optimized.imported.inputs[0]);
    ExpectEncoding(optimized, clip, 1, .5f, -2);
    ExpectEncoding(optimized, clip, 3, 1.0f, 3);
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
    EXPECT_EQ(optimized.imported.outputs[0], clip->result(0));
}

TEST(OptimizerQdqFusion, OptionalClipBoundsPreserveAnObservedSharedDecode) {
    for (int mode : { 0, 1, 2 }) {
        SCOPED_TRACE(mode);
        SpineGraphTestBuilder builder("optimizer_optional_clip_bounds");
        InitializerData       data;
        builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
        AddEncoding(builder, data, "input", .5f, -2);
        AddEncoding(builder, data, "output", 1.0f, 3);
        builder.AddInitializer("bound", {}, core::dtype::kFloat32);
        data["bound"] = Bytes<float>({ mode == 0 ? -.5f : 1.5f });
        builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("clipped", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
        auto & clip_node = builder.AddNode("clip", "Clip",
                                           mode == 0 ? std::vector<std::string>{ "decoded", "bound" } :
                                           mode == 1 ? std::vector<std::string>{ "decoded", "", "bound" } :
                                                       std::vector<std::string>{ "decoded" },
                                           { "clipped" });
        if (mode == 2) {
            clip_node.AddAttribute("min", 1.5f);
            clip_node.AddAttribute("max", -.5f);
        }
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "output_scale", "output_zero" }, { "y" });
        builder.MarkOutput("decoded");
        OptimizedGraph optimized(builder.Build(), data);
        const auto     clips = optimized.Forward("pd_op.clip");
        ASSERT_EQ(clips.size(), 1u);
        ASSERT_EQ(clips.front()->num_operands(), 5u);
        const float minimum = clips.front()->attribute<pir::FloatAttribute>("min").data();
        const float maximum = clips.front()->attribute<pir::FloatAttribute>("max").data();
        EXPECT_EQ(minimum, mode == 1 ? -std::numeric_limits<float>::infinity() : -.5f);
        EXPECT_EQ(maximum, mode == 0 ? std::numeric_limits<float>::infinity() : mode == 1 ? 1.5f : -.5f);
        EXPECT_EQ(clips.front()->operand_source(0), optimized.imported.inputs[0]);
        const auto dqs = optimized.Forward("pd_op.dequantize_linear");
        ASSERT_EQ(dqs.size(), 1u);
        EXPECT_EQ(optimized.imported.outputs[1], dqs.front()->result(0));
        EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
    }
}

TEST(OptimizerQdqFusion, ClipRejectsUnsafeReachableConversionAndDynamicBounds) {
    for (bool dynamic : { false, true }) {
        SCOPED_TRACE(dynamic);
        SpineGraphTestBuilder builder("optimizer_unsupported_clip");
        InitializerData       data;
        builder.AddInput("x", { 2, 3 }, core::dtype::kInt8);
        AddEncoding(builder, data, "input", .5f, 0);
        AddEncoding(builder, data, "output", 1.0f, 3);
        if (dynamic) {
            builder.AddInput("minimum", {}, core::dtype::kFloat32);
        } else {
            builder.AddInitializer("minimum", {}, core::dtype::kFloat32);
            data["minimum"] = Bytes<float>({ 1.0e30f });
        }
        builder.AddTensor("decoded", { 2, 3 }, core::dtype::kFloat32);
        builder.AddTensor("clipped", { 2, 3 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
        builder.AddNode("decode", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
        builder.AddNode("clip", "Clip", { "decoded", "minimum" }, { "clipped" });
        builder.AddNode("encode", "QuantizeLinear", { "clipped", "output_scale", "output_zero" }, { "y" });
        OptimizedGraph optimized(builder.Build(), data);
        ASSERT_EQ(optimized.Forward("pd_op.clip").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").size(), 1u);
    }
}

TEST(OptimizerQdqFusion, BroadcastBinaryRetainsIndependentOperandEncodings) {
    for (const auto * kind : { "Add", "Mul" }) {
        for (const int8_t output_zero : { int8_t{ 0 }, int8_t{ -128 }, int8_t{ 7 } }) {
            SCOPED_TRACE(::testing::Message() << kind << " output zero=" << int(output_zero));
            SpineGraphTestBuilder builder("optimizer_quantized_broadcast_add");
            InitializerData       data;
            builder.AddInput("lhs", { 2, 3 }, core::dtype::kInt8);
            builder.AddInput("rhs", { 1, 3 }, core::dtype::kInt8);
            AddEncoding(builder, data, "lhs", .5f, 3);
            AddEncoding(builder, data, "rhs", .25f, -2);
            AddEncoding(builder, data, "output", .125f, output_zero);
            builder.AddTensor("left", { 2, 3 }, core::dtype::kFloat32);
            builder.AddTensor("right", { 1, 3 }, core::dtype::kFloat32);
            builder.AddTensor("sum", { 2, 3 }, core::dtype::kFloat32);
            builder.AddOutput("y", { 2, 3 }, core::dtype::kInt8);
            builder.AddNode("decode_left", "DequantizeLinear", { "lhs", "lhs_scale", "lhs_zero" }, { "left" });
            builder.AddNode("decode_right", "DequantizeLinear", { "rhs", "rhs_scale", "rhs_zero" }, { "right" });
            builder.AddNode("binary", kind, { "left", "right" }, { "sum" });
            builder.AddNode("encode", "QuantizeLinear", { "sum", "output_scale", "output_zero" }, { "y" });
            OptimizedGraph optimized(builder.Build(), data);
            const auto     adds = optimized.Forward(std::string_view(kind) == "Add" ? "pd_op.add" : "pd_op.multiply");
            ASSERT_EQ(adds.size(), 1u);
            auto * add = adds.front();
            ASSERT_EQ(add->num_operands(), 8u);
            ASSERT_EQ(add->attribute<pir::StrAttribute>("precision").AsString(), "int8");
            EXPECT_EQ(add->attribute<pir::StrAttribute>("quantize_type_0").AsString(), "pertensor");
            EXPECT_EQ(add->attribute<pir::StrAttribute>("quantize_type_1").AsString(), "pertensor");
            EXPECT_EQ(add->operand_source(0), optimized.imported.inputs[0]);
            EXPECT_EQ(add->operand_source(1), optimized.imported.inputs[1]);
            EXPECT_EQ(pir::ValueDims(add->result(0)), (SpineDims{ 2, 3 }));
            EXPECT_TRUE(pir::ValueDtype(add->result(0)).isa<pir::Int8Type>());
            ExpectEncoding(optimized, add, 2, .5f, 3);
            ExpectEncoding(optimized, add, 4, .25f, -2);
            ExpectEncoding(optimized, add, 6, .125f, output_zero);
            EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
            EXPECT_EQ(optimized.imported.outputs[0], add->result(0));
            optimized.ExpectInitIndependentOfInputs();
        }
    }
}

namespace {
struct RealOutputConvGraph {
    SpineGraphTestBuilder builder{ "optimizer_real_output_int8_conv" };
    InitializerData       data;
    SpineDims             input_shape, output_shape, weight_shape;
    std::string           algorithm, pack;

    RealOutputConvGraph(int        rank,
                        DLDataType dtype,
                        int64_t    groups             = 1,
                        bool       symbolic           = false,
                        bool       per_channel_weight = true) {
        input_shape  = { symbolic ? core::kSpineDynamicDim : 1 };
        output_shape = input_shape;
        input_shape.insert(input_shape.end(), rank, symbolic ? core::kSpineDynamicDim : 5);
        output_shape.insert(output_shape.end(), rank, symbolic ? core::kSpineDynamicDim : 3);
        input_shape.push_back(3 * groups);
        output_shape.push_back(5 * groups);
        weight_shape = { 5 * groups, 3 };
        weight_shape.insert(weight_shape.end(), rank, 3);
        const auto caps = DefaultTestCapabilities();
        const bool direct =
            dtype == core::dtype::kFloat32 && ((rank == 1 && caps.HasIme2() && caps.VlenBits() == 1024) ||
                                               (rank == 2 && caps.HasIme1() && caps.VlenBits() == 256));
        algorithm = "pd_op.conv" + std::to_string(rank) + (direct ? "d_direct" : "d_im2col_mmt4d");
        pack      = "pd_op.conv" + std::to_string(rank) + (direct ? "d_direct_pack_weight" : "d_mmt4d_pack_weight");
        builder.AddInput("x", input_shape, core::dtype::kInt8);
        builder.AddInitializer("w", weight_shape, core::dtype::kInt8);
        int64_t count = 1;
        for (auto extent : weight_shape) {
            count *= extent;
        }
        std::vector<int8_t> weight(count);
        for (size_t i = 0; i < weight.size(); ++i) {
            weight[i] = static_cast<int8_t>(int(i % 7) - 3);
        }
        data["w"] = Bytes(weight);
        AddEncoding(builder, data, "x", .25f, 3);
        const int64_t parameters = per_channel_weight ? weight_shape[0] : 1;
        builder.AddInitializer("w_scale", { parameters }, core::dtype::kFloat32);
        builder.AddInitializer("w_zero", { parameters }, core::dtype::kInt8);
        std::vector<float> scales(parameters);
        for (size_t i = 0; i < scales.size(); ++i) {
            scales[i] = .125f * (1 + i % 4);
        }
        data["w_scale"] = Bytes(scales);
        data["w_zero"]  = Bytes(std::vector<int8_t>(parameters, 0));
        builder.AddTensor("x_real", input_shape, dtype);
        builder.AddTensor("w_real", weight_shape, dtype);
        builder.AddOutput("y", output_shape, dtype);
        builder.AddNode("input_dq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "x_real" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "w_real" })
            .AddAttribute("axis", 0);
        builder.AddNode("conv", "Conv", { "x_real", "w_real" }, { "y" }).AddAttribute("group", int(groups));
    }
};

void ExpectRealOutputConv(const OptimizedGraph & optimized, pir::Operation * conv, DLDataType dtype) {
    ASSERT_EQ(conv->num_operands(), 9u);
    EXPECT_EQ(conv->attribute<pir::StrAttribute>("precision").AsString(), "int8");
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(0)).isa<pir::Int8Type>());
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(1)).isa<pir::Int8Type>());
    if (dtype == core::dtype::kFloat16) {
        EXPECT_TRUE(pir::ValueDtype(conv->result(0)).isa<pir::Float16Type>());
    } else {
        EXPECT_TRUE(pir::ValueDtype(conv->result(0)).isa<pir::Float32Type>());
    }
    EXPECT_EQ(pir::IntAttr(conv, "epilogue"),
              paddle::dialect::SpineEpilogue::kAddBiasRelu | paddle::dialect::SpineEpilogue::kDequant);
    EXPECT_FALSE(conv->operand_source(8));
    EXPECT_FALSE(conv->attribute("quantize_type_out"));
    EXPECT_FALSE(conv->attribute("quant_axis_out"));
    for (size_t slot : { 1u, 2u, 5u, 6u, 7u }) {
        ASSERT_TRUE(conv->operand_source(slot)) << "prepared slot " << slot;
        EXPECT_TRUE(OptimizedGraph::OwnedByInit(conv->operand_source(slot))) << "prepared slot " << slot;
    }
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(2)).isa<pir::Float32Type>());
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(6)).isa<pir::Float32Type>());
    EXPECT_TRUE(pir::ValueDtype(conv->operand_source(7)).isa<pir::Int32Type>());
    EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
    EXPECT_EQ(optimized.Forward("pd_op.conv2d_direct").size(), conv->name() == "pd_op.conv2d_direct" ? 1u : 0u);
    EXPECT_TRUE(optimized.Forward("pd_op.conv2d_dw").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.conv2d_expand_im2col_mmt4d").empty());
    optimized.ExpectInitIndependentOfInputs();
}

struct RealOutputConvCase {
    int        rank;
    DLDataType dtype;
};

class OptimizerRealOutputConvQdq : public ::testing::TestWithParam<RealOutputConvCase> {};

TEST_P(OptimizerRealOutputConvQdq, SharedPipelineUsesIntegerDenseWithUnencodedRealOutput) {
    const auto          test = GetParam();
    // No source precision/out_dtype attribute or output Q: the binder must
    // discover integer arithmetic and preserve the declared real result.
    RealOutputConvGraph source(test.rank, test.dtype);
    OptimizedGraph      optimized(source.builder.Build(), source.data);
    const auto          convs = optimized.Forward(source.algorithm);
    ASSERT_EQ(convs.size(), 1u);
    auto * conv = convs.front();
    ExpectRealOutputConv(optimized, conv, test.dtype);
    EXPECT_EQ(conv->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_EQ(optimized.imported.outputs[0], conv->result(0));
    EXPECT_EQ(pir::ValueDims(conv->result(0)), source.output_shape);
    EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
    ASSERT_EQ(optimized.Prepared(source.pack).size(), 1u);
    EXPECT_TRUE(pir::ValueDtype(optimized.Prepared(source.pack)[0]->operand_source(0)).isa<pir::Int8Type>());
}

INSTANTIATE_TEST_SUITE_P(AllRanks,
                         OptimizerRealOutputConvQdq,
                         ::testing::Values(RealOutputConvCase{ 1, core::dtype::kFloat32 },
                                           RealOutputConvCase{ 1, core::dtype::kFloat16 },
                                           RealOutputConvCase{ 2, core::dtype::kFloat32 },
                                           RealOutputConvCase{ 2, core::dtype::kFloat16 },
                                           RealOutputConvCase{ 3, core::dtype::kFloat32 },
                                           RealOutputConvCase{ 3, core::dtype::kFloat16 }),
                         [](const ::testing::TestParamInfo<RealOutputConvCase> & info) {
                             return "Conv" + std::to_string(info.param.rank) + "D_" +
                                    (info.param.dtype == core::dtype::kFloat16 ? "F16" : "DefaultF32");
                         });
}  // namespace

TEST(OptimizerQdqFusion, RealOutputConvPreservesExportedDecodeAndSharedResult) {
    RealOutputConvGraph source(2, core::dtype::kFloat32);
    source.builder.AddOutput("negative", source.output_shape, core::dtype::kFloat32);
    source.builder.AddNode("negate", "Neg", { "y" }, { "negative" });
    source.builder.MarkOutput("x_real");
    OptimizedGraph optimized(source.builder.Build(), source.data);
    const auto     convs = optimized.Forward(source.algorithm);
    ASSERT_EQ(convs.size(), 1u);
    ExpectRealOutputConv(optimized, convs[0], core::dtype::kFloat32);
    const auto neg = optimized.Forward("pd_op.neg"), dq = optimized.Forward("pd_op.dequantize_linear");
    ASSERT_EQ(neg.size(), 1u);
    ASSERT_EQ(dq.size(), 1u);
    ASSERT_EQ(optimized.imported.outputs.size(), 3u);
    EXPECT_EQ(optimized.imported.outputs[0], convs[0]->result(0));
    EXPECT_EQ(neg[0]->operand_source(0), convs[0]->result(0));
    EXPECT_EQ(optimized.imported.outputs[1], neg[0]->result(0));
    EXPECT_EQ(optimized.imported.outputs[2], dq[0]->result(0));
    EXPECT_EQ(dq[0]->operand_source(0), convs[0]->operand_source(0));
}

TEST(OptimizerQdqFusion, RealOutputConvKeepsSymbolicActivationAndGroupedWeightContract) {
    RealOutputConvGraph source(3, core::dtype::kFloat32, 2, true);
    OptimizedGraph      optimized(source.builder.Build(), source.data);
    const auto          convs = optimized.Forward(source.algorithm);
    ASSERT_EQ(convs.size(), 1u);
    auto * conv = convs[0];
    ExpectRealOutputConv(optimized, conv, core::dtype::kFloat32);
    EXPECT_EQ(pir::IntAttr(conv, "group"), 2);
    EXPECT_EQ(pir::IntArrayAttr(conv, "logical_weight_shape"), source.weight_shape);
    const auto dims = pir::ValueDims(conv->result(0));
    ASSERT_EQ(dims.size(), 5u);
    for (size_t i = 0; i + 1 < dims.size(); ++i) {
        EXPECT_LT(dims[i], 0);
    }
    EXPECT_EQ(dims.back(), 10);
    ASSERT_EQ(optimized.Prepared(source.pack).size(), 1u);
    EXPECT_EQ(pir::IntAttr(optimized.Prepared(source.pack)[0], "group"), 2);
}

TEST(OptimizerQdqFusion, AsymmetricScalarWeightEncodingRetainsRealComputation) {
    RealOutputConvGraph source(2, core::dtype::kFloat32, 1, false, false);
    source.data["w_zero"] = Bytes<int8_t>({ 2 });
    OptimizedGraph optimized(source.builder.Build(), source.data);
    const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d");
    ASSERT_EQ(convs.size(), 1u);
    EXPECT_EQ(convs[0]->attribute<pir::StrAttribute>("precision").AsString(), "float");
    EXPECT_TRUE(pir::ValueDtype(convs[0]->operand_source(0)).isa<pir::Float32Type>());
    EXPECT_EQ(pir::IntAttr(convs[0], "epilogue") & paddle::dialect::SpineEpilogue::kDequant, 0);
    EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").size(), 1u);
    EXPECT_TRUE(pir::ValueDtype(optimized.imported.outputs[0]).isa<pir::Float32Type>());
}

TEST(OptimizerQdqFusion, ObservedConvWithOutputQRetainsItsRealBoundary) {
    RealOutputConvGraph source(2, core::dtype::kFloat32);
    AddEncoding(source.builder, source.data, "output", .25f, 0);
    source.builder.AddOutput("encoded", source.output_shape, core::dtype::kInt8);
    source.builder.AddNode("encode", "QuantizeLinear", { "y", "output_scale", "output_zero" }, { "encoded" });
    OptimizedGraph optimized(source.builder.Build(), source.data);
    const auto     convs = optimized.Forward("pd_op.conv2d_im2col_mmt4d"),
               quant     = optimized.Forward("pd_op.quantize_linear");
    ASSERT_EQ(convs.size(), 1u);
    ASSERT_EQ(quant.size(), 1u);
    EXPECT_EQ(convs[0]->attribute<pir::StrAttribute>("precision").AsString(), "float");
    EXPECT_EQ(optimized.imported.outputs[0], convs[0]->result(0));
    EXPECT_EQ(quant[0]->operand_source(0), convs[0]->result(0));
    EXPECT_EQ(optimized.imported.outputs[1], quant[0]->result(0));
}

// A Conv followed by Clip and Q is still a static INT8 boundary.
// Propagation exposes Conv's output Q before ordinary fusion binds precision.
TEST(OptimizerQdqFusion, PropagatedClipEncodingKeepsConvAndDepthwiseQuantized) {
    for (const int groups : { 1, 16 }) {
        SCOPED_TRACE(groups);
        SpineGraphTestBuilder builder("conv_clip_quantize_order");
        InitializerData       data;
        const SpineDims       shape{ 1, 7, 7, 16 }, weights{ 16, 16 / groups, 3, 3 };
        builder.AddInput("x", shape, core::dtype::kInt8);
        builder.AddInitializer("w", weights, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(16 * 16 / groups * 9, 1));
        AddEncoding(builder, data, "input", .25f, -3);
        AddEncoding(builder, data, "weight", .125f, 0);
        AddEncoding(builder, data, "output", .0625f, -127);
        builder.AddTensor("decoded", shape, core::dtype::kFloat32);
        builder.AddTensor("weight_real", weights, core::dtype::kFloat32);
        builder.AddTensor("conv", shape, core::dtype::kFloat32);
        builder.AddTensor("clip", shape, core::dtype::kFloat32);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        builder.AddNode("dq", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "decoded" });
        builder.AddNode("weight_dq", "DequantizeLinear", { "w", "weight_scale", "weight_zero" }, { "weight_real" });
        auto & conv = builder.AddNode("conv", "Conv", { "decoded", "weight_real" }, { "conv" });
        conv.AddAttribute("group", groups);
        conv.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
        auto & clip = builder.AddNode("clip", "Clip", { "conv" }, { "clip" });
        clip.AddAttribute("min", 0.f);
        clip.AddAttribute("max", 6.f);
        builder.AddNode("q", "QuantizeLinear", { "clip", "output_scale", "output_zero" }, { "y" });
        OptimizedGraph optimized(builder.Build(), data);
        auto *         result = optimized.imported.outputs[0].defining_op();
        ASSERT_TRUE(result);
        ASSERT_TRUE(result->attribute<pir::StrAttribute>("precision"));
        EXPECT_EQ(result->attribute<pir::StrAttribute>("precision").AsString(), "int8");
        EXPECT_TRUE(pir::ValueDtype(result->result(0)).isa<pir::Int8Type>());
        EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.dequantize_linear").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.clip").empty());
        if (groups == 16) {
            EXPECT_EQ(result->name(), "pd_op.conv2d_dw");
        }
    }
}

TEST(OptimizerQdqFusion, RealOutputConvTransposeChecksOverlapAndPreservesAnObservedQuantizer) {
    for (const auto & [stride, add_quantizer] : {
             std::pair<int, bool>{ 1, false },
              { 4, false },
              { 4, true  }
    }) {
        SCOPED_TRACE(::testing::Message() << "stride=" << stride << " quantizer=" << add_quantizer);
        constexpr int64_t     channels = 20000;
        const SpineDims       input{ 1, 5, channels }, weight{ channels, 1, 4 }, output{ 1, 4 * stride + 4, 1 };
        SpineGraphTestBuilder builder("conv_transpose_real_overlap");
        InitializerData       data;
        builder.AddInput("x", input, core::dtype::kInt8);
        builder.AddInitializer("w", weight, core::dtype::kInt8);
        data["w"] = Bytes(std::vector<int8_t>(channels * 4, 127));
        AddEncoding(builder, data, "x", .125f, -128);
        AddEncoding(builder, data, "w", .25f, 0);
        builder.AddTensor("xr", input, core::dtype::kFloat32);
        builder.AddTensor("wr", weight, core::dtype::kFloat32);
        builder.AddOutput("real", output, core::dtype::kFloat32);
        builder.AddNode("xdq", "DequantizeLinear", { "x", "x_scale", "x_zero" }, { "xr" });
        builder.AddNode("wdq", "DequantizeLinear", { "w", "w_scale", "w_zero" }, { "wr" });
        auto & conv     = builder.AddNode("conv", "ConvTranspose", { "xr", "wr" }, { "real" });
        conv.OpDomain() = framework::kMSInternalNHWCDomain;
        conv.AddAttribute("strides", SpineDims{ stride });
        if (add_quantizer) {
            AddEncoding(builder, data, "y", .5f, 1);
            builder.AddOutput("codes", output, core::dtype::kInt8);
            builder.AddNode("quantize", "QuantizeLinear", { "real", "y_scale", "y_zero" }, { "codes" });
        }
        auto graph  = builder.Build();
        auto shared = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, data);
        cinn::tile_compiler::RunPassesFrontendCommon(shared);
        EXPECT_TRUE(pir::ValueDtype(shared.outputs.front().defining_op()->operand_source(0)).isa<pir::Float32Type>());

        OptimizedGraph optimized(std::move(graph), data, true);
        const auto     algorithms = optimized.Forward("pd_op.conv1d_transpose_mmt4d");
        ASSERT_EQ(algorithms.size(), 1U);
        // At unit stride the four tap bounds can overlap above INT32_MAX.
        // A separate Q observing the real output must also retain its boundary.
        EXPECT_EQ(pir::ValueDtype(algorithms.front()->operand_source(0)).isa<pir::Int8Type>(),
                  stride == 4 && !add_quantizer);
        EXPECT_TRUE(pir::ValueDtype(algorithms.front()->result(0)).isa<pir::Float32Type>());
        EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").size(), size_t(add_quantizer));
    }
}

TEST(OptimizerQdqFusion, ConvTransposeNdKeepsWeightAxisAndNativePreparationBoundary) {
    for (int rank : { 1, 3 }) {
        for (int8_t weight_zero : { int8_t(0), int8_t(1) }) {
            SCOPED_TRACE(::testing::Message() << "rank=" << rank << " weight_zero=" << int(weight_zero));
            SpineGraphTestBuilder builder("transpose_nd_qdq_contract");
            InitializerData       data;
            SpineDims             input(rank + 2, 3), output(rank + 2, 4), weight(rank + 2, 2);
            input.front() = output.front() = 1;
            input.back() = weight.front() = 4;
            output.back()                 = 6;
            weight[1]                     = 3;
            int64_t count                 = 1;
            for (auto extent : weight) {
                count *= extent;
            }
            builder.AddInput("x", input, core::dtype::kInt8);
            builder.AddInitializer("w", weight, core::dtype::kInt8);
            builder.AddInitializer("b", { 6 }, core::dtype::kFloat32);
            builder.AddInitializer("ws", { 3 }, core::dtype::kFloat32);
            builder.AddInitializer("wz", { 3 }, core::dtype::kInt8);
            data["w"]  = Bytes(std::vector<int8_t>(count, 2));
            data["b"]  = Bytes(std::vector<float>(6, .25f));
            data["ws"] = Bytes<float>({ .0625f, .125f, .25f });
            data["wz"] = Bytes(std::vector<int8_t>(3, weight_zero));
            AddEncoding(builder, data, "input", .125f, 7);
            AddEncoding(builder, data, "output", .25f, -11);
            builder.AddTensor("xr", input, core::dtype::kFloat32);
            builder.AddTensor("wr", weight, core::dtype::kFloat32);
            builder.AddTensor("yr", output, core::dtype::kFloat32);
            builder.AddOutput("y", output, core::dtype::kInt8);
            builder.AddNode("xdq", "DequantizeLinear", { "x", "input_scale", "input_zero" }, { "xr" });
            builder.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", -rank - 1);
            auto & conv     = builder.AddNode("conv", "ConvTranspose", { "xr", "wr", "b" }, { "yr" });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", 2);
            builder.AddNode("q", "QuantizeLinear", { "yr", "output_scale", "output_zero" }, { "y" });
            OptimizedGraph optimized(builder.Build(), data, true);
            const auto     kind       = "pd_op.conv" + std::to_string(rank) + "d_transpose_mmt4d";
            const auto     algorithms = optimized.Forward(kind);
            ASSERT_EQ(algorithms.size(), 1U);
            auto * algorithm = algorithms.front();
            EXPECT_EQ(pir::ValueDims(algorithm->result(0)), output);
            EXPECT_EQ(pir::IntArrayAttr(algorithm, "kernel_size"), SpineDims(rank, 2));
            ASSERT_EQ(optimized.Prepared(kind + "_pack_weight").size(), 1U);
            EXPECT_TRUE(OptimizedGraph::OwnedByInit(algorithm->operand_source(1)));
            if (weight_zero == 0) {
                // Numeric equality alone cannot prove that the native integer
                // contract was selected instead of an explicit floating fallback.
                EXPECT_TRUE(pir::ValueDtype(algorithm->operand_source(0)).isa<pir::Int8Type>());
                EXPECT_TRUE(pir::ValueDtype(algorithm->result(0)).isa<pir::Int8Type>());
                EXPECT_TRUE(OptimizedGraph::OwnedByInit(algorithm->operand_source(5)));
                EXPECT_TRUE(OptimizedGraph::OwnedByInit(algorithm->operand_source(6)));
                EXPECT_EQ(pir::ValueDims(algorithm->operand_source(5)), (SpineDims{ 3 }));
                EXPECT_EQ(optimized.Prepared("pd_op.col_sum").size(), 1U);
                EXPECT_TRUE(optimized.Forward("pd_op.quantize_linear").empty());
            } else {
                EXPECT_TRUE(pir::ValueDtype(algorithm->operand_source(0)).isa<pir::Float32Type>());
                EXPECT_FALSE(algorithm->operand_source(5));
                EXPECT_FALSE(algorithm->operand_source(6));
                EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").size(), 1U);
            }
            optimized.ExpectInitIndependentOfInputs();
        }
    }
    // Direct semantic PIR also permits the schema's symmetric padding arrays.
    // Import normally expands these, so restore that legal form before Stage2
    // to ensure its builder cannot accidentally rely on ONNX normalization.
    for (int rank : { 1, 2, 3 }) {
        for (int64_t pad : { int64_t(0), int64_t(1) }) {
            SCOPED_TRACE(::testing::Message() << "symmetric rank=" << rank << " pad=" << pad);
            SpineGraphTestBuilder builder("transpose_symmetric_pir_padding");
            SpineDims             input(rank + 2, 3), weight(rank + 2, 2), output(rank + 2, 4 - 2 * pad);
            input.front() = output.front() = 1;
            input.back() = weight.front() = 4;
            output.back() = weight[1] = 3;
            builder.AddInput("x", input, core::dtype::kFloat32);
            builder.AddInitializer("w", weight, core::dtype::kFloat32);
            builder.AddOutput("y", output, core::dtype::kFloat32);
            auto & node     = builder.AddNode("conv", "ConvTranspose", { "x", "w" }, { "y" });
            node.OpDomain() = framework::kMSInternalNHWCDomain;
            node.AddAttribute("pads", SpineDims(2 * rank, pad));
            auto    graph = builder.Build();
            int64_t count = 1;
            for (auto extent : weight) {
                count *= extent;
            }
            auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(
                *graph, {
                            { "w", Bytes(std::vector<float>(count, .125f)) }
            });
            const auto kind = "pd_op.conv" + std::to_string(rank) + "d_transpose";
            for (auto & op : *imported.program->block()) {
                if (op.name() != kind) {
                    continue;
                }
                std::vector<pir::Attribute> pads(rank, pir::Int64Attribute::get(op.ir_context(), pad));
                if (rank == 2 && pad == 0) {
                    pads.clear();  // Explicit empty pads also mean zero padding.
                }
                op.set_attribute("paddings", pir::ArrayAttribute::get(op.ir_context(), pads));
            }
            cinn::tile_compiler::FrontendOptimizer::Optimize(imported, DefaultTestTarget());
            auto * algorithm = imported.outputs[0].defining_op();
            ASSERT_NE(algorithm, nullptr);
            EXPECT_EQ(algorithm->name(), kind + "_mmt4d");
            EXPECT_EQ(pir::IntArrayAttr(algorithm, "paddings"), SpineDims(2 * rank, pad));
            EXPECT_EQ(pir::ValueDims(algorithm->result(0)), output);
        }
    }
}

}  // namespace spacemit::optimizer_test
