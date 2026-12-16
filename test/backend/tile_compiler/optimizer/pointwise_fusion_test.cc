// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "core/pointwise_ops.h"
#include "optimizer_test_utils.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"

namespace spacemit::optimizer_test {
namespace {
std::unique_ptr<framework::SpineGraph> SigmoidMultiply(bool expose_sigmoid) {
    SpineGraphTestBuilder builder("optimizer_swish");
    builder.AddInput("x", { 2, 3 }, core::dtype::kFloat32);
    builder.AddTensor("sigmoid", { 2, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y", { 2, 3 }, core::dtype::kFloat32);
    builder.AddNode("sigmoid", "Sigmoid", { "x" }, { "sigmoid" });
    builder.AddNode("multiply", "Mul", { "x", "sigmoid" }, { "y" });
    if (expose_sigmoid) {
        builder.MarkOutput("sigmoid");
    }
    return builder.Build();
}
}  // namespace

TEST(OptimizerPointwiseFusion, ConsumerAndNativeEncodingSetsStayIndependent) {
    namespace q      = ::common::pointwise_quantization;
    // The three sets are independently observable. For example, PRelu has a
    // native I8 instance, but only Default binds the QDQ pattern.
    const auto check = [](const char * suffix, bool unary, bool binary, bool tile_qdq, bool native) {
        const std::string name = std::string("pd_op.") + suffix;
        SCOPED_TRACE(name);
        EXPECT_EQ(q::DefaultUnaryKind(name), unary);
        EXPECT_EQ(q::DefaultBinaryKind(name), binary);
        EXPECT_EQ(q::TileCompilerUnaryKind(name), tile_qdq && unary);
        EXPECT_EQ(q::TileCompilerBinaryKind(name), tile_qdq && binary);
        EXPECT_EQ(q::NativeUnaryKind(name), native && unary);
        EXPECT_EQ(q::NativeEncodingSupported(name, .5f, .25f, .125f, 7), native);
    };
    for (const auto * name : { "clip", "swish", "hard_swish", "gelu" }) {
        check(name, true, false, true, true);
    }
    for (const auto * name : { "relu", "leaky_relu", "hard_sigmoid", "sigmoid", "elu", "abs", "erf", "tanh" }) {
        check(name, true, false, false, true);
    }
    for (const auto * name : { "celu", "selu", "sqrt", "rsqrt", "neg", "log", "reciprocal", "softplus", "softsign",
                               "sin", "cos", "tan", "sinh", "cosh", "floor", "ceil" }) {
        check(name, true, false, false, false);
    }
    for (const auto * name : { "add", "multiply" }) {
        check(name, false, true, true, true);
    }
    check("prelu", false, true, false, true);
    for (const auto * name : { "subtract", "divide", "pow" }) {
        check(name, false, true, false, false);
    }
    for (const auto * name : { "exp", "quantize_linear", "dequantize_linear", "requantize_linear", "cast", "copy",
                               "logical_not", "logical_and", "logical_or", "logical_xor", "bitwise_not", "bitwise_and",
                               "bitwise_or", "bitwise_xor", "gelu_tanh", "unknown" }) {
        check(name, false, false, false, false);
    }
}

TEST(OptimizerPointwiseFusion, AxisPropagationAndLoweringHaveDifferentBoundaries) {
    using core::AxisRule;
    using core::PointwiseFamily;
    const auto check = [](const char * name, PointwiseFamily family, unsigned arity, AxisRule rule, bool tile) {
        SCOPED_TRACE(name);
        const auto * op = core::FindPointwise(std::string("pd_op.") + name);
        ASSERT_NE(op, nullptr);
        EXPECT_EQ(op->family, family);
        EXPECT_EQ(op->data_arity, arity);
        EXPECT_EQ(op->axis_rule, rule);
        EXPECT_EQ(op->tile_elementwise, tile);
    };
    for (const auto * name : { "tanh", "sigmoid", "relu", "abs", "exp", "clip", "swish", "hard_sigmoid", "hard_swish",
                               "gelu", "erf", "sqrt", "log", "neg", "softplus", "sin", "cos" }) {
        check(name, PointwiseFamily::kUnary, 1, AxisRule::kPreserve, true);
    }
    for (const auto * name : { "leaky_relu", "elu", "celu", "selu", "rsqrt", "reciprocal", "softsign", "tan", "sinh",
                               "cosh", "floor", "ceil" }) {
        check(name, PointwiseFamily::kUnary, 1, AxisRule::kSpecial, false);
    }
    for (const auto * name : { "add", "subtract", "multiply", "divide", "pow", "prelu" }) {
        check(name, PointwiseFamily::kBinary, 2, AxisRule::kBroadcast, true);
    }
    for (const auto * name : { "quantize_linear", "dequantize_linear" }) {
        check(name, PointwiseFamily::kConvert, 1, AxisRule::kPreserve, true);
    }
    for (const auto * name : { "cast", "requantize_linear" }) {
        check(name, PointwiseFamily::kConvert, 1, AxisRule::kPreserve, false);
    }
    check("copy", PointwiseFamily::kCopy, 1, AxisRule::kPreserve, false);
    check("logical_not", PointwiseFamily::kLogical, 1, AxisRule::kPreserve, true);
    check("bitwise_not", PointwiseFamily::kBitwise, 1, AxisRule::kPreserve, true);
    for (const auto * name : { "logical_and", "logical_or", "logical_xor" }) {
        check(name, PointwiseFamily::kLogical, 2, AxisRule::kBroadcast, true);
    }
    for (const auto * name : { "bitwise_and", "bitwise_or", "bitwise_xor" }) {
        check(name, PointwiseFamily::kBitwise, 2, AxisRule::kBroadcast, true);
    }
    EXPECT_EQ(core::FindPointwise("pd_op.gelu_tanh"), nullptr);
    EXPECT_EQ(core::FindPointwise("pd_op.unknown"), nullptr);
}

TEST(OptimizerPointwiseFusion, LoweringPreservesUnaryAndBinaryTokens) {
    using namespace cinn::backends;
    // GeluTanh is a lowered variant tag. It must never become an extra PIR op.
    for (const auto & [name, token] : std::initializer_list<std::pair<const char *, const char *>>{
             { "abs",          "Abs"         },
             { "sin",          "Sin"         },
             { "cos",          "Cos"         },
             { "neg",          "Neg"         },
             { "softplus",     "Softplus"    },
             { "log",          "Log"         },
             { "erf",          "Erf"         },
             { "sqrt",         "Sqrt"        },
             { "tanh",         "Tanh"        },
             { "sigmoid",      "Sigmoid"     },
             { "relu",         "Relu"        },
             { "exp",          "Exp"         },
             { "clip",         "Clip"        },
             { "swish",        "Swish"       },
             { "hard_sigmoid", "HardSigmoid" },
             { "hard_swish",   "HardSwish"   },
             { "gelu",         "GeluErf"     },
             { "gelu_tanh",    "GeluTanh"    }
    }) {
        EXPECT_EQ(SpeUnaryOpEnum(std::string("pd_op.") + name), std::string("spe_unary_op::") + token);
    }
    for (const auto & [name, token] : std::initializer_list<std::pair<const char *, const char *>>{
             { "prelu",    "PReLU" },
             { "pow",      "POW"   },
             { "add",      "ADD"   },
             { "subtract", "SUB"   },
             { "multiply", "MUL"   },
             { "divide",   "DIV"   }
    }) {
        EXPECT_EQ(SpeBinaryOpEnum(std::string("pd_op.") + name), std::string("spe_binary_op::") + token);
    }
    for (const auto * name : { "pd_op.leaky_relu", "pd_op.copy", "pd_op.cast", "pd_op.requantize_linear",
                               "pd_op.logical_not", "pd_op.bitwise_and", "pd_op.unknown" }) {
        EXPECT_EQ(SpeUnaryOpEnum(name), "spe_unary_op::UNARY_NONE");
        EXPECT_EQ(SpeBinaryOpEnum(name), "spe_binary_op::BINARY_NONE");
    }
}

TEST(OptimizerPointwiseFusion, SigmoidMultiplyFusesToSwishAndRetargetsOutput) {
    OptimizedGraph optimized(SigmoidMultiply(false));
    const auto     swish = optimized.Forward("pd_op.swish");
    ASSERT_EQ(swish.size(), 1u);
    EXPECT_EQ(swish.front()->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_EQ(optimized.imported.outputs[0], swish.front()->result(0));
    EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.sigmoid").empty());
    EXPECT_TRUE(optimized.Forward("pd_op.module_init").empty());
    EXPECT_EQ(pir::ValueDims(optimized.imported.outputs[0]), (SpineDims{ 2, 3 }));
}

TEST(OptimizerPointwiseFusion, ObservedSigmoidSurvivesTerminalSwishFusion) {
    OptimizedGraph optimized(SigmoidMultiply(true));
    const auto     swish = optimized.Forward("pd_op.swish"), sigmoid = optimized.Forward("pd_op.sigmoid");
    ASSERT_EQ(swish.size(), 1u);
    ASSERT_EQ(sigmoid.size(), 1u);
    ASSERT_EQ(optimized.imported.outputs.size(), 2u);
    EXPECT_EQ(optimized.imported.outputs[0], swish.front()->result(0));
    EXPECT_EQ(optimized.imported.outputs[1], sigmoid.front()->result(0));
    EXPECT_EQ(sigmoid.front()->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_EQ(swish.front()->operand_source(0), optimized.imported.inputs[0]);
    EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
}
}  // namespace spacemit::optimizer_test

namespace spacemit::optimizer_test {
namespace {
struct PointwiseQdqGraph {
    std::unique_ptr<framework::SpineGraph> graph;
    InitializerData                        data;

    PointwiseQdqGraph(bool binary, DLDataType real_dtype, DLDataType scale_dtype, bool observed_decode = false) {
        SpineGraphTestBuilder builder("pointwise_source_precision");
        const SpineDims       shape{ 2, 7 };
        auto                  encoding = [&](const std::string & name, float scale) {
            builder.AddInitializer(name + "s", { 1 }, scale_dtype);
            builder.AddInitializer(name + "z", { 1 }, core::dtype::kInt8);
            data[name + "s"] = scale_dtype == core::dtype::kFloat16 ?
                                                    Bytes<phi::dtype::float16>({ phi::dtype::float16(scale) }) :
                                                    Bytes<float>({ scale });
            data[name + "z"] = Bytes<int8_t>({ 3 });
        };
        std::vector<std::string> operands;
        for (const auto name : binary ? std::vector<std::string>{ "a", "b" } : std::vector<std::string>{ "a" }) {
            builder.AddInput(name, shape, core::dtype::kInt8);
            builder.AddTensor(name + "d", shape, real_dtype);
            encoding(name, name == "a" ? .1f : .2f);
            builder.AddNode(name + "dq", "DequantizeLinear", { name, name + "s", name + "z" }, { name + "d" });
            operands.push_back(name + "d");
        }
        encoding("y", .03125f);
        builder.AddTensor("real", shape, real_dtype);
        builder.AddOutput("y", shape, core::dtype::kInt8);
        builder.AddNode("pointwise", binary ? "Add" : "Floor", operands, { "real" });
        builder.AddNode("encode", "QuantizeLinear", { "real", "ys", "yz" }, { "y" });
        if (observed_decode) {
            builder.MarkOutput("ad");
        }
        graph = builder.Build();
    }
};
}  // namespace

TEST(OptimizerPointwiseFusion, DefaultPreservesHalfComputeAndPromotesOnlyEncodingStorage) {
    for (bool binary : { false, true }) {
        for (const auto scale_dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
            PointwiseQdqGraph source(binary, core::dtype::kFloat16, scale_dtype, true);
            OptimizedGraph    optimized(std::move(source.graph), source.data, true);
            const auto        ops = optimized.Forward(binary ? "pd_op.add" : "pd_op.floor");
            ASSERT_EQ(ops.size(), 1u);
            auto * op = ops.front();
            EXPECT_EQ(op->attribute<pir::StrAttribute>("compute_dtype").AsString(), "float16");
            EXPECT_EQ(op->attribute<pir::StrAttribute>("precision").AsString(), "int8");
            EXPECT_TRUE(pir::ValueDtype(op->result(0)).isa<pir::Int8Type>());
            const size_t count = binary ? 2 : 1;
            for (size_t i = 0; i <= count; ++i) {
                const auto scale = op->operand_source(count + 2 * i);
                EXPECT_TRUE(pir::ValueDtype(scale).isa<pir::Float32Type>());
                const float original = i == count ? .03125f : i == 0 ? .1f : .2f;
                const float expected =
                    scale_dtype == core::dtype::kFloat16 ? static_cast<float>(phi::dtype::float16(original)) : original;
                EXPECT_EQ(optimized.PreparedData(scale), (std::vector<double>{ expected }));
            }
            ASSERT_EQ(optimized.imported.outputs.size(), 2u);
            EXPECT_TRUE(pir::ValueDtype(optimized.imported.outputs[1]).isa<pir::Float16Type>());
            EXPECT_EQ(optimized.imported.outputs[1].defining_op()->name(), "pd_op.dequantize_linear");
        }
    }
}

TEST(OptimizerPointwiseFusion, HalfComputeDoesNotExpandTileCompilerIntegerAdmission) {
    PointwiseQdqGraph source(true, core::dtype::kFloat16, core::dtype::kFloat16);
    OptimizedGraph    optimized(std::move(source.graph), source.data, false);
    const auto        ops = optimized.Forward("pd_op.add");
    ASSERT_EQ(ops.size(), 1u);
    EXPECT_TRUE(pir::ValueDtype(ops.front()->result(0)).isa<pir::Float16Type>());
    EXPECT_EQ(optimized.Forward("pd_op.dequantize_linear").size(), 2u);
    EXPECT_EQ(optimized.Forward("pd_op.quantize_linear").size(), 1u);
}

TEST(OptimizerPointwiseFusion, RejectedHalfBoundariesDoNotRegisterPromotedScales) {
    for (const std::string variant : { "mixed_real_dtype", "runtime_scale", "perchannel", "observed_compute" }) {
        SCOPED_TRACE(variant);
        PointwiseQdqGraph source(true, core::dtype::kFloat16, core::dtype::kFloat16);
        auto imported = cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*source.graph, source.data);
        pir::Operation * compute = nullptr;
        for (auto & op : *imported.program->block()) {
            if (op.name() == "pd_op.add") {
                compute = &op;
            }
        }
        ASSERT_NE(compute, nullptr);
        auto * dq = compute->operand_source(0).defining_op();
        if (variant == "mixed_real_dtype") {
            const auto type = dq->result(0).type().dyn_cast<pir::DenseTensorType>();
            dq->result(0).set_type(pir::DenseTensorType::get(
                compute->ir_context(), pir::Float32Type::get(compute->ir_context()), type.dims()));
        } else if (variant == "runtime_scale") {
            imported.tensor_data.RemoveInitializer(dq->operand_source(1));
        } else if (variant == "perchannel") {
            dq->set_attribute("quantize_type", pir::StrAttribute::get(compute->ir_context(), "perchannel"));
        } else {
            imported.outputs.push_back(compute->result(0));
        }
        const auto         initializers = imported.tensor_data.Initializers();
        const auto         data         = SnapshotConstants(imported.tensor_data);
        std::ostringstream before;
        imported.program->Print(before);
        pir::PassManager       pm(compute->ir_context());
        auto                   pass = pir::CreateExtendedQdqFusionPass({ pir::QdqBinding::ExtendedPointwise });
        ::pir::PirGraphContext pass_graph{ imported.outputs, &imported.tensor_data };
        pass_graph.Attach(*pass);
        pm.AddPass(std::move(pass));
        EXPECT_NO_THROW(pm.Run(imported.program.get()));
        std::ostringstream after;
        imported.program->Print(after);
        EXPECT_EQ(before.str(), after.str());
        EXPECT_EQ(imported.tensor_data.Initializers(), initializers);
        EXPECT_EQ(SnapshotConstants(imported.tensor_data), data);
    }
}
}  // namespace spacemit::optimizer_test
