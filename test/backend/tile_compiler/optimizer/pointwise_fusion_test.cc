// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "core/pointwise_ops.h"
#include "optimizer_test_utils.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/common/pointwise_quantization.h"
#include "paddle/fluid_meta/pir/dialect/operator/interface/infermeta.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/transforms/general/geglu_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/qdq_fusion_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/slice_to_split_pass.h"
#include "paddle/fluid_meta/pir/transforms/general/swiglu_fusion_pass.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include <climits>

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
    for (const auto * name :
         { "celu",  "selu",       "sqrt",     "rsqrt",    "neg",  "exp",  "expm1",  "log",
           "log1p", "reciprocal", "softplus", "softsign", "sin",  "cos",  "tan",    "sinh",
           "cosh",  "floor",      "ceil",     "round",    "sign", "mish", "shrink", "thresholded_relu" }) {
        check(name, true, false, false, false);
    }
    for (const auto * name : { "add", "multiply" }) {
        check(name, false, true, true, true);
    }
    check("prelu", false, true, false, true);
    for (const auto * name : { "subtract", "divide", "mod", "pow" }) {
        check(name, false, true, false, false);
    }
    for (const auto * name :
         { "geglu",       "swiglu",      "quantize_linear", "dequantize_linear",  "requantize_linear",   "cast",
           "copy",        "logical_not", "logical_and",     "logical_or",         "logical_xor",         "bitwise_not",
           "bitwise_and", "bitwise_or",  "bitwise_xor",     "bitwise_left_shift", "bitwise_right_shift", "gelu_tanh",
           "geglu_tanh",  "mod_trunc",   "unknown" }) {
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
    for (const auto * name : { "tanh",
                               "sigmoid",
                               "relu",
                               "abs",
                               "exp",
                               "expm1",
                               "round",
                               "sign",
                               "mish",
                               "shrink",
                               "thresholded_relu",
                               "clip",
                               "swish",
                               "hard_sigmoid",
                               "hard_swish",
                               "gelu",
                               "erf",
                               "sqrt",
                               "log",
                               "log1p",
                               "neg",
                               "softplus",
                               "sin",
                               "cos" }) {
        check(name, PointwiseFamily::kUnary, 1, AxisRule::kPreserve, true);
    }
    for (const auto * name : { "leaky_relu", "elu", "celu", "selu", "rsqrt", "reciprocal", "softsign", "tan", "sinh",
                               "cosh", "floor", "ceil" }) {
        check(name, PointwiseFamily::kUnary, 1, AxisRule::kSpecial, false);
    }
    for (const auto * name : { "add", "subtract", "multiply", "divide", "mod", "pow", "prelu", "geglu", "swiglu" }) {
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
    for (const auto * name :
         { "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_left_shift", "bitwise_right_shift" }) {
        check(name, PointwiseFamily::kBitwise, 2, AxisRule::kBroadcast, true);
    }
    EXPECT_EQ(core::FindPointwise("pd_op.gelu_tanh"), nullptr);
    EXPECT_EQ(core::FindPointwise("pd_op.geglu_tanh"), nullptr);
    EXPECT_EQ(core::FindPointwise("pd_op.mod_trunc"), nullptr);
    EXPECT_EQ(core::FindPointwise("pd_op.unknown"), nullptr);
}

TEST(OptimizerPointwiseFusion, LoweringPreservesUnaryAndBinaryTokens) {
    using namespace cinn::backends;
    // GeluTanh is a lowered variant tag. It must never become an extra PIR op.
    for (const auto & [name, token] : std::initializer_list<std::pair<const char *, const char *>>{
             { "abs",              "Abs"             },
             { "sin",              "Sin"             },
             { "cos",              "Cos"             },
             { "neg",              "Neg"             },
             { "softplus",         "Softplus"        },
             { "log",              "Log"             },
             { "log1p",            "Log1p"           },
             { "erf",              "Erf"             },
             { "sqrt",             "Sqrt"            },
             { "tanh",             "Tanh"            },
             { "sigmoid",          "Sigmoid"         },
             { "relu",             "Relu"            },
             { "exp",              "Exp"             },
             { "expm1",            "Expm1"           },
             { "round",            "Round"           },
             { "sign",             "Sign"            },
             { "mish",             "Mish"            },
             { "shrink",           "Shrink"          },
             { "thresholded_relu", "ThresholdedRelu" },
             { "clip",             "Clip"            },
             { "swish",            "Swish"           },
             { "hard_sigmoid",     "HardSigmoid"     },
             { "hard_swish",       "HardSwish"       },
             { "gelu",             "GeluErf"         },
             { "gelu_tanh",        "GeluTanh"        }
    }) {
        EXPECT_EQ(SpeUnaryOpEnum(std::string("pd_op.") + name), std::string("spe_unary_op::") + token);
    }
    for (const auto & [name, token] : std::initializer_list<std::pair<const char *, const char *>>{
             { "prelu",      "PReLU"     },
             { "pow",        "POW"       },
             { "add",        "ADD"       },
             { "subtract",   "SUB"       },
             { "multiply",   "MUL"       },
             { "divide",     "DIV"       },
             { "mod",        "ModFloor"  },
             { "mod_trunc",  "ModTrunc"  },
             { "geglu",      "GegluErf"  },
             { "geglu_tanh", "GegluTanh" },
             { "swiglu",     "Swiglu"    }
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

namespace {
void AddI64Init(SpineGraphTestBuilder & builder,
                InitializerData &       data,
                const std::string &     name,
                std::vector<int64_t>    values) {
    builder.AddInitializer(name, { static_cast<int64_t>(values.size()) }, core::dtype::kInt64);
    data[name] = Bytes<int64_t>(values);
}

struct SliceGeGLUGraph {
    std::unique_ptr<framework::SpineGraph> graph;
    InitializerData                        data;

    SliceGeGLUGraph(DLDataType          dtype,
                    const SpineDims &   input_shape,
                    const std::string & approximate,
                    bool                gelu_on_rhs,
                    bool                reversed_slices,
                    bool                expose_gelu = false) {
        SpineGraphTestBuilder builder("slice_geglu");
        const int64_t         half = input_shape.back() / 2;
        SpineDims             part = input_shape;
        part.back()                = half;
        builder.AddInput("x", input_shape, dtype);
        builder.AddTensor("s0", part, dtype);
        builder.AddTensor("s1", part, dtype);
        builder.AddTensor("g", part, dtype);
        builder.AddOutput("y", part, dtype);

        AddI64Init(builder, data, "st0", { reversed_slices ? half : 0 });
        AddI64Init(builder, data, "en0", { reversed_slices ? 2 * half : half });
        AddI64Init(builder, data, "st1", { reversed_slices ? 0 : half });
        AddI64Init(builder, data, "en1", { reversed_slices ? half : 2 * half });
        AddI64Init(builder, data, "ax", { static_cast<int64_t>(input_shape.size()) - 1 });
        AddI64Init(builder, data, "sp", { 1 });

        builder.AddNode("slice0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "s0" });
        builder.AddNode("slice1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "s1" });
        const std::string gelu_in = reversed_slices ? "s1" : "s0";
        const std::string gate_in = reversed_slices ? "s0" : "s1";
        auto &            gelu    = builder.AddNode("gelu", "Gelu", { gelu_in }, { "g" });
        if (!approximate.empty()) {
            gelu.AddAttribute("approximate", approximate);
        }
        builder.AddNode(
            "mul", "Mul",
            gelu_on_rhs ? std::vector<std::string>{ gate_in, "g" } : std::vector<std::string>{ "g", gate_in }, { "y" });
        if (expose_gelu) {
            builder.MarkOutput("g");
        }
        graph = builder.Build();
    }
};
}  // namespace

TEST(OptimizerSliceToSplitAndGeGLU, ReversedDynamicSlicesFoldToSplitAndGeGLU) {
    for (bool default_consumer : { true, false }) {
        for (const auto dtype : { core::dtype::kFloat16, core::dtype::kFloat32 }) {
            for (const std::string approx : { "none", "tanh" }) {
                for (bool gelu_on_rhs : { false, true }) {
                    SCOPED_TRACE(std::string(default_consumer ? "default_" : "tile_") + approx +
                                 (gelu_on_rhs ? "_rhs" : "_lhs"));
                    // Dynamic shape for Default; static shape for TileCompiler specialization.
                    const SpineDims shape = default_consumer ? SpineDims{ -1, -1, 2304 } : SpineDims{ 2, 5, 64 };
                    SliceGeGLUGraph source(dtype, shape, approx, gelu_on_rhs, /*reversed_slices=*/true);
                    OptimizedGraph  optimized(std::move(source.graph), source.data, default_consumer);

                    EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
                    EXPECT_TRUE(optimized.Forward("pd_op.slice").empty());
                    EXPECT_TRUE(optimized.Forward("pd_op.gelu").empty());
                    EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());

                    const auto splits = optimized.Forward("pd_op.split");
                    const auto geglus = optimized.Forward("pd_op.geglu");
                    ASSERT_EQ(splits.size(), 1u);
                    ASSERT_EQ(geglus.size(), 1u);
                    const auto sections = pir::ReadIntegerArrayAttr(splits.front()->attribute("split"));
                    ASSERT_TRUE(sections.has_value());
                    EXPECT_EQ(*sections, (std::vector<int64_t>{ shape.back() / 2, shape.back() / 2 }));
                    // Reversed slices (1152:2304 -> gate, 0:1152 -> gelu) must map
                    // split->result(0) to x (operand 0) and split->result(1) to gate (operand 1).
                    EXPECT_EQ(geglus.front()->operand_source(0), splits.front()->result(0));
                    EXPECT_EQ(geglus.front()->operand_source(1), splits.front()->result(1));
                    EXPECT_EQ(geglus.front()->attribute<pir::StrAttribute>("approximate").AsString(), approx);
                }
            }
        }
    }
}

TEST(OptimizerSliceToSplitAndGeGLU, SliceToSplitRejectsPartialOverlapAndNonUnitStride) {
    struct BadSliceCase {
        std::string          name;
        std::vector<int64_t> s0, e0, st0, s1, e1, st1;
    };

    const std::vector<BadSliceCase> cases = {
        { "gap",         { 0 }, { 4 },  { 1 }, { 6 }, { 12 }, { 1 } },
        { "overlap",     { 0 }, { 8 },  { 1 }, { 4 }, { 12 }, { 1 } },
        { "non_unit_st", { 0 }, { 12 }, { 2 }, { 1 }, { 12 }, { 2 } },
    };
    for (const auto & tc : cases) {
        SCOPED_TRACE(tc.name);
        SpineGraphTestBuilder builder("bad_slice_" + tc.name);
        InitializerData       data;
        builder.AddInput("x", { 2, 12 }, core::dtype::kFloat32);
        builder.AddOutput("y0", { 2, -1 }, core::dtype::kFloat32);
        builder.AddOutput("y1", { 2, -1 }, core::dtype::kFloat32);
        AddI64Init(builder, data, "s0", tc.s0);
        AddI64Init(builder, data, "e0", tc.e0);
        AddI64Init(builder, data, "st0", tc.st0);
        AddI64Init(builder, data, "s1", tc.s1);
        AddI64Init(builder, data, "e1", tc.e1);
        AddI64Init(builder, data, "st1", tc.st1);
        AddI64Init(builder, data, "ax", { 1 });
        builder.AddNode("sl0", "Slice", { "x", "s0", "e0", "ax", "st0" }, { "y0" });
        builder.AddNode("sl1", "Slice", { "x", "s1", "e1", "ax", "st1" }, { "y1" });
        OptimizedGraph optimized(builder.Build(), data, true);
        EXPECT_TRUE(optimized.Forward("pd_op.split").empty());
        EXPECT_EQ(optimized.Forward("pd_op.slice").size(), 2u);
    }
}

TEST(OptimizerSliceToSplitAndGeGLU, GeGLURejectsBroadcastUnprovenDynamicAndObservedGelu) {
    // 1. Observed gelu result must not fuse.
    {
        SliceGeGLUGraph source(core::dtype::kFloat32, { 2, 4, 16 }, "none", false, true, /*expose_gelu=*/true);
        OptimizedGraph  optimized(std::move(source.graph), source.data, true);
        EXPECT_TRUE(optimized.Forward("pd_op.geglu").empty());
        EXPECT_EQ(optimized.Forward("pd_op.gelu").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.split").size(), 1u);
    }
    // 2. Broadcasted gate shape [2, 1, 8] vs [2, 4, 8] must not fuse.
    {
        SpineGraphTestBuilder builder("geglu_broadcast_reject");
        builder.AddInput("x", { 2, 4, 8 }, core::dtype::kFloat32);
        builder.AddInput("gate", { 2, 1, 8 }, core::dtype::kFloat32);
        builder.AddTensor("g", { 2, 4, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 4, 8 }, core::dtype::kFloat32);
        builder.AddNode("gelu", "Gelu", { "x" }, { "g" });
        builder.AddNode("mul", "Mul", { "g", "gate" }, { "y" });
        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_TRUE(optimized.Forward("pd_op.geglu").empty());
        EXPECT_EQ(optimized.Forward("pd_op.gelu").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
    }
    // 3. Unproven distinct dynamic inputs [-1, 8] and [-1, 8] must not fuse.
    {
        SpineGraphTestBuilder builder("geglu_unproven_dynamic_reject");
        builder.AddInput("x", { -1, 8 }, core::dtype::kFloat32);
        builder.AddInput("gate", { -1, 8 }, core::dtype::kFloat32);
        builder.AddTensor("g", { -1, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { -1, 8 }, core::dtype::kFloat32);
        builder.AddNode("gelu", "Gelu", { "x" }, { "g" });
        builder.AddNode("mul", "Mul", { "g", "gate" }, { "y" });
        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_TRUE(optimized.Forward("pd_op.geglu").empty());
        EXPECT_EQ(optimized.Forward("pd_op.gelu").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
    }
    // 4. Self-multiply gelu(x) * gelu(x) must NOT fuse; x == gate dynamic MUST fuse.
    {
        SpineGraphTestBuilder builder("geglu_self_mul_reject");
        builder.AddInput("x", { 2, 8 }, core::dtype::kFloat32);
        builder.AddTensor("g", { 2, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 8 }, core::dtype::kFloat32);
        builder.AddNode("gelu", "Gelu", { "x" }, { "g" });
        builder.AddNode("mul", "Mul", { "g", "g" }, { "y" });
        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_TRUE(optimized.Forward("pd_op.geglu").empty());
        EXPECT_EQ(optimized.Forward("pd_op.gelu").size(), 1u);
    }
    {
        SpineGraphTestBuilder builder("geglu_same_value_dynamic_fuse");
        builder.AddInput("x", { -1, -1, 8 }, core::dtype::kFloat32);
        builder.AddTensor("g", { -1, -1, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { -1, -1, 8 }, core::dtype::kFloat32);
        builder.AddNode("gelu", "Gelu", { "x" }, { "g" });
        builder.AddNode("mul", "Mul", { "g", "x" }, { "y" });
        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_EQ(optimized.Forward("pd_op.geglu").size(), 1u);
        EXPECT_TRUE(optimized.Forward("pd_op.gelu").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
    }
    // 5. Partial equal-length slices (not folded to split) still prove same shape for GeGLU.
    {
        SpineGraphTestBuilder builder("geglu_partial_equal_slices");
        InitializerData       data;
        builder.AddInput("x", { -1, 24 }, core::dtype::kFloat32);
        builder.AddTensor("a", { -1, 8 }, core::dtype::kFloat32);
        builder.AddTensor("b", { -1, 8 }, core::dtype::kFloat32);
        builder.AddTensor("g", { -1, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { -1, 8 }, core::dtype::kFloat32);
        AddI64Init(builder, data, "s0", { 0 });
        AddI64Init(builder, data, "e0", { 8 });
        AddI64Init(builder, data, "s1", { 12 });
        AddI64Init(builder, data, "e1", { 20 });
        AddI64Init(builder, data, "ax", { 1 });
        AddI64Init(builder, data, "sp", { 1 });
        builder.AddNode("sl0", "Slice", { "x", "s0", "e0", "ax", "sp" }, { "a" });
        builder.AddNode("sl1", "Slice", { "x", "s1", "e1", "ax", "sp" }, { "b" });
        builder.AddNode("gelu", "Gelu", { "a" }, { "g" });
        builder.AddNode("mul", "Mul", { "g", "b" }, { "y" });
        OptimizedGraph optimized(builder.Build(), data, true);
        EXPECT_TRUE(optimized.Forward("pd_op.split").empty());
        EXPECT_EQ(optimized.Forward("pd_op.slice").size(), 2u);
        EXPECT_EQ(optimized.Forward("pd_op.geglu").size(), 1u);
    }
}

TEST(OptimizerSliceToSplitAndGeGLU, NestedAndDuplicateSlicesFoldSafelyWithoutUaf) {
    // Regression for nested slices (slice-of-slice) and duplicate slices:
    // %s0 = slice(%x, axis=1, [0:8]), %s0_dup = slice(%x, axis=1, [0:8]),
    // %s1 = slice(%x, axis=1, [8:16]),
    // %t0 = slice(%s0, axis=2, [0:4]), %t1 = slice(%s0_dup, axis=2, [4:8]).
    SpineGraphTestBuilder builder("nested_and_dup_slices");
    InitializerData       data;
    builder.AddInput("x", { -1, 16, 8 }, core::dtype::kFloat32);
    builder.AddTensor("s0", { -1, 8, 8 }, core::dtype::kFloat32);
    builder.AddTensor("s0_dup", { -1, 8, 8 }, core::dtype::kFloat32);
    builder.AddOutput("s1", { -1, 8, 8 }, core::dtype::kFloat32);
    builder.AddOutput("t0", { -1, 8, 4 }, core::dtype::kFloat32);
    builder.AddOutput("t1", { -1, 8, 4 }, core::dtype::kFloat32);
    AddI64Init(builder, data, "z", { 0 });
    AddI64Init(builder, data, "e8", { 8 });
    AddI64Init(builder, data, "e16", { 16 });
    AddI64Init(builder, data, "e4", { 4 });
    AddI64Init(builder, data, "a1", { 1 });
    AddI64Init(builder, data, "a2", { -1 });  // negative axis mixed with positive
    AddI64Init(builder, data, "sp", { 1 });
    builder.AddNode("sl0", "Slice", { "x", "z", "e8", "a1", "sp" }, { "s0" });
    builder.AddNode("sl0_dup", "Slice", { "x", "z", "e8", "a1", "sp" }, { "s0_dup" });
    builder.AddNode("sl1", "Slice", { "x", "e8", "e16", "a1", "sp" }, { "s1" });
    builder.AddNode("tl0", "Slice", { "s0", "z", "e4", "a2", "sp" }, { "t0" });
    builder.AddNode("tl1", "Slice", { "s0_dup", "e4", "e8", "a2", "sp" }, { "t1" });

    OptimizedGraph optimized(builder.Build(), data, true);
    EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
    EXPECT_TRUE(optimized.Forward("pd_op.slice").empty());
    EXPECT_EQ(optimized.Forward("pd_op.split").size(), 2u);
}

TEST(OptimizerSliceToSplitAndGeGLU, DynamicShapeSliceSplitReshapePreservesSymbolicData) {
    // Regression: Shape(x) -> 1D Slice([0:1],[1:2],[2:3]) -> SliceToSplitPass
    // -> pd_op.split must propagate 1D symbolic data() across split outputs so
    // downstream Concat/Reshape resolve symbolic shapes without losing data().
    SpineGraphTestBuilder builder("shape_split_reshape");
    InitializerData       data;
    builder.AddInput("x", { -1, -1, -1 }, core::dtype::kFloat32);
    builder.AddTensor("sh", { 3 }, core::dtype::kInt64);
    builder.AddTensor("d0", { 1 }, core::dtype::kInt64);
    builder.AddTensor("d1", { 1 }, core::dtype::kInt64);
    builder.AddTensor("d2", { 1 }, core::dtype::kInt64);
    builder.AddTensor("tgt", { 3 }, core::dtype::kInt64);
    builder.AddOutput("y", { -1, -1, -1 }, core::dtype::kFloat32);
    AddI64Init(builder, data, "i0", { 0 });
    AddI64Init(builder, data, "i1", { 1 });
    AddI64Init(builder, data, "i2", { 2 });
    AddI64Init(builder, data, "i3", { 3 });
    AddI64Init(builder, data, "ax0", { 0 });
    AddI64Init(builder, data, "st1", { 1 });
    builder.AddNode("shape", "Shape", { "x" }, { "sh" });
    builder.AddNode("s0", "Slice", { "sh", "i0", "i1", "ax0", "st1" }, { "d0" });
    builder.AddNode("s1", "Slice", { "sh", "i1", "i2", "ax0", "st1" }, { "d1" });
    builder.AddNode("s2", "Slice", { "sh", "i2", "i3", "ax0", "st1" }, { "d2" });
    builder.AddNode("cat", "Concat", { "d0", "d2", "d1" }, { "tgt" }).AddAttribute("axis", 0);
    builder.AddNode("reshape", "Reshape", { "x", "tgt" }, { "y" }).AddAttribute("allowzero", 1);
    // Keep tgt observed so DCE retains the split->concat->reshape chain
    // through ShapeInferencePass.
    builder.MarkOutput("tgt");

    OptimizedGraph optimized(builder.Build(), data, true);
    EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
    auto splits = optimized.Forward("pd_op.split");
    ASSERT_EQ(splits.size(), 1u);
    EXPECT_TRUE(optimized.Forward("pd_op.slice").empty());
    ASSERT_EQ(splits.front()->num_results(), 3u);

    const auto & analysis = pir::ShapeAnalysisManager::Instance().Get(optimized.imported.program.get());
    auto *       x_sd     = analysis.TryGetShapeOrDataForValue(optimized.imported.inputs.front());
    ASSERT_NE(x_sd, nullptr);
    ASSERT_EQ(x_sd->shape().size(), 3u);
    for (uint32_t i = 0; i < 3; ++i) {
        auto * out_sd = analysis.TryGetShapeOrDataForValue(splits.front()->result(i));
        ASSERT_NE(out_sd, nullptr);
        ASSERT_TRUE(out_sd->data().has_value()) << "split output " << i << " lost 1D symbolic data()";
        ASSERT_EQ(out_sd->data()->size(), 1u);
        EXPECT_EQ((*out_sd->data())[0], x_sd->shape()[i]);
    }
    auto reshapes = optimized.Forward("pd_op.reshape");
    ASSERT_EQ(reshapes.size(), 1u);
    auto * tgt_sd = analysis.TryGetShapeOrDataForValue(reshapes.front()->operand_source(1));
    ASSERT_NE(tgt_sd, nullptr);
    ASSERT_TRUE(tgt_sd->data().has_value());
    ASSERT_EQ(tgt_sd->data()->size(), 3u);
    EXPECT_EQ((*tgt_sd->data())[0], x_sd->shape()[0]);
    EXPECT_EQ((*tgt_sd->data())[1], x_sd->shape()[2]);
    EXPECT_EQ((*tgt_sd->data())[2], x_sd->shape()[1]);
    auto * y_sd = analysis.TryGetShapeOrDataForValue(reshapes.front()->result(0));
    ASSERT_NE(y_sd, nullptr);
    ASSERT_EQ(y_sd->shape().size(), 3u);
    EXPECT_EQ(y_sd->shape()[0], x_sd->shape()[0]);
    EXPECT_EQ(y_sd->shape()[1], x_sd->shape()[2]);
    EXPECT_EQ(y_sd->shape()[2], x_sd->shape()[1]);
}

TEST(OptimizerSliceToSplitAndGeGLU, SliceNegativeBoundsClampingAndThreeUnequalSections) {
    SpineGraphTestBuilder builder("slice_neg_clamped_3way");
    InitializerData       data;
    builder.AddInput("x", { -1, 10 }, core::dtype::kFloat32);
    builder.AddOutput("y0", { -1, 3 }, core::dtype::kFloat32);
    builder.AddOutput("y1", { -1, 2 }, core::dtype::kFloat32);
    builder.AddOutput("y2", { -1, 5 }, core::dtype::kFloat32);
    AddI64Init(builder, data, "s0", { INT64_MIN });
    AddI64Init(builder, data, "e0", { -7 });         // [0, 3)
    AddI64Init(builder, data, "s1", { 3 });
    AddI64Init(builder, data, "e1", { 5 });          // [3, 5)
    AddI64Init(builder, data, "s2", { -5 });
    AddI64Init(builder, data, "e2", { INT64_MAX });  // [5, 10)
    AddI64Init(builder, data, "ax", { -1 });
    AddI64Init(builder, data, "sp", { 1 });
    builder.AddNode("sl0", "Slice", { "x", "s0", "e0", "ax", "sp" }, { "y0" });
    builder.AddNode("sl1", "Slice", { "x", "s1", "e1", "ax", "sp" }, { "y1" });
    builder.AddNode("sl2", "Slice", { "x", "s2", "e2", "ax", "sp" }, { "y2" });

    OptimizedGraph optimized(builder.Build(), data, true);
    EXPECT_TRUE(optimized.Forward("pd_op.slice").empty());
    const auto splits = optimized.Forward("pd_op.split");
    ASSERT_EQ(splits.size(), 1u);
    const auto sections = pir::ReadIntegerArrayAttr(splits.front()->attribute("split"));
    ASSERT_TRUE(sections.has_value());
    EXPECT_EQ(*sections, (std::vector<int64_t>{ 3, 2, 5 }));
}

TEST(OptimizerSliceToSplitAndGeGLU, RejectsUnrankedDDimAndMalformedSplitOrSliceAttrs) {
    // Direct PIR tests for unranked DDim(-1), malformed strides, decrease_axis,
    // and split attribute variants (num vs num_outputs vs array num_or_sections).
    auto * ctx = pir::IrContext::Instance();
    paddle::dialect::RegisterOperatorDialect();

    auto make_unranked = [&]() {
        return pir::DenseTensorType::get(ctx, pir::Float32Type::get(ctx), common::DDim{});
    };
    auto make_dyn = [&](std::vector<int64_t> dims) {
        return pir::DenseTensorType::get(ctx, pir::Float32Type::get(ctx), common::make_ddim(dims));
    };

    // 1. InferMetaForOp("pd_op.geglu") must reject unranked DDim(-1) and precision="int8".
    {
        pir::Program prog(ctx);
        auto *       b      = prog.block();
        const auto   p_info = ctx->GetRegisteredOpInfo("builtin.parameter");
        auto *       p0     = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_unranked() }, p_info);
        auto * p1 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "g") } }, { make_unranked() }, p_info);
        b->push_back(p0);
        b->push_back(p1);
        EXPECT_THROW(paddle::dialect::InferMetaForOp("pd_op.geglu", { p0->result(0), p1->result(0) }, {}),
                     std::invalid_argument);
        auto * p2 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x2") } }, { make_dyn({ 2, 4 }) }, p_info);
        auto * p3 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "g2") } }, { make_dyn({ 2, 4 }) }, p_info);
        b->push_back(p2);
        b->push_back(p3);
        EXPECT_THROW(paddle::dialect::InferMetaForOp("pd_op.geglu",
                                                     {
                                                         p2->result(0), p3->result(0)
        },
                                                     { { "precision", pir::StrAttribute::get(ctx, "int8") } }),
                     std::invalid_argument);
    }

    // 2. GeGLUFusionPass must reject unranked DDim(-1) inputs (vectorize(DDim(-1)) == {0} trap).
    {
        pir::Program prog(ctx);
        auto *       b  = prog.block();
        auto *       p0 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_unranked() },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        auto * p1 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "g") } }, { make_unranked() },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        auto * gelu =
            pir::Operation::Create({ p0->result(0) }, {}, { make_unranked() }, ctx->GetRegisteredOpInfo("pd_op.gelu"));
        auto * mul = pir::Operation::Create({ gelu->result(0), p1->result(0) }, {}, { make_unranked() },
                                            ctx->GetRegisteredOpInfo("pd_op.multiply"));
        b->push_back(p0);
        b->push_back(p1);
        b->push_back(gelu);
        b->push_back(mul);
        pir::PassManager pm(ctx);
        pm.AddPass(pir::CreateGeGLUFusionPass());
        pm.Run(&prog);
        bool has_geglu = false;
        for (auto & op : *b) {
            has_geglu |= (op.name() == "pd_op.geglu");
        }
        EXPECT_FALSE(has_geglu);
    }

    // 3. SameSplitEqualSections: scalar "num"=2 fuses; "num_outputs"=2 (ceil-split)
    //    and array "num_or_sections"=[4, 8] must NOT fuse.
    for (const std::string kind : { "num_ok", "num_outputs_bad", "num_or_sections_array_bad" }) {
        SCOPED_TRACE(kind);
        pir::Program prog(ctx);
        auto *       b   = prog.block();
        auto *       src = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_dyn({ -1, -1 }) },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        pir::AttributeMap attrs;
        attrs["axis"] = pir::Int64Attribute::get(ctx, 1);
        if (kind == "num_ok") {
            attrs["num"] = pir::Int64Attribute::get(ctx, 2);
        } else if (kind == "num_outputs_bad") {
            attrs["num_outputs"] = pir::Int64Attribute::get(ctx, 2);
        } else {
            attrs["num_or_sections"] =
                pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, 4), pir::Int64Attribute::get(ctx, 8) });
        }
        auto * sp   = pir::Operation::Create({ src->result(0) }, attrs, { make_dyn({ -1, -1 }), make_dyn({ -1, -1 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.split"));
        auto * gelu = pir::Operation::Create({ sp->result(0) }, {}, { make_dyn({ -1, -1 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.gelu"));
        auto * mul  = pir::Operation::Create({ gelu->result(0), sp->result(1) }, {}, { make_dyn({ -1, -1 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.multiply"));
        b->push_back(src);
        b->push_back(sp);
        b->push_back(gelu);
        b->push_back(mul);
        pir::PassManager pm(ctx);
        pm.AddPass(pir::CreateGeGLUFusionPass());
        pm.Run(&prog);
        bool has_geglu = false;
        for (auto & op : *b) {
            has_geglu |= (op.name() == "pd_op.geglu");
        }
        EXPECT_EQ(has_geglu, kind == "num_ok");
    }

    // 4. SliceToSplitPass & GeGLUFusionPass reject malformed non-array strides and decrease_axis.
    {
        pir::Program prog(ctx);
        auto *       b   = prog.block();
        auto *       src = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_dyn({ -1, 16 }) },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        auto arr = [&](int64_t v) {
            return pir::ArrayAttribute::get(ctx, { pir::Int64Attribute::get(ctx, v) });
        };
        pir::AttributeMap a0{
            { "starts", arr(0) },
            { "ends", arr(8) },
            { "axes", arr(1) },
            { "strides", pir::StrAttribute::get(ctx, "bad") }
        };
        pir::AttributeMap a1{
            { "starts", arr(8) },
            { "ends", arr(16) },
            { "axes", arr(1) },
            { "strides", pir::StrAttribute::get(ctx, "bad") }
        };
        auto * sl0  = pir::Operation::Create({ src->result(0) }, a0, { make_dyn({ -1, 8 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.slice"));
        auto * sl1  = pir::Operation::Create({ src->result(0) }, a1, { make_dyn({ -1, 8 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.slice"));
        auto * gelu = pir::Operation::Create({ sl0->result(0) }, {}, { make_dyn({ -1, 8 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.gelu"));
        auto * mul  = pir::Operation::Create({ gelu->result(0), sl1->result(0) }, {}, { make_dyn({ -1, 8 }) },
                                             ctx->GetRegisteredOpInfo("pd_op.multiply"));
        b->push_back(src);
        b->push_back(sl0);
        b->push_back(sl1);
        b->push_back(gelu);
        b->push_back(mul);
        pir::PassManager pm(ctx);
        pm.AddPass(pir::CreateSliceToSplitPass());
        pm.AddPass(pir::CreateGeGLUFusionPass());
        pm.Run(&prog);
        bool has_split = false, has_geglu = false;
        for (auto & op : *b) {
            has_split |= (op.name() == "pd_op.split");
            has_geglu |= (op.name() == "pd_op.geglu");
        }
        EXPECT_FALSE(has_split);
        EXPECT_FALSE(has_geglu);
    }
}

TEST(OptimizerSliceToSplitAndGeGLU, SwiGLUFusionPatternsAndRejections) {
    // 1. Reversed dynamic Slice x2 + Sigmoid + Mul + Mul -> Split + SwiGLU across
    //    FP32/FP16, Default/TileCompiler consumers, and both Mul operand orders.
    for (const auto dtype : { core::dtype::kFloat32, core::dtype::kFloat16 }) {
        for (bool default_consumer : { false, true }) {
            for (bool swish_on_rhs : { false, true }) {
                SCOPED_TRACE(std::string(dtype == core::dtype::kFloat16 ? "f16" : "f32") +
                             (default_consumer ? "_default" : "_tile") + (swish_on_rhs ? "_rhs" : "_lhs"));
                SpineGraphTestBuilder builder("swiglu_slice_split");
                InitializerData       data;
                builder.AddInput("x", { -1, -1, 32 }, dtype);
                builder.AddTensor("gate", { -1, -1, 16 }, dtype);
                builder.AddTensor("act", { -1, -1, 16 }, dtype);
                builder.AddTensor("sig", { -1, -1, 16 }, dtype);
                builder.AddTensor("sw", { -1, -1, 16 }, dtype);
                builder.AddOutput("y", { -1, -1, 16 }, dtype);
                AddI64Init(builder, data, "s0", { 16 });
                AddI64Init(builder, data, "e0", { 32 });
                AddI64Init(builder, data, "s1", { 0 });
                AddI64Init(builder, data, "e1", { 16 });
                AddI64Init(builder, data, "ax", { 2 });
                AddI64Init(builder, data, "sp", { 1 });
                builder.AddNode("sl0", "Slice", { "x", "s0", "e0", "ax", "sp" }, { "gate" });
                builder.AddNode("sl1", "Slice", { "x", "s1", "e1", "ax", "sp" }, { "act" });
                builder.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
                builder.AddNode("sw_mul", "Mul", { "act", "sig" }, { "sw" });
                builder.AddNode(
                    "mul", "Mul",
                    swish_on_rhs ? std::vector<std::string>{ "gate", "sw" } : std::vector<std::string>{ "sw", "gate" },
                    { "y" });

                OptimizedGraph optimized(builder.Build(), data, default_consumer);
                EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
                EXPECT_TRUE(optimized.Forward("pd_op.slice").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.sigmoid").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.swish").empty());
                EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
                ASSERT_EQ(optimized.Forward("pd_op.split").size(), 1u);
                const auto swiglus = optimized.Forward("pd_op.swiglu");
                ASSERT_EQ(swiglus.size(), 1u);
                auto * split  = optimized.Forward("pd_op.split").front();
                auto * swiglu = swiglus.front();
                // Operand 0 must be x (act = [0:16]), operand 1 must be gate ([16:32]).
                EXPECT_EQ(swiglu->operand_source(0), split->result(0));
                EXPECT_EQ(swiglu->operand_source(1), split->result(1));
            }
        }
    }

    // 2. Two-MatMul dynamic SwiGLU (Llama/Qwen MLP pattern: MatMul(W_gate), MatMul(W_up)).
    {
        SpineGraphTestBuilder builder("swiglu_two_matmul");
        InitializerData       data;
        builder.AddInput("h", { -1, -1, 8 }, core::dtype::kFloat32);
        builder.AddInitializer("wg", { 8, 16 }, core::dtype::kFloat32);
        builder.AddInitializer("wu", { 8, 16 }, core::dtype::kFloat32);
        data["wg"] = Bytes<float>(std::vector<float>(8 * 16, 0.25f));
        data["wu"] = Bytes<float>(std::vector<float>(8 * 16, 0.5f));
        builder.AddTensor("xg", { -1, -1, 16 }, core::dtype::kFloat32);
        builder.AddTensor("xu", { -1, -1, 16 }, core::dtype::kFloat32);
        builder.AddTensor("sig", { -1, -1, 16 }, core::dtype::kFloat32);
        builder.AddTensor("sw", { -1, -1, 16 }, core::dtype::kFloat32);
        builder.AddOutput("y", { -1, -1, 16 }, core::dtype::kFloat32);
        builder.AddNode("mm_g", "MatMul", { "h", "wg" }, { "xg" });
        builder.AddNode("mm_u", "MatMul", { "h", "wu" }, { "xu" });
        builder.AddNode("sigmoid", "Sigmoid", { "xg" }, { "sig" });
        builder.AddNode("sw_mul", "Mul", { "xg", "sig" }, { "sw" });
        builder.AddNode("mul", "Mul", { "sw", "xu" }, { "y" });

        OptimizedGraph optimized(builder.Build(), data, true);
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
        EXPECT_EQ(optimized.Forward("pd_op.swiglu").size(), 1u);
        EXPECT_TRUE(optimized.Forward("pd_op.swish").empty());
        EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
    }

    // 3. Reject broadcast, unproven dynamic, observed swish, self-mul swish(x)*swish(x).
    for (const std::string kind : { "broadcast", "unproven_dyn", "observed_swish", "self_mul" }) {
        SCOPED_TRACE(kind);
        SpineGraphTestBuilder builder("swiglu_reject_" + kind);
        const SpineDims       x_shape    = kind == "unproven_dyn" ? SpineDims{ -1, 8 } : SpineDims{ 2, 8 };
        const SpineDims       gate_shape = kind == "broadcast" ? SpineDims{ 1, 8 } : x_shape;
        builder.AddInput("x", x_shape, core::dtype::kFloat32);
        if (kind != "self_mul") {
            builder.AddInput("gate", gate_shape, core::dtype::kFloat32);
        }
        builder.AddTensor("sig", x_shape, core::dtype::kFloat32);
        builder.AddTensor("sw", x_shape, core::dtype::kFloat32);
        builder.AddOutput("y", x_shape, core::dtype::kFloat32);
        builder.AddNode("sigmoid", "Sigmoid", { "x" }, { "sig" });
        builder.AddNode("sw_mul", "Mul", { "x", "sig" }, { "sw" });
        if (kind == "self_mul") {
            builder.AddNode("mul", "Mul", { "sw", "sw" }, { "y" });
        } else {
            builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });
        }
        if (kind == "observed_swish") {
            builder.MarkOutput("sw");
        }

        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_TRUE(optimized.Forward("pd_op.swiglu").empty());
        EXPECT_EQ(optimized.Forward("pd_op.swish").size(), 1u);
        EXPECT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
    }

    // 4. Direct PIR checks: InferMetaForOp and SwiGLUFusionPass reject unranked DDim(-1) and precision="int8".
    {
        auto * ctx = pir::IrContext::Instance();
        paddle::dialect::RegisterOperatorDialect();
        auto make_unranked = [&]() {
            return pir::DenseTensorType::get(ctx, pir::Float32Type::get(ctx), common::DDim{});
        };
        auto make_static = [&](std::vector<int64_t> dims) {
            return pir::DenseTensorType::get(ctx, pir::Float32Type::get(ctx), common::make_ddim(dims));
        };

        pir::Program prog(ctx);
        auto *       b      = prog.block();
        const auto   p_info = ctx->GetRegisteredOpInfo("builtin.parameter");
        auto *       p0     = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_unranked() }, p_info);
        auto * p1 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "g") } }, { make_unranked() }, p_info);
        auto * sw =
            pir::Operation::Create({ p0->result(0) }, {}, { make_unranked() }, ctx->GetRegisteredOpInfo("pd_op.swish"));
        auto * ml = pir::Operation::Create({ sw->result(0), p1->result(0) }, {}, { make_unranked() },
                                           ctx->GetRegisteredOpInfo("pd_op.multiply"));
        b->push_back(p0);
        b->push_back(p1);
        b->push_back(sw);
        b->push_back(ml);
        EXPECT_THROW(paddle::dialect::InferMetaForOp("pd_op.swiglu", { p0->result(0), p1->result(0) }, {}),
                     std::invalid_argument);
        auto * s0 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "sx") } }, { make_static({ 2, 4 }) }, p_info);
        auto * s1 = pir::Operation::Create(
            {
        },
            { { "parameter_name", pir::StrAttribute::get(ctx, "sg") } }, { make_static({ 2, 4 }) }, p_info);
        b->push_back(s0);
        b->push_back(s1);
        EXPECT_THROW(paddle::dialect::InferMetaForOp("pd_op.swiglu",
                                                     {
                                                         s0->result(0), s1->result(0)
        },
                                                     { { "precision", pir::StrAttribute::get(ctx, "int8") } }),
                     std::invalid_argument);

        pir::PassManager pm(ctx);
        pm.AddPass(pir::CreateSwiGLUFusionPass());
        pm.Run(&prog);
        bool has_swiglu = false;
        for (auto & op : *b) {
            has_swiglu |= (op.name() == "pd_op.swiglu");
        }
        EXPECT_FALSE(has_swiglu);
    }

    // 5. Imported Swish node (SpineGraphImporter publishes beta=1.0f) fuses into
    //    pd_op.swiglu, while non-unit Swish(alpha=1.702f -> beta=1.702f) is rejected.
    for (const bool unit_beta : { true, false }) {
        SCOPED_TRACE(unit_beta ? "imported_swish_unit_beta" : "imported_swish_non_unit_beta");
        SpineGraphTestBuilder builder(unit_beta ? "swiglu_imported_swish_ok" : "swiglu_imported_swish_reject");
        builder.AddInput("x", { 2, 8 }, core::dtype::kFloat32);
        builder.AddInput("gate", { 2, 8 }, core::dtype::kFloat32);
        builder.AddTensor("sw", { 2, 8 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 2, 8 }, core::dtype::kFloat32);
        auto & sw = builder.AddNode("swish", "Swish", { "x" }, { "sw" });
        if (!unit_beta) {
            sw.AddAttribute("alpha", 1.702f);
        }
        builder.AddNode("mul", "Mul", { "sw", "gate" }, { "y" });

        OptimizedGraph optimized(builder.Build(), {}, true);
        EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
        if (unit_beta) {
            EXPECT_EQ(optimized.Forward("pd_op.swiglu").size(), 1u);
            EXPECT_TRUE(optimized.Forward("pd_op.swish").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.multiply").empty());
        } else {
            EXPECT_TRUE(optimized.Forward("pd_op.swiglu").empty());
            EXPECT_EQ(optimized.Forward("pd_op.swish").size(), 1u);
            EXPECT_EQ(optimized.Forward("pd_op.multiply").size(), 1u);
        }
    }

    // 6. Direct PIR checks for pd_op.swish beta attr types (DoubleAttribute(1.0)
    //    accepted; non-unit float or non-float rejected) and diagnostic provenance
    //    attributes (source_name/source_domain/source_opset) ignored by SliceToSplit,
    //    GeGLUFusion, and SwiGLUFusion.
    {
        auto * ctx = pir::IrContext::Instance();
        paddle::dialect::RegisterOperatorDialect();
        auto make_static = [&](std::vector<int64_t> dims) {
            return pir::DenseTensorType::get(ctx, pir::Float32Type::get(ctx), common::make_ddim(dims));
        };
        const auto p_info = ctx->GetRegisteredOpInfo("builtin.parameter");

        for (int mode = 0; mode < 3; ++mode) {
            SCOPED_TRACE(mode);
            pir::Program prog(ctx);
            auto *       b  = prog.block();
            auto *       p0 = pir::Operation::Create(
                {
            },
                { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_static({ 2, 8 }) }, p_info);
            auto * p1 = pir::Operation::Create(
                {
            },
                { { "parameter_name", pir::StrAttribute::get(ctx, "g") } }, { make_static({ 2, 8 }) }, p_info);
            pir::AttributeMap sw_attrs;
            if (mode == 0) {
                sw_attrs["beta"] = pir::DoubleAttribute::get(ctx, 1.0);
            } else if (mode == 1) {
                sw_attrs["beta"] = pir::FloatAttribute::get(ctx, 2.0f);
            } else {
                sw_attrs["beta"] = pir::Int64Attribute::get(ctx, 1);
            }
            auto * sw = pir::Operation::Create({ p0->result(0) }, sw_attrs, { make_static({ 2, 8 }) },
                                               ctx->GetRegisteredOpInfo("pd_op.swish"));
            auto * ml = pir::Operation::Create({ sw->result(0), p1->result(0) }, {}, { make_static({ 2, 8 }) },
                                               ctx->GetRegisteredOpInfo("pd_op.multiply"));
            b->push_back(p0);
            b->push_back(p1);
            b->push_back(sw);
            b->push_back(ml);

            pir::PassManager pm(ctx);
            pm.AddPass(pir::CreateSwiGLUFusionPass());
            pm.Run(&prog);
            bool has_swiglu = false;
            for (auto & op : *b) {
                has_swiglu |= (op.name() == "pd_op.swiglu");
            }
            EXPECT_EQ(has_swiglu, mode == 0);
        }

        // Provenance attrs on Slice/Gelu/Swish/Mul must not block fusion.
        for (const bool is_geglu : { true, false }) {
            SCOPED_TRACE(is_geglu ? "provenance_geglu" : "provenance_swiglu");
            pir::Program prog(ctx);
            auto *       b  = prog.block();
            auto *       in = pir::Operation::Create(
                {
            },
                { { "parameter_name", pir::StrAttribute::get(ctx, "x") } }, { make_static({ 2, 16 }) }, p_info);
            auto int_arr = [&](std::vector<int64_t> v) {
                return paddle::dialect::IntArrayAttribute::get(ctx, phi::IntArray(v));
            };
            pir::AttributeMap prov = {
                { "source_name",   pir::StrAttribute::get(ctx,   "node_0") },
                { "source_domain", pir::StrAttribute::get(ctx,   "")       },
                { "source_opset",  pir::Int64Attribute::get(ctx, 13)       },
            };
            auto make_slice_attrs = [&](int64_t st, int64_t en) {
                pir::AttributeMap m = prov;
                m["starts"]         = int_arr({ st });
                m["ends"]           = int_arr({ en });
                m["axes"]           = int_arr({ 1 });
                m["strides"]        = int_arr({ 1 });
                return m;
            };
            auto * s0 = pir::Operation::Create({ in->result(0) }, make_slice_attrs(0, 8), { make_static({ 2, 8 }) },
                                               ctx->GetRegisteredOpInfo("pd_op.slice"));
            auto * s1 = pir::Operation::Create({ in->result(0) }, make_slice_attrs(8, 16), { make_static({ 2, 8 }) },
                                               ctx->GetRegisteredOpInfo("pd_op.slice"));
            pir::AttributeMap act_attrs = prov;
            if (is_geglu) {
                act_attrs["approximate"] = pir::StrAttribute::get(ctx, "tanh");
            } else {
                act_attrs["beta"] = pir::FloatAttribute::get(ctx, 1.0f);
            }
            auto * act = pir::Operation::Create({ s0->result(0) }, act_attrs, { make_static({ 2, 8 }) },
                                                ctx->GetRegisteredOpInfo(is_geglu ? "pd_op.gelu" : "pd_op.swish"));
            auto * mul = pir::Operation::Create({ act->result(0), s1->result(0) }, prov, { make_static({ 2, 8 }) },
                                                ctx->GetRegisteredOpInfo("pd_op.multiply"));
            b->push_back(in);
            b->push_back(s0);
            b->push_back(s1);
            b->push_back(act);
            b->push_back(mul);

            pir::PassManager pm(ctx);
            pm.AddPass(pir::CreateSliceToSplitPass());
            pm.AddPass(is_geglu ? pir::CreateGeGLUFusionPass() : pir::CreateSwiGLUFusionPass());
            pm.Run(&prog);
            size_t splits = 0, slices = 0, fused = 0;
            for (auto & op : *b) {
                splits += (op.name() == "pd_op.split");
                slices += (op.name() == "pd_op.slice");
                fused += (op.name() == (is_geglu ? "pd_op.geglu" : "pd_op.swiglu"));
            }
            EXPECT_EQ(slices, 0u);
            EXPECT_EQ(splits, 1u);
            EXPECT_EQ(fused, 1u);
        }
    }

    // 7. QDQ-wrapped Gelu/Swish + Mul must stay quantized and NOT be stolen by
    //    GeGLUFusionPass / SwiGLUFusionPass.
    for (const bool is_geglu : { true, false }) {
        for (const bool default_consumer : { true, false }) {
            SCOPED_TRACE(std::string(is_geglu ? "qdq_geglu_" : "qdq_swiglu_") +
                         (default_consumer ? "default" : "tile"));
            SpineGraphTestBuilder builder(is_geglu ? "qdq_geglu_guard" : "qdq_swiglu_guard");
            InitializerData       data;
            const SpineDims       shape = { 2, 8 };
            auto                  enc   = [&](const std::string & prefix, float scale) {
                builder.AddInitializer(prefix + "s", { 1 }, core::dtype::kFloat32);
                builder.AddInitializer(prefix + "z", { 1 }, core::dtype::kInt8);
                data[prefix + "s"] = Bytes<float>({ scale });
                data[prefix + "z"] = Bytes<int8_t>({ 0 });
            };
            enc("x", 0.1f);
            enc("g", 0.2f);
            enc("a", 0.15f);
            enc("y", 0.05f);
            builder.AddInput("xq", shape, core::dtype::kInt8);
            builder.AddInput("gq", shape, core::dtype::kInt8);
            builder.AddTensor("x", shape, core::dtype::kFloat32);
            builder.AddTensor("g", shape, core::dtype::kFloat32);
            builder.AddTensor("act", shape, core::dtype::kFloat32);
            builder.AddTensor("act_q", shape, core::dtype::kInt8);
            builder.AddTensor("act_dq", shape, core::dtype::kFloat32);
            builder.AddTensor("prod", shape, core::dtype::kFloat32);
            builder.AddOutput("yq", shape, core::dtype::kInt8);
            builder.AddNode("dq_x", "DequantizeLinear", { "xq", "xs", "xz" }, { "x" });
            builder.AddNode("dq_g", "DequantizeLinear", { "gq", "gs", "gz" }, { "g" });
            if (is_geglu) {
                builder.AddNode("act_op", "Gelu", { "x" }, { "act" }).AddAttribute("approximate", std::string("none"));
            } else {
                builder.AddNode("act_op", "Swish", { "x" }, { "act" });
            }
            builder.AddNode("q_a", "QuantizeLinear", { "act", "as", "az" }, { "act_q" });
            builder.AddNode("dq_a", "DequantizeLinear", { "act_q", "as", "az" }, { "act_dq" });
            builder.AddNode("mul", "Mul", { "act_dq", "g" }, { "prod" });
            builder.AddNode("q_y", "QuantizeLinear", { "prod", "ys", "yz" }, { "yq" });

            OptimizedGraph optimized(builder.Build(), data, default_consumer);
            EXPECT_TRUE(HasValidSsaOrder(*optimized.imported.program->block()));
            EXPECT_TRUE(optimized.Forward("pd_op.geglu").empty());
            EXPECT_TRUE(optimized.Forward("pd_op.swiglu").empty());
        }
    }
}
}  // namespace spacemit::optimizer_test
