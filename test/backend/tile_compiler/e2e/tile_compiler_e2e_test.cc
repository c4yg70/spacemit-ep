// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
// Representative structures share fixtures with frontend tests and benchmarks.
// This legacy executor target is excluded from CMake. Its EfficientNet integer
// oracle models the unfused baseline; migrate that numeric gate to the promoted
// FP16 SE contract before reenabling it. Active SE tests live in test/backend/default/operator.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/hlir/framework/spine_operation_tile_plan.h"
#include "paddle/cinn/hlir/framework/spmd_parallel_interface.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/utils/ir_nodes_collector.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "sched/internal.h"
#include "spine_compiler_runtime_context.h"
#include "spine_graph_test_builder.h"
#include "tile_compiler_e2e_test_utils.h"
#include "tile_compiler_qdq_reference.h"
#include "tile_compiler_test_utils.h"

namespace mlir::speir::speoperator {
int32_t AttentionPrepare(SpineCompilerRuntimeContext *,
                         int64_t,
                         const ::spacemit::core::SpineMemref *,
                         int64_t,
                         const ::spacemit::core::SpineMemref *,
                         int64_t,
                         const char *);
void    AttentionForward(spert::Context *,
                         void *,
                         ::spacemit::core::SpineMemref *,
                         int64_t,
                         ::spacemit::core::SpineMemref *,
                         int64_t);
int32_t SwinAttentionPrepare(SpineCompilerRuntimeContext *,
                             int64_t,
                             const ::spacemit::core::SpineMemref *,
                             int64_t,
                             const ::spacemit::core::SpineMemref *,
                             int64_t,
                             const char *);
void    SwinAttentionForward(spert::Context *,
                             void *,
                             ::spacemit::core::SpineMemref *,
                             int64_t,
                             ::spacemit::core::SpineMemref *,
                             int64_t);
}  // namespace mlir::speir::speoperator

namespace onnxruntime::spacemit {
namespace {

// The generator emits one translation unit as three files: a header holding
// every definition the sources share, and two sources -- Init, and the Forward
// pair -- that reference each other in no way. Assertions about what the unit
// does and does not define are about the unit as a whole, so they read it as one
// text; assertions about one entry point read that entry point's file.
std::string SpineEmitCText(const ::cinn::backends::SpineEmitCUnit & unit) {
    return unit.header + "\n" + unit.init_source + "\n" + unit.forward_source;
}

using test_helpers::E2EModelRunner;
using test_helpers::ModelBuilder;

// Both activation positions must affect arithmetic, including negative hidden
// values; two batches also verify the existing worker-prepared attention scope.
TEST(TileCompilerE2ESETest, IndependentActivationsMatchUnfusedFloatChain) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (const auto & kinds : {
                 std::pair<std::string, std::string>{ "relu",    "sigmoid" },
                 { "sigmoid", "relu"    },
                 { "swish",   "swish"   }
        }) {
            SCOPED_TRACE(::testing::Message() << int(precision) << " " << kinds.first << "/" << kinds.second);
            const auto build = [&] {
                return BuildSeActivationBlock(precision, kinds.first, kinds.second);
            };
            E2EModelRunner reference(build(), precision, false, 1);
            reference.Predict();
            E2EModelRunner tile(build(), precision, true, 4);
            ASSERT_TRUE(tile.IsSingleCinnRegion());
            tile.Predict();
            EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), reference.OutputFloats(),
                                                     precision == ModelPrecision::kF16 ? 0.01f : 0.0001f, 0.001f));

            auto graph    = build();
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            size_t se_count = 0;
            for (auto & op : *imported.program->block()) {
                se_count += op.name() == "pd_op.se_module";
            }
            ASSERT_EQ(se_count, 1u);
            ::cinn::hlir::framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads = 4;
            const auto lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            std::map<std::string, int> semantics;
            for (const auto & function : lowered.module.functions()) {
                const auto match = [](const ::cinn::ir::Expr * expr) {
                    const auto * call = expr->As<::cinn::ir::Call>();
                    return call && call->name == "spe_unary_2d";
                };
                const auto calls = function->body_block.defined() ?
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, match) :
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body, match);
                for (const auto & expr : calls) {
                    const auto * call     = expr.As<::cinn::ir::Call>();
                    const auto   semantic = std::get<std::string>(call->attrs.at("spe.semantic"));
                    ++semantics[semantic];
                    ASSERT_EQ(call->read_args.size(), 9u);
                    if (semantic == "pd_op.swish") {
                        const auto * config = call->read_args[8].As<::cinn::ir::Call>();
                        ASSERT_NE(config, nullptr);
                        EXPECT_EQ(config->name, "spe_unary_config");
                        EXPECT_EQ(std::get<std::string>(config->attrs.at("spe.kind")), "swish");
                        EXPECT_EQ(std::get<int>(config->attrs.at("spe.precision_mode")), 0);
                    } else {
                        EXPECT_EQ(call->read_args[8].as_int64(), 0);
                    }
                }
            }
            std::map<std::string, int> expected;
            ++expected["pd_op." + kinds.first];
            ++expected["pd_op." + kinds.second];
            EXPECT_EQ(semantics, expected);
        }
    }
}

// The oversized window touches explicit padding. A global average must divide
// by real spatial elements, and max must not introduce zero for negative data.
TEST(TileCompilerE2EPoolCanonicalizationTest, FullCoverageUsesRealElementsForAverageAndNegativeMax) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (const std::string kind : { "AveragePool", "MaxPool" }) {
            SCOPED_TRACE(::testing::Message() << kind << " precision=" << int(precision));
            const auto            dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                              ::spacemit::core::SpineDType::kFloat32;
            SpineGraphTestBuilder builder("full_domain_pool");
            builder.AddInput("x", { 2, 3, 4, 5 }, dtype);
            builder.AddOutput("y", { 2, 1, 1, 5 }, dtype);
            auto & pool = builder.AddNode("pool", kind, { "x" }, { "y" });
            pool.AddAttribute("kernel_shape", std::vector<int64_t>{ 5, 7 });
            pool.AddAttribute("strides", std::vector<int64_t>{ 3, 4 });
            pool.AddAttribute("pads", std::vector<int64_t>{ 1, 2, 1, 1 });
            const auto         bytes = test_helpers::PatternBuffer(120, dtype, -4.f, -1.f);
            const auto         x     = test_helpers::BufferToFloat(bytes, dtype);
            std::vector<float> expected(10, kind == "AveragePool" ? 0.f : -std::numeric_limits<float>::infinity());
            for (size_t n = 0; n < 2; ++n) {
                for (size_t spatial = 0; spatial < 12; ++spatial) {
                    for (size_t c = 0; c < 5; ++c) {
                        auto &     out   = expected[n * 5 + c];
                        const auto value = x[(n * 12 + spatial) * 5 + c];
                        out              = kind == "AveragePool" ? out + value / 12.f : std::max(out, value);
                    }
                }
            }
            E2EModelRunner runner(builder.Build(), precision, true, 4, "",
                                  {
            },
                                  { { "x", bytes } });
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.Predict();
            EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(0), expected,
                                                     precision == ModelPrecision::kF16 ? 0.005f : 1e-6f, 0));
        }
    }
}

// Reordered and repeated slabs must retain the ONNX index-vector axis.
TEST(TileCompilerE2EGatherTest, ConstantVectorsPreserveOrderAndRank) {
    const ::spacemit::core::SpineDims shape{ 2, 3, 5 };
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        for (int64_t axis = 0; axis < 3; ++axis) {
            for (const auto & indices : {
                     std::vector<int64_t>{ -1, 0, -1 },
                     std::vector<int64_t>{ 1 }
            }) {
                SCOPED_TRACE(::testing::Message() << int(precision) << " axis=" << axis << " count=" << indices.size());
                SpineGraphTestBuilder builder("constant_vector_gather");
                builder.AddInput("x", shape, dtype);
                builder.AddInitializer("indices", { static_cast<int64_t>(indices.size()) },
                                       ::spacemit::core::SpineDType::kInt64);
                auto out  = shape;
                out[axis] = indices.size();
                builder.AddOutput("y", out, dtype);
                auto & gather = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
                gather.AddAttribute("axis", static_cast<int>(axis - 3));
                const auto bytes = test_helpers::PatternBuffer(30, dtype, -1.f, 2.f);
                const auto x     = test_helpers::BufferToFloat(bytes, dtype);
                int64_t    outer = 1, inner = 1;
                for (int64_t i = 0; i < axis; ++i) {
                    outer *= shape[i];
                }
                for (int64_t i = axis + 1; i < 3; ++i) {
                    inner *= shape[i];
                }
                std::vector<float> expected;
                for (int64_t row = 0; row < outer; ++row) {
                    for (auto index : indices) {
                        if (index < 0) {
                            index += shape[axis];
                        }
                        const auto start = x.begin() + (row * shape[axis] + index) * inner;
                        expected.insert(expected.end(), start, start + inner);
                    }
                }
                std::vector<uint8_t> index_bytes(indices.size() * sizeof(int64_t));
                std::memcpy(index_bytes.data(), indices.data(), index_bytes.size());
                E2EModelRunner runner(builder.Build(), precision, true, 4, "",
                                      {
                                          { "indices", index_bytes }
                },
                                      { { "x", bytes } });
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                runner.Predict();
                EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(0), expected, 0, 0));
            }
        }
    }
}

TEST(TileCompilerE2EGatherTest, InternalProducerKeepsRepeatedSections) {
    SpineGraphTestBuilder builder("internal_vector_gather");
    const auto            dtype = ::spacemit::core::SpineDType::kFloat16;
    builder.AddInput("x", { 3, 5 }, dtype);
    builder.AddTensor("source", { 3, 5 }, dtype);
    builder.AddNode("producer", "Relu", { "x" }, { "source" });
    builder.AddInitializer("indices", { 3 }, ::spacemit::core::SpineDType::kInt32);
    builder.AddOutput("y", { 3, 3 }, dtype);
    auto & gather = builder.AddNode("gather", "Gather", { "source", "indices" }, { "y" });
    gather.AddAttribute("axis", 1);
    builder.MarkOutput("source");
    const std::vector<int32_t> indices{ 4, 0, 4 };
    std::vector<uint8_t>       index_bytes(indices.size() * sizeof(int32_t));
    std::memcpy(index_bytes.data(), indices.data(), index_bytes.size());
    const auto bytes  = test_helpers::PatternBuffer(15, dtype, -1.f, 2.f);
    auto       source = test_helpers::BufferToFloat(bytes, dtype);
    for (auto & value : source) {
        value = std::max(value, 0.f);
    }
    std::vector<float> expected;
    for (size_t row = 0; row < 3; ++row) {
        for (auto index : indices) {
            expected.push_back(source[row * 5 + index]);
        }
    }
    E2EModelRunner runner(builder.Build(), ModelPrecision::kF16, true, 4, "",
                          {
                              { "indices", index_bytes }
    },
                          { { "x", bytes } });
    ASSERT_TRUE(runner.IsSingleCinnRegion());
    runner.Predict();
    EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(0), expected, 0, 0));
    EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(1), source, 0, 0));
}

TEST(TileCompilerE2EGatherTest, StridedSourceSupportsLogicalScalarAndNdIndicesAcrossWorkers) {
    for (bool scalar : { true, false }) {
        for (int workers : { 3, 4 }) {
            SCOPED_TRACE(::testing::Message() << "scalar=" << scalar << " workers=" << workers);
            SpineGraphTestBuilder builder("strided_nd_gather");
            const auto            dtype = ::spacemit::core::SpineDType::kFloat32;
            builder.AddInput("x", { 3, 4, 6 }, dtype);
            builder.AddTensor("slice", { 3, 4, 3 }, dtype);
            test_helpers::InitializerData constants;
            const auto                    constant = [&](const std::string & name, ::spacemit::core::SpineDims shape,
                                      std::vector<int64_t> values) {
                builder.AddInitializer(name, shape, ::spacemit::core::SpineDType::kInt64);
                auto & bytes = constants[name];
                bytes.resize(values.size() * sizeof(int64_t));
                std::memcpy(bytes.data(), values.data(), bytes.size());
            };
            constant("start", { 1 }, { 0 });
            constant("end", { 1 }, { 6 });
            constant("axes", { 1 }, { 2 });
            constant("steps", { 1 }, { 2 });
            builder.AddNode("strided", "Slice", { "x", "start", "end", "axes", "steps" }, { "slice" })
                .AddAttribute("steps", std::vector<int>{ 2 });
            constant("indices", scalar ? ::spacemit::core::SpineDims{} : ::spacemit::core::SpineDims{ 2, 2 },
                     scalar ? std::vector<int64_t>{ -1 } : std::vector<int64_t>{ -1, 0, 2, -1 });
            builder.AddOutput(
                "y", scalar ? ::spacemit::core::SpineDims{ 4, 3 } : ::spacemit::core::SpineDims{ 3, 2, 2, 3 }, dtype);
            builder.AddNode("gather", "Gather", { "slice", "indices" }, { "y" }).AddAttribute("axis", scalar ? 0 : 1);
            const auto         bytes  = test_helpers::PatternBuffer(72, dtype, -1.f, 2.f);
            const auto         values = test_helpers::BufferToFloat(bytes, dtype);
            std::vector<float> expected;
            for (int outer = scalar ? 2 : 0; outer < 3; ++outer) {
                for (int column : scalar ? std::vector<int>{ 0, 1, 2, 3 } : std::vector<int>{ 3, 0, 2, 3 }) {
                    for (int inner = 0; inner < 6; inner += 2) {
                        expected.push_back(values[(outer * 4 + column) * 6 + inner]);
                    }
                }
            }
            auto graph    = builder.Build();
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, constants);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            size_t gathers = 0, slices = 0, reshapes = 0;
            for (auto & op : *imported.program->block()) {
                gathers += op.name() == "pd_op.gather";
                slices += op.name() == "pd_op.slice";
                reshapes += op.name() == "pd_op.reshape";
            }
            EXPECT_EQ(gathers, scalar ? 0u : 1u);
            EXPECT_EQ(slices, scalar ? 2u : 1u);
            EXPECT_EQ(reshapes, scalar ? 1u : 0u);
            E2EModelRunner runner(std::move(graph), ModelPrecision::kF32, true, workers, "", constants,
                                  {
                                      { "x", bytes }
            });
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.Predict();
            EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 0, 0));
        }
    }
}

TEST(TileCompilerGatherCapabilityTest, RejectsUnsupportedIndexSchemasAndPayloads) {
    for (const std::string kind : { "runtime", "index_output_shape", "empty", "dtype", "output", "axis" }) {
        SCOPED_TRACE(kind);
        SpineGraphTestBuilder builder("invalid_gather");
        builder.AddInput("x", { 2, 3 }, ::spacemit::core::SpineDType::kFloat32);
        if (kind == "runtime") {
            builder.AddInput("indices", { 2 }, ::spacemit::core::SpineDType::kInt64);
        } else {
            builder.AddInitializer(
                "indices",
                kind == "index_output_shape" ? ::spacemit::core::SpineDims{ 1, 2 } :
                kind == "empty"              ? ::spacemit::core::SpineDims{ 0 } :
                                               ::spacemit::core::SpineDims{ 2 },
                kind == "dtype" ? ::spacemit::core::SpineDType::kFloat32 : ::spacemit::core::SpineDType::kInt64);
        }
        builder.AddOutput("y",
                          kind == "output" ? ::spacemit::core::SpineDims{ 3, 2 } : ::spacemit::core::SpineDims{ 2, 3 },
                          ::spacemit::core::SpineDType::kFloat32);
        auto & node = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
        node.AddAttribute("axis", kind == "axis" ? 2 : 0);
        EXPECT_FALSE(::spacemit::backend::TileCompilerBackend().Support(node));
    }
    {
        // Index storage can overflow even when the f32 output byte size fits.
        SpineGraphTestBuilder builder("gather_index_byte_overflow");
        const auto            count = std::numeric_limits<int64_t>::max() / sizeof(int64_t) + 1;
        builder.AddInput("x", { 1 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddInitializer("indices", { static_cast<int64_t>(count) }, ::spacemit::core::SpineDType::kInt64);
        builder.AddOutput("y", { static_cast<int64_t>(count) }, ::spacemit::core::SpineDType::kFloat32);
        auto & node = builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
        EXPECT_FALSE(::spacemit::backend::TileCompilerBackend().Support(node));
    }
    for (const auto & indices : {
             std::vector<int64_t>{},
             std::vector<int64_t>{ 1 },
             std::vector<int64_t>{ 0, 2 },
             std::vector<int64_t>{ -3, 0 }
    }) {
        SpineGraphTestBuilder builder("invalid_gather_payload");
        builder.AddInput("x", { 2, 3 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddInitializer("indices", { 2 }, ::spacemit::core::SpineDType::kInt64);
        builder.AddOutput("y", { 2, 3 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddNode("gather", "Gather", { "x", "indices" }, { "y" });
        auto                 graph = builder.Build();
        std::vector<uint8_t> bytes(indices.size() * sizeof(int64_t));
        if (!bytes.empty()) {
            std::memcpy(bytes.data(), indices.data(), bytes.size());
        }
        EXPECT_THROW(::cinn::tile_compiler::SpineGraphImporter::Import(*graph,
                                                                       {
                                                                           { "indices", bytes }
        }),
                     std::invalid_argument);
    }
}

// Non-square tails and distinct batches expose row-stride, pack lifetime and
// block-ordinal errors that a one-row classifier head cannot detect.
TEST(TileCompilerE2EMatmulTest, MultipleRowBlocksPreserveBatchesAndTails) {
    constexpr int64_t B = 2, M = 19, K = 13, N = 35;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        for (bool constant_rhs : { false, true }) {
            SCOPED_TRACE(::testing::Message()
                         << "precision=" << static_cast<int>(precision) << " constant=" << constant_rhs);
            SpineGraphTestBuilder builder("batched_matmul_tails");
            builder.AddInput("lhs", { B, M, K }, dtype);
            if (constant_rhs) {
                builder.AddInitializer("rhs", { K, N }, dtype);
            } else {
                builder.AddInput("rhs", { B, K, N }, dtype);
            }
            builder.AddOutput("out", { B, M, N }, dtype);
            builder.AddNode("mm", "MatMul", { "lhs", "rhs" }, { "out" });
            const auto         lhs_bytes = test_helpers::PatternBuffer(B * M * K, dtype);
            const auto         rhs_bytes = test_helpers::PatternBuffer((constant_rhs ? 1 : B) * K * N, dtype);
            const auto         lhs       = test_helpers::BufferToFloat(lhs_bytes, dtype);
            const auto         rhs       = test_helpers::BufferToFloat(rhs_bytes, dtype);
            std::vector<float> expected(B * M * N, 0.0f);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t m = 0; m < M; ++m) {
                    for (int64_t n = 0; n < N; ++n) {
                        for (int64_t k = 0; k < K; ++k) {
                            expected[(b * M + m) * N + n] +=
                                lhs[(b * M + m) * K + k] * rhs[((constant_rhs ? 0 : b) * K + k) * N + n];
                        }
                    }
                }
            }
            test_helpers::InitializerData initializers, inputs{
                { "lhs", lhs_bytes }
            };
            (constant_rhs ? initializers : inputs).emplace("rhs", rhs_bytes);
            E2EModelRunner tile(builder.Build(), precision, true, 4, "", initializers, inputs);
            ASSERT_TRUE(tile.IsSingleCinnRegion());
            tile.Predict();
            const double tolerance = precision == ModelPrecision::kF16 ? 5e-2 : 1e-4;
            ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, tolerance, tolerance));
        }
    }
}

// One output row forces a legal four-worker plan to split N. The RHS is
// larger than TCM as a whole, and the final column tile has a real tail.
TEST(TileCompilerE2ERuntimeMatmulTest, ColumnTilesPreserveRuntimeBiasAndTranspose) {
    constexpr int64_t M = 1, K = 513, N = 1003;
    for (bool ty : { false, true }) {
        for (bool with_bias : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "transB=" << ty << " bias=" << with_bias);
            SpineGraphTestBuilder builder("runtime_matmul_column_tail");
            const auto            dtype = ::spacemit::core::SpineDType::kFloat16;
            builder.AddInput("lhs", { M, K }, dtype);
            builder.AddInput("rhs", ty ? ::spacemit::core::SpineDims{ N, K } : ::spacemit::core::SpineDims{ K, N },
                             dtype);
            if (with_bias) {
                builder.AddInput("bias", { N }, dtype);
            }
            builder.AddOutput("out", { M, N }, dtype);
            auto & gemm = builder.AddNode(
                "mm", "Gemm",
                with_bias ? std::vector<std::string>{ "lhs", "rhs", "bias" } : std::vector<std::string>{ "lhs", "rhs" },
                { "out" });
            gemm.AddAttribute("transA", 0);
            gemm.AddAttribute("transB", static_cast<int>(ty));
            const auto         lhs_bytes  = test_helpers::PatternBuffer(M * K, dtype, -0.25f, 0.25f);
            const auto         rhs_bytes  = test_helpers::PatternBuffer(K * N, dtype, -0.25f, 0.25f);
            const auto         bias_bytes = test_helpers::PatternBuffer(N, dtype, -0.5f, 0.5f);
            const auto         lhs        = test_helpers::BufferToFloat(lhs_bytes, dtype);
            const auto         rhs        = test_helpers::BufferToFloat(rhs_bytes, dtype);
            const auto         bias       = test_helpers::BufferToFloat(bias_bytes, dtype);
            std::vector<float> expected(N);
            for (int64_t n = 0; n < N; ++n) {
                float sum = 0;
                for (int64_t k = 0; k < K; ++k) {
                    sum += lhs[k] * rhs[ty ? n * K + k : k * N + n];
                }
                expected[n] = sum + (with_bias ? bias[n] : 0.0f);
            }
            auto graph    = builder.Build();
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            ::cinn::hlir::framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads        = 4;
            const auto lowered        = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            size_t     split_matrices = 0;
            for (const auto & group : lowered.bufferization.groups()) {
                for (const auto * op : group.compute_ops) {
                    if (op->name() != "pd_op.matmul_mmt4d") {
                        continue;
                    }
                    const auto plan    = ::cinn::hlir::framework::ReadOperationTilePlan(*op);
                    const auto nominal = ::cinn::hlir::framework::BuildNominalTileShape(plan);
                    ASSERT_LT(nominal.back(), N) << "four workers must actually partition columns";
                    EXPECT_NE(N % nominal.back(), 0) << "the last nonzero N origin must exercise a tail";
                    ++split_matrices;
                }
            }
            ASSERT_EQ(split_matrices, 1U);
            test_helpers::InitializerData inputs{
                { "lhs", lhs_bytes },
                { "rhs", rhs_bytes }
            };
            if (with_bias) {
                inputs.emplace("bias", bias_bytes);
            }
            E2EModelRunner tile(std::move(graph), ModelPrecision::kF16, true, 4, "", {}, inputs);
            ASSERT_TRUE(tile.IsSingleCinnRegion());
            tile.Predict();
            EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, 1e-2, 1e-2));
        }
    }
}

// A column-partitioned K3 plan stages RHS blocks at nonzero N origins. The
// final worker and macro call must clamp tails while bias keeps global indexing.
TEST(TileCompilerE2EMatmulTest, StagedWeightsPreserveColumnTailAndBias) {
    constexpr int64_t     M = 129, K = 513, N = 1003;
    const auto            dtype = ::spacemit::core::SpineDType::kFloat16;
    SpineGraphTestBuilder builder("staged_matmul_column_tail");
    builder.AddInput("lhs", { M, K }, dtype);
    builder.AddInitializer("rhs", { K, N }, dtype);
    builder.AddInitializer("bias", { N }, dtype);
    builder.AddOutput("out", { M, N }, dtype);
    auto & gemm = builder.AddNode("mm", "Gemm", { "lhs", "rhs", "bias" }, { "out" });
    gemm.AddAttribute("alpha", 1.0f);
    gemm.AddAttribute("beta", 1.0f);
    gemm.AddAttribute("transA", 0);
    gemm.AddAttribute("transB", 0);
    const auto         x_bytes    = test_helpers::PatternBuffer(M * K, dtype, -0.25f, 0.25f);
    const auto         w_bytes    = test_helpers::PatternBuffer(K * N, dtype, -0.25f, 0.25f);
    const auto         bias_bytes = test_helpers::PatternBuffer(N, dtype, -0.5f, 0.5f);
    const auto         x          = test_helpers::BufferToFloat(x_bytes, dtype);
    const auto         w          = test_helpers::BufferToFloat(w_bytes, dtype);
    const auto         bias       = test_helpers::BufferToFloat(bias_bytes, dtype);
    std::vector<float> expected(M * N);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float sum = 0;
            for (int64_t k = 0; k < K; ++k) {
                sum += x[m * K + k] * w[k * N + n];
            }
            expected[m * N + n] = sum + bias[n];
        }
    }
    const test_helpers::ScopedDumpPrefix dump("staged_matmul_column_tail");
    E2EModelRunner                       tile(builder.Build(), ModelPrecision::kF16, true, 4, dump.Path(),
                                              {
                            { "rhs",  w_bytes    },
                            { "bias", bias_bytes }
    },
                                              { { "lhs", x_bytes } });
    ASSERT_TRUE(tile.IsSingleCinnRegion());
    tile.Predict();
    EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, 1e-2, 1e-2));
}

TEST(TileCompilerE2EMatmulTest, RowViewsPreserveBatchPitchAndResidualSemantics) {
    constexpr int64_t B = 2, M = 19, K = 13, N = 35;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype     = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kFloat32;
        const auto weights   = test_helpers::PatternBuffer(K * N, dtype, -0.25f, 0.25f);
        const auto rhs_bytes = test_helpers::PatternBuffer(B * K * N, dtype, -0.5f, 0.5f);
        const auto w         = test_helpers::BufferToFloat(weights, dtype);
        const auto rhs       = test_helpers::BufferToFloat(rhs_bytes, dtype);
        for (int threads : test_helpers::kE2EThreadCounts) {
            SCOPED_TRACE(::testing::Message() << "precision=" << int(precision) << " threads=" << threads);
            auto           x_bytes = test_helpers::PatternBuffer(B * 2 * M * K, dtype, -0.75f, 0.75f);
            E2EModelRunner tile(BuildConstantMatmulRowViews(precision), precision, true, threads, "",
                                {
                                    { "w", weights }
            },
                                { { "x", x_bytes }, { "rhs", rhs_bytes } });
            ASSERT_TRUE(tile.IsSingleCinnRegion());
            for (size_t generation = 0; generation < 2; ++generation) {
                x_bytes           = test_helpers::PatternBuffer(B * 2 * M * K, dtype, -0.75f, 0.75f, generation * 7);
                const auto x      = test_helpers::BufferToFloat(x_bytes, dtype);
                const auto narrow = [precision](float v) {
                    return precision == ModelPrecision::kF16 ? Ort::Float16_t(v).ToFloat() : v;
                };
                std::vector<float> matrix(B * M * N), sum(B * M * N);
                for (int64_t b = 0; b < B; ++b) {
                    for (int64_t m = 0; m < M; ++m) {
                        for (int64_t n = 0; n < N; ++n) {
                            float a = 0, c = 0;
                            for (int64_t k = 0; k < K; ++k) {
                                const auto v = x[(b * 2 * M + m) * K + k];
                                a += v * w[k * N + n];
                                c += v * rhs[(b * K + k) * N + n];
                            }
                            const auto i = (b * M + m) * N + n;
                            matrix[i]    = narrow(a);
                            sum[i]       = narrow(matrix[i] + narrow(c));
                        }
                    }
                }
                tile.RebindInputBuffer("x", x_bytes);
                tile.RebindOutputBuffers(generation == 0 ? 0xa5 : 0x5a);
                tile.Predict();
                const auto tolerance = precision == ModelPrecision::kF16 ? 5e-2 : 1e-4;
                EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(0), matrix, tolerance, tolerance));
                EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(1), sum, tolerance, tolerance));
            }
        }
    }
}

TEST(TileCompilerE2EMatmulTest, FrontendCanonicalViewsAndSplitBiasPreserveValues) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype   = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                 ::spacemit::core::SpineDType::kFloat32;
        const auto input   = test_helpers::PatternBuffer(15 * 7, dtype, -0.75f, 0.75f);
        const auto weights = test_helpers::PatternBuffer(7 * 9, dtype, -0.25f, 0.25f, 3);
        const auto x       = test_helpers::BufferToFloat(input, dtype);
        const auto w       = test_helpers::BufferToFloat(weights, dtype);
        test_helpers::InitializerData initializers{
            { "w", weights }
        };
        std::vector<std::vector<float>> expected(3);
        const auto                      narrow = [precision](float v) {
            return precision == ModelPrecision::kF16 ? Ort::Float16_t(v).ToFloat() : v;
        };
        int offset = 0;
        for (int part = 0; part < 3; ++part) {
            const int  width = part + 2;
            const auto bytes = test_helpers::PatternBuffer(width, dtype, -0.1f, 0.3f, part * 5);
            initializers["bias" + std::to_string(part)] = bytes;
            const auto bias                             = test_helpers::BufferToFloat(bytes, dtype);
            expected[part].resize(15 * width);
            for (int row = 0; row < 15; ++row) {
                for (int n = 0; n < width; ++n) {
                    float sum = 0;
                    for (int k = 0; k < 7; ++k) {
                        sum += x[row * 7 + k] * w[k * 9 + offset + n];
                    }
                    // The oracle retains the original MatMul-output rounding.
                    expected[part][row * width + n] = narrow(narrow(sum) + bias[n]);
                }
            }
            offset += width;
        }
        for (bool split_views : { false, true }) {
            for (int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE(::testing::Message() << "precision=" << int(precision) << " threads=" << threads);
                E2EModelRunner tile(BuildFrontendCanonicalLinear(precision, split_views), precision, true, threads, "",
                                    initializers,
                                    {
                                        { "x", input }
                });
                ASSERT_TRUE(tile.IsSingleCinnRegion());
                tile.Predict();
                for (size_t part = 0; part < expected.size(); ++part) {
                    const auto tolerance = precision == ModelPrecision::kF16 ? 1e-3 : 1e-5;
                    EXPECT_TRUE(
                        test_helpers::CompareOutputs(tile.OutputFloats(part), expected[part], tolerance, tolerance));
                }
            }
        }
    }
}

TEST(TileCompilerE2EMatmulTest, ConstantConcatPreparationCopiesStridedSectionsOnce) {
    // Nonzero concat axis requires row-strided copies into a wider output.
    // This exercises the generic init path beyond one-dimensional bias vectors.
    SpineGraphTestBuilder b("constant_concat_preparation");
    const auto            dtype = ::spacemit::core::SpineDType::kFloat32;
    b.AddInput("x", { 2, 5 }, dtype);
    b.AddInitializer("a", { 2, 3 }, dtype);
    b.AddInitializer("b", { 2, 2 }, dtype);
    b.AddTensor("prepared", { 2, 5 }, dtype);
    b.AddOutput("out", { 2, 5 }, dtype);
    b.AddNode("concat", "Concat", { "a", "b" }, { "prepared" }).AddAttribute("axis", -1);
    b.AddNode("add", "Add", { "x", "prepared" }, { "out" });
    const auto     a_bytes = test_helpers::PatternBuffer(6, dtype, -0.5f, 0.5f);
    const auto     b_bytes = test_helpers::PatternBuffer(4, dtype, 1.0f, 2.0f);
    const auto     a = test_helpers::BufferToFloat(a_bytes, dtype), c = test_helpers::BufferToFloat(b_bytes, dtype);
    auto           input = test_helpers::PatternBuffer(10, dtype, -0.25f, 0.75f);
    E2EModelRunner tile(b.Build(), ModelPrecision::kF32, true, 4, "",
                        {
                            { "a", a_bytes },
                            { "b", b_bytes }
    },
                        { { "x", input } });
    ASSERT_TRUE(tile.IsSingleCinnRegion());
    for (size_t generation = 0; generation < 2; ++generation) {
        input         = test_helpers::PatternBuffer(10, dtype, -0.25f, 0.75f, generation * 3);
        auto expected = test_helpers::BufferToFloat(input, dtype);
        for (size_t row = 0; row < 2; ++row) {
            for (size_t col = 0; col < 5; ++col) {
                expected[row * 5 + col] += col < 3 ? a[row * 3 + col] : c[row * 2 + col - 3];
            }
        }
        tile.RebindInputBuffer("x", input);
        tile.RebindOutputBuffers(generation == 0 ? 0xa5 : 0x5a);
        tile.Predict();
        EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, 1e-6, 1e-6));
    }
}

TEST(TileCompilerE2EViewTest, HeadPermutationPreservesContiguousFeatures) {
    SpineGraphTestBuilder builder("head_permute");
    builder.AddInput("x", { 7, 3, 5 }, ::spacemit::core::SpineDType::kFloat32);
    builder.AddOutput("out", { 3, 7, 5 }, ::spacemit::core::SpineDType::kFloat32);
    builder.AddNode("transpose", "Transpose", { "x" }, { "out" }).AddAttribute("perm", std::vector<int64_t>{ 1, 0, 2 });
    auto               input  = test_helpers::PatternBuffer(7 * 3 * 5, ::spacemit::core::SpineDType::kFloat32);
    const auto         values = test_helpers::BufferToFloat(input, ::spacemit::core::SpineDType::kFloat32);
    std::vector<float> expected(values.size());
    for (int h = 0; h < 3; ++h) {
        for (int s = 0; s < 7; ++s) {
            for (int c = 0; c < 5; ++c) {
                expected[(h * 7 + s) * 5 + c] = values[(s * 3 + h) * 5 + c];
            }
        }
    }
    E2EModelRunner tile(builder.Build(), ModelPrecision::kF32, true, 4, "",
                        {
    },
                        { { "x", input } });
    ASSERT_TRUE(tile.IsSingleCinnRegion());
    tile.Predict();
    EXPECT_EQ(tile.OutputFloats(), expected);
}

// One independent oracle covers the three declared external layouts. It
// materializes the original operation boundaries, including all four separate scales and the
// intermediate fp16 QK/probability tensors; no DefaultImpl attention code is used.
void CheckAttentionWholeOperator(bool packed, bool sequence_major, bool exporter_views = false) {
    constexpr int64_t S = 19, H = 3, D = 5;
    const int64_t     B = sequence_major ? 1 : 2;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype  = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                ::spacemit::core::SpineDType::kFloat32;
        const auto narrow = [&](float value) {
            return dtype == ::spacemit::core::SpineDType::kFloat16 ? Ort::Float16_t(value).ToFloat() : value;
        };
        const auto index = [&](int64_t b, int64_t h, int64_t s, int64_t d) {
            return packed ? ((b * S + s) * H + h) * D + d : ((b * H + h) * S + s) * D + d;
        };
        const auto                    payloads = BuildAttentionInitializerData(precision);
        test_helpers::InitializerData inputs;
        inputs["q"] = test_helpers::PatternBuffer(B * H * S * D, dtype, -1.1f, 1.3f, 1);
        inputs["k"] = test_helpers::PatternBuffer(B * H * S * D, dtype, -0.9f, 1.2f, 5);
        inputs["v"] = test_helpers::PatternBuffer(B * H * S * D, dtype, -0.8f, 0.7f, 11);
        auto q      = test_helpers::BufferToFloat(inputs.at("q"), dtype);
        auto k      = test_helpers::BufferToFloat(inputs.at("k"), dtype);
        auto v      = test_helpers::BufferToFloat(inputs.at("v"), dtype);
        for (auto & value : q) {
            value = narrow(value / 8.0f);
        }
        for (auto & value : k) {
            value = narrow(value * narrow(-0.75f));
        }
        for (auto & value : v) {
            value = narrow(value * narrow(1.25f));
        }
        std::vector<float> expected(B * H * S * D);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t row = 0; row < S; ++row) {
                    std::vector<float> scores(S), probabilities(S);
                    for (int64_t col = 0; col < S; ++col) {
                        float sum = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            sum += q[index(b, h, row, d)] * k[index(b, h, col, d)];
                        }
                        scores[col] = narrow(narrow(sum) * narrow(-0.5f));
                    }
                    const float maximum     = *std::max_element(scores.begin(), scores.end());
                    float       denominator = 0;
                    for (int64_t col = 0; col < S; ++col) {
                        probabilities[col] = std::exp(scores[col] - maximum);
                        denominator += probabilities[col];
                    }
                    for (auto & probability : probabilities) {
                        probability = narrow(probability / denominator);
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float sum = 0;
                        for (int64_t col = 0; col < S; ++col) {
                            sum += probabilities[col] * v[index(b, h, col, d)];
                        }
                        expected[index(b, h, row, d)] = narrow(sum);
                    }
                }
            }
        }
        for (int threads : { 1, 3 }) {
            SCOPED_TRACE(::testing::Message() << "precision=" << static_cast<int>(precision) << " threads=" << threads);
            if (threads == 1) {
                auto graph    = BuildAttentionBlock(precision, B, packed, sequence_major, true, exporter_views);
                auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, payloads);
                ::cinn::tile_compiler::RunPassesFrontendStructure(
                    imported.program.get(), imported.outputs, &imported.quantization_context, &imported.initializers);
                ::cinn::hlir::framework::TileCompilerOption option;
                option.target =
                    ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
                option.num_threads = threads;
                auto lowered       = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
                ::cinn::backends::SpineEmitCHostConfig config;
                config.region_id = 1;
                config.grid_size = threads;
                SpineArchInfoDef arch{ .value = 0 };
                SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(spert::backend_info().core_arch_id));
                config.arch                     = arch.value;
                config.input_tensor_count       = imported.inputs.size();
                config.initializer_tensor_count = imported.initializers.size();
                config.output_tensor_count      = imported.outputs.size();
                ::cinn::backends::CodeGenCSpine codegen(option.target);
                const auto                      unit =
                    codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
                const auto source = SpineEmitCText(unit);
                ASSERT_NE(source.find("mlir::speir::speoperator::AttentionPrepare(runtime, 0ll,"), std::string::npos);
                ASSERT_NE(source.find("mlir::speir::speoperator::AttentionForward(ctx, operator_ctx_0,"),
                          std::string::npos);
                EXPECT_EQ(source.find("spe_permute"), std::string::npos) << "head transforms belong inside attention";
                EXPECT_EQ(source.find("spe_mmt4d"), std::string::npos) << "GEMMs must be owned by the contrib operator";
            }
            E2EModelRunner runner(BuildAttentionBlock(precision, B, packed, sequence_major, true, exporter_views),
                                  precision, true, threads, "", payloads, inputs);
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.RebindOutputBuffers(0xa5);
            runner.Predict();
            // Account for the contiguous RVV NC Softmax contract:
            // its cubic exp approximation propagates through the PV product.
            const double tolerance = precision == ModelPrecision::kF16 ? 0.002 : 2e-4;
            ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, tolerance, tolerance));
            // Prepare and compiled launch must bind the current output allocation.
            const auto first = runner.OutputBytes();
            runner.RebindOutputBuffers(0x5a);
            runner.Predict();
            EXPECT_EQ(runner.OutputBytes(), first);
        }
    }
}

TEST(TileCompilerE2EAttentionTest, IndependentValueWidthFusedGraphsPreserveSharedValue) {
    constexpr int64_t B = 2, H = 2, S = 6, Dq = 5, Dv = 11, W = 2 * Dq + Dv;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (bool packed : { false, true }) {
            SCOPED_TRACE(::testing::Message() << "precision=" << int(precision) << " packed=" << packed);
            const auto dtype  = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                    ::spacemit::core::SpineDType::kFloat32;
            const auto narrow = [&](float x) {
                return precision == ModelPrecision::kF16 ? Ort::Float16_t(x).ToFloat() : x;
            };
            test_helpers::InitializerData inputs;
            inputs["qkv"]   = test_helpers::PatternBuffer(B * S * H * W, dtype, -0.9f, 1.1f, 7);
            const auto data = test_helpers::BufferToFloat(inputs.at("qkv"), dtype);
            const auto at   = [&](int64_t b, int64_t h, int64_t token, int64_t d, int64_t offset) {
                return data[((b * S + token) * H + h) * W + offset + d];
            };
            std::vector<float> expected(B * S * H * Dv);
            for (int64_t b = 0; b < B; ++b) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t row = 0; row < S; ++row) {
                        std::vector<float> probabilities(S);
                        for (int64_t col = 0; col < S; ++col) {
                            float dot = 0;
                            for (int64_t d = 0; d < Dq; ++d) {
                                dot += at(b, h, row, d, 0) * at(b, h, col, d, Dq);
                            }
                            probabilities[col] = narrow(narrow(dot) * 0.25f);
                        }
                        const float maximum     = *std::max_element(probabilities.begin(), probabilities.end());
                        float       denominator = 0;
                        for (auto & p : probabilities) {
                            p = std::exp(p - maximum);
                            denominator += p;
                        }
                        for (auto & p : probabilities) {
                            p = narrow(p / denominator);
                        }
                        for (int64_t d = 0; d < Dv; ++d) {
                            float sum = 0;
                            for (int64_t col = 0; col < S; ++col) {
                                sum += probabilities[col] * at(b, h, col, d, 2 * Dq);
                            }
                            expected[((b * S + row) * H + h) * Dv + d] = narrow(narrow(sum) + at(b, h, row, d, 2 * Dq));
                        }
                    }
                }
            }
            if (!packed) {
                auto graph    = BuildAttentionValueWidthBlock(precision, Dq, Dv, false, 2, 3);
                auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(
                    *graph, BuildAttentionValueWidthInitializerData(precision, Dq, Dv));
                ::cinn::tile_compiler::RunPassesFrontendStructure(
                    imported.program.get(), imported.outputs, &imported.quantization_context, &imported.initializers);
                ::cinn::hlir::framework::TileCompilerOption option;
                option.target =
                    ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
                option.num_threads = 3;
                auto lowered       = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
                ::cinn::backends::SpineEmitCHostConfig config;
                config.region_id = 1;
                config.grid_size = 3;
                SpineArchInfoDef arch{ .value = 0 };
                SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(spert::backend_info().core_arch_id));
                config.arch                     = arch.value;
                config.input_tensor_count       = imported.inputs.size();
                config.initializer_tensor_count = imported.initializers.size();
                config.output_tensor_count      = imported.outputs.size();
                ::cinn::backends::CodeGenCSpine codegen(option.target);
                const auto                      unit =
                    codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
                const auto source = SpineEmitCText(unit);
                EXPECT_NE(source.find("AttentionForward"), std::string::npos);
                EXPECT_EQ(source.find("spe_permute"), std::string::npos);
            }
            E2EModelRunner runner(BuildAttentionValueWidthBlock(precision, Dq, Dv, packed, 2, 3), precision, true, 3,
                                  "", BuildAttentionValueWidthInitializerData(precision, Dq, Dv), inputs);
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.Predict();
            const double tolerance = precision == ModelPrecision::kF16 ? 0.002 : 2e-4;
            EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, tolerance, tolerance));
        }
    }
}

TEST(TileCompilerE2EAttentionTest, QuantizedChannelMajorClosurePreservesEncodedValueBranches) {
    ASSERT_EQ(::setenv(test_helpers::kSpertStackBytesEnv, test_helpers::kTileCompilerTestStackBytes, 0), 0);
    constexpr int64_t             B = 2, H = 2, S = 6, Dq = 5, Dv = 11, W = 2 * Dq + Dv;
    const auto                    precision = ModelPrecision::kQdqInt8;
    const auto                    payloads  = BuildAttentionValueWidthInitializerData(precision, Dq, Dv);
    test_helpers::InitializerData inputs;
    inputs["qkv"] = test_helpers::PatternBuffer(B * S * H * W, ::spacemit::core::SpineDType::kFloat32, -9.0f, 11.0f, 7);
    const auto data   = test_helpers::BufferToFloat(inputs.at("qkv"), ::spacemit::core::SpineDType::kFloat32);
    const auto scalar = [&](const std::string & name) {
        float value;
        std::memcpy(&value, payloads.at(name).data(), sizeof(value));
        return value;
    };
    const auto zero = [&](const std::string & name) {
        int8_t value;
        std::memcpy(&value, payloads.at(name).data(), sizeof(value));
        return int(value);
    };
    const auto encode = [&](float value, const std::string & stage) {
        return float(
            test_helpers::ReferenceQuantizeNormalized(value / scalar(stage + "_q_scale"), zero(stage + "_q_zp")));
    };
    const auto decode = [&](float value, const std::string & stage) {
        return (value - zero(stage + "_dq_zp")) * scalar(stage + "_dq_scale");
    };
    const auto boundary = [&](float value, const std::string & stage) {
        return decode(encode(value, stage), stage);
    };
    const auto half = [](float value) {
        return Ort::Float16_t(value).ToFloat();
    };
    const auto source = [&](int64_t b, int64_t h, int64_t token, int64_t d, int64_t offset) {
        return boundary(boundary(data[((b * S + token) * H + h) * W + offset + d], "source"), "view");
    };
    std::vector<float> core_expected(B * S * H * Dv), position_values(B * S * H * Dv);
    // External stages are independent encodings, including saturation. Only
    // internal score/probability QDQ is omitted. The existing precision pass
    // converts the now-closed DQ/Attention/Q region to FP16.
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t row = 0; row < S; ++row) {
                std::vector<float> probabilities(S);
                for (int64_t col = 0; col < S; ++col) {
                    float sum = 0;
                    for (int64_t d = 0; d < Dq; ++d) {
                        const auto q = half(boundary(boundary(source(b, h, row, d, 0), "q"), "q_head"));
                        const auto k = half(boundary(source(b, h, col, d, Dq), "k"));
                        sum += q * k;
                    }
                    probabilities[col] = half(half(sum) * 0.25f);
                }
                const float maximum     = *std::max_element(probabilities.begin(), probabilities.end());
                float       denominator = 0;
                for (auto & probability : probabilities) {
                    probability = std::exp(probability - maximum);
                    denominator += probability;
                }
                for (auto & probability : probabilities) {
                    probability = half(probability / denominator);
                }
                for (int64_t d = 0; d < Dv; ++d) {
                    float sum = 0;
                    for (int64_t col = 0; col < S; ++col) {
                        const auto code = encode(source(b, h, col, d, 2 * Dq), "v");
                        sum += probabilities[col] * half(decode(code, "v"));
                    }
                    const auto code        = encode(source(b, h, row, d, 2 * Dq), "v");
                    const auto position    = boundary(decode(code, "v_pos"), "v_merge");
                    const auto index       = ((b * S + row) * H + h) * Dv + d;
                    core_expected[index]   = half(sum);
                    position_values[index] = position;
                }
            }
        }
    }
    auto graph    = BuildAttentionValueWidthBlock(precision, Dq, Dv, false, 2, 3);
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, payloads);
    ::cinn::tile_compiler::RunPassesFrontendStructure(imported.program.get(), imported.outputs,
                                                      &imported.quantization_context, &imported.initializers);
    size_t attention_count = 0;
    for (auto & op : *imported.program->block()) {
        if (op.name() != "pd_op.attention") {
            continue;
        }
        ++attention_count;
        EXPECT_EQ(::pir::ValueDims(op.result(0)), (std::vector<int64_t>{ B, S, H * Dv }));
        EXPECT_TRUE(::pir::ValueDtype(op.result(0)).isa<::pir::Float16Type>());
    }
    ASSERT_EQ(attention_count, 1U);
    ::cinn::hlir::framework::TileCompilerOption option;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    option.num_threads = 3;
    auto lowered       = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
    ::cinn::backends::SpineEmitCHostConfig config;
    config.region_id = 1;
    config.grid_size = 3;
    SpineArchInfoDef arch{ .value = 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(arch, SpineCoreArchID(spert::backend_info().core_arch_id));
    config.arch                     = arch.value;
    config.input_tensor_count       = imported.inputs.size();
    config.initializer_tensor_count = imported.initializers.size();
    config.output_tensor_count      = imported.outputs.size();
    ::cinn::backends::CodeGenCSpine codegen(option.target);
    const auto unit = codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
    const auto emitted = SpineEmitCText(unit);
    EXPECT_NE(emitted.find("AttentionForward"), std::string::npos);
    EXPECT_EQ(emitted.find("spe_permute"), std::string::npos);
    // Check native core arithmetic separately before quantization. The RVV
    // approximate Softmax may differ by one FP16 ULP within the established
    // tolerance; a later Q can amplify that into an entire integer code.
    // These packed inputs come only from the independent encoding reference,
    // never from the compiled graph being checked below.
    using ::spacemit::core::SpineDType;
    using ::spacemit::core::SpineMemref;
    std::array<std::array<int64_t, 3>, 4> shapes, strides;
    std::array<std::vector<_Float16>, 4>  core_data;
    std::array<SpineMemref, 3>            core_inputs;
    SpineMemref                           core_output;
    for (int operand = 0; operand < 4; ++operand) {
        const int64_t depth = operand < 2 ? Dq : Dv;
        shapes[operand]     = { B, S, H * depth };
        strides[operand]    = { S * H * depth * 2, H * depth * 2, 2 };
        core_data[operand].resize(B * S * H * depth);
        SpineMemref descriptor{ nullptr, shapes[operand].data(), strides[operand].data(), 3, SpineDType::kFloat16, 0 };
        if (operand < 3) {
            core_inputs[operand] = descriptor;
        } else {
            core_output = descriptor;
        }
        if (operand == 3) {
            continue;
        }
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t token = 0; token < S; ++token) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t d = 0; d < depth; ++d) {
                        const auto value   = source(b, h, token, d, operand * Dq);
                        const auto decoded = operand == 0 ? boundary(boundary(value, "q"), "q_head") :
                                             operand == 1 ? boundary(value, "k") :
                                                            boundary(value, "v");
                        core_data[operand][((b * S + token) * H + h) * depth + d] = _Float16(decoded);
                    }
                }
            }
        }
    }
    mlir::speir::SpineCompilerRuntimeContext runtime{};
    runtime.abi_version = mlir::speir::kSpineCompilerRuntimeABIVersion;
    runtime.struct_size = sizeof(runtime);
    runtime.alloc_fn    = [](int64_t, int64_t bytes, int64_t) noexcept {
        return std::malloc(bytes);
    };
    runtime.free_fn = [](int64_t, void * pointer, int64_t) noexcept {
        std::free(pointer);
    };
    void * slot                        = nullptr;
    runtime.contrib_operator_ctx       = &slot;
    runtime.contrib_operator_ctx_count = 1;
    const auto prepare = mlir::speir::speoperator::AttentionPrepare(&runtime, 0, core_inputs.data(), 3, &core_output, 1,
                                                                    "q_num_heads=2;kv_num_heads=2;qk_scale=0.25");
    std::unique_ptr<void, decltype(&std::free)> context(slot, &std::free);
    ASSERT_EQ(prepare, 0);
    for (int operand = 0; operand < 3; ++operand) {
        core_inputs[operand].base = core_data[operand].data();
    }
    core_output.base = core_data[3].data();
    for (int threads : { 1, 3 }) {
        // Release the native core grant before the graph executor creates its
        // own stream on the same backend.
        {
            spert::Stream stream{ 0 };
            ASSERT_TRUE(stream.valid());
            auto future = stream.launch(spert::Grid{ uint32_t(threads) }, [&](spert::Context * ctx) {
                mlir::speir::speoperator::AttentionForward(ctx, context.get(), core_inputs.data(), 3, &core_output, 1);
            });
            ASSERT_TRUE(future.valid());
            ASSERT_EQ(future.sync(), spert::Status::Ok);
        }
        const std::vector<float> native_core(core_data[3].begin(), core_data[3].end());
        ASSERT_TRUE(test_helpers::CompareOutputs(native_core, core_expected, 0.002, 0.002));
        std::vector<float> expected(native_core.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = boundary(boundary(native_core[i], "pv"), "pv_merge") + position_values[i];
        }
        E2EModelRunner runner(BuildAttentionValueWidthBlock(precision, Dq, Dv, false, 2, 3), precision, true, threads,
                              "", payloads, inputs);
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.Predict();
        EXPECT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 0.002, 0.002));
    }
}

template <typename T> void CheckAttentionValueWidthRuntime(int mask_count = 0, bool no_scratch = false) {
    constexpr int64_t B = 2, H = 2, S = 7;
    using ::spacemit::core::SpineDType;
    using ::spacemit::core::SpineMemref;
    const auto narrow = [](float x) {
        return float(T(x));
    };
    spert::Stream stream{ 0 };
    ASSERT_TRUE(stream.valid());
    for (bool packed : { false, true }) {
        if (mask_count && packed) {
            continue;
        }
        for (auto widths : {
                 std::pair<int64_t, int64_t>{ 5,  11 },
                  { 13, 3  }
        }) {
            for (bool strided : { false, true }) {
                SCOPED_TRACE(::testing::Message() << "packed=" << packed << " Dq=" << widths.first
                                                  << " Dv=" << widths.second << " strided=" << strided);
                const int64_t                       Dq = widths.first, Dv = widths.second, step = strided ? 2 : 1;
                std::array<std::vector<int64_t>, 4> shapes, strides;
                std::array<std::vector<T>, 4>       data;
                std::vector<SpineMemref>            inputs(3 + mask_count);
                SpineMemref                         output;
                const auto index = [&](int operand, int64_t b, int64_t h, int64_t s, int64_t d) {
                    const int64_t depth = operand < 2 ? Dq : Dv;
                    return (packed ? ((b * S + s) * H + h) * depth + d : ((b * H + h) * S + s) * depth + d) * step;
                };
                for (int operand = 0; operand < 4; ++operand) {
                    const int64_t depth = operand < 2 ? Dq : Dv;
                    shapes[operand] =
                        packed ? std::vector<int64_t>{ B, S, H * depth } : std::vector<int64_t>{ B, H, S, depth };
                    strides[operand].resize(shapes[operand].size());
                    int64_t stride = step * sizeof(T);
                    for (int axis = int(shapes[operand].size()) - 1; axis >= 0; --axis) {
                        strides[operand][axis] = stride;
                        stride *= shapes[operand][axis];
                    }
                    data[operand].assign(B * H * S * depth * step + 8, T(123));
                    if (operand < 3) {
                        for (int64_t b = 0; b < B; ++b) {
                            for (int64_t h = 0; h < H; ++h) {
                                for (int64_t token = 0; token < S; ++token) {
                                    for (int64_t d = 0; d < depth; ++d) {
                                        data[operand][index(operand, b, h, token, d)] =
                                            T(0.6f *
                                              std::sin(float(1 + b * 97 + h * 31 + token * 13 + d * 7 + operand * 43)));
                                    }
                                }
                            }
                        }
                    }
                    SpineMemref descriptor{ nullptr,
                                            shapes[operand].data(),
                                            strides[operand].data(),
                                            int64_t(shapes[operand].size()),
                                            sizeof(T) == 2 ? SpineDType::kFloat16 : SpineDType::kFloat32,
                                            0 };
                    if (operand < 3) {
                        inputs[operand] = descriptor;
                    } else {
                        output = descriptor;
                    }
                }
                std::array<std::vector<int64_t>, 2> mask_shapes, mask_strides;
                std::array<std::vector<T>, 2>       mask_data;
                const auto mask_index = [&](int mask, int64_t b, int64_t h, int64_t q, int64_t k) {
                    const int64_t row = mask == 0 ? q : ((b * H + h) * S + q);
                    return (row * S + (strided ? S - 1 - k : k)) * step;
                };
                for (int m = 0; m < mask_count; ++m) {
                    mask_shapes[m] = m == 0 ? std::vector<int64_t>{ S, S } : std::vector<int64_t>{ B, H, S, S };
                    mask_strides[m] =
                        m == 0 ? std::vector<int64_t>{ S * step * int64_t(sizeof(T)), step * int64_t(sizeof(T)) } :
                                 std::vector<int64_t>{ H * S * S * step * int64_t(sizeof(T)),
                                                       S * S * step * int64_t(sizeof(T)), S * step * int64_t(sizeof(T)),
                                                       step * int64_t(sizeof(T)) };
                    if (strided) {
                        mask_strides[m].back() *= -1;
                    }
                    mask_data[m].assign((m == 0 ? S * S : B * H * S * S) * step, T(777));
                    for (int64_t b = 0; b < (m == 0 ? 1 : B); ++b) {
                        for (int64_t h = 0; h < (m == 0 ? 1 : H); ++h) {
                            for (int64_t q = 0; q < S; ++q) {
                                for (int64_t k = 0; k < S; ++k) {
                                    // Large cancelling masks expose merging two rounded FP16 Adds.
                                    const float value                       = mask_count == 2 ?
                                                                                  (m == 0 ? 2048.f : -2048.f + float((b + h + q + k) % 2)) :
                                                                                  0.2f * float(q - 2 * k);
                                    mask_data[m][mask_index(m, b, h, q, k)] = T(value);
                                }
                            }
                        }
                    }
                    inputs[3 + m] = { nullptr,
                                      mask_shapes[m].data(),
                                      mask_strides[m].data(),
                                      int64_t(mask_shapes[m].size()),
                                      inputs[0].dtype,
                                      0 };
                }
                const auto original_masks = mask_data;
                const auto prepare        = mask_count == 2 ? mlir::speir::speoperator::SwinAttentionPrepare :
                                                              mlir::speir::speoperator::AttentionPrepare;
                const auto forward        = mask_count == 2 ? mlir::speir::speoperator::SwinAttentionForward :
                                                              mlir::speir::speoperator::AttentionForward;
                mlir::speir::SpineCompilerRuntimeContext runtime{};
                runtime.abi_version = mlir::speir::kSpineCompilerRuntimeABIVersion;
                runtime.struct_size = sizeof(runtime);
                runtime.alloc_fn    = [](int64_t, int64_t bytes, int64_t) noexcept {
                    return std::malloc(bytes);
                };
                runtime.free_fn = [](int64_t, void * pointer, int64_t) noexcept {
                    std::free(pointer);
                };
                void * slot                        = nullptr;
                runtime.contrib_operator_ctx       = &slot;
                runtime.contrib_operator_ctx_count = 1;
                const char * attrs =
                    packed ? (strided ?
                                  "kv_num_heads=2;q_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25" :
                                  "q_num_heads=2;kv_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25") :
                             "q_num_heads=2;q_scale=0.75;k_scale=1.25;v_scale=-0.5;qk_scale=0.25";
                for (const char * invalid :
                     { "q_num_heads=2;kv_num_heads=1", "q_num_heads=2;kv_num_heads=2;kv_num_heads=2",
                       "q_num_heads=2;kv_num_heads=0", "q_num_heads=2;kv_num_heads=-1", "kv_num_heads=2" }) {
                    EXPECT_NE(prepare(&runtime, 0, inputs.data(), inputs.size(), &output, 1, invalid), 0);
                }
                const auto status = prepare(&runtime, 0, inputs.data(), inputs.size(), &output, 1, attrs);
                std::unique_ptr<void, decltype(&std::free)> context(slot, &std::free);
                ASSERT_EQ(status, 0);
                const auto valid_shape = output.shape;
                output.shape           = shapes[0].data();
                EXPECT_NE(prepare(&runtime, 0, inputs.data(), inputs.size(), &output, 1, attrs), 0)
                    << "output width must follow V, not Q";
                output.shape = valid_shape;
                for (int i = 0; i < 3; ++i) {
                    inputs[i].base = data[i].data();
                }
                for (int m = 0; m < mask_count; ++m) {
                    inputs[3 + m].base = mask_data[m].data() + (strided ? (S - 1) * step : 0);
                }
                output.base = data[3].data();
                std::vector<float> expected(B * H * S * Dv);
                for (int64_t b = 0; b < B; ++b) {
                    for (int64_t h = 0; h < H; ++h) {
                        for (int64_t row = 0; row < S; ++row) {
                            std::vector<float> probabilities(S);
                            for (int64_t col = 0; col < S; ++col) {
                                float dot = 0;
                                for (int64_t d = 0; d < Dq; ++d) {
                                    dot += narrow(float(data[0][index(0, b, h, row, d)]) * 0.75f) *
                                           narrow(float(data[1][index(1, b, h, col, d)]) * 1.25f);
                                }
                                probabilities[col] = narrow(narrow(dot) * 0.25f);
                                for (int m = 0; m < mask_count; ++m) {
                                    probabilities[col] =
                                        narrow(probabilities[col] + float(mask_data[m][mask_index(m, b, h, row, col)]));
                                }
                            }
                            const float maximum     = *std::max_element(probabilities.begin(), probabilities.end());
                            float       denominator = 0;
                            for (auto & p : probabilities) {
                                p = std::exp(p - maximum);
                                denominator += p;
                            }
                            for (auto & p : probabilities) {
                                p = narrow(p / denominator);
                            }
                            for (int64_t d = 0; d < Dv; ++d) {
                                float sum = 0;
                                for (int64_t col = 0; col < S; ++col) {
                                    sum += probabilities[col] * narrow(float(data[2][index(2, b, h, col, d)]) * -0.5f);
                                }
                                expected[index(3, b, h, row, d) / step] = narrow(sum);
                            }
                        }
                    }
                }
                for (int threads : { 1, 3, 4 }) {
                    std::fill(data[3].begin(), data[3].end(), T(123));
                    if (no_scratch) {
                        // Context is the runtime's opaque view of its actual Tile
                        // (spert.hpp Context::tile). No worker TLS exists here.
                        for (int id = 0; id < threads; ++id) {
                            spert::detail::Tile tile{};
                            tile.pid[0]   = id;
                            tile.gdim[0]  = threads;
                            auto * worker = reinterpret_cast<spert::Context *>(&tile);
                            ASSERT_EQ(worker->shared_buffer().data, nullptr);
                            ASSERT_EQ(worker->shared_buffer().size, 0u);
                            forward(worker, context.get(), inputs.data(), inputs.size(), &output, 1);
                        }
                    } else {
                        auto future = stream.launch(spert::Grid{ uint32_t(threads) }, [&](spert::Context * ctx) {
                            forward(ctx, context.get(), inputs.data(), inputs.size(), &output, 1);
                        });
                        ASSERT_TRUE(future.valid());
                        ASSERT_EQ(future.sync(), spert::Status::Ok);
                    }
                    for (size_t i = 0; i < expected.size(); ++i) {
                        EXPECT_NEAR(float(data[3][i * step]), expected[i], sizeof(T) == 2 ? 0.002 : 2e-4);
                    }
                    EXPECT_EQ(mask_data, original_masks);
                    if (strided) {
                        for (size_t i = 1; i < data[3].size(); i += 2) {
                            EXPECT_EQ(float(data[3][i]), 123.0f);
                        }
                    }
                    for (size_t i = expected.size() * step; i < data[3].size(); ++i) {
                        EXPECT_EQ(float(data[3][i]), 123.0f);
                    }
                }
            }
        }
    }
}

// A fourth descriptor is an observable score operand, not optional metadata.
TEST(TileCompilerE2ESwinAttentionTest, MaskedPreparePreservesActualDescriptorArity) {
    using ::spacemit::core::SpineDType;
    using ::spacemit::core::SpineMemref;
    const int64_t              shape[]{ 1, 1, 2, 1 }, strides[]{ 8, 8, 4, 4 };
    const int64_t              mask_shape[]{ 2, 2 }, mask_strides[]{ 8, 4 };
    std::array<SpineMemref, 4> inputs;
    for (int i = 0; i < 3; ++i) {
        inputs[i] = { nullptr, shape, strides, 4, SpineDType::kFloat32, 0 };
    }
    inputs[3] = { nullptr, mask_shape, mask_strides, 2, SpineDType::kFloat32, 0 };
    SpineMemref                              output{ nullptr, shape, strides, 4, SpineDType::kFloat32, 0 };
    mlir::speir::SpineCompilerRuntimeContext runtime{};
    runtime.abi_version = mlir::speir::kSpineCompilerRuntimeABIVersion;
    runtime.struct_size = sizeof(runtime);
    runtime.alloc_fn    = [](int64_t, int64_t bytes, int64_t) noexcept {
        return std::malloc(bytes);
    };
    runtime.free_fn = [](int64_t, void * pointer, int64_t) noexcept {
        std::free(pointer);
    };
    void * slot                        = nullptr;
    runtime.contrib_operator_ctx       = &slot;
    runtime.contrib_operator_ctx_count = 1;
    const int status = mlir::speir::speoperator::AttentionPrepare(&runtime, 0, inputs.data(), inputs.size(), &output, 1,
                                                                  "q_num_heads=1");
    std::unique_ptr<void, decltype(&std::free)> context(slot, &std::free);
    ASSERT_EQ(status, 0) << "the mask must be admitted and retained by Prepare";
    float q[]{ 0, 0 }, k[]{ 0, 0 }, v[]{ 1, 3 }, mask[]{ 0, std::log(3.f), std::log(3.f), 0 };
    float result[]{ -123, -123, 999 };
    inputs[0].base = q;
    inputs[1].base = k;
    inputs[2].base = v;
    inputs[3].base = mask;
    output.base    = result;
    spert::Stream stream{ 0 };
    ASSERT_TRUE(stream.valid());
    for (int workers : { 1, 3, 4 }) {
        auto future = stream.launch(spert::Grid{ uint32_t(workers) }, [&](spert::Context * worker) {
            mlir::speir::speoperator::AttentionForward(worker, context.get(), inputs.data(), inputs.size(), &output, 1);
        });
        ASSERT_TRUE(future.valid());
        ASSERT_EQ(future.sync(), spert::Status::Ok);
        EXPECT_NEAR(result[0], 2.5f, 2e-4);
        EXPECT_NEAR(result[1], 1.5f, 2e-4);
        EXPECT_EQ(result[2], 999);
    }
}

TEST(TileCompilerE2ESwinAttentionTest, MaskMetadataValidationKeepsScalarAndPreparedViewContracts) {
    using ::spacemit::core::SpineDType;
    using ::spacemit::core::SpineMemref;
    const int64_t              shape[]{ 1, 1, 2, 1 }, strides[]{ 8, 8, 4, 4 };
    int64_t                    mask_shape[]{ 1, 2, 2 }, mask_strides[]{ 16, 8, 4 };
    std::array<SpineMemref, 4> inputs;
    for (int i = 0; i < 3; ++i) {
        inputs[i] = { nullptr, shape, strides, 4, SpineDType::kFloat32, 0 };
    }
    inputs[3] = { nullptr, mask_shape, mask_strides, 3, SpineDType::kFloat32, 0 };
    SpineMemref                              output{ nullptr, shape, strides, 4, SpineDType::kFloat32, 0 };
    mlir::speir::SpineCompilerRuntimeContext runtime{};
    runtime.abi_version = mlir::speir::kSpineCompilerRuntimeABIVersion;
    runtime.struct_size = sizeof(runtime);
    runtime.alloc_fn    = [](int64_t, int64_t bytes, int64_t) noexcept {
        return std::malloc(bytes);
    };
    runtime.free_fn = [](int64_t, void * pointer, int64_t) noexcept {
        std::free(pointer);
    };
    void * slot                        = nullptr;
    runtime.contrib_operator_ctx       = &slot;
    runtime.contrib_operator_ctx_count = 1;
    const auto prepare                 = [&] {
        return mlir::speir::speoperator::AttentionPrepare(&runtime, 0, inputs.data(), 4, &output, 1, "q_num_heads=1");
    };
    for (const std::string kind : { "dtype", "broadcast", "overflow", "rank", "reserved" }) {
        SCOPED_TRACE(kind);
        const auto saved = inputs[3];
        if (kind == "dtype") {
            inputs[3].dtype = SpineDType::kFloat16;
        }
        if (kind == "broadcast") {
            mask_shape[0] = 2;
        }
        if (kind == "overflow") {
            mask_strides[2] = std::numeric_limits<int64_t>::min();
        }
        if (kind == "rank") {
            inputs[3].rank = 5;
        }
        if (kind == "reserved") {
            inputs[3].reserved = 1;
        }
        EXPECT_NE(prepare(), 0);
        EXPECT_EQ(slot, nullptr);
        inputs[3]       = saved;
        mask_shape[0]   = 1;
        mask_strides[2] = 4;
    }
    ASSERT_EQ(prepare(), 0);
    std::unique_ptr<void, decltype(&std::free)> owner(slot, &std::free);
    float q[]{ 0, 0 }, k[]{ 0, 0 }, v[]{ 1, 3 }, mask[]{ 0, 1, 1, 0 }, result[2]{};
    inputs[0].base = q;
    inputs[1].base = k;
    inputs[2].base = v;
    inputs[3].base = mask;
    output.base    = result;
    spert::detail::Tile tile{};
    auto *              worker = reinterpret_cast<spert::Context *>(&tile);
    mask_strides[2]            = 0;  // Still a valid broadcast view, but not the prepared view.
    EXPECT_DEATH(mlir::speir::speoperator::AttentionForward(worker, owner.get(), inputs.data(), 4, &output, 1),
                 "live mask metadata differs");
    mask_strides[2] = 4;
    for (auto & input : inputs) {
        input.base = nullptr;
    }
    output.base = nullptr;
    inputs[3]   = { nullptr, nullptr, nullptr, 0, SpineDType::kFloat32, 0 };
    ASSERT_EQ(prepare(), 0) << "scalar mask metadata may have null shape/stride pointers";
    float scalar_mask = 2;
    inputs[0].base    = q;
    inputs[1].base    = k;
    inputs[2].base    = v;
    inputs[3].base    = &scalar_mask;
    output.base       = result;
    ASSERT_EQ(worker->shared_buffer().data, nullptr);
    mlir::speir::speoperator::AttentionForward(worker, owner.get(), inputs.data(), 4, &output, 1);
    EXPECT_FLOAT_EQ(result[0], 2);
    EXPECT_FLOAT_EQ(result[1], 2);
}

TEST(TileCompilerE2ESwinAttentionTest, OrderedMasksPreserveScaleRoundingAndStridedBroadcastAcrossWorkers) {
    for (int masks : { 1, 2 }) {
        CheckAttentionValueWidthRuntime<float>(masks);
        CheckAttentionValueWidthRuntime<_Float16>(masks);
    }
}

TEST(TileCompilerE2ESwinAttentionTest, CompiledMaskedCallsRetainEveryScoreOperand) {
    for (bool twice : { false, true }) {
        const auto dtype = ::spacemit::core::SpineDType::kFloat16;
        const auto build = [&] {
            SpineGraphTestBuilder b("masked_attention_compiled");
            b.AddInput("q", { 2, 2, 3, 4 }, dtype);
            b.AddInput("k", { 2, 2, 3, 4 }, dtype);
            b.AddInput("v", { 2, 2, 3, 5 }, dtype);
            b.AddInitializer("mask", { 3, 3 }, dtype);
            if (twice) {
                b.AddInitializer("shift", { 2, 1, 3, 3 }, dtype);
            }
            b.AddTensor("kt", { 2, 2, 4, 3 }, dtype);
            b.AddNode("kt", "Transpose", { "k" }, { "kt" }).AddAttribute("perm", std::vector<int>{ 0, 1, 3, 2 });
            b.AddTensor("scores", { 2, 2, 3, 3 }, dtype);
            b.AddNode("qk", "MatMul", { "q", "kt" }, { "scores" });
            b.AddTensor("biased", { 2, 2, 3, 3 }, dtype);
            b.AddNode("bias", "Add", { "scores", "mask" }, { "biased" });
            std::string score = "biased";
            if (twice) {
                b.AddTensor("shifted", { 2, 2, 3, 3 }, dtype);
                b.AddNode("shift", "Add", { "biased", "shift" }, { "shifted" });
                score = "shifted";
            }
            b.AddTensor("probabilities", { 2, 2, 3, 3 }, dtype);
            b.AddNode("softmax", "Softmax", { score }, { "probabilities" }).AddAttribute("axis", -1);
            b.AddOutput("out", { 2, 2, 3, 5 }, dtype);
            b.AddNode("pv", "MatMul", { "probabilities", "v" }, { "out" });
            return b.Build();
        };
        test_helpers::InitializerData constants{
            { "mask", test_helpers::PatternBuffer(9, dtype, -0.5f, 0.75f, 3) }
        };
        if (twice) {
            constants["shift"] = test_helpers::PatternBuffer(18, dtype, -2.f, 0.25f, 5);
        }
        test_helpers::InitializerData inputs{
            { "q", test_helpers::PatternBuffer(48, dtype, -0.5f,  0.5f,  2)  },
            { "k", test_helpers::PatternBuffer(48, dtype, -0.25f, 0.75f, 7)  },
            { "v", test_helpers::PatternBuffer(60, dtype, -1.f,   1.f,   11) }
        };
        std::vector<float> expected;
        {
            E2EModelRunner reference(build(), ModelPrecision::kF16, false, 1, "", constants, inputs);
            reference.Predict();
            expected = reference.OutputFloats();
        }
        E2EModelRunner compiled(build(), ModelPrecision::kF16, true, 4, "", constants, inputs);
        ASSERT_TRUE(compiled.IsSingleCinnRegion());
        compiled.Predict();
        EXPECT_TRUE(test_helpers::CompareOutputs(compiled.OutputFloats(), expected, 0.003, 0.003));
    }
}

TEST(TileCompilerE2ESwinAttentionTest, AllocationFreeReferenceRetainsOrderedMasks) {
    CheckAttentionValueWidthRuntime<_Float16>(2, true);
    CheckAttentionValueWidthRuntime<float>(1, true);
}

TEST(TileCompilerE2EAttentionTest, IndependentValueWidthRuntimePreservesPackedAndFallbackAddressing) {
    CheckAttentionValueWidthRuntime<float>();
    CheckAttentionValueWidthRuntime<_Float16>();
}

TEST(TileCompilerE2EAttentionTest, TransposedOutputKeepsBatchesSharedValueAndQuantizedBoundaries) {
    constexpr int64_t B = 2, S = 7, H = 2, D = 3;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        SCOPED_TRACE(int(precision));
        const bool quantized = precision == ModelPrecision::kQdqInt8;
        const auto dtype     = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kFloat32;
        const auto narrow    = [&](float x) {
            return precision == ModelPrecision::kF16 ? Ort::Float16_t(x).ToFloat() : x;
        };
        const auto decode = [&](float x) {
            return quantized ? (std::clamp(std::nearbyint(x / 0.0625f) + 2.0f, -128.0f, 127.0f) - 2.0f) * 0.0625f : x;
        };
        test_helpers::InitializerData inputs;
        inputs["qkv"]    = test_helpers::PatternBuffer(B * S * H * 3 * D, dtype, -0.9f, 1.1f, 7);
        const auto data  = test_helpers::BufferToFloat(inputs.at("qkv"), dtype);
        const auto value = [&](int64_t b, int64_t h, int64_t s, int64_t d, int64_t slot) {
            return decode(data[((b * S + s) * H + h) * 3 * D + slot * D + d]);
        };
        std::vector<float> expected(B * S * H * D);
        // Independent reference follows the documented floating core policy:
        // preserve external QDQ, omit score/probability pairs, scale after QK.
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t row = 0; row < S; ++row) {
                    std::vector<float> probabilities(S);
                    for (int64_t col = 0; col < S; ++col) {
                        float sum = 0;
                        for (int64_t d = 0; d < D; ++d) {
                            sum += value(b, h, row, d, 0) * value(b, h, col, d, 1);
                        }
                        probabilities[col] = narrow(narrow(sum) * 0.25f);
                    }
                    const float maximum     = *std::max_element(probabilities.begin(), probabilities.end());
                    float       denominator = 0;
                    for (auto & p : probabilities) {
                        p = std::exp(p - maximum);
                        denominator += p;
                    }
                    for (auto & p : probabilities) {
                        p = narrow(p / denominator);
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float sum = 0;
                        for (int64_t col = 0; col < S; ++col) {
                            sum += probabilities[col] * value(b, h, col, d, 2);
                        }
                        expected[((b * S + row) * H + h) * D + d] =
                            narrow(decode(narrow(sum)) + value(b, h, row, d, 2));
                    }
                }
            }
        }
        for (int threads : { 1, 3 }) {
            E2EModelRunner runner(BuildTransposedAttentionBlock(precision), precision, true, threads, "",
                                  BuildTransposedAttentionInitializerData(precision), inputs);
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.Predict();
            const double tolerance = precision == ModelPrecision::kF16 ? 0.002 : 2e-4;
            ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, tolerance, tolerance));
        }
    }
}

TEST(TileCompilerE2EAttentionTest, PackedHeadsPreserveDistinctBatches) {
    CheckAttentionWholeOperator(true, false);
}

TEST(TileCompilerE2EAttentionTest, FlattenedExporterKeepsBatchesAndScaleRounding) {
    CheckAttentionWholeOperator(true, false, true);
}

TEST(TileCompilerE2EAttentionTest, SingletonSequenceMajorExportAbsorbsTransposes) {
    CheckAttentionWholeOperator(true, true);
}

TEST(TileCompilerE2EAttentionTest, FourDimensionalHeadsPreserveDistinctBatches) {
    CheckAttentionWholeOperator(false, false);
}

struct ModelCase {
    std::string    name;
    ModelBuilder   build;
    ModelPrecision precision;
};

// A capture-less lambda converts to ModelBuilder, but function-pointer equality
// no longer distinguishes the view case. This wrapper keeps the "has no QDQ
// variant" classification readable at the call site.
std::unique_ptr<::spacemit::framework::SpineGraph> BuildSingleAxisTranspose(ModelPrecision precision) {
    return BuildViewBlock(precision, ViewCase::kSingleAxisTranspose);
}

bool IsSingleAxisTranspose(ModelBuilder build) {
    return build == BuildSingleAxisTranspose;
}

std::vector<ModelCase> TypicalModels() {
    const std::vector<std::pair<std::string, ModelBuilder>> blocks = {
        { "ResNetHead",        BuildResNetHead          },
        { "ResNetBlock",       BuildResNetBlock         },
        { "ResNetMidS2",       BuildResNetMidS2         },
        { "ResNetTail",        BuildResNetTail          },
        { "ConcatSplit",       BuildConcatSplitBlock    },
        { "YoloV8Block",       BuildYoloV8Block         },
        { "MobileNetBlock",    BuildMobileNetBlock      },
        { "EfficientNetBlock", BuildEfficientNetBlock   },
        { "Elementwise",       BuildElementwiseBlock    },
        { "Transpose",         BuildSingleAxisTranspose },
    };
    std::vector<ModelCase> cases;
    for (const auto & [name, build] : blocks) {
        cases.push_back({ name + "F32", build, ModelPrecision::kF32 });
        cases.push_back({ name + "F16", build, ModelPrecision::kF16 });
        if (build != BuildElementwiseBlock && !IsSingleAxisTranspose(build)) {
            cases.push_back({ name + "QdqInt8", build, ModelPrecision::kQdqInt8 });
        }
    }
    // Caller-port concat/split: the frontend materializes the graph-input
    // branch and the exported split section with explicit copies. The fixture
    // carries float boundaries only, so it stays outside the loop above.
    cases.push_back({ "ExternalPortConcatF32", BuildExternalPortConcatBlock, ModelPrecision::kF32 });
    cases.push_back({ "ExternalPortConcatF16", BuildExternalPortConcatBlock, ModelPrecision::kF16 });
    return cases;
}

std::vector<float> ReferenceOutput(const ModelCase & model) {
    if (model.build == BuildEfficientNetBlock && model.precision == ModelPrecision::kQdqInt8) {
        // The independent reference preserves integer SE boundaries; Swish
        // retains its separately scoped composite arithmetic.
        auto         graph = model.build(model.precision);
        const auto * input = graph->GetGraphInputs().front();
        return test_helpers::ReferenceEfficientNetQdq(
            test_helpers::BufferToFloat(
                test_helpers::PatternBuffer(::spacemit::core::ShapeSize(input->Dim()), input->Type()), input->Type()),
            BuildQdqModelInitializerData(*graph), test_helpers::SelectedPublicMulRounding(),
            test_helpers::SelectedDenseHpArithmetic());
    }
    E2EModelRunner reference(model.build, model.precision, false, 1);
    reference.Predict();
    return reference.OutputFloats();
}

template <typename Build>
void CheckAcrossThreads(const std::string &                   name,
                        ModelPrecision                        precision,
                        const std::vector<float> &            reference,
                        Build                                 build,
                        const test_helpers::InitializerData & initializer_overrides = {}) {
    const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_" + name);
    const auto                           expected_dtype = build()->GetGraphOutputs().front()->Type();
    const double                         tolerance      = expected_dtype == ::spacemit::core::SpineDType::kInt8 ? 0.0 :
                                                          precision == ModelPrecision::kF16                     ? 5e-2 :
                                                                                                                  1e-3;
    if (precision != ModelPrecision::kQdqInt8) {
        ASSERT_FALSE(reference.empty());
        const auto [minimum, maximum] = std::minmax_element(reference.begin(), reference.end());
        ASSERT_GT(*maximum - *minimum, tolerance) << "fixture output must vary enough to expose numerical regressions";
    }
    std::vector<uint8_t> single_thread_output;
    for (int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE("threads=" + std::to_string(threads));
        E2EModelRunner tile(build(), precision, true, threads, dump.Path(), initializer_overrides);
        ASSERT_TRUE(tile.IsSingleCinnRegion()) << "the entire model must execute through TileCompiler";
        ASSERT_EQ(tile.OutputDtype(), expected_dtype);
        tile.Predict();
        ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), reference, tolerance, tolerance));
        if (threads == 1) {
            single_thread_output = tile.OutputBytes();
        } else {
            ASSERT_TRUE(tile.OutputBytes() == single_thread_output) << "SPMD thread count changed the output bytes";
        }
    }
}

class TileCompilerE2ETest : public ::testing::TestWithParam<ModelCase> {};

TEST_P(TileCompilerE2ETest, MatchesReferenceAcrossThreads) {
    const auto & model = GetParam();
    if (model.build == BuildElementwiseBlock || model.build == BuildEfficientNetBlock) {
        // Released kernels can ignore strides after disabled assertions. Check
        // their byte-stride contract as well as the numerical execution below,
        // including the packed fp16 weights of floating SE.
        auto                       graph = model.build(model.precision);
        test_helpers::E2EModelData data(*graph, model.precision);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, data.initializers);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        auto                     lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        std::vector<std::string> se_mv_outputs;
        if (model.build == BuildEfficientNetBlock) {
            // The init producer and forward consumer must agree for each weight,
            // even when prepack hoisting gives their tensors different names.
            const auto weight_buffer = [&](const ::cinn::ir::Expr & pointer) {
                const auto tensors = ::cinn::ir::ir_utils::CollectIRNodes(
                    pointer, [](const ::cinn::ir::Expr * value) { return value->as_tensor() != nullptr; });
                EXPECT_EQ(tensors.size(), 1U);
                if (tensors.size() != 1 || !tensors.begin()->as_tensor()->buffer.defined()) {
                    ADD_FAILURE() << "SE weight pointer must identify one bound buffer";
                    return std::string{};
                }
                const auto & view = lowered.bufferization.View(
                    lowered.bufferization.ViewId(tensors.begin()->as_tensor()->buffer->name));
                return std::to_string(view.buffer_id) + ":" + std::to_string(view.offset_bytes);
            };
            std::map<std::string, std::tuple<int, int, int>> packed_weights;
            std::vector<const ::cinn::ir::Call *>            mvs;
            for (const auto & function : lowered.module.functions()) {
                const auto teller = [](const ::cinn::ir::Expr * value) {
                    const auto * call = value->As<::cinn::ir::Call>();
                    return call && (call->name == "spe_conv2d_mmt4d_pack_weight" || call->name == "spe_mv");
                };
                const auto calls = function->body_block.defined() ?
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, teller) :
                                       ::cinn::ir::ir_utils::CollectIRNodes(function->body, teller);
                for (const auto & expression : calls) {
                    const auto * call = expression.As<::cinn::ir::Call>();
                    if (call->name == "spe_mv") {
                        EXPECT_NE(function->name, "spine_init");
                        mvs.push_back(call);
                        const auto outputs = ::cinn::ir::ir_utils::CollectIRNodes(
                            call->read_args.at(3),
                            [](const ::cinn::ir::Expr * value) { return value->as_tensor() != nullptr; });
                        ASSERT_EQ(outputs.size(), 1U);
                        se_mv_outputs.push_back(outputs.begin()->as_tensor()->name);
                    } else {
                        EXPECT_EQ(function->name, "spine_init");
                        packed_weights.emplace(weight_buffer(call->read_args.at(1)),
                                               std::make_tuple(std::get<int>(call->attrs.at("spe.nb")),
                                                               std::get<int>(call->attrs.at("spe.kb")),
                                                               std::get<int>(call->attrs.at("spe.perm_inner"))));
                    }
                }
            }
            ASSERT_EQ(mvs.size(), model.precision == ModelPrecision::kQdqInt8 ? 0U : 2U)
                << "only floating SE lowers its two FCs through MV";
            for (const auto * mv : mvs) {
                const auto buffer = weight_buffer(mv->read_args.at(1));
                const auto pack   = packed_weights.find(buffer);
                ASSERT_NE(pack, packed_weights.end()) << buffer;
                const auto expected = pack->second;
                EXPECT_EQ(std::get<0>(expected), model.precision == ModelPrecision::kF32 ? 16 : 32);
                if (model.precision == ModelPrecision::kF32) {
                    EXPECT_EQ(std::get<2>(expected), 1);
                }
                EXPECT_EQ(std::get<int>(mv->attrs.at("spe.nb")), std::get<0>(expected)) << buffer;
                EXPECT_EQ(std::get<int>(mv->attrs.at("spe.kb")), std::get<1>(expected)) << buffer;
                EXPECT_EQ(std::get<int>(mv->attrs.at("spe.perm_inner")), std::get<2>(expected)) << buffer;
            }
        }
        if (model.build == BuildEfficientNetBlock && model.precision == ModelPrecision::kQdqInt8) {
            EXPECT_TRUE(se_mv_outputs.empty());
        }
        size_t unary_count = 0, binary_count = 0;
        bool   half_swish = false, half_sigmoid = false, int8_gate = false;
        for (const auto & function : lowered.module.functions()) {
            const auto calls = ::cinn::ir::ir_utils::CollectIRNodes(function, [](const ::cinn::ir::Expr * value) {
                const auto * call = value->As<::cinn::ir::Call>();
                return call && (call->name == "spe_unary_2d" || call->name == "spe_binary_2d" ||
                                call->name == "spe_binary_2d_quantize");
            });
            for (const auto & expression : calls) {
                const auto * call  = expression.As<::cinn::ir::Call>();
                const bool   unary = call->name == "spe_unary_2d";
                ASSERT_EQ(call->read_args.size(), unary ? 9U : call->name == "spe_binary_2d" ? 13U : 19U);
                unary ? ++unary_count : ++binary_count;
                for (size_t slot = 0; slot < (unary ? 6U : 9U); slot += 3) {
                    const auto tensors = ::cinn::ir::ir_utils::CollectIRNodes(
                        call->read_args.at(slot),
                        [](const ::cinn::ir::Expr * value) { return value->as_tensor() != nullptr; });
                    ASSERT_EQ(tensors.size(), 1U) << "a tensor argument may include a prepared batch-row offset";
                    const auto * tensor   = tensors.begin()->as_tensor();
                    const auto & semantic = std::get<std::string>(call->attrs.at("spe.semantic"));
                    half_swish |= unary && tensor->type() == ::cinn::common::F16() && semantic == "pd_op.swish";
                    half_sigmoid |= unary && tensor->type() == ::cinn::common::F16() && semantic == "pd_op.sigmoid";
                    int8_gate |= call->name == "spe_binary_2d_quantize" && tensor->type() == ::cinn::common::Int(8) &&
                                 semantic == "pd_op.multiply";
                    EXPECT_TRUE(call->read_args.at(slot + 2).defined())
                        << call->name << " tensor=" << tensor->name << ": every operand carries its own byte row pitch";
                }
            }
        }
        if (model.precision != ModelPrecision::kQdqInt8) {
            EXPECT_GT(unary_count, 0U);
        }
        EXPECT_GT(binary_count, 0U);
        if (model.precision == ModelPrecision::kQdqInt8) {
            EXPECT_TRUE(half_swish && half_sigmoid) << "quantized SE promotes both internal activations to FP16";
            EXPECT_TRUE(int8_gate) << "quantized SE must exercise its int8 gate";
        }
    }
    const auto reference = ReferenceOutput(model);
    CheckAcrossThreads(model.name, model.precision, reference, [&] { return model.build(model.precision); });
}

TEST(TileCompilerE2EDepthwiseTest, ChannelBlockThresholdAndTailMatchReference) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        for (int64_t channels : { 48, 49, 65 }) {
            const auto name =
                "DepthwiseNb_" + std::to_string(channels) + "_" + std::to_string(static_cast<int>(precision));
            SCOPED_TRACE(name);
            const auto build = [=] {
                return BuildMobileNetV2DwConvSized(precision, 9, channels);
            };
            E2EModelRunner reference(build(), precision, false, 1);
            reference.Predict();
            CheckAcrossThreads(name, precision, reference.OutputFloats(), build);
        }
    }
}

TEST(TileCompilerE2EQuantizationTest, SpatialConvChainPreservesHaloAcrossThreads) {
    for (const auto & shape : {
             ::spacemit::core::SpineDims{ 1, 512, 640, 16 },
             ::spacemit::core::SpineDims{ 1, 257, 320, 16 }
    }) {
        const auto build = [&] {
            return BuildQuantizedSpatialConvChain(shape);
        };
        const auto                    graph     = build();
        const auto                    constants = BuildQdqModelInitializerData(*graph);
        test_helpers::InitializerData inputs;
        auto &                        bytes = inputs["x"];
        bytes.resize(::spacemit::core::ShapeSize(shape));
        for (size_t i = 0; i < bytes.size(); ++i) {
            const int8_t value = static_cast<int8_t>(static_cast<int>((i * 7) % 127) - 63);
            std::memcpy(bytes.data() + i, &value, sizeof(value));
        }
        E2EModelRunner reference(build(), ModelPrecision::kQdqInt8, false, 1, "", constants, inputs);
        reference.Predict();
        const auto expected = reference.OutputBytes();
        for (const int threads : test_helpers::kE2EThreadCounts) {
            SCOPED_TRACE(threads);
            E2EModelRunner candidate(build(), ModelPrecision::kQdqInt8, true, threads, "", constants, inputs);
            ASSERT_TRUE(candidate.IsSingleCinnRegion());
            candidate.RebindOutputBuffers(0xff);
            candidate.Predict();
            EXPECT_EQ(candidate.OutputBytes(), expected)
                << "changing fused tile and worker boundaries must preserve quantized halo results";
        }
    }
}

TEST(TileCompilerE2EQuantizationTest, ImplicitI32BiasZeroPointKeepsPreparationInsideCinn) {
    for (auto variant :
         { QdqInputTransposeCase::kImplicitBiasZeroPoint, QdqInputTransposeCase::kImplicitPerTensorBiasZeroPoint }) {
        SCOPED_TRACE(static_cast<int>(variant));
        const auto build = [variant] {
            return BuildQdqInputTransposeHead(variant);
        };
        // Use the equivalent f32-initializer graph as the oracle, so default
        // DQ handling cannot hide an importer zero-point/binding regression.
        const auto payloads = BuildQdqModelInitializerData(*build());
        const auto scales =
            test_helpers::BufferToFloat(payloads.at("bias_scale"), ::spacemit::core::SpineDType::kFloat32);
        const auto &         raw = payloads.at("bias_q");
        std::vector<uint8_t> bias(raw.size());
        for (size_t i = 0; i < raw.size() / sizeof(int32_t); ++i) {
            int32_t value;
            std::memcpy(&value, raw.data() + i * sizeof(value), sizeof(value));
            const float real = value * scales[scales.size() == 1 ? 0 : i];
            std::memcpy(bias.data() + i * sizeof(real), &real, sizeof(real));
        }
        E2EModelRunner reference(BuildQdqInputTransposeHead(QdqInputTransposeCase::kQuantizedInput),
                                 ModelPrecision::kQdqInt8, false, 1, "",
                                 {
                                     { "bias", bias }
        });
        reference.Predict();
        CheckAcrossThreads("ImplicitBiasZeroPoint_" + std::to_string(static_cast<int>(variant)),
                           ModelPrecision::kQdqInt8, reference.OutputFloats(), build);
    }
}

TEST(TileCompilerE2EQuantizationTest, RuntimeBiasRebindingChangesDenseDepthwiseAndSeOutputs) {
    // Matching encodings do not make the internal pool boundary removable:
    // codes [3,4] at scale .125/zp 3 average to .0625, but RNE stores code 3.
    const auto pooled_code = test_helpers::ReferenceAverageCode(1, 2, 0.125f, 0.125f, 3);
    ASSERT_EQ(pooled_code, 3);
    ASSERT_NE((pooled_code - 3) * 0.125f, 0.0625f);
    // This graph models the CINN region's explicit f32 bias boundary. An outer
    // Default DQ producer is neither represented nor falsely counted as CINN.
    auto       control  = BuildEfficientNetBlock(ModelPrecision::kQdqInt8);
    const auto baseline = BuildQdqModelInitializerData(*control);
    const auto input =
        test_helpers::BufferToFloat(test_helpers::PatternBuffer(14 * 14 * 16, ::spacemit::core::SpineDType::kFloat32),
                                    ::spacemit::core::SpineDType::kFloat32);
    using test_helpers::PublicMulRounding;
    const auto selected_rounding = test_helpers::SelectedPublicMulRounding();
    const auto dense_hp          = test_helpers::SelectedDenseHpArithmetic();
    const auto scalar_a =
        test_helpers::ReferenceEfficientNetQdq(input, baseline, PublicMulRounding::kScalarRne, dense_hp);
    const auto rvv_a = test_helpers::ReferenceEfficientNetQdq(input, baseline, PublicMulRounding::kRvvRnu, dense_hp);
    ASSERT_NE(scalar_a, rvv_a) << "the retained integer SE chain exposes the distinct Mul tie policies";
    const auto & reference_a          = selected_rounding == PublicMulRounding::kScalarRne ? scalar_a : rvv_a;
    auto         unsupported_encoding = baseline;
    const float  different_scale      = 0.25f;
    std::memcpy(unsupported_encoding.at("scaled_scale").data(), &different_scale, sizeof(different_scale));
    EXPECT_THROW(
        test_helpers::ReferenceEfficientNetQdq(input, unsupported_encoding, PublicMulRounding::kRvvRnu, dense_hp),
        std::invalid_argument)
        << "the simplified RVV model must reject encodings outside its proved domain";
    const std::vector<std::string>  bias_names{ "b_expand", "b_dw", "b_fc1", "b_fc2", "b_project" };
    std::vector<std::vector<float>> changed_references;
    test_helpers::InitializerData   changed_buffers;
    bool                            distinguishes_mul_rounding = false;
    for (const auto & name : bias_names) {
        auto         payloads = baseline;
        const size_t count    = baseline.at(name).size() / sizeof(float);
        changed_buffers[name] =
            test_helpers::PatternBuffer(count, ::spacemit::core::SpineDType::kFloat32, -32.f, -32.f);
        payloads[name] = changed_buffers.at(name);
        const auto scalar_b =
            test_helpers::ReferenceEfficientNetQdq(input, payloads, PublicMulRounding::kScalarRne, dense_hp);
        const auto rvv_b =
            test_helpers::ReferenceEfficientNetQdq(input, payloads, PublicMulRounding::kRvvRnu, dense_hp);
        // Bias perturbations must still exercise the distinct Mul rounding
        // domains, without tying that intent to a downstream dense output index.
        distinguishes_mul_rounding |= scalar_b != rvv_b;
        changed_references.push_back(selected_rounding == PublicMulRounding::kScalarRne ? scalar_b : rvv_b);
        ASSERT_NE(changed_references.back(), reference_a) << name << " must independently affect the oracle";
    }
    EXPECT_TRUE(distinguishes_mul_rounding);
    const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_RuntimeBiasQdq");
    std::vector<std::vector<uint8_t>>    single_thread;
    for (int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE("threads=" + std::to_string(threads));
        E2EModelRunner tile(BuildEfficientNetBlockQdqVariant(EfficientNetBlockCase::kRuntimeBias),
                            ModelPrecision::kQdqInt8, true, threads, dump.Path());
        ASSERT_TRUE(tile.IsSingleCinnRegion()) << "the fixture represents one region, not its external bias producers";
        auto buffers_a = baseline;  // Keep A alive throughout B, guaranteeing distinct allocation addresses.
        for (const auto & name : bias_names) {
            tile.RebindInputBuffer(name, buffers_a.at(name));
        }
        const auto check = [&](const std::vector<float> & expected, size_t step) {
            tile.RebindOutputBuffers(0xA5);
            tile.Predict();
            EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, 1e-3, 1e-3));
            if (threads == 1) {
                single_thread.push_back(tile.OutputBytes());
            } else {
                EXPECT_EQ(tile.OutputBytes(), single_thread.at(step));
            }
        };
        check(reference_a, 0);
        for (size_t i = 0; i < bias_names.size(); ++i) {
            const auto & name = bias_names[i];
            SCOPED_TRACE(name);
            auto fresh_b = changed_buffers.at(name);
            ASSERT_NE(fresh_b.data(), buffers_a.at(name).data());
            tile.RebindInputBuffer(name, fresh_b);
            check(changed_references[i], 2 * i + 1);
            tile.RebindInputBuffer(name, buffers_a.at(name));
            check(reference_a, 2 * i + 2);
        }
    }
}

TEST(TileCompilerE2EQuantizationTest, IndependentCompositeEncodingsMatchFusedReferenceAcrossThreads) {
    const ModelCase shared{ "EfficientNetBlockQdqInt8", BuildEfficientNetBlock, ModelPrecision::kQdqInt8 };
    const auto      reference = ReferenceOutput(shared);
    ASSERT_GT(reference.size(), 112u);
    EXPECT_FLOAT_EQ(reference[112], -1.5f);
    for (bool duplicate_feature_dq : { false, true }) {
        SCOPED_TRACE(duplicate_feature_dq);
        CheckAcrossThreads(
            duplicate_feature_dq ? "EfficientNetDuplicatedQdqInputs" : "EfficientNetIndependentQdqParameters",
            ModelPrecision::kQdqInt8, reference, [=] {
                return BuildEfficientNetBlockQdqVariant(duplicate_feature_dq ?
                                                            EfficientNetBlockCase::kDuplicatedFeatureDq :
                                                            EfficientNetBlockCase::kIndependentQdqParameters);
            });
    }
}

TEST(TileCompilerE2EChannelTailTest, ConvClassifierPreservesLogicalBiasExtent) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        // Adjacent-to-aligned widths exercise a logical tail even when SPMD
        // chooses aligned nominal channel windows; 256 is the no-tail boundary.
        for (int64_t output_channels : { 257, 513, 256 }) {
            const auto precision_name = precision == ModelPrecision::kF32 ? "F32" :
                                        precision == ModelPrecision::kF16 ? "F16" :
                                                                            "QdqInt8";
            const auto name = std::string("ConvClassifier") + precision_name + "_OC" + std::to_string(output_channels);
            SCOPED_TRACE(name);
            const auto build = [&] {
                return BuildConvClassifier(precision, output_channels);
            };
            E2EModelRunner reference(build(), precision, false, 1);
            reference.Predict();
            const auto expected = reference.OutputFloats();
            ASSERT_EQ(expected.size(), static_cast<size_t>(output_channels));
            const auto [minimum, maximum] = std::minmax_element(expected.begin(), expected.end());
            ASSERT_GT(*maximum - *minimum, 5e-2f) << "mixed-sign channel data must expose missing bias preparation";
            CheckAcrossThreads(name, precision, expected, build);
        }
    }
}

std::vector<uint8_t> EncodeRealValues(const std::vector<float> & values, ::spacemit::core::SpineDType dtype) {
    std::vector<uint8_t> bytes(values.size() * ::spacemit::core::SpineDTypeToBytes(dtype));
    for (size_t i = 0; i < values.size(); ++i) {
        if (dtype == ::spacemit::core::SpineDType::kFloat16) {
            const auto half = Ort::Float16_t(values[i]).val;
            std::memcpy(bytes.data() + i * sizeof(half), &half, sizeof(half));
        } else {
            std::memcpy(bytes.data() + i * sizeof(float), &values[i], sizeof(float));
        }
    }
    return bytes;
}

// A double oracle exposes reduction/stride mistakes and bounds RVV FP32
// accumulation error independently of the Default backend's implementation.
TEST(TileCompilerMeanTest, SpatialWindowsAndChannelTailsMatchDoubleReference) {
    for (const auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        for (const ::spacemit::core::SpineDims shape : {
                 ::spacemit::core::SpineDims{ 1, 56, 56, 256 },
                 ::spacemit::core::SpineDims{ 2, 17, 19, 13  }
        }) {
            const int64_t      channels = shape[3], window = shape[1] * shape[2];
            std::vector<float> values(::spacemit::core::ShapeSize(shape));
            for (size_t i = 0; i < values.size(); ++i) {
                values[i] = static_cast<float>(static_cast<int>((i * 37 + i / channels * 13) % 2003) - 1001) / 63.f;
            }
            const auto         encoded = EncodeRealValues(values, dtype);
            const auto         rounded = test_helpers::BufferToFloat(encoded, dtype);
            std::vector<float> expected(shape[0] * channels);
            for (int64_t n = 0; n < shape[0]; ++n) {
                for (int64_t c = 0; c < channels; ++c) {
                    double sum = 0;
                    for (int64_t k = 0; k < window; ++k) {
                        sum += rounded[(n * window + k) * channels + c];
                    }
                    expected[n * channels + c] = sum / window;
                }
            }
            for (const int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE(::testing::Message()
                             << int(precision) << " channels=" << channels << " threads=" << threads);
                E2EModelRunner tile(BuildMeanBlock(precision, shape,
                                                   {
                                                       1, 2
                }),
                                    precision, true, threads, "", {}, { { "x", encoded } });
                ASSERT_TRUE(tile.IsSingleCinnRegion());
                tile.RebindOutputBuffers(0xa5);
                tile.Predict();
                EXPECT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected,
                                                         precision == ModelPrecision::kF16 ? 5e-4 : 2e-5, 1e-3));
            }
        }
    }
}

TEST(TileCompilerMeanTest, ExtensionPreservesNonfiniteValues) {
    for (const auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto     dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kFloat32;
        const float    inf   = std::numeric_limits<float>::infinity();
        const float    nan   = std::numeric_limits<float>::quiet_NaN();
        const float    large = precision == ModelPrecision::kF16 ? 65504.f : std::numeric_limits<float>::max();
        const auto     input = EncodeRealValues({ inf, -inf, nan, large, inf, -inf, nan, large }, dtype);
        E2EModelRunner tile(BuildMeanBlock(precision,
                                           {
                                               1, 2, 4
        },
                                           { 1 }),
                            precision, true, 1, "", {}, { { "x", input } });
        ASSERT_TRUE(tile.IsSingleCinnRegion());
        tile.Predict();
        const auto actual = tile.OutputFloats();
        ASSERT_EQ(actual.size(), 4U);
        EXPECT_EQ(actual[0], inf);
        EXPECT_EQ(actual[1], -inf);
        EXPECT_TRUE(std::isnan(actual[2]));
#if defined(__riscv)
        // The established RVV mean accumulates in FP32; unlike the host
        // double reference, an extreme finite f32 sum may overflow.
        EXPECT_EQ(actual[3], precision == ModelPrecision::kF16 ? large : inf);
#else
        EXPECT_EQ(actual[3], large);
#endif
    }
}

TEST(TileCompilerE2EGeluTest, FloatingGeluRequestsErfPrecision) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto            dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                          ::spacemit::core::SpineDType::kFloat32;
        SpineGraphTestBuilder builder("gelu_precision");
        builder.AddInput("x", { 2, 19 }, dtype);
        builder.AddOutput("out", { 2, 19 }, dtype);
        builder.AddNode("gelu", "Gelu", { "x" }, { "out" });
        auto graph    = builder.Build();
        // The RVV null-config default is QuickGELU. Verify that lowering
        // explicitly requests the model's erf activation on every backend.
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        auto   lowered      = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        size_t gelu_configs = 0;
        for (const auto & function : lowered.module.functions()) {
            const auto match = [](const ::cinn::ir::Expr * value) {
                const auto * call = value->As<::cinn::ir::Call>();
                return call && call->name == "spe_unary_config" &&
                       std::get<std::string>(call->attrs.at("spe.kind")) == "gelu";
            };
            const auto configs = function->body_block.defined() ?
                                     ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, match) :
                                     ::cinn::ir::ir_utils::CollectIRNodes(function->body, match);
            for (const auto & expression : configs) {
                EXPECT_EQ(std::get<int>(expression.As<::cinn::ir::Call>()->attrs.at("spe.precision_mode")), 0);
                ++gelu_configs;
            }
        }
        ASSERT_GT(gelu_configs, 0U);
        auto input    = test_helpers::PatternBuffer(38, dtype, -3.0f, 3.0f);
        auto expected = test_helpers::BufferToFloat(input, dtype);
        for (auto & value : expected) {
            value = 0.5f * value * (1.0f + std::erf(value / std::sqrt(2.0f)));
        }
        E2EModelRunner runner(std::move(graph), precision, true, 1, "",
                              {
        },
                              { { "x", input } });
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.Predict();
        const double tolerance = precision == ModelPrecision::kF16 ? 2e-3 : 1e-5;
        ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, tolerance, tolerance));
    }
}

// Grouped conv: the group is a problem partition, so each output channel reads
// only its own group's input channels and its own filter slice, and the packed
// weight is blocked per group. The oracle below is written from that contract,
// so an ungrouped addressing bug -- a global weight block index, the feature's
// channel origin instead of the group's, or a bias/correction vector read from
// channel zero -- changes the numbers rather than merely shrinking them.
//
// The per-group channel counts stay below every nb the target uses (4 outputs,
// 3 inputs), which is exactly where the group-local block index `g*nc + local`
// differs from the global `c/nb` and where the group's weight and bias tails
// must be padded INSIDE the group.
TEST(TileCompilerE2ENormalizationTest, LayerNormGeluPreservesWorkerRowSlices) {
    constexpr int64_t B = 2, S = 7, C = 13;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto            dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                          ::spacemit::core::SpineDType::kFloat32;
        SpineGraphTestBuilder builder("layernorm_gelu_rows");
        builder.AddInput("x", { B, S, C }, dtype);
        builder.AddInitializer("gamma", { C }, dtype);
        builder.AddInitializer("beta", { C }, dtype);
        builder.AddTensor("normalized", { B, S, C }, dtype);
        auto & ln = builder.AddNode("ln", "LayerNormalization", { "x", "gamma", "beta" }, { "normalized" });
        ln.AddAttribute("axis", 2);
        ln.AddAttribute("epsilon", 1e-5f);
        builder.AddOutput("out", { B, S, C }, dtype);
        builder.AddNode("gelu", "Gelu", { "normalized" }, { "out" });
        builder.AddOutput("residual", { B, S, C }, dtype);
        builder.AddNode("residual", "Add", { "normalized", "x" }, { "residual" });
        const auto         input = test_helpers::PatternBuffer(B * S * C, dtype);
        const auto         x     = test_helpers::BufferToFloat(input, dtype);
        std::vector<float> gamma(C), beta(C), normalized(x.size());
        for (int64_t c = 0; c < C; ++c) {
            gamma[c] = 0.5f + c * 0.03125f;
            beta[c]  = (c - 6) * 0.0625f;
        }
        for (int64_t row = 0; row < B * S; ++row) {
            float mean = 0, variance = 0;
            for (int64_t c = 0; c < C; ++c) {
                mean += x[row * C + c];
            }
            mean /= C;
            for (int64_t c = 0; c < C; ++c) {
                const float d = x[row * C + c] - mean;
                variance += d * d;
            }
            for (int64_t c = 0; c < C; ++c) {
                normalized[row * C + c] =
                    (x[row * C + c] - mean) / std::sqrt(variance / C + 1e-5f) * gamma[c] + beta[c];
            }
        }
        auto expected = test_helpers::BufferToFloat(EncodeRealValues(normalized, dtype), dtype);
        auto residual = expected;
        for (size_t i = 0; i < residual.size(); ++i) {
            residual[i] += x[i];
        }
        residual = test_helpers::BufferToFloat(EncodeRealValues(residual, dtype), dtype);
        for (auto & v : expected) {
            v = 0.5f * v * (1.0f + std::erf(v / std::sqrt(2.0f)));
        }
        E2EModelRunner tile(
            builder.Build(), precision, true, 4, "",
            {
                { "gamma", EncodeRealValues(gamma, dtype) },
                { "beta",  EncodeRealValues(beta,  dtype) }
        },
            { { "x", input } });
        ASSERT_TRUE(tile.IsSingleCinnRegion());
        tile.Predict();
        ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, 2e-3, 2e-3));
        ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(1), residual, 2e-3, 2e-3));
    }
}

TEST(TileCompilerE2EGroupedConvTest, PerGroupChannelsPairOnlyWithTheirOwnGroup) {
    const std::vector<GroupedConvSpec> specs{
        { 2,  3, 4,  3, 1, 1, 5, 5, 2 }, // im2col, both per-group tails misaligned
        { 2,  3, 4,  1, 1, 0, 4, 5, 2 }, // grouped pointwise: the direct-input pack
        { 3,  5, 4,  3, 2, 1, 7, 7, 1 }, // stride 2, three groups
        { 2,  8, 32, 3, 1, 1, 5, 5, 1 }, // ocg == nb: the aligned control
        // OC a MULTIPLE of nb while ocg is NOT (ResNeXt-50 32x4d: OC=128,
        // ocg=4). The epilogue reads nb bias values per block, so the bias pad
        // is needed whenever ocg % nb != 0 -- and a rule that measures the pad
        // against the full OC sees "no pad needed" here. That is how the pad
        // buffer came to be allocated but never filled, and every one of
        // resnext50's 48 grouped layers read uninitialized shared memory. The
        // cases above cannot catch it: there OC % nb != 0 too, so the wrong
        // rule produces the right answer.
        { 8,  4, 4,  3, 1, 1, 5, 5, 1 }, // OC = 32 == nb, ocg = 4
        { 8,  4, 4,  5, 1, 2, 7, 7, 1 }, // same, forced off the direct path
        { 16, 4, 8,  3, 1, 1, 5, 5, 1 }, // OC = 128, ocg = 8
        { 32, 4, 4,  3, 1, 1, 7, 7, 1 }, // ResNeXt-50 32x4d layer1, verbatim
    };
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        for (const auto & spec : specs) {
            const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kFloat32;
            const auto name  = std::string("GroupedConv_") + (precision == ModelPrecision::kF16 ? "F16_" : "F32_") +
                              "G" + std::to_string(spec.groups) + "_ICg" + std::to_string(spec.group_input_channels) +
                              "_OCg" + std::to_string(spec.group_output_channels) + "_K" + std::to_string(spec.kernel) +
                              "_S" + std::to_string(spec.stride);
            SCOPED_TRACE(name);
            const int64_t      ic       = spec.group_input_channels * spec.groups;
            const int64_t      oc       = spec.group_output_channels * spec.groups;
            const int64_t      output_h = (spec.height + 2 * spec.pad - spec.kernel) / spec.stride + 1;
            const int64_t      output_w = (spec.width + 2 * spec.pad - spec.kernel) / spec.stride + 1;
            // Distinct weight values per (group, channel, tap): a group that read
            // its neighbour's slice would land on different numbers, not on noise.
            std::vector<float> weights(static_cast<size_t>(oc * spec.group_input_channels * spec.kernel * spec.kernel));
            for (size_t i = 0; i < weights.size(); ++i) {
                weights[i] = (static_cast<int>(i % 17) - 8) * 0.125f;
            }
            std::vector<float> bias(static_cast<size_t>(oc));
            for (size_t i = 0; i < bias.size(); ++i) {
                bias[i] = (static_cast<int>(i % 7) - 3) * 0.25f;
            }
            const test_helpers::InitializerData constants{
                { "w",    EncodeRealValues(weights, dtype) },
                { "bias", EncodeRealValues(bias,    dtype) }
            };
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_" + name);
            std::vector<uint8_t>                 first_thread_outputs;
            for (int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE("threads=" + std::to_string(threads));
                E2EModelRunner runner(BuildGroupedConv(precision, spec), precision, true, threads, dump.Path(),
                                      constants);
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                std::vector<float> input(static_cast<size_t>(spec.batch * spec.height * spec.width * ic));
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = (static_cast<int>(i % 19) - 9) * 0.25f;
                }
                auto input_bytes = EncodeRealValues(input, dtype);
                runner.RebindInputBuffer("x", input_bytes);
                runner.RebindOutputBuffers(0xff);
                runner.Predict();
                const auto   expected  = GroupedConvOracle(spec, input, weights, bias);
                const double tolerance = precision == ModelPrecision::kF16 ? 2e-2 : 1e-5;
                ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, tolerance, tolerance));
                if (threads == 1) {
                    first_thread_outputs = runner.OutputBytes();
                } else {
                    EXPECT_EQ(runner.OutputBytes(), first_thread_outputs)
                        << "a different worker count must not change the grouped conv's bytes";
                }
            }
            (void) output_h;
            (void) output_w;
        }
    }
}

struct HpConvCase {
    ModelPrecision precision;
    bool           grouped;
};

class TileCompilerE2EHpConvTest : public ::testing::TestWithParam<HpConvCase> {};

TEST_P(TileCompilerE2EHpConvTest, PreparedHalfParametersMatchIndependentArithmetic) {
    ::cinn::hlir::framework::TileCompilerOption option;
    option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    SpineArchInfoDef arch_info{ .value = 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(arch_info,
                                        SpineCoreArchID(spert::backend_info(spert::default_backend()).core_arch_id));
    if (arch_info.fields.core_ext_info.fields.ime < 2) {
        GTEST_SKIP() << "HP convolution requires an IME2 execution backend";
    }
    const auto [precision, grouped] = GetParam();
    const bool            quantized = precision == ModelPrecision::kQdqInt8;
    // Ordinary OC=35 crosses a bias/scale block; grouped OC=32 is aligned in
    // total but every group's OC=4 needs its own padded epilogue parameters.
    // The pointwise and k5 geometries both avoid the direct-convolution path.
    const GroupedConvSpec spec =
        grouped ? GroupedConvSpec{ 8, 4, 4, 5, 1, 2, 7, 7, 1 } : GroupedConvSpec{ 1, 16, 35, 1, 1, 0, 4, 5, 1, true };
    const int64_t   ic        = spec.groups * spec.group_input_channels;
    const int64_t   oc        = spec.groups * spec.group_output_channels;
    const int64_t   reduction = spec.group_input_channels * spec.kernel * spec.kernel;
    const auto      dtype = quantized ? ::spacemit::core::SpineDType::kFloat32 : ::spacemit::core::SpineDType::kFloat16;
    constexpr float input_scale = 0.125f, output_scale = 0.125f;
    constexpr int   input_zp = 3, output_zp = -5;
    const auto      half = [](float value) {
        return Ort::Float16_t(value).ToFloat();
    };
    std::vector<float> input(static_cast<size_t>(spec.batch * spec.height * spec.width * ic));
    std::vector<float> centered_input(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        centered_input[i] = static_cast<int>(i % 5) - 2;
        input[i]          = centered_input[i] * input_scale;
    }
    std::vector<float> weights(static_cast<size_t>(oc * reduction));
    std::vector<float> raw_weights(weights.size());
    std::vector<float> bias(static_cast<size_t>(oc)), scales(static_cast<size_t>(oc));
    std::vector<float> weight_sums(static_cast<size_t>(oc), 0.f);
    for (int64_t c = 0; c < oc; ++c) {
        // Distinct values after channel 32 catch byte-stride mistakes, while
        // exact dyadic parameters keep the test about ABI preparation rather
        // than the accuracy difference between HP and f32 accumulation.
        bias[c]   = (static_cast<int>(c % 7) - 3) * 0.125f + c * 0.015625f;
        scales[c] = 0.0078125f * (1 + c % 4);
        for (int64_t k = 0; k < reduction; ++k) {
            const float value = k % 3 == c % 3 ? ((k + c) % 5 == 0 ? -1.f : 1.f) : 0.f;
            const auto  at    = static_cast<size_t>(c * reduction + k);
            raw_weights[at]   = value;
            weights[at]       = value * 0.125f;
            weight_sums[c] += value;
        }
    }
    auto graph     = BuildGroupedConv(precision, spec);
    auto constants = quantized ? test_helpers::InitializerData(BuildQdqModelInitializerData(*graph)) :
                                 test_helpers::InitializerData{};
    if (!spec.runtime_bias) {
        constants["bias"] = EncodeRealValues(bias, dtype);
    }
    if (quantized) {
        std::vector<uint8_t> weight_bytes(raw_weights.size());
        for (size_t i = 0; i < raw_weights.size(); ++i) {
            weight_bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(raw_weights[i]));
        }
        constants["w_q"]        = std::move(weight_bytes);
        constants["w_scale"]    = EncodeRealValues(scales, ::spacemit::core::SpineDType::kFloat32);
        constants["x_scale"]    = EncodeRealValues({ input_scale }, ::spacemit::core::SpineDType::kFloat32);
        constants["conv_scale"] = EncodeRealValues({ output_scale }, ::spacemit::core::SpineDType::kFloat32);
        constants["x_zp"]       = { static_cast<uint8_t>(input_zp) };
        constants["conv_zp"]    = { static_cast<uint8_t>(static_cast<int8_t>(output_zp)) };
    } else {
        constants["w"] = EncodeRealValues(weights, dtype);
    }
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, constants);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    const auto initializer_count = imported.initializers.size();
    ::cinn::hlir::framework::RunPassesTargetSpecialization(imported, option);
    EXPECT_EQ(imported.initializers.size(), initializer_count)
        << "HP preparation must use kernel outputs without adding runtime initializer bindings";
    size_t hp_convs = 0;
    for (auto & op : *imported.program->block()) {
        if (op.name() != "pd_op.conv2d_im2col_mmt4d") {
            continue;
        }
        ++hp_convs;
        EXPECT_EQ(op.attribute("epilogue").dyn_cast<::pir::Int64Attribute>().data(), quantized ? 224 : 192);
        EXPECT_EQ(op.attribute("mb").dyn_cast<::pir::Int64Attribute>().data(), quantized ? 32 : 16);
        EXPECT_EQ(op.attribute("nb").dyn_cast<::pir::Int64Attribute>().data(), 32);
        EXPECT_EQ(op.attribute("kb").dyn_cast<::pir::Int64Attribute>().data(), quantized ? 16 : 8);
        ASSERT_TRUE(op.operand_source(2).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float16Type>());
        if (quantized) {
            ASSERT_TRUE(
                op.operand_source(6).type().dyn_cast<::pir::DenseTensorType>().dtype().isa<::pir::Float16Type>());
        }
    }
    ASSERT_EQ(hp_convs, 1U) << "a fallback algorithm cannot validate the HP parameter contract";

    std::vector<float> expected;
    if (quantized) {
        const auto centered = GroupedConvOracle(spec, centered_input, raw_weights, std::vector<float>(oc, 0.f));
        expected.resize(centered.size());
        for (size_t i = 0; i < centered.size(); ++i) {
            const auto  c               = i % static_cast<size_t>(oc);
            const float scale           = half(input_scale * scales[c] / output_scale);
            const float prepared_bias   = half(bias[c] / output_scale + output_zp - input_zp * weight_sums[c] * scale);
            const float raw_accumulator = centered[i] + input_zp * weight_sums[c];
            // vmadot.hp applies the half scale during accumulation; vfadd
            // adds half bias, then vfncvt.x.f.w rounds to nearest, ties even.
            // Sparse integer weights bound every partial sum so the dyadic
            // products here are exact in half, independent of K blocking.
            const float value    = std::clamp(half(half(raw_accumulator * scale) + prepared_bias), -128.f, 127.f);
            const float lower    = std::floor(value);
            const float fraction = value - lower;
            const float rounded  = fraction < 0.5f                  ? lower :
                                   fraction > 0.5f                  ? lower + 1.f :
                                   static_cast<int>(lower) % 2 == 0 ? lower :
                                                                      lower + 1.f;
            expected[i]          = (rounded - output_zp) * output_scale;
        }
    } else {
        expected = GroupedConvOracle(spec, input, weights, bias);
        for (auto & value : expected) {
            value = half(value);
        }
    }
    const auto [minimum, maximum] = std::minmax_element(expected.begin(), expected.end());
    ASSERT_GT(*maximum - *minimum, 0.5f) << "constant output cannot expose half parameter addressing errors";
    auto input_bytes      = EncodeRealValues(input, dtype);
    auto bias_a           = EncodeRealValues(bias, dtype);
    auto shifted_bias     = bias;
    auto shifted_expected = expected;
    for (auto & value : shifted_bias) {
        value += 1.f;
    }
    for (auto & value : shifted_expected) {
        value += 1.f;
    }
    auto                 bias_b          = EncodeRealValues(shifted_bias, dtype);
    // Keep all three allocations alive: restoring A must bind a third address,
    // so neither an init-only preparation nor a cached input pointer can pass.
    auto                 restored_bias_a = bias_a;
    std::vector<uint8_t> single_thread_output, single_thread_shifted_output;
    for (const int threads : { 1, 8 }) {
        SCOPED_TRACE("threads=" + std::to_string(threads));
        E2EModelRunner runner(BuildGroupedConv(precision, spec), precision, true, threads, "", constants);
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.RebindInputBuffer("x", input_bytes);
        if (spec.runtime_bias) {
            runner.RebindInputBuffer("bias", bias_a);
        }
        runner.RebindOutputBuffers(0xff);
        runner.Predict();
        ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 0.0, 0.0));
        if (threads == 1) {
            single_thread_output = runner.OutputBytes();
        } else {
            EXPECT_EQ(runner.OutputBytes(), single_thread_output);
        }
        if (spec.runtime_bias) {
            // +1 real bias adds eight quantized codes, an even integer that
            // preserves ties-to-even. These bounded dyadic fixtures neither
            // saturate nor lose half precision, so the independent oracle
            // shifts by exactly one for both FP16 and INT8.
            runner.RebindInputBuffer("bias", bias_b);
            runner.RebindOutputBuffers(0xff);
            runner.Predict();
            ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), shifted_expected, 0.0, 0.0));
            if (threads == 1) {
                single_thread_shifted_output = runner.OutputBytes();
            } else {
                EXPECT_EQ(runner.OutputBytes(), single_thread_shifted_output);
            }
            runner.RebindInputBuffer("bias", restored_bias_a);
            runner.RebindOutputBuffers(0xff);
            runner.Predict();
            ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 0.0, 0.0));
            EXPECT_EQ(runner.OutputBytes(), single_thread_output);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Ime2,
                         TileCompilerE2EHpConvTest,
                         ::testing::Values(HpConvCase{ ModelPrecision::kF16, false },
                                           HpConvCase{ ModelPrecision::kF16, true },
                                           HpConvCase{ ModelPrecision::kQdqInt8, false },
                                           HpConvCase{ ModelPrecision::kQdqInt8, true }),
                         [](const ::testing::TestParamInfo<HpConvCase> & info) {
                             return std::string(info.param.precision == ModelPrecision::kF16 ? "Fp16" : "Int8") +
                                    (info.param.grouped ? "GroupTail" : "ChannelTail");
                         });

// The same fixture through the quantized stack, against the independent
// DefaultImpl backend: this is where the per-group scale/correction layout (the
// correction is BLOCKED, the scale is dense per channel) has to agree with the
// group-local epilogue indexing.
TEST(TileCompilerE2EGroupedConvTest, QuantizedGroupedConvMatchesTheDefaultBackend) {
    for (const auto & spec : std::vector<GroupedConvSpec>{
             // The ungrouped control: if this one disagrees too, the diff is
             // not the group.
             { 1, 4, 8, 3, 1, 1, 5, 5, 1 },
             { 2, 3, 4, 3, 1, 1, 5, 5, 2 },
             // OC % nb == 0 with ocg % nb != 0 -- the shape that made the
             // per-group scale pad disappear from the declared facts while the
             // lowering still staged one. This is the FixtureName that used to
             // disagree with DefaultImpl by two int8 codes at the first channel
             // of group 0.
             { 4, 4, 8, 3, 1, 1, 5, 5, 1 },
             { 8, 4, 4, 3, 1, 1, 5, 5, 1 },
    }) {
        const auto build = [&] {
            return BuildGroupedConv(ModelPrecision::kQdqInt8, spec);
        };
        const auto name = std::string("GroupedConv_QdqInt8_G") + std::to_string(spec.groups) + "_OCg" +
                          std::to_string(spec.group_output_channels);
        SCOPED_TRACE(name);
        E2EModelRunner reference(build(), ModelPrecision::kQdqInt8, false, 1);
        reference.Predict();
        CheckAcrossThreads(name, ModelPrecision::kQdqInt8, reference.OutputFloats(), build);
    }
}

TEST(TileCompilerE2EInputWindowTest, TrailingPointwisePaddingWritesBiasAtEveryLogicalOutput) {
    const std::vector<float> weights{ 1.0f, 0.5f, -0.5f, 2.0f, 0.25f, -1.0f };
    const std::vector<float> bias{ 0.75f, -1.25f, 2.5f };
    for (const auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        for (const auto & pads :
             { std::make_pair(false, false), std::make_pair(true, false), std::make_pair(false, true) }) {
            const auto name = std::string("TrailingPointwisePadding_") +
                              (precision == ModelPrecision::kF16 ? "F16_" : "F32_") +
                              (pads.first  ? "Bottom" :
                               pads.second ? "Right" :
                                             "Unpadded");
            SCOPED_TRACE(name);
            const test_helpers::InitializerData constants{
                { "weight", EncodeRealValues(weights, dtype) },
                { "bias",   EncodeRealValues(bias,    dtype) }
            };
            const int64_t                     output_h = 2 + int64_t(pads.first), output_w = 3 + int64_t(pads.second);
            std::vector<std::vector<uint8_t>> first_thread_outputs(2);
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_" + name);
            for (int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE("threads=" + std::to_string(threads));
                E2EModelRunner runner(BuildTrailingPaddedPointwiseConv(precision, pads.first, pads.second), precision,
                                      true, threads, dump.Path(), constants);
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                for (int invocation = 0; invocation < 2; ++invocation) {
                    std::vector<float> input(2 * 2 * 3 * 2);
                    for (size_t i = 0; i < input.size(); ++i) {
                        input[i] = (int(i % 13) - 6) * 0.25f + invocation * 0.125f;
                    }
                    auto input_bytes = EncodeRealValues(input, dtype);
                    runner.RebindInputBuffer("x", input_bytes);
                    // Unwritten padding outputs stay NaN in both FP32 and FP16.
                    runner.RebindOutputBuffers(0xff);
                    runner.Predict();
                    std::vector<float> expected(2 * output_h * output_w * 3);
                    for (int64_t n = 0; n < 2; ++n) {
                        for (int64_t h = 0; h < output_h; ++h) {
                            for (int64_t w = 0; w < output_w; ++w) {
                                for (int64_t c = 0; c < 3; ++c) {
                                    float value = bias[c];
                                    // Independent image-coordinate oracle. A padded tap
                                    // contributes zero; its valid output still writes bias.
                                    if (h < 2 && w < 3) {
                                        for (int64_t k = 0; k < 2; ++k) {
                                            value += input[((n * 2 + h) * 3 + w) * 2 + k] * weights[c * 2 + k];
                                        }
                                    }
                                    expected[((n * output_h + h) * output_w + w) * 3 + c] = value;
                                }
                            }
                        }
                    }
                    ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 1e-5, 1e-5));
                    if (threads == 1) {
                        first_thread_outputs[invocation] = runner.OutputBytes();
                    } else {
                        EXPECT_EQ(runner.OutputBytes(), first_thread_outputs[invocation]);
                    }
                }
            }
        }
    }
}

test_helpers::InitializerData PerAxisEncoding(const std::string & prefix, size_t channels) {
    std::vector<float>   scales(channels);
    std::vector<uint8_t> zero_points(channels);
    for (size_t i = 0; i < channels; ++i) {
        scales[i]      = 0.125f * static_cast<float>(i + 1);
        zero_points[i] = static_cast<uint8_t>(static_cast<int>(i * 2) - 3);
    }
    return {
        { prefix + "_scale", EncodeRealValues(scales, ::spacemit::core::SpineDType::kFloat32) },
        { prefix + "_zp", zero_points }
    };
}

void CheckResidualSectionOutputs(int64_t rows, int64_t cols, bool live_producer) {
    SCOPED_TRACE("rows=" + std::to_string(rows) + " cols=" + std::to_string(cols));
    const auto build = [&] {
        return BuildQdqResidualSections(rows, cols, live_producer);
    };
    test_helpers::InitializerData encoding;
    for (const std::string name : { "x", "rhs", "left", "right", "result", "joined" }) {
        encoding[name + "_scale"] = EncodeRealValues({ 0.125f }, ::spacemit::core::SpineDType::kFloat32);
        encoding[name + "_zp"]    = { 0 };
    }
    test_helpers::InitializerData inputs;
    for (int64_t i = 0; i < rows * cols * 2; ++i) {
        inputs["x"].push_back(static_cast<uint8_t>(i % 17 - 8));
    }
    for (int64_t i = 0; i < rows * cols; ++i) {
        inputs["rhs"].push_back(static_cast<uint8_t>(i % 11 - 5));
    }
    std::vector<float> expected;
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < 2 * cols; ++col) {
            expected.push_back(static_cast<int8_t>(inputs["x"][row * 2 * cols + col]) * .125f);
        }
        for (int64_t col = 0; col < cols; ++col) {
            expected.push_back(
                ((live_producer ? 2 : 1) * static_cast<int8_t>(inputs["x"][row * 2 * cols + cols + col]) +
                 static_cast<int8_t>(inputs["rhs"][row * cols + col])) *
                .125f);
        }
    }
    E2EModelRunner reference(build(), ModelPrecision::kQdqInt8, false, 1, "", encoding, inputs);
    reference.Predict();
    ASSERT_EQ(reference.OutputFloats(), expected);
    for (const int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE(threads);
        E2EModelRunner candidate(build(), ModelPrecision::kQdqInt8, true, threads, "", encoding, inputs);
        candidate.Predict();
        ASSERT_TRUE(candidate.IsSingleCinnRegion());
        EXPECT_EQ(candidate.OutputFloats(), expected);
    }
}

TEST(PointwiseStagingE2ETest, ResidualSectionsPreserveSiblingReadsAndTails) {
    // Independent holdout, wide direct case and inactive workers.
    for (const auto geometry : {
             std::pair<int64_t, int64_t>{ 257, 24  },
              { 512, 256 },
              { 3,   12  }
    }) {
        CheckResidualSectionOutputs(geometry.first, geometry.second, false);
    }
}

TEST(PointwiseStagingE2ETest, RepeatedDispatchPreservesProducerAndOutputTails) {
    // One worker needs multiple tiles to retain the producer in physical TCM.
    // The frontend companion asserts this Add actually selects staging at k>1.
    CheckResidualSectionOutputs(32769, 24, true);
}

TEST(TileCompilerE2ETcmConcatTest, InternalConcatUsesResidentGroupStorage) {
    for (const auto & geometry : {
             std::array<int64_t, 3>{ 55, 64, 64 },
              { 27, 48, 80 }
    }) {
        SCOPED_TRACE(::testing::Message()
                     << "spatial=" << geometry[0] << " branches=" << geometry[1] << "," << geometry[2]);
        const auto build = [&] {
            return BuildFireConcatConsumer(ModelPrecision::kF16, geometry[0], geometry[1], geometry[2]);
        };
        auto graph    = build();
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::SpacemiTK3Target(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads = 4;
        const auto lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);

        ::pir::Operation * concat = nullptr;
        for (const auto & group : lowered.bufferization.groups()) {
            for (auto * op : group.compute_ops) {
                if (op->name() == "pd_op.concat") {
                    concat = op;
                }
            }
        }
        ASSERT_NE(concat, nullptr);
        ASSERT_EQ(concat->num_results(), 1u);
        EXPECT_FALSE(lowered.bufferization.Contains(concat->result(0)));
        EXPECT_TRUE(lowered.bufferization.IsGroupLocalConcat(*concat));

        bool found_resident_group = false;
        for (const auto & group : lowered.bufferization.groups()) {
            const auto has = [&](const ::pir::Operation * op) {
                return std::find(group.compute_ops.begin(), group.compute_ops.end(), op) != group.compute_ops.end();
            };
            if (!has(concat)) {
                continue;
            }
            ASSERT_FALSE(found_resident_group);
            found_resident_group = true;
            for (const auto input : concat->operands_source()) {
                ASSERT_NE(input.defining_op(), nullptr);
                EXPECT_TRUE(has(input.defining_op())) << "each concat producer must write its group-local section";
            }
            ASSERT_EQ(concat->result(0).use_count(), 1u);
            const auto * consumer = concat->result(0).first_use().owner();
            EXPECT_TRUE(has(consumer)) << "the concat consumer must read the resident result in the same group";
            const auto concat_plan = ::cinn::hlir::framework::ReadOperationTilePlan(*concat);
            EXPECT_EQ(concat_plan.parallel_grid, 4U)
                << "the fused concat plan must use the group worker grid, not a cached singleton plan";
        }
        ASSERT_TRUE(found_resident_group) << "the benchmark must select the TCM concat path";
        const auto capabilities = ::cinn::hlir::framework::MakeTargetCapabilities(option.target);
        EXPECT_GT(lowered.local_scratch_bytes, 0u);
        EXPECT_LE(lowered.local_scratch_bytes, static_cast<size_t>(capabilities.PerCoreTcmBytes()));

        E2EModelRunner reference(build(), ModelPrecision::kF16, false, 1);
        E2EModelRunner candidate(build(), ModelPrecision::kF16, true, 4);
        ASSERT_TRUE(candidate.IsSingleCinnRegion());
        reference.Predict();
        candidate.Predict();
        EXPECT_TRUE(test_helpers::CompareOutputs(candidate.OutputFloats(), reference.OutputFloats(), 0.01f, 0.01f));
    }
}

TEST(TileCompilerE2EQuantizedBinaryTest, PublicArithmeticPreservesPerRowBroadcast) {
    for (const std::string operation : { "Add", "Mul", "Sub", "Div" }) {
        // SUB/DIV are deliberately left between explicit Q/DQ. Equal-shape
        // controls and either-side row scalars all remain numerical tests.
        for (int layout = 0; layout < 3; ++layout) {
            const bool        broadcast   = layout != 0;
            const bool        scalar_left = layout == 2;
            const std::string name        = "QdqBinary" + operation + "_layout" + std::to_string(layout);
            SCOPED_TRACE(name);
            const float                   output_scale = operation == "Mul" ? 0.015625f : 0.125f;
            test_helpers::InitializerData encoding;
            for (const std::string input : { "lhs", "rhs", "result" }) {
                encoding[input + "_scale"] = EncodeRealValues({ input == "result" ? output_scale : 0.125f },
                                                              ::spacemit::core::SpineDType::kFloat32);
                encoding[input + "_zp"]    = { 0 };
            }
            const auto build = [&] {
                return BuildQdqBinaryBlock(operation, broadcast, scalar_left);
            };
            E2EModelRunner reference(build(), ModelPrecision::kQdqInt8, false, 1, "", encoding);
            reference.Predict();
            const auto expected = reference.OutputFloats();
            ASSERT_EQ(expected.size(), 9u * 13u);
            if (broadcast && (operation == "Add" || operation == "Mul")) {
                EXPECT_NE(expected[0], expected[13]) << "row scalar data must make a stale-row read observable";
            }
            for (const int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE(threads);
                const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_" + name + "_t" + std::to_string(threads));
                E2EModelRunner candidate(build(), ModelPrecision::kQdqInt8, true, threads, dump.Path(), encoding);
                candidate.Predict();
                ASSERT_TRUE(candidate.IsSingleCinnRegion());
                const auto actual = candidate.OutputFloats();
                ASSERT_EQ(actual.size(), expected.size());
                for (size_t i = 0; i < actual.size(); ++i) {
                    EXPECT_FLOAT_EQ(actual[i], expected[i]) << "element " << i;
                }
            }
        }
    }
}

// Channel sections have contiguous columns but retain the parent's row
// pitch. Explicit Q and DQ must each observe every row and f16 Q keeps f32 scale.
TEST(TileCompilerE2EPreparedOutputTest, PerTensorQdqReadsChannelSections) {
    for (int mode = 0; mode < 3; ++mode) {
        const bool quantize    = mode != 2;
        const auto input_dtype = mode == 0 ? ::spacemit::core::SpineDType::kFloat32 :
                                 mode == 1 ? ::spacemit::core::SpineDType::kFloat16 :
                                             ::spacemit::core::SpineDType::kInt8;
        const auto output_dtype =
            quantize ? ::spacemit::core::SpineDType::kInt8 : ::spacemit::core::SpineDType::kFloat32;
        const auto build = [&] {
            SpineGraphTestBuilder builder("pointwise_2d_qdq_section");
            builder.AddInput("x", { 1, 3, 5, 17 }, input_dtype);
            builder.AddInitializer("scale", { 1 }, ::spacemit::core::SpineDType::kFloat32);
            builder.AddInitializer("zp", { 1 }, ::spacemit::core::SpineDType::kInt8);
            builder.AddTensor("prefix", { 1, 3, 5, 3 }, input_dtype);
            builder.AddTensor("section", { 1, 3, 5, 7 }, input_dtype);
            builder.AddTensor("suffix", { 1, 3, 5, 7 }, input_dtype);
            auto & split = builder.AddNode("section", "Split", { "x" }, { "prefix", "section", "suffix" });
            split.AddAttribute("axis", 3);
            split.AddAttribute("split", std::vector<int>{ 3, 7, 7 });
            builder.AddOutput("out", { 1, 3, 5, 7 }, output_dtype);
            builder.AddNode("boundary", quantize ? "QuantizeLinear" : "DequantizeLinear", { "section", "scale", "zp" },
                            { "out" });
            return builder.Build();
        };
        test_helpers::InitializerData parameters{
            { "scale", EncodeRealValues({ 0.125f }, ::spacemit::core::SpineDType::kFloat32) },
            { "zp", { 3 } }
        };
        std::vector<float>   values(3 * 5 * 17);
        std::vector<uint8_t> input;
        for (size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(static_cast<int>(i % 91) - 45) * (quantize ? 0.125f : 1.f);
        }
        if (quantize) {
            input = EncodeRealValues(values, input_dtype);
        } else {
            for (const auto value : values) {
                input.push_back(static_cast<uint8_t>(static_cast<int8_t>(value)));
            }
        }
        std::vector<float> expected;
        for (int row = 0; row < 15; ++row) {
            for (int col = 3; col < 10; ++col) {
                const auto value = values[row * 17 + col];
                expected.push_back(quantize ? std::nearbyint(value / 0.125f + 3.f) : (value - 3.f) * 0.125f);
            }
        }
        {
            auto                       graph     = build();
            const auto                 precision = quantize ? ModelPrecision::kQdqInt8 : ModelPrecision::kF32;
            test_helpers::E2EModelData data(*graph, precision, parameters,
                                            {
                                                { "x", input }
            });
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, data.initializers);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
            ::cinn::hlir::framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads            = 1;
            const auto lowered            = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            bool       has_offset_section = false;
            for (const auto & group : lowered.bufferization.groups()) {
                for (const auto * op : group.compute_ops) {
                    if (op->name() == (quantize ? "pd_op.quantize_linear" : "pd_op.dequantize_linear")) {
                        const auto & view =
                            lowered.bufferization.View(lowered.bufferization.ViewId(op->operand_source(0)));
                        EXPECT_EQ(view.offset_bytes, 3 * ::spacemit::core::SpineDTypeToBytes(input_dtype));
                        has_offset_section = true;
                    }
                }
            }
            EXPECT_TRUE(has_offset_section) << "the boundary must read the middle channel section";
            size_t boundaries = 0;
            for (const auto & function : lowered.module.functions()) {
                const auto calls = ::cinn::ir::ir_utils::CollectIRNodes(function, [&](const ::cinn::ir::Expr * value) {
                    const auto * call = value->As<::cinn::ir::Call>();
                    return call && call->name == (quantize ? "spe_quantize_2d" : "spe_dequantize_2d");
                });
                for (const auto & expression : calls) {
                    const auto * call = expression.As<::cinn::ir::Call>();
                    ++boundaries;
                    ASSERT_EQ(call->read_args.size(), 10U);
                    EXPECT_EQ(call->read_args[2].as_int64(), 17 * ::spacemit::core::SpineDTypeToBytes(input_dtype));
                    EXPECT_FALSE(call->read_args[6].is_constant() && call->read_args[6].as_int64() == 1)
                        << "the channel gap must be represented by a multirow boundary call";
                    EXPECT_EQ(call->read_args[8].type(), ::cinn::common::F32())
                        << "the scale value remains f32 even for f16 input";
                    EXPECT_EQ(call->read_args[9].type(), ::cinn::common::Int(32));
                }
            }
            EXPECT_GT(boundaries, 0U);
        }
        for (const int threads : test_helpers::kE2EThreadCounts) {
            SCOPED_TRACE("mode=" + std::to_string(mode) + " threads=" + std::to_string(threads));
            const test_helpers::ScopedDumpPrefix dump("pointwise_2d_qdq_section");
            E2EModelRunner runner(build(), quantize ? ModelPrecision::kQdqInt8 : ModelPrecision::kF32, true, threads,
                                  dump.Path(), parameters,
                                  {
                                      { "x", input }
            });
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.RebindOutputBuffers(0xa5);
            runner.Predict();
            EXPECT_EQ(runner.OutputFloats(), expected);
        }
    }
}

TEST(TileCompilerE2EViewTest, NativeDequantizeWritesConcatSections) {
    // NCW branches have different pitches after concat. N > 1 and unequal
    // tails exercise outer loops and prevent flattening across channel gaps.
    const int64_t                 batch = 2, channels = 7;
    const std::vector<int64_t>    widths{ 17, 9, 3 };
    const int64_t                 total_width = 29;
    const std::vector<float>      scales{ 0.125f, 0.25f, 0.5f };
    const std::vector<int8_t>     zero_points{ -3, 5, 11 };
    test_helpers::InitializerData parameters, inputs;
    for (size_t branch = 0; branch < widths.size(); ++branch) {
        const auto suffix            = std::to_string(branch);
        parameters["scale" + suffix] = EncodeRealValues({ scales[branch] }, ::spacemit::core::SpineDType::kFloat32);
        parameters["zp" + suffix]    = { static_cast<uint8_t>(zero_points[branch]) };
        inputs["x" + suffix].resize(batch * channels * widths[branch]);
    }
    const auto build = [&] {
        return BuildNativeDequantizeConcat(batch, channels, widths);
    };
    {
        auto                       graph = build();
        test_helpers::E2EModelData data(*graph, ModelPrecision::kF32, parameters, inputs);
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, data.initializers);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads      = 4;
        const auto lowered      = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        size_t     concat_count = 0;
        for (const auto & group : lowered.bufferization.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() != "pd_op.concat") {
                    continue;
                }
                ++concat_count;
                EXPECT_TRUE(lowered.bufferization.Copies(op).empty())
                    << "pitched DQ writers must eliminate concat's separate read/write pass";
                const auto & out    = lowered.bufferization.View(lowered.bufferization.ViewId(op->result(0)));
                int64_t      prefix = 0;
                for (const auto input : op->operands_source()) {
                    const auto & view = lowered.bufferization.View(lowered.bufferization.ViewId(input));
                    EXPECT_EQ(view.buffer_id, out.buffer_id);
                    EXPECT_EQ(view.strides_elements, out.strides_elements);
                    EXPECT_EQ(view.offset_bytes, out.offset_bytes + prefix * sizeof(float));
                    prefix += view.shape.back();
                }
                EXPECT_EQ(prefix, total_width);
            }
        }
        EXPECT_EQ(concat_count, 1U);
    }
    for (const int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE(threads);
        const test_helpers::ScopedDumpPrefix dump("native_dq_concat_sections");
        E2EModelRunner runner(build(), ModelPrecision::kF32, true, threads, dump.Path(), parameters, inputs);
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        for (size_t generation = 0; generation < 2; ++generation) {
            std::vector<float> expected(batch * channels * total_width);
            int64_t            prefix = 0;
            for (size_t branch = 0; branch < widths.size(); ++branch) {
                auto & bytes = inputs.at("x" + std::to_string(branch));
                for (size_t i = 0; i < bytes.size(); ++i) {
                    const int8_t code = static_cast<int>((i * 7 + branch * 13 + generation * 19) % 199) - 99;
                    bytes[i]          = static_cast<uint8_t>(code);
                    const auto row = i / widths[branch], col = i % widths[branch];
                    expected[row * total_width + prefix + col] = (code - zero_points[branch]) * scales[branch];
                }
                runner.RebindInputBuffer("x" + std::to_string(branch), bytes);
                prefix += widths[branch];
            }
            runner.RebindOutputBuffers(generation == 0 ? 0xa5 : 0x5a);
            runner.Predict();
            EXPECT_EQ(runner.OutputFloats(), expected)
                << "every branch must use its own scale and zero point at the destination pitch";
        }
    }
}

TEST(TileCompilerE2EViewTest, DequantizeConcatPreservesOutputAnchorsAndConsumerLayout) {
    for (const bool exported : { false, true }) {
        SCOPED_TRACE(exported);
        SpineGraphTestBuilder builder("dq_concat_guard");
        builder.AddInput("x", { 2, 3, 5 }, ::spacemit::core::SpineDType::kInt8);
        builder.AddInput("prefix", { 2, 3, 2 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddInitializer("scale", { 1 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddInitializer("zp", { 1 }, ::spacemit::core::SpineDType::kInt8);
        builder.AddTensor("dq", { 2, 3, 5 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddNode("dq", "DequantizeLinear", { "x", "scale", "zp" }, { "dq" });
        builder.AddOutput("concat", { 2, 3, 7 }, ::spacemit::core::SpineDType::kFloat32);
        builder.AddNode("concat", "Concat", { "prefix", "dq" }, { "concat" }).AddAttribute("axis", 2);
        if (exported) {
            builder.AddOutput("dq", { 2, 3, 5 }, ::spacemit::core::SpineDType::kFloat32);
        } else {
            // Axis 1 requires the entire CW suffix to be contiguous. A concat
            // section has a gap after W=5, so the side reader vetoes redirect.
            builder.AddOutput("side", { 2, 3, 5 }, ::spacemit::core::SpineDType::kFloat32);
            builder.AddNode("side", "Softmax", { "dq" }, { "side" }).AddAttribute("axis", 1);
        }
        auto                       graph = builder.Build();
        test_helpers::E2EModelData data(
            *graph, ModelPrecision::kF32,
            {
                { "scale", EncodeRealValues({ 0.125f }, ::spacemit::core::SpineDType::kFloat32) },
                { "zp", { 3 } }
        },
            { { "x", std::vector<uint8_t>(30) } });
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, data.initializers);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads        = 4;
        const auto lowered        = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        size_t     guarded_copies = 0;
        for (const auto & group : lowered.bufferization.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() != "pd_op.concat") {
                    continue;
                }
                for (const auto & copy : lowered.bufferization.Copies(op)) {
                    const auto & source = lowered.bufferization.View(copy.source);
                    if (source.shape != std::vector<int64_t>{ 2, 3, 5 }) {
                        continue;
                    }
                    ++guarded_copies;
                    EXPECT_EQ(source.strides_elements, (std::vector<int64_t>{ 15, 5, 1 }));
                }
            }
        }
        EXPECT_EQ(guarded_copies, 1U)
            << "writer capability must not override an output anchor or a layout-sensitive side consumer";
    }
}

TEST(TileCompilerE2EViewTest, SliceRetainsOffsetsAndMaterializesIncompatibleSpatialPitch) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        // The alias case keeps the source pitch; the materialized case crosses
        // the spatial pitch and must copy. Both carry the same oracle.
        for (const auto scenario : { ViewCase::kStaticSliceAlias, ViewCase::kStaticSliceMaterialized }) {
            SCOPED_TRACE(static_cast<int>(scenario));
            const auto & spec  = DescribeViewCase(scenario);
            const auto & shape = spec.shape;
            const int    axis  = spec.axis;
            const auto   build = [&] {
                return BuildViewBlock(precision, scenario);
            };
            const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                   ::spacemit::core::SpineDType::kFloat32;
            const auto probe = build();
            const auto data  = BuildViewBlockInitializerData(*probe);
            const auto input = test_helpers::BufferToFloat(
                test_helpers::PatternBuffer(::spacemit::core::ShapeSize(shape), dtype), dtype);
            auto out_shape  = shape;
            out_shape[axis] = spec.length;
            {
                std::vector<float> expected(::spacemit::core::ShapeSize(out_shape));
                for (size_t i = 0; i < expected.size(); ++i) {
                    size_t rest = i, source = 0, stride = 1;
                    for (int dim = static_cast<int>(shape.size()) - 1; dim >= 0; --dim) {
                        const size_t coordinate = rest % out_shape[dim];
                        rest /= out_shape[dim];
                        source += (coordinate + (dim == axis ? 1 : 0)) * stride;
                        stride *= shape[dim];
                    }
                    expected[i] = 2.f * input[source];
                }
                CheckAcrossThreads("Slice_axis" + std::to_string(axis) + "_rank" + std::to_string(shape.size()),
                                   precision, expected, build, data);
            }
        }
    }
}

TEST(TileCompilerE2EViewTest, DetectionTransposePreservesBothOuterCoordinates) {
    for (const auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        const auto input = test_helpers::BufferToFloat(test_helpers::PatternBuffer(2 * 3 * 5 * 7, dtype), dtype);
        std::vector<float> expected(input.size());
        // The independent row-major oracle distinguishes both outer axes and
        // both transposed dimensions; no lowering descriptor computes it.
        for (int n = 0; n < 2; ++n) {
            for (int outer = 0; outer < 3; ++outer) {
                for (int row = 0; row < 5; ++row) {
                    for (int col = 0; col < 7; ++col) {
                        expected[((n * 3 + outer) * 7 + col) * 5 + row] = input[((n * 3 + outer) * 5 + row) * 7 + col];
                    }
                }
            }
        }
        const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_detection_transpose");
        for (int threads : test_helpers::kE2EThreadCounts) {
            E2EModelRunner runner(BuildViewBlock(precision, ViewCase::kAdjacentAxisTranspose), precision, true, threads,
                                  dump.Path());
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.Predict();
            EXPECT_EQ(runner.OutputFloats(), expected);
        }
    }
}

TEST(TileCompilerE2EDepthToSpaceTest, PermutationIsBitExactWithMultipleWorkers) {
    struct Scenario {
        ::spacemit::core::SpineDType dtype;
        bool                         nhwc;
        int64_t                      block;
        const char *                 mode;
    };

    // Four semantic mappings plus each additional ABI payload width/type. Avoid
    // a redundant Cartesian product: all cases retain N=2, Cout=3 and four workers.
    const Scenario cases[] = {
        { ::spacemit::core::SpineDType::kFloat32, false, 2, "DCR" },
        { ::spacemit::core::SpineDType::kFloat16, false, 3, "CRD" },
        { ::spacemit::core::SpineDType::kFloat16, true,  3, "DCR" },
        { ::spacemit::core::SpineDType::kFloat32, true,  2, "CRD" },
        { ::spacemit::core::SpineDType::kInt8,    true,  2, "CRD" },
        { ::spacemit::core::SpineDType::kUInt8,   false, 2, "DCR" },
        { ::spacemit::core::SpineDType::kInt32,   true,  2, "DCR" },
    };
    for (const auto & scenario : cases) {
        const auto        dtype = scenario.dtype;
        const bool        nhwc  = scenario.nhwc;
        const int64_t     block = scenario.block;
        const std::string mode  = scenario.mode;
        SCOPED_TRACE(mode + (nhwc ? " NHWC " : " NCHW ") + std::to_string(block));
        const size_t         bytes = ::spacemit::core::SpineDTypeToBytes(dtype);
        const int64_t        ci    = 3 * block * block;
        std::vector<uint8_t> input(2 * ci * 3 * 5 * bytes), expected(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = static_cast<uint8_t>(i * 37 + i / 251);
        }
        // Inverse ONNX coordinate oracle, independent of lowering's width-copy loop.
        for (int64_t n = 0; n < 2; ++n) {
            for (int64_t c = 0; c < 3; ++c) {
                for (int64_t y = 0; y < 3 * block; ++y) {
                    for (int64_t x = 0; x < 5 * block; ++x) {
                        const int64_t q   = (y % block) * block + x % block;
                        const int64_t ic  = mode == "DCR" ? q * 3 + c : c * block * block + q;
                        const int64_t src = nhwc ? ((n * 3 + y / block) * 5 + x / block) * ci + ic :
                                                   ((n * ci + ic) * 3 + y / block) * 5 + x / block;
                        const int64_t dst = nhwc ? ((n * 3 * block + y) * 5 * block + x) * 3 + c :
                                                   ((n * 3 + c) * 3 * block + y) * 5 * block + x;
                        std::memcpy(expected.data() + dst * bytes, input.data() + src * bytes, bytes);
                    }
                }
            }
        }
        E2EModelRunner runner(BuildDepthToSpace(dtype, block, mode, nhwc), ModelPrecision::kF32, true, 4, "",
                              {
        },
                              { { "x", input } });
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.RebindOutputBuffers(0xa5);
        runner.Predict();
        EXPECT_EQ(runner.OutputBytes(), expected);
    }
}

TEST(TileCompilerE2ETest, SoftmaxColumnBlocksPreserveOuterSlicesAndTail) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        // Non-divisible columns require a short final workspace block. A
        // leading-axis case also exercises the same bounded CN lowering.
        for (const auto & shape : {
                 ::spacemit::core::SpineDims{ 2, 3, 16, 8403 },
                 ::spacemit::core::SpineDims{ 16, 73 }
        }) {
            const int     axis  = shape.size() == 4 ? 2 : 0;
            const int64_t outer = shape.size() == 4 ? 6 : 1, c = 16, inner = shape.back();
            const auto    dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                                      ::spacemit::core::SpineDType::kFloat32;
            const auto    input = test_helpers::BufferToFloat(
                test_helpers::PatternBuffer(::spacemit::core::ShapeSize(shape), dtype), dtype);
            std::vector<float> expected(input.size());
            for (int64_t b = 0; b < outer; ++b) {
                for (int64_t column = 0; column < inner; ++column) {
                    double sum = 0;
                    for (int64_t row = 0; row < c; ++row) {
                        sum += std::exp(input[(b * c + row) * inner + column]);
                    }
                    for (int64_t row = 0; row < c; ++row) {
                        const auto index = (b * c + row) * inner + column;
                        expected[index]  = std::exp(input[index]) / sum;
                    }
                }
            }
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_softmax_" + std::to_string(shape.size()));
            std::vector<uint8_t>                 first;
            for (int threads : test_helpers::kE2EThreadCounts) {
                E2EModelRunner runner(BuildSoftmaxSingleOp(precision, shape, axis), precision, true, threads,
                                      dump.Path());
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                runner.Predict();
                ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(), expected, 1e-4, 1e-3));
                if (threads == 1) {
                    first = runner.OutputBytes();
                } else {
                    EXPECT_EQ(first, runner.OutputBytes());
                }
            }
        }
    }
}

void CheckYoloDecodeWholeOperator(bool concat_input) {
    // Four projection bins and fourteen batch/position pairs expose channel,
    // batch and worker tails without requiring a detector-sized fixture.
    constexpr int64_t n = 2, g = 4, x = 4, c = 3, f = 7;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        const auto build = [&] {
            return BuildYoloDecodeBlock(precision, concat_input);
        };
        test_helpers::InitializerData payloads;
        const auto                    integers = [&](const char * name, std::vector<int64_t> values) {
            auto & bytes = payloads[name];
            bytes.resize(values.size() * sizeof(int64_t));
            std::memcpy(bytes.data(), values.data(), bytes.size());
        };
        integers("sections", { g * x, c });
        integers("shape1", { n, g, x, f });
        integers("shape2", { n, g, f });
        integers("slice_axis", { 1 });
        integers("slice_start", { 0 });
        integers("slice_middle", { g / 2 });
        integers("slice_end", { g });
        payloads["pre_scale"]    = test_helpers::PatternBuffer(1, dtype, .75f, .75f);
        payloads["post_bias"]    = test_helpers::PatternBuffer(1, dtype, .125f, .125f);
        payloads["projection"]   = test_helpers::PatternBuffer(x, dtype, -.25f, 2.75f, 3);
        payloads["left_offset"]  = test_helpers::PatternBuffer(g / 2 * f, dtype, -.2f, .3f, 2);
        payloads["right_offset"] = test_helpers::PatternBuffer(n * g / 2, dtype, .4f, .9f, 5);
        payloads["divisor"]      = test_helpers::PatternBuffer(1, dtype, 3.f, 3.f);
        payloads["scale"]        = test_helpers::PatternBuffer(f, dtype, .5f, 1.5f, 4);
        // DefaultImpl's unobserved view buffers are corrupted for this graph:
        // its softmax becomes uniform and final concat reads stale raw data.
        // Exporting all intermediates makes every DefaultImpl stage agree with
        // this oracle. Keep the test independent of that legacy reuse path and
        // preserve rounding at each original operator's output boundary.
        const auto narrow        = [&](float value) {
            return dtype == ::spacemit::core::SpineDType::kFloat16 ? Ort::Float16_t(value).ToFloat() : value;
        };
        const auto values = [&](const char * name) {
            return test_helpers::BufferToFloat(payloads.at(name), dtype);
        };
        const auto                    raw_bytes = test_helpers::PatternBuffer(n * (g * x + c) * f, dtype);
        auto                          raw       = test_helpers::BufferToFloat(raw_bytes, dtype);
        test_helpers::InitializerData inputs;
        if (concat_input) {
            const size_t bytes = raw_bytes.size() / raw.size();
            auto &       left  = inputs["input_left"];
            auto &       right = inputs["input_right"];
            for (int64_t row = 0; row < n * (g * x + c); ++row) {
                left.insert(left.end(), raw_bytes.begin() + row * f * bytes, raw_bytes.begin() + (row * f + 3) * bytes);
                right.insert(right.end(), raw_bytes.begin() + (row * f + 3) * bytes,
                             raw_bytes.begin() + (row + 1) * f * bytes);
            }
        }
        const auto pre_scale = values("pre_scale"), post_bias = values("post_bias");
        const auto projection = values("projection"), left_offset = values("left_offset");
        const auto right_offset = values("right_offset"), divisor = values("divisor"), scale = values("scale");
        for (auto & value : raw) {
            value = narrow(value * pre_scale[0]);
        }
        std::vector<float> distances(n * g * f), expected(n * (g + c) * f);
        for (int64_t batch = 0; batch < n; ++batch) {
            for (int64_t geometry = 0; geometry < g; ++geometry) {
                for (int64_t position = 0; position < f; ++position) {
                    std::vector<float> logits(x), exponentials(x);
                    for (int64_t bin = 0; bin < x; ++bin) {
                        logits[bin] = raw[(batch * (g * x + c) + geometry * x + bin) * f + position];
                    }
                    const float maximum     = *std::max_element(logits.begin(), logits.end());
                    float       denominator = 0.f;
                    for (int64_t bin = 0; bin < x; ++bin) {
                        exponentials[bin] = std::exp(logits[bin] - maximum);
                        denominator += exponentials[bin];
                    }
                    float projected = 0.f;
                    for (int64_t bin = 0; bin < x; ++bin) {
                        const float probability = narrow(exponentials[bin] / denominator);
                        projected += probability * projection[bin];
                    }
                    distances[(batch * g + geometry) * f + position] = narrow(projected);
                }
            }
            for (int64_t position = 0; position < f; ++position) {
                for (int64_t coordinate = 0; coordinate < g / 2; ++coordinate) {
                    const float left  = narrow(left_offset[coordinate * f + position] -
                                               distances[(batch * g + coordinate) * f + position]);
                    const float right = narrow(right_offset[batch * (g / 2) + coordinate] +
                                               distances[(batch * g + g / 2 + coordinate) * f + position]);
                    const float size = narrow(right - left), sum = narrow(left + right);
                    const float center                                              = narrow(sum / divisor[0]);
                    expected[(batch * (g + c) + coordinate) * f + position]         = narrow(center * scale[position]);
                    expected[(batch * (g + c) + g / 2 + coordinate) * f + position] = narrow(size * scale[position]);
                }
                for (int64_t category = 0; category < c; ++category) {
                    const float logit = raw[(batch * (g * x + c) + g * x + category) * f + position];
                    expected[(batch * (g + c) + g + category) * f + position] = narrow(1.f / (1.f + std::exp(-logit)));
                }
            }
        }
        for (auto & value : expected) {
            value = narrow(value + post_bias[0]);
        }
        std::vector<uint8_t> single_thread;
        for (int threads : { 1, 3 }) {
            SCOPED_TRACE("precision=" + std::to_string(static_cast<int>(precision)) +
                         " threads=" + std::to_string(threads));
            auto graph    = build();
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, payloads);
            ::cinn::tile_compiler::RunPassesFrontendStructure(imported.program.get(), imported.outputs,
                                                              &imported.quantization_context, &imported.initializers);
            size_t fused = 0;
            for (auto & op : *imported.program->block()) {
                fused += op.name() == "pd_op.yolo_decode";
            }
            ASSERT_EQ(fused, 1u);
            ::cinn::hlir::framework::TileCompilerOption option;
            option.target =
                ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
            option.num_threads = threads;
            auto   lowered     = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
            size_t groups = 0, whole_groups = 0;
            for (auto & op : *imported.program->block()) {
                if (!op.isa<paddle::dialect::ParallelDispatchOp>()) {
                    continue;
                }
                ++groups;
                auto kind = op.attribute("execution_kind");
                if (kind && kind.dyn_cast<::pir::StrAttribute>().AsString() == "whole_operator") {
                    ++whole_groups;
                }
            }
            EXPECT_EQ(whole_groups, 1u);
            if (!concat_input) {
                EXPECT_EQ(groups, 3u) << "producer and consumer must remain separate from the complete operator";
            } else {
                const auto &            plan    = lowered.bufferization;
                const ::pir::Operation *decoder = nullptr, *concat = nullptr;
                for (const auto & group : plan.groups()) {
                    for (const auto * op : group.compute_ops) {
                        if (op->name() == "pd_op.yolo_decode") {
                            decoder = op;
                        }
                        if (op->name() == "pd_op.concat") {
                            concat = op;
                        }
                    }
                }
                ASSERT_NE(decoder, nullptr);
                ASSERT_NE(concat, nullptr);
                EXPECT_EQ(plan.ViewId(decoder->operand_source(0)), plan.ViewId(concat->result(0)));
                const auto & raw_view = plan.View(plan.ViewId(decoder->operand_source(0)));
                EXPECT_EQ(raw_view.strides_elements[2], 1);
                EXPECT_EQ(raw_view.strides_elements[1], f);
                EXPECT_TRUE(plan.Copies(decoder).empty());
                EXPECT_TRUE(plan.Copies(concat).empty())
                    << "connected groups let independent producers write their own concat sections directly";
                // The shared fixture concatenates positions on its last axis.
                int64_t prefix = 0;
                for (const auto input : concat->operands_source()) {
                    const auto & section = plan.View(plan.ViewId(input));
                    EXPECT_EQ(section.buffer_id, raw_view.buffer_id);
                    EXPECT_EQ(section.offset_bytes,
                              raw_view.offset_bytes + prefix * raw_view.strides_elements[2] * raw_view.dtype.bytes());
                    EXPECT_EQ(section.strides_elements, raw_view.strides_elements);
                    prefix += section.shape[2];
                }
                EXPECT_EQ(prefix, raw_view.shape[2]);
                const auto accepts = [&](uint32_t slot, ::spacemit::core::SpineDims shape, std::vector<int64_t> strides,
                                         bool output = false) {
                    return ::cinn::hlir::spe::AcceptsSectionStorage(*decoder, slot, output, raw_view.dtype, shape,
                                                                    strides);
                };
                EXPECT_TRUE(accepts(0, { n, g * x + c, f }, { 500, f, 1 }));
                EXPECT_FALSE(accepts(0, { n, g * x + c, f }, { 500, f + 1, 1 }));
                EXPECT_TRUE(accepts(0, { n, 1, f }, { 500, 99, 1 }));
                EXPECT_TRUE(accepts(2, { n, g / 2, f }, { 500, 99, 2 }));
                EXPECT_TRUE(accepts(0, { n, g + c, f }, { 500, 99, 2 }, true));
            }
            ::cinn::backends::SpineEmitCHostConfig config;
            config.region_id = 1;
            config.grid_size = threads;
            SpineArchInfoDef arch{ .value = 0 };
            SpineCoreInfo::GetSpineCoreArchInfo(
                arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
            config.arch                     = arch.value;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.initializers.size();
            config.output_tensor_count      = imported.outputs.size();
            ::cinn::backends::CodeGenCSpine codegen(option.target);
            const auto                      unit =
                codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
            const auto source = SpineEmitCText(unit);
            // The descriptor types and the call-site helpers have exactly one
            // definition -- the shared runtime context header -- so the
            // generated header includes it and the sources declare none of it.
            EXPECT_NE(unit.header.find("#include \"spine_compiler_runtime_context.h\""), std::string::npos);
            for (const auto * definition : { "enum class SpineDType :", "struct SpineMemref {", "SpineTemp(T&& value)",
                                             "MakeSpineUnaryConfig(spe_unary_op op" }) {
                EXPECT_EQ(source.find(definition), std::string::npos) << "redefined: " << definition;
            }
            // Both entry points are declared once, called once, and only inside
            // their registered namespace: the call site's context slot is a local
            // the generated ForwardPrepare filled, so Forward never receives the
            // runtime context itself.
            const auto declaration = source.find("void YoloDecodeForward(");
            ASSERT_NE(declaration, std::string::npos);
            EXPECT_EQ(source.find("void YoloDecodeForward(", declaration + 1), std::string::npos);
            const auto prepare_declaration = source.find("int32_t YoloDecodePrepare(");
            ASSERT_NE(prepare_declaration, std::string::npos);
            EXPECT_EQ(source.find("int32_t YoloDecodePrepare(", prepare_declaration + 1), std::string::npos);
            EXPECT_NE(source.find("namespace mlir::speir::speoperator"), std::string::npos);
            EXPECT_NE(source.find("mlir::speir::speoperator::YoloDecodePrepare(runtime, 0ll,"), std::string::npos);
            EXPECT_NE(source.find("mlir::speir::speoperator::YoloDecodeForward(ctx, operator_ctx_0,"),
                      std::string::npos);
            // The site's slot is pinned in a local, checked for null and captured
            // by the launch lambda, exactly like the two executor-owned tables.
            EXPECT_NE(source.find("void* operator_ctx_0 = runtime->contrib_operator_ctx[0];"), std::string::npos);
            EXPECT_NE(source.find("if (runtime->contrib_operator_ctx[0] == nullptr) return -1;"), std::string::npos);
            EXPECT_EQ(source.find("extern \"C\" void YoloDecodeForward"), std::string::npos);
            EXPECT_NE(source.find("spe_binary_2d"), std::string::npos);
            E2EModelRunner tile(build(), precision, true, threads, "", payloads, inputs);
            ASSERT_TRUE(tile.IsSingleCinnRegion());
            tile.RebindOutputBuffers(0xff);
            tile.Predict();
            // Existing end-to-end dtype tolerances also accommodate kernel
            // transcendental approximations and fp16 internal rounding.
            const double tolerance = precision == ModelPrecision::kF16 ? 5e-2 : 1e-3;
            ASSERT_TRUE(test_helpers::CompareOutputs(tile.OutputFloats(), expected, tolerance, tolerance));
            if (threads == 1) {
                single_thread = tile.OutputBytes();
            } else {
                EXPECT_EQ(tile.OutputBytes(), single_thread);
            }
        }
    }
}

TEST(TileCompilerE2ETest, YoloDecodeWholeOperatorMatchesDecomposedReference) {
    CheckYoloDecodeWholeOperator(false);
}

TEST(TileCompilerE2ETest, YoloDecodeConsumesCompleteConcatDestination) {
    CheckYoloDecodeWholeOperator(true);
}

// The EP's layout transform restores NCHW in front of every detector branch's
// flattening reshape. That transpose only exists because the decoder's raw was
// declared channel-major: the same bytes are already its position-major raw once
// the reshape stops merging the spatial axes first. The rewrite therefore moves
// no data, and the frontend-derived graph is compared against the channel-major
// one the oracle test above already validates.
//
// The two graphs are decoded by different kernels -- the channel-major one
// vectorizes across positions and the position-major one works along a position's
// bins and channels -- so they agree to the tolerance that policy grants, not bit
// for bit. The reference itself is unaffected: this compares two compiled graphs
// over identical input bytes.
void CheckYoloDecodeRestoredTranspose(int64_t branches) {
    constexpr int64_t          n = 2, g = 4, x = 4, c = 3, f = 7;
    const std::vector<int64_t> widths = branches == 1 ? std::vector<int64_t>{ f } : std::vector<int64_t>{ 3, 2, 2 };
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        // Both graphs take the same initializer payloads, so the comparison does
        // not depend on which values these are -- only on the layouts differing.
        test_helpers::InitializerData payloads = BuildYoloDecodeShapeData();
        // Unity pre-scale: only the channel-major graph applies it, so the two
        // graphs must start from the same raw values.
        payloads["pre_scale"]                  = test_helpers::PatternBuffer(1, dtype, 1.f, 1.f);
        payloads["post_bias"]                  = test_helpers::PatternBuffer(1, dtype, .125f, .125f);
        payloads["projection"]                 = test_helpers::PatternBuffer(x, dtype, -.25f, 2.75f, 3);
        payloads["left_offset"]                = test_helpers::PatternBuffer(g / 2 * f, dtype, -.2f, .3f, 2);
        payloads["right_offset"]               = test_helpers::PatternBuffer(n * g / 2, dtype, .4f, .9f, 5);
        payloads["divisor"]                    = test_helpers::PatternBuffer(1, dtype, 3.f, 3.f);
        payloads["scale"]                      = test_helpers::PatternBuffer(f, dtype, .5f, 1.5f, 4);
        const auto raw_bytes                   = test_helpers::PatternBuffer(n * (g * x + c) * f, dtype);

        // The branch inputs hold their slice of the raw in the rank-four NHWC
        // order the restore transpose reads: [N, 1, W_i, C].
        const auto          element = dtype == ::spacemit::core::SpineDType::kFloat16 ? 2 : 4;
        std::vector<size_t> prefix(widths.size(), 0);
        for (size_t i = 1; i < widths.size(); ++i) {
            prefix[i] = prefix[i - 1] + static_cast<size_t>(widths[i - 1]);
        }
        test_helpers::InitializerData inputs;
        for (size_t branch = 0; branch < widths.size(); ++branch) {
            auto & bytes = inputs["branch" + std::to_string(branch)];
            // [N, 1, W_i, C] is position-major within a batch: the position runs
            // before the channel, which is what makes the restore transpose read
            // this slice straight back into the raw's channel-major order.
            for (int64_t batch = 0; batch < n; ++batch) {
                for (int64_t position = 0; position < widths[branch]; ++position) {
                    for (int64_t channel = 0; channel < g * x + c; ++channel) {
                        const auto at = (static_cast<size_t>(batch * (g * x + c) + channel) * f + prefix[branch] +
                                         static_cast<size_t>(position)) *
                                        element;
                        bytes.insert(bytes.end(), raw_bytes.begin() + at, raw_bytes.begin() + at + element);
                    }
                }
            }
        }

        std::vector<uint8_t> reference, subject;
        for (int threads : test_helpers::kE2EThreadCounts) {
            SCOPED_TRACE("precision=" + std::to_string(static_cast<int>(precision)) +
                         " threads=" + std::to_string(threads));
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_decode_restored_transpose");
            {
                E2EModelRunner runner(BuildYoloDecodeBlock(precision, false), precision, true, threads, dump.Path(),
                                      payloads,
                                      {
                                          { "input", raw_bytes }
                });
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                runner.RebindOutputBuffers(0xa5);
                runner.Predict();
                reference = runner.OutputBytes();
            }
            {
                E2EModelRunner runner(BuildYoloDecodeTransposeBlock(precision, branches), precision, true, threads,
                                      dump.Path(), payloads, inputs);
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                runner.RebindOutputBuffers(0xa5);
                runner.Predict();
                subject = runner.OutputBytes();
            }
            // The two graphs decode with different vectorizations, so they agree
            // to the tolerance the decoder's own oracle test grants rather than
            // bit for bit; fp16 rounds inside both, f32 only in the reference.
            const double tolerance = precision == ModelPrecision::kF16 ? 5e-2 : 1e-3;
            EXPECT_TRUE(test_helpers::CompareOutputs(test_helpers::BufferToFloat(subject, dtype),
                                                     test_helpers::BufferToFloat(reference, dtype), tolerance,
                                                     tolerance))
                << "the frontend's layout rewrite must not change what the decoder computes";
        }
    }
}

// The two graphs only differ once the frontend drops the restore transposes, and
// that rewrite is not in the shipped pipeline (see
// doc/tile_compiler/operator_call.md): with it off both graphs decode
// channel-major and this would compare a graph with itself. Enable both together.
TEST(TileCompilerE2ETest, DISABLED_YoloDecodeRestoredTransposeMatchesTheChannelMajorGraph) {
    CheckYoloDecodeRestoredTranspose(3);
    CheckYoloDecodeRestoredTranspose(1);
}

TEST(TileCompilerE2ETest, ConvSwishResidualPreservesHaloAcrossThreads) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto build = [&] {
            return BuildConvSwishResidual(precision);
        };
        E2EModelRunner reference(build(), precision, false, 1);
        reference.Predict();
        CheckAcrossThreads("ConvSwishResidual", precision, reference.OutputFloats(), build);
    }
}

// The tile compiler's host-side fan-out is a compile-TIME knob: it may change
// how long a region takes to compile, never what it compiles. Driving one model
// through the same path with one compile thread and with several and comparing
// the OUTPUT BYTES is the end-to-end form of that contract (grouping, tile plans,
// scratch layout, argument table, kernel ABI, numerics). Variable names are
// explicitly not part of it, so this compares results, not artifacts.
//
// Two shapes are covered on purpose: a fused multi-op chain, and a block that
// splits into many groups (YoloV8Block: 7) so the fan-out really has several
// concurrent tasks instead of a single inline one.

// A quantized unary site must ask the library for its TABLE implementation and a
// floating-point one must not. The table is the same polynomial the per-element
// path evaluates, but evaluated once per int8 code and then gathered, so an int8
// site gets bit-identical output for ~7 vector instructions per VLEN instead of
// ~45; a float site would instead get a DIFFERENT approximation, which is why the
// flag is gated on the site being quantized rather than on the op. This is not a
// micro-optimization: activations are emitted once per graph activation, and the
// per-element path measured about 3x the DefaultImpl backend's on yolov8n.q.
TEST(TileCompilerE2EUnaryConfigTest, QuantizedSitesAskForTheTableImplementation) {
    const auto source_for = [](ModelPrecision precision) {
        auto       graph     = BuildEfficientNetBlock(precision);
        const bool quantized = precision == ModelPrecision::kQdqInt8;
        auto       imported  = ::cinn::tile_compiler::SpineGraphImporter::Import(
            *graph, quantized ? test_helpers::InitializerData(BuildQdqModelInitializerData(*graph)) :
                                       test_helpers::InitializerData{});
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        ::cinn::hlir::framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads = 1;
        auto lowered       = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
        ::cinn::backends::SpineEmitCHostConfig config;
        config.region_id = 1;
        config.grid_size = 1;
        SpineArchInfoDef arch{ .value = 0 };
        SpineCoreInfo::GetSpineCoreArchInfo(
            arch, SpineCoreArchID(spert::backend_info(option.target.backend_handle()).core_arch_id));
        config.arch                     = arch.value;
        config.input_tensor_count       = imported.inputs.size();
        config.initializer_tensor_count = imported.initializers.size();
        config.output_tensor_count      = imported.outputs.size();
        ::cinn::backends::CodeGenCSpine codegen(option.target);
        return codegen.CompileSpine(lowered.module, ::cinn::backends::BuildSpineEmitCRequest(lowered, config));
    };
    const auto occurrences = [](const std::string & source, const std::string & needle) {
        size_t count = 0, at = 0;
        while ((at = source.find(needle, at)) != std::string::npos) {
            ++count;
            at += needle.size();
        }
        return count;
    };
    const std::string table = "MakeSpineUnaryConfig(spe_unary_op::Swish, 0.0f, 0.0f, 1.0f, 0.0f, " +
                              std::to_string(::cinn::hlir::spe::kSpeUnaryTableMode) + ")";
    const std::string elementwise = "MakeSpineUnaryConfig(spe_unary_op::Swish, 0.0f, 0.0f, 1.0f, 0.0f, 0)";
    // Quantized Swish sites remain integer, including the retained SE chain.
    // Floating sites keep their separate per-element policy.
    const auto        quantized   = SpineEmitCText(source_for(ModelPrecision::kQdqInt8));
    EXPECT_GT(occurrences(quantized, table), 0u) << "an int8 swish must take the table implementation";
    const auto floating = SpineEmitCText(source_for(ModelPrecision::kF32));
    EXPECT_GT(occurrences(floating, elementwise), 0u) << "a float swish must keep the per-element implementation";
    EXPECT_EQ(occurrences(floating, table), 0u) << "mode 1 means a different approximation outside the int8 kernels";
}

TEST(TileCompilerE2EUnaryConfigTest, QuantizedClipKeepsRealBoundsSeparateFromEncodingSlots) {
    using DType = ::spacemit::core::SpineDType;
    SpineGraphTestBuilder builder("quantized_clip_config");
    builder.AddInput("x", { 2, 19 }, DType::kInt8);
    for (const auto * name : { "xs", "ys", "minimum", "maximum" }) {
        builder.AddInitializer(name, { 1 }, DType::kFloat32);
    }
    for (const auto * name : { "xz", "yz" }) {
        builder.AddInitializer(name, { 1 }, DType::kInt8);
    }
    builder.AddTensor("decoded", { 2, 19 }, DType::kFloat32);
    builder.AddTensor("clipped", { 2, 19 }, DType::kFloat32);
    builder.AddOutput("y", { 2, 19 }, DType::kInt8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
    builder.AddNode("clip", "Clip", { "decoded", "minimum", "maximum" }, { "clipped" });
    builder.AddNode("encode", "QuantizeLinear", { "clipped", "ys", "yz" }, { "y" });
    auto                          graph = builder.Build();
    test_helpers::InitializerData data{
        { "xs", EncodeRealValues({ .5f }, DType::kFloat32) },
        { "ys", EncodeRealValues({ 1.f }, DType::kFloat32) },
        { "xz", { static_cast<uint8_t>(int8_t{ -2 }) } },
        { "yz", { 3 } },
        { "minimum", EncodeRealValues({ -.5f }, DType::kFloat32) },
        { "maximum", EncodeRealValues({ 1.5f }, DType::kFloat32) }
    };
    auto imported = ::cinn::tile_compiler::SpineGraphImporter::Import(*graph, data);
    ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
    ::cinn::hlir::framework::TileCompilerOption option;
    option.target  = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    auto   lowered = ::cinn::hlir::framework::TileCompilerLowerWithMetadata(imported, option);
    size_t clips   = 0;
    for (const auto & function : lowered.module.functions()) {
        const auto match = [](const ::cinn::ir::Expr * value) {
            const auto * call = value->As<::cinn::ir::Call>();
            return call && call->name == "spe_unary_config" &&
                   std::get<std::string>(call->attrs.at("spe.kind")) == "clip";
        };
        const auto configs = function->body_block.defined() ?
                                 ::cinn::ir::ir_utils::CollectIRNodes(function->body_block, match) :
                                 ::cinn::ir::ir_utils::CollectIRNodes(function->body, match);
        for (const auto & expression : configs) {
            const auto * config = expression.As<::cinn::ir::Call>();
            ASSERT_EQ(config->read_args.size(), 2u);
            ASSERT_NE(config->read_args[0].As<::cinn::ir::FloatImm>(), nullptr);
            ASSERT_NE(config->read_args[1].As<::cinn::ir::FloatImm>(), nullptr);
            EXPECT_EQ(config->read_args[0].As<::cinn::ir::FloatImm>()->value, -.5f);
            EXPECT_EQ(config->read_args[1].As<::cinn::ir::FloatImm>()->value, 1.5f);
            EXPECT_EQ(std::get<int>(config->attrs.at("spe.precision_mode")), ::cinn::hlir::spe::kSpeUnaryTableMode);
            ++clips;
        }
    }
    EXPECT_GT(clips, 0u);
}

TEST(TileCompilerE2ECompileThreadsTest, CompileFanoutDoesNotChangeTheCompiledResult) {
    struct Case {
        std::string                 name;
        ModelBuilder                build;
        std::vector<ModelPrecision> precisions;
    };

    // Wrappers: several builders carry default arguments, so their function
    // pointer type is not ModelBuilder's.
    const std::vector<Case> cases = {
        { "ConvSwishResidual",
         [](ModelPrecision precision) { return BuildConvSwishResidual(precision); },
         { ModelPrecision::kF32 } },
        { "YoloV8Block",
         [](ModelPrecision precision) { return BuildYoloV8Block(precision); },
         { ModelPrecision::kF16 } },
    };
    for (const auto & model : cases) {
        for (const auto precision : model.precisions) {
            SCOPED_TRACE(model.name + " precision=" + std::to_string(static_cast<int>(precision)));
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_compile_threads_" + model.name);
            std::vector<uint8_t>                 serial_output;
            // 1 = serial, 4 = explicit fan-out, 0 = the auto default every user
            // gets (max(1, hardware_concurrency() / 4)). The default must agree
            // with serial too, or turning the feature on would change results.
            for (const int compile_threads : { 1, 4, 0 }) {
                SCOPED_TRACE("compile_threads=" + std::to_string(compile_threads));
                E2EModelRunner tile(model.build, precision, true, 4, dump.Path(), compile_threads);
                ASSERT_TRUE(tile.IsSingleCinnRegion()) << "the entire model must execute through TileCompiler";
                tile.Predict();
                if (compile_threads == 1) {
                    serial_output = tile.OutputBytes();
                } else {
                    ASSERT_FALSE(serial_output.empty());
                    ASSERT_TRUE(tile.OutputBytes() == serial_output)
                        << "the compile fan-out changed the compiled result";
                }
            }
        }
    }
}

TEST(TileCompilerE2EViewTest, RedirectedSectionsPreserveTailsAndOverlappingReaders) {
    const auto         precision    = ModelPrecision::kF16;
    const auto         dtype        = ::spacemit::core::SpineDType::kFloat16;
    const auto         x_bytes      = test_helpers::PatternBuffer(12 * 21, dtype, -0.7f, -0.2f);
    const auto         prefix_bytes = test_helpers::PatternBuffer(12 * 5, dtype, 0.1f, 0.4f);
    const auto         x            = test_helpers::BufferToFloat(x_bytes, dtype);
    const auto         prefix       = test_helpers::BufferToFloat(prefix_bytes, dtype);
    std::vector<float> expected, side;
    for (size_t pixel = 0; pixel < 12; ++pixel) {
        for (size_t c = 0; c < 5; ++c) {
            expected.push_back(2.f * prefix[pixel * 5 + c]);
        }
        for (size_t c = 0; c < 21; ++c) {
            expected.push_back(2.f * x[pixel * 21 + c]);
        }
        for (size_t c = 7; c < 18; ++c) {
            expected.push_back(4.f * x[pixel * 21 + c]);
        }
        for (size_t c = 4; c < 10; ++c) {
            side.push_back(4.f * x[pixel * 21 + c]);
        }
    }
    for (const auto scenario : { SectionViewCase::kSplit, SectionViewCase::kSlices, SectionViewCase::kMixed,
                                 SectionViewCase::kSideSlice, SectionViewCase::kRows }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        const test_helpers::ScopedDumpPrefix dump("section_alias_" + std::to_string(static_cast<int>(scenario)));
        for (int threads : test_helpers::kE2EThreadCounts) {
            SCOPED_TRACE(threads);
            E2EModelRunner runner(BuildViewBlock(precision, scenario), precision, true, threads, dump.Path(),
                                  BuildViewBlockInitializerData(precision, scenario),
                                  {
                                      { "x",            x_bytes      },
                                      { "prefix_input", prefix_bytes }
            });
            ASSERT_TRUE(runner.IsSingleCinnRegion());
            runner.RebindOutputBuffers(0xa5);
            runner.Predict();
            auto scenario_expected = expected;
            if (scenario == SectionViewCase::kRows) {
                for (auto & value : scenario_expected) {
                    value *= 2.f;
                }
            }
            EXPECT_EQ(runner.OutputFloats(), scenario_expected)
                << "logical section tails and the independent physical row pitch must both be preserved";
            if (scenario == SectionViewCase::kSideSlice) {
                EXPECT_EQ(runner.OutputFloats(1), side);
            }
        }
    }
}

TEST(TileCompilerE2EViewTest, SoftmaxReadsRedirectedOuterRows) {
    const auto         precision    = ModelPrecision::kF16;
    const auto         scenario     = SectionViewCase::kSoftmaxReader;
    const auto         dtype        = ::spacemit::core::SpineDType::kFloat16;
    const auto         x_bytes      = test_helpers::PatternBuffer(12 * 21, dtype, -0.7f, 0.5f);
    const auto         prefix_bytes = test_helpers::PatternBuffer(12 * 5, dtype, 0.1f, 0.4f);
    const auto         x            = test_helpers::BufferToFloat(x_bytes, dtype);
    std::vector<float> expected(x.size());
    for (size_t row = 0; row < 12; ++row) {
        double sum = 0;
        for (size_t c = 0; c < 21; ++c) {
            sum += std::exp(2.f * x[row * 21 + c]);
        }
        for (size_t c = 0; c < 21; ++c) {
            expected[row * 21 + c] = std::exp(2.f * x[row * 21 + c]) / sum;
        }
    }
    const test_helpers::ScopedDumpPrefix dump("section_alias_softmax");
    for (int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE(threads);
        E2EModelRunner runner(BuildViewBlock(precision, scenario), precision, true, threads, dump.Path(),
                              BuildViewBlockInitializerData(precision, scenario),
                              {
                                  { "x",            x_bytes      },
                                  { "prefix_input", prefix_bytes }
        });
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.RebindOutputBuffers(0xa5);
        runner.Predict();
        ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(1), expected, 1e-4, 1e-3));
    }
}

TEST(TileCompilerE2EViewTest, SoftmaxIgnoresSingletonInnerStrides) {
    const auto                           precision = ModelPrecision::kF16;
    const auto                           scenario  = SectionViewCase::kSoftmaxSingletonReader;
    const auto                           dtype     = ::spacemit::core::SpineDType::kFloat16;
    const test_helpers::ScopedDumpPrefix dump("section_alias_softmax_singleton");
    E2EModelRunner                       runner(BuildViewBlock(precision, scenario), precision, true, 1, dump.Path(),
                                                BuildViewBlockInitializerData(precision, scenario),
                                                {
                              { "x",            test_helpers::PatternBuffer(2 * 21, dtype, -0.7f, 0.5f) },
                              { "prefix_input", test_helpers::PatternBuffer(2 * 5,  dtype, 0.1f,  0.4f) }
    });
    ASSERT_TRUE(runner.IsSingleCinnRegion());
    runner.Predict();
    EXPECT_EQ(runner.OutputFloats(1), std::vector<float>(2 * 21, 1.f));
}

TEST(TileCompilerE2EViewTest, TanhReadsRedirectedSectionRows) {
    const auto         precision    = ModelPrecision::kF16;
    const auto         scenario     = SectionViewCase::kTanhReader;
    const auto         dtype        = ::spacemit::core::SpineDType::kFloat16;
    const auto         x_bytes      = test_helpers::PatternBuffer(12 * 21, dtype, -0.7f, -0.2f);
    const auto         prefix_bytes = test_helpers::PatternBuffer(12 * 5, dtype, 0.1f, 0.4f);
    const auto         x            = test_helpers::BufferToFloat(x_bytes, dtype);
    std::vector<float> expected;
    for (float value : x) {
        expected.push_back(std::tanh(2.f * value));
    }
    const test_helpers::ScopedDumpPrefix dump("section_alias_tanh");
    for (int threads : test_helpers::kE2EThreadCounts) {
        SCOPED_TRACE(threads);
        E2EModelRunner runner(BuildViewBlock(precision, scenario), precision, true, threads, dump.Path(),
                              BuildViewBlockInitializerData(precision, scenario),
                              {
                                  { "x",            x_bytes      },
                                  { "prefix_input", prefix_bytes }
        });
        ASSERT_TRUE(runner.IsSingleCinnRegion());
        runner.RebindOutputBuffers(0xa5);
        runner.Predict();
        // The side reader sees the root's widened physical row pitch, while
        // its logical values remain independent of adjacent Concat sections.
        ASSERT_TRUE(test_helpers::CompareOutputs(runner.OutputFloats(1), expected, 5e-2, 5e-2));
    }
}

TEST(TileCompilerE2EViewTest, ExternalBuffersAnchorSplitConcatAndStridedReshape) {
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        const auto dtype = precision == ModelPrecision::kF16 ? ::spacemit::core::SpineDType::kFloat16 :
                                                               ::spacemit::core::SpineDType::kFloat32;
        for (auto variant : { ViewCase::kOutputConcat, ViewCase::kMixedOutputConcat, ViewCase::kSplitReshape,
                              ViewCase::kSplitConcat, ViewCase::kBatchGap }) {
            const auto name = "BufferViews_" + std::to_string(static_cast<int>(precision)) + "_" +
                              std::to_string(static_cast<int>(variant));
            SCOPED_TRACE(name);
            const test_helpers::ScopedDumpPrefix dump("tile_compiler_e2e_" + name);
            for (int threads : test_helpers::kE2EThreadCounts) {
                SCOPED_TRACE(threads);
                E2EModelRunner runner(BuildViewBlock(precision, variant), precision, true, threads, dump.Path());
                ASSERT_TRUE(runner.IsSingleCinnRegion());
                std::vector<std::vector<uint8_t>> input_generations;
                for (size_t generation = 0; generation < 2; ++generation) {
                    const size_t pixels = variant == ViewCase::kBatchGap ? 48 : 24;
                    input_generations.push_back(
                        test_helpers::PatternBuffer(pixels * 12, dtype, -0.7f, -0.2f, generation * 5));
                    auto &             input_bytes    = input_generations.back();
                    const auto         input_snapshot = input_bytes;
                    const auto         input          = test_helpers::BufferToFloat(input_bytes, dtype);
                    std::vector<float> expected, left;
                    for (size_t pixel = 0; pixel < pixels; ++pixel) {
                        for (size_t channel = 0; channel < 12; ++channel) {
                            if (variant == ViewCase::kBatchGap && pixel % 24 >= 8) {
                                continue;
                            }
                            float value = input[pixel * 12 + channel];
                            if (variant == ViewCase::kOutputConcat || variant == ViewCase::kMixedOutputConcat ||
                                variant == ViewCase::kBatchGap) {
                                value += value;
                            }
                            if (variant != ViewCase::kSplitReshape || channel < 4) {
                                expected.push_back(value);
                            }
                            if (channel < 4) {
                                left.push_back(value);
                            }
                        }
                    }
                    runner.RebindInputBuffer("x", input_bytes);
                    runner.RebindOutputBuffers(generation == 0 ? 0xa5 : 0x5a);
                    runner.Predict();
                    EXPECT_EQ(input_bytes, input_snapshot) << "split views must not overwrite caller input";
                    EXPECT_EQ(runner.OutputFloats(), expected)
                        << "every output pixel and batch must use its actual pitch";
                    if (variant == ViewCase::kMixedOutputConcat) {
                        EXPECT_EQ(runner.OutputFloats(1), left);
                    }
                }
            }
        }
    }
}

TEST(TileCompilerE2EViewTest, ShapeMetadataDoesNotAliasTheDataBuffer) {
    for (auto precision : { ModelPrecision::kF16, ModelPrecision::kF32 }) {
        for (bool shape_operand : { true, false }) {
            const auto name = "ViewMetadataTail_" + std::to_string(static_cast<int>(precision)) +
                              (shape_operand ? "_operand" : "_attribute");
            SCOPED_TRACE(name);
            const auto build = [&] {
                return BuildViewBlock(precision,
                                      shape_operand ? ViewCase::kReshapeMetadata : ViewCase::kReshapeMetadataAttribute);
            };
            auto           graph      = build();
            const auto     shape_data = BuildViewBlockInitializerData(*graph);
            E2EModelRunner reference(build(), precision, false, 1, "", shape_data);
            reference.Predict();
            CheckAcrossThreads(name, precision, reference.OutputFloats(), build, shape_data);
        }
    }
}

TEST(TileCompilerE2EInputWindowTest, ConvPoolStemPreservesItsNativeOutputBoundary) {
    for (const auto precision : { ModelPrecision::kF16, ModelPrecision::kQdqInt8 }) {
        for (const auto & shape : {
                 ::spacemit::core::SpineDims{ 1, 3, 224, 224 },
                 ::spacemit::core::SpineDims{ 1, 5, 230, 226 }
        }) {
            // The second geometry has spatial/channel tails and uneven worker
            // partitions, rather than a resized copy of the RGB image data.
            const int  channels = shape[1] == 3 ? 64 : 70;
            const auto build    = [&] {
                return BuildConvPoolStem(precision, shape, channels);
            };
            auto graph = build();
            auto data  = precision == ModelPrecision::kQdqInt8 ? BuildConvPoolStemInitializerData(*graph) :
                                                                 test_helpers::InitializerData{};
            if (precision == ModelPrecision::kQdqInt8) {
                // This test owns the native boundary and the 7x7 input window,
                // not HP-vs-f32 epilogue rounding. Three signed taps retain
                // both halo corners and channel-dependent addressing. With
                // |input code| <= 3 (including padding), each scaled partial
                // sum is <= 4.5 and every prepared parameter is a multiple of
                // 1/8 below magnitude 256: all HP half operations are exact.
                // The even output zp (-128) also preserves ties-to-even when
                // moved before rounding, so DefaultImpl is an exact oracle.
                auto & weights = data.at("w_q");
                std::fill(weights.begin(), weights.end(), uint8_t{ 0 });
                for (int c = 0; c < channels; ++c) {
                    for (int tap = 0; tap < 3; ++tap) {
                        const int64_t input_c = (c + tap) % shape[1];
                        const size_t  at      = static_cast<size_t>((c * shape[1] + input_c) * 49 + tap * 24);
                        weights[at]           = static_cast<uint8_t>(static_cast<int8_t>((c + tap) % 2 ? -1 : 1));
                    }
                    const float scale = 0.125f * (1 + c % 4);
                    std::memcpy(data.at("w_scale").data() + c * sizeof(float), &scale, sizeof(scale));
                }
            }
            E2EModelRunner reference(build(), precision, false, 1, "", data);
            reference.Predict();
            const auto expected = reference.OutputFloats();
            ASSERT_EQ(reference.OutputDtype(), precision == ModelPrecision::kQdqInt8 ?
                                                   ::spacemit::core::SpineDType::kInt8 :
                                                   ::spacemit::core::SpineDType::kFloat16);
            if (precision == ModelPrecision::kQdqInt8) {
                const auto [minimum, maximum] = std::minmax_element(expected.begin(), expected.end());
                ASSERT_LT(*minimum, 0.f) << "native signed codes must not be read as uint8 or dequantized";
                ASSERT_GT(*maximum, *minimum) << "constant saturation cannot validate the stem";
            }
            CheckAcrossThreads(
                "conv_pool_stem_" + std::to_string(static_cast<int>(precision)) + "_" + std::to_string(channels),
                precision, expected, build, data);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(TypicalModels,
                         TileCompilerE2ETest,
                         ::testing::ValuesIn(TypicalModels()),
                         [](const ::testing::TestParamInfo<ModelCase> & info) { return info.param.name; });

}  // namespace
}  // namespace onnxruntime::spacemit
