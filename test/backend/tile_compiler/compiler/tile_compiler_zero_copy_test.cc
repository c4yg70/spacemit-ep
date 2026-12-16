// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Active planning and execution regression tests for unified zero-copy storage
// analysis, segmented tile copies, 3D QKV Split -> Attention views, and strided
// permute / whole-operator output contracts.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/tile_compiler/spine_tile_compiler_emitc_compiler.h"
#include "backend/tile_compiler/spine_tile_compiler_graph_executor.h"
#include "contrib_ops/permute_expand_single_axis.h"
#include "core/core.h"
#include "framework/spine_graph.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/axis_role_analysis.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/spine_group_cluster_pass.h"
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/cinn/hlir/framework/spine_group_lowering.h"
#include "paddle/cinn/hlir/framework/spine_value_names.h"
#include "paddle/cinn/hlir/framework/spine_zero_copy_analysis.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "spacemit_ep_core.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"
#include "spine_model_test_builder.h"

namespace onnxruntime {
namespace spacemit {
namespace {

namespace framework = ::cinn::hlir::framework;
namespace spe       = ::cinn::hlir::spe;
using ::cinn::tile_compiler::RunPassesFrontendCommon;
using ::cinn::tile_compiler::SpineGraphImporter;
using ::spacemit::backend::SpineTileCompilerGraphExecutor;
using ::spacemit::core::SpineDims;
using ::spacemit::framework::SpineExecutorOptions;
using ::spacemit::framework::SpineGraph;

framework::TileCompilerOption HostOption(int num_threads = 8) {
    framework::TileCompilerOption option;
    option.target      = ::cinn::common::SpacemiTK3Target(spert::default_backend(), ::cinn::common::Target::OS::Linux);
    option.num_threads = num_threads;
    option.compile_threads = 1;
    return option;
}

std::vector<const ::pir::Operation *> FindOps(const ::pir::Program & program, const std::string & name) {
    std::vector<const ::pir::Operation *> ops;
    for (const auto & op : *program.block()) {
        if (op.name() == name) {
            ops.push_back(&op);
        }
    }
    return ops;
}

ONNX_NAMESPACE::TensorProto_DataType ToOnnxDataType(DLDataType dtype) {
    switch (::spacemit::core::DTypeKey(dtype)) {
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat32):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT;
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kFloat16):
            return ONNX_NAMESPACE::TensorProto_DataType_FLOAT16;
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt8):
            return ONNX_NAMESPACE::TensorProto_DataType_INT8;
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt32):
            return ONNX_NAMESPACE::TensorProto_DataType_INT32;
        case ::spacemit::core::DTypeKey(::spacemit::core::dtype::kInt64):
            return ONNX_NAMESPACE::TensorProto_DataType_INT64;
        default:
            ADD_FAILURE() << "Unsupported initializer dtype in test";
            return ONNX_NAMESPACE::TensorProto_DataType_UNDEFINED;
    }
}

void AttachInitializers(SpineGraph & graph, const std::unordered_map<std::string, std::vector<uint8_t>> & payloads) {
    for (const auto & [name, bytes] : payloads) {
        const auto * tensor = graph.GetSpineTensor(name);
        ASSERT_NE(tensor, nullptr) << "Missing initializer tensor: " << name;
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(ToOnnxDataType(tensor->Type()));
        for (int64_t dim : tensor->Dim()) {
            proto->add_dims(dim);
        }
        proto->set_raw_data(bytes.data(), bytes.size());
        graph.AddInitializerData(std::move(proto), true);
    }
}

struct HostTensorBuffer {
    std::string          name;
    DLDataType           dtype;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    std::vector<uint8_t> bytes;
    DLTensor             tensor{};

    static HostTensorBuffer Make(std::string name, DLDataType dtype, std::vector<int64_t> shape) {
        HostTensorBuffer buf;
        buf.name                  = std::move(name);
        buf.dtype                 = dtype;
        buf.shape                 = std::move(shape);
        buf.strides               = framework::DenseElementStrides(buf.shape);
        const int64_t total_bytes = framework::ViewElementCount(buf.shape) * ::spacemit::core::DTypeBytes(buf.dtype);
        buf.bytes.resize(static_cast<size_t>(std::max<int64_t>(total_bytes, 1)), 0);
        buf.Refresh();
        return buf;
    }

    void Refresh() {
        tensor = ::spacemit::core::MakeTensor(bytes.data(), dtype, shape.size(), shape.data(), strides.data());
    }
};

std::string DiscoverCcpkgDir() {
    if (const char * env = std::getenv("SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR"); env && *env) {
        return env;
    }
    std::error_code ec;
    auto            dir = std::filesystem::canonical("/proc/self/exe", ec).parent_path();
    for (int level = 0; level < 6 && !dir.empty(); ++level, dir = dir.parent_path()) {
        const auto kit = dir / "ccpkg";
        if (std::filesystem::is_regular_file(kit / "lib" / "x86_64" / "target.txt", ec)) {
            return kit.string();
        }
    }
    return {};
}

std::vector<HostTensorBuffer> ExecuteGraph(std::unique_ptr<SpineGraph>                                   graph,
                                           const std::unordered_map<std::string, std::vector<uint8_t>> & init_payloads,
                                           std::vector<HostTensorBuffer>                                 inputs,
                                           int64_t                                                       num_threads,
                                           uint64_t                                                      hash_seed) {
    AttachInitializers(*graph, init_payloads);
    std::vector<std::string>      in_names;
    std::vector<const DLTensor *> in_ptrs;
    for (auto & input : inputs) {
        input.Refresh();
        in_names.push_back(input.name);
        in_ptrs.push_back(&input.tensor);
    }
    std::vector<std::string>      out_names;
    std::vector<HostTensorBuffer> outputs;
    for (const auto * out : graph->GetGraphOutputs()) {
        out_names.push_back(out->Name());
        outputs.push_back(HostTensorBuffer::Make(out->Name(), out->Type(), out->Dim()));
    }
    std::vector<const DLTensor *> out_ptrs;
    for (auto & output : outputs) {
        output.Refresh();
        out_ptrs.push_back(&output.tensor);
    }

    SpineExecutorOptions options;
    options.num_threads = num_threads;
    options.model_hash  = hash_seed;
    SpineCoreInfo::GetSpineCoreArchInfo(options.core_arch_info, SpineCoreArchID(spert::backend_info().core_arch_id));

    ::spacemit::backend::SpineTileCompilerExecutorOptions compile_options;
    compile_options.tile_compiler_ccpkg_dir = DiscoverCcpkgDir();

    SpineTileCompilerGraphExecutor executor(std::move(graph), options, compile_options);
    executor.SetOrderedInputs(in_names);
    executor.SetOrderedOutputs(out_names);
    executor.BindInputs(in_ptrs);
    executor.Compile();
    executor.BindOutputs(out_ptrs);
    const auto status = executor.Predict();
    EXPECT_TRUE(status.ok()) << status.message();
    return outputs;
}

template <typename T> std::vector<T> ReadTyped(const HostTensorBuffer & buf) {
    const size_t   count = static_cast<size_t>(framework::ViewElementCount(buf.shape));
    std::vector<T> out(count);
    std::memcpy(out.data(), buf.bytes.data(), count * sizeof(T));
    return out;
}

template <typename T> void WriteTyped(HostTensorBuffer & buf, const std::vector<T> & values) {
    ASSERT_EQ(values.size() * sizeof(T), buf.bytes.size());
    std::memcpy(buf.bytes.data(), values.data(), buf.bytes.size());
}

struct PlannedGraph {
    ::cinn::tile_compiler::SpineGraphImportResult imported;
    ::cinn::dialect::ir::AxisRoleMap              roles;
    framework::SpineBufferizationResult           plan;
};

PlannedGraph PlanGraph(const SpineGraph &                                            graph,
                       const std::unordered_map<std::string, std::vector<uint8_t>> & payloads,
                       int                                                           num_threads       = 8,
                       bool                                                          enable_group_dump = false) {
    auto imported = SpineGraphImporter::ImportForAnalysis(graph, payloads);
    RunPassesFrontendCommon(imported);
    const auto option = HostOption(num_threads);
    framework::RunPassesTargetSpecialization(imported, option);
    auto roles = ::cinn::dialect::ir::RunAxisRoleAnalysis(imported.program.get());
    ::cinn::dialect::ir::RunGroupCluster(imported.program.get(), imported.outputs, option.target, option.num_threads,
                                         roles);
    auto plan = framework::RunSpineBufferization(*imported.program, imported.inputs, imported.constant_bindings.sources,
                                                 imported.outputs, roles, enable_group_dump);
    plan.Verify();
    return { std::move(imported), std::move(roles), std::move(plan) };
}

int64_t TotalForwardCopyBytes(const framework::SpineBufferizationResult & plan) {
    int64_t bytes = 0;
    for (const auto & group : plan.groups()) {
        for (const auto * op : group.compute_ops) {
            for (const auto & copy : plan.Copies(op)) {
                const auto & source = plan.View(copy.source);
                bytes += framework::ViewElementCount(source.shape) * source.dtype.bytes();
            }
        }
    }
    return bytes;
}

TEST(TileCompilerTarget, InitUsesFinalSourcesAfterFolding) {
    const auto            f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder b("init_source_order");
    b.AddInput("x", { 1, 4 }, f32);
    for (auto name : { "a", "factor", "b" }) {
        b.AddInitializer(name, { 1, 4 }, f32);
    }
    b.AddTensor("bias", { 1, 4 }, f32);
    b.AddTensor("sum", { 1, 4 }, f32);
    b.AddOutput("y", { 1, 4 }, f32);
    b.AddNode("fold", "Add", { "a", "b" }, { "bias" });
    b.AddNode("add", "Add", { "x", "bias" }, { "sum" });
    b.AddNode("mul", "Mul", { "sum", "factor" }, { "y" });
    auto       graph = b.Build();
    const auto bytes = [&](float value) {
        auto buf = HostTensorBuffer::Make("", f32, { 1, 4 });
        WriteTyped(buf, std::vector<float>(4, value));
        return buf.bytes;
    };
    const std::unordered_map<std::string, std::vector<uint8_t>> payloads{
        { "a",      bytes(2) },
        { "factor", bytes(3) },
        { "b",      bytes(5) }
    };

    // The two live sources have identical sizes. Only their order distinguishes
    // (x + 7) * 3 from (x + 3) * 7. The original a and b must not hold slots.
    auto imported = SpineGraphImporter::ImportForAnalysis(*graph, payloads);
    RunPassesFrontendCommon(imported);
    framework::RunPassesTargetSpecialization(imported, HostOption());
    const auto & sources = imported.constant_bindings.sources;
    ASSERT_EQ(sources.size(), 2u);
    EXPECT_EQ(imported.tensor_data.SourceName(sources[0]), "factor");
    EXPECT_EQ(imported.tensor_data.Read(sources[1]), std::vector<double>(4, 7));

    auto x = HostTensorBuffer::Make("x", f32, { 1, 4 });
    WriteTyped(x, std::vector<float>{ 1, 2, 3, 4 });
    const auto output = ExecuteGraph(std::move(graph), payloads, { x }, 1, 71);
    ASSERT_EQ(output.size(), 1u);
    EXPECT_EQ(ReadTyped<float>(output.front()), (std::vector<float>{ 24, 27, 30, 33 }));
}

TEST(TileCompilerTarget, DelayedReplicaKeepsSourceOnlyUntilItsInit) {
    const auto            f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder b("tile_weight_lifetime");
    b.AddInput("x", { 1, 4 }, f32);
    b.AddInitializer("w", { 1, 4 }, f32);
    b.AddOutput("y", { 1, 4 }, f32);
    b.AddNode("add", "Add", { "x", "w" }, { "y" });
    auto graph = b.Build();
    auto w     = HostTensorBuffer::Make("w", f32, { 1, 4 });
    WriteTyped(w, std::vector<float>{ 2, 3, 4, 5 });
    AttachInitializers(*graph, {
                                   { "w", w.bytes }
    });
    std::weak_ptr<const ONNX_NAMESPACE::TensorProto> source = graph->GetInitializer("w")->data;
    auto                                             second = std::make_unique<SpineGraph>(*graph);
    SpineExecutorOptions                             options;
    options.num_threads = 1;
    options.model_hash  = 73;
    SpineCoreInfo::GetSpineCoreArchInfo(options.core_arch_info, SpineCoreArchID(spert::backend_info().core_arch_id));
    ::spacemit::backend::SpineTileCompilerExecutorOptions compile_options;
    compile_options.tile_compiler_ccpkg_dir = DiscoverCcpkgDir();
    SpineTileCompilerGraphExecutor first(std::move(graph), options, compile_options);
    SpineTileCompilerGraphExecutor late(std::move(second), options, compile_options);
    auto                           run = [&](SpineTileCompilerGraphExecutor & executor, float data) {
        auto x = HostTensorBuffer::Make("x", f32, { 1, 4 });
        auto y = HostTensorBuffer::Make("y", f32, { 1, 4 });
        WriteTyped(x, std::vector<float>(4, data));
        executor.BindInputs({ &x.tensor });
        executor.PrepareForRun();
        ASSERT_EQ(executor.GetGraph().GetConstantInitializer("w"), nullptr);
        executor.BindOutputs({ &y.tensor });
        ASSERT_TRUE(executor.Predict().ok());
        EXPECT_EQ(ReadTyped<float>(y), (std::vector<float>{ data + 2, data + 3, data + 4, data + 5 }));
    };
    run(first, 0);
    EXPECT_FALSE(source.expired());
    run(late, 1);
    EXPECT_TRUE(source.expired());
    // Both sessions can run again without consulting the expired graph payload.
    run(first, 3);
    run(late, 7);
}

TEST(TileCompilerTarget, NativeEpcResolvesOnlyHostInit) {
    // Resolve both toolchains for this host first. Splitting the units then
    // models native EPC even on x86 where the usual EPC toolchain is cross.
    ::spacemit::backend::SpineEmitCCompileOptions options;
    options.ccpkg_dir                   = DiscoverCcpkgDir();
    options.resolved                    = ::spacemit::backend::ResolveSpineEmitCToolchains(options);
    options.split_units                 = true;
    constexpr uint64_t               id = 42;
    ::cinn::backends::SpineEmitCUnit unit;
    unit.header_name = "epc.h";
    unit.init_source = "#include <stdint.h>\nextern \"C\" int SpineTileCompilerInit_" +
                       ::cinn::backends::SpineEmitCHexId(id) + "(void *, const void * const *, int64_t) { return 17; }";
    // An attempt to resolve the device ABI in this process must fail.
    unit.forward_source = "void device_only() {}";
    const auto artifact =
        ::spacemit::backend::CompileSpineTileCompilerEmitC(std::move(unit), "native_epc", id, options);
    EXPECT_TRUE(std::filesystem::is_regular_file(artifact.SharedObject()));
    EXPECT_EQ(artifact.GetPrepare(), nullptr);
    EXPECT_EQ(artifact.GetForward(), nullptr);
    ASSERT_NE(artifact.GetInitialize(), nullptr);
    EXPECT_EQ(artifact.GetInitialize()(nullptr, nullptr, 0), 17);
}

TEST(TileCompilerZeroCopyTest, CopyRegionsBypassIntermediateStorageAndPreserveAnchors) {
    for (const auto scenario :
         { CopyCompositionCase::kRoll, CopyCompositionCase::kComputeSide, CopyCompositionCase::kExportSide,
           CopyCompositionCase::kCopyFanout, CopyCompositionCase::kExternalSource, CopyCompositionCase::kStepped,
           CopyCompositionCase::kMaterializedOutput }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        auto         graph    = BuildCopyCompositionBlock(7, 11, scenario);
        const auto   payloads = BuildCopyCompositionInitializerData(11, scenario);
        auto         planned  = PlanGraph(*graph, payloads);
        const auto & plan     = planned.plan;

        std::ostringstream dump;
        plan.Dump(dump);
        const bool    composed = dump.str().find("tile_read_composition buffer=") != std::string::npos;
        const int64_t bytes    = TotalForwardCopyBytes(plan);

        if (scenario == CopyCompositionCase::kRoll) {
            EXPECT_TRUE(composed) << dump.str();
            EXPECT_EQ(bytes, 0) << "the final tile reads original leaves without DDR materialization\n" << dump.str();
            size_t pieces       = 0;
            bool   crosses_rows = false;
            for (const auto & group : plan.groups()) {
                for (const auto * op : group.compute_ops) {
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        for (const auto & segment : plan.ReadSegments(op, slot)) {
                            ++pieces;
                            EXPECT_EQ(segment.origin.size(), 4u) << "consumer rank is preserved";
                            crosses_rows |= segment.origin.at(1) > 0;
                        }
                    }
                }
            }
            EXPECT_EQ(pieces, 4u);
            EXPECT_TRUE(crosses_rows) << "tile reads must span the original row rotation";

            auto               instrumented = PlanGraph(*graph, payloads, 8, true);
            std::ostringstream instrumented_dump;
            instrumented.plan.Dump(instrumented_dump);
            EXPECT_EQ(instrumented_dump.str().find("tile_read_composition buffer="), std::string::npos)
                << "group dumps can observe outputs after their last real reader";
            EXPECT_LT(plan.forward_arena_bytes(), instrumented.plan.forward_arena_bytes())
                << "bypassed intermediate buffers must be pruned from the forward arena";
            bool has_unmaterialized = false;
            for (const auto & buf : plan.buffers()) {
                if (buf.owner == framework::SpineBufferOwner::kUnmaterialized) {
                    has_unmaterialized = true;
                    EXPECT_EQ(buf.capacity_bytes, 0);
                }
            }
            EXPECT_TRUE(has_unmaterialized) << dump.str();
        }
        if (scenario == CopyCompositionCase::kComputeSide || scenario == CopyCompositionCase::kExportSide) {
            EXPECT_GE(bytes, 7 * 11 * 4 * 4) << dump.str();
        }
        if (scenario == CopyCompositionCase::kExternalSource) {
            bool external_to_external = false;
            for (const auto & group : plan.groups()) {
                for (const auto * op : group.compute_ops) {
                    for (const auto & copy : plan.Copies(op)) {
                        external_to_external |= plan.Buffer(plan.View(copy.source).buffer_id).owner ==
                                                    framework::SpineBufferOwner::kInput &&
                                                plan.Buffer(plan.View(copy.destination).buffer_id).owner ==
                                                    framework::SpineBufferOwner::kOutput;
                    }
                }
            }
            EXPECT_FALSE(external_to_external) << "caller input/output addresses may alias\n" << dump.str();
            EXPECT_EQ(bytes, 7 * 11 * 4 * 4) << dump.str();
        }
        if (scenario == CopyCompositionCase::kStepped) {
            // Stepped columns still compose directly into read segments on the
            // column axis (bypassing the column-concat intermediate buffer),
            // while retaining the row materialization.
            EXPECT_TRUE(composed) << "stepped columns must still compose read segments\n" << dump.str();
            size_t read_pieces = 0;
            for (const auto & group : plan.groups()) {
                for (const auto * op : group.compute_ops) {
                    for (uint32_t slot = 0; slot < op->num_operands(); ++slot) {
                        read_pieces += plan.ReadSegments(op, slot).size();
                    }
                }
            }
            EXPECT_GE(read_pieces, 2u) << dump.str();
            EXPECT_EQ(bytes, 7 * 11 * 4 * 4) << dump.str();
        }
        if (scenario == CopyCompositionCase::kMaterializedOutput) {
            EXPECT_FALSE(composed) << "copy-only sinks retain the validated baseline plan";
            EXPECT_GT(bytes, 0);
        }
    }

    // Numerically verify kRoll on real x86 JIT execution across 1 and 4 threads.
    // BuildCopyCompositionBlock applies prepare=Add(x,x), rolls (H/2, W/2),
    // then consume=Add(joined, joined) => 4 * x[src_h, src_w, c].
    constexpr int64_t  H = 7, W = 11, C = 4;
    std::vector<float> in_data(H * W * C);
    for (size_t i = 0; i < in_data.size(); ++i) {
        in_data[i] = static_cast<float>((static_cast<int>(i) * 17 % 41) - 20) * 0.25f;
    }
    std::vector<float> expected(H * W * C);
    const int64_t      row_split = H / 2;
    const int64_t      col_split = W / 2;
    for (int64_t h = 0; h < H; ++h) {
        const int64_t src_h = (h + row_split) % H;
        for (int64_t w = 0; w < W; ++w) {
            const int64_t src_w = (w + col_split) % W;
            for (int64_t c = 0; c < C; ++c) {
                expected[(h * W + w) * C + c] = 4.0f * in_data[(src_h * W + src_w) * C + c];
            }
        }
    }
    for (int64_t threads : { 1, 4 }) {
        SCOPED_TRACE(::testing::Message() << "kRoll threads=" << threads);
        auto in_buf = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat32, { 1, H, W, C });
        WriteTyped(in_buf, in_data);
        auto outputs = ExecuteGraph(BuildCopyCompositionBlock(H, W, CopyCompositionCase::kRoll),
                                    BuildCopyCompositionInitializerData(W, CopyCompositionCase::kRoll), { in_buf },
                                    threads, 0x9100ULL + static_cast<uint64_t>(threads));
        ASSERT_EQ(outputs.size(), 1U);
        const auto actual = ReadTyped<float>(outputs.front());
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_FLOAT_EQ(actual[i], expected[i]) << "at index " << i;
        }
    }
}

TEST(TileCompilerZeroCopyTest, SegmentedPermuteComposesMixedWritersAndSplitReshapes) {
    struct CaseSpec {
        const char * name;
        std::unique_ptr<SpineGraph> (*builder)();
        size_t expected_read_segments;
        size_t expected_write_segments;
        bool   expect_arena_shrink;
    };

    const std::vector<CaseSpec> cases{
        { "mixed_channel_shuffle",  BuildMixedSplitPermuteBlock,        2u, 0u, false },
        { "window_roll_6d",         BuildWindowRollPermuteBlock,        9u, 0u, true  },
        { "reverse_window_roll_6d", BuildReverseWindowRollPermuteBlock, 0u, 9u, true  },
    };
    for (const auto & item : cases) {
        SCOPED_TRACE(item.name);
        auto         graph   = item.builder();
        auto         planned = PlanGraph(*graph, {});
        const auto & plan    = planned.plan;

        std::ostringstream dump;
        plan.Dump(dump);
        const char * expected_tag =
            item.expected_write_segments > 0 ? "tile_write_composition buffer=" : "tile_read_composition buffer=";
        EXPECT_NE(dump.str().find(expected_tag), std::string::npos) << dump.str();
        EXPECT_EQ(TotalForwardCopyBytes(plan), 0) << dump.str();

        size_t read_segs = 0, write_segs = 0;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.permute_single_axis") {
                    read_segs += plan.ReadSegments(op, 0).size();
                    write_segs += plan.WriteSegments(op, 0).size();
                }
            }
        }
        EXPECT_EQ(read_segs, item.expected_read_segments) << dump.str();
        EXPECT_EQ(write_segs, item.expected_write_segments) << dump.str();
        if (item.expect_arena_shrink) {
            auto instrumented = PlanGraph(*graph, {}, 8, true);
            if (item.expected_write_segments > 0) {
                EXPECT_LE(plan.forward_arena_bytes(), instrumented.plan.forward_arena_bytes()) << dump.str();
                size_t unmaterialized = 0;
                for (const auto & buf : plan.buffers()) {
                    if (buf.owner == framework::SpineBufferOwner::kUnmaterialized) {
                        ++unmaterialized;
                        EXPECT_EQ(buf.capacity_bytes, 0);
                    }
                }
                EXPECT_GE(unmaterialized, 2u) << dump.str();
            } else {
                EXPECT_LT(plan.forward_arena_bytes(), instrumented.plan.forward_arena_bytes()) << dump.str();
            }
        }
    }

    // Numerically verify window_roll_6d (9 read segments) and reverse_window_roll_6d (9 write segments).
    constexpr int64_t  H = 14, W = 14, C = 8, kShift = 3, kWin = 7;
    std::vector<float> in_data(H * W * C);
    for (size_t i = 0; i < in_data.size(); ++i) {
        in_data[i] = static_cast<float>((static_cast<int>(i) * 13 % 53) - 26) * 0.25f;
    }
    // Forward window roll: Add(x,x) -> roll(-3,-3) -> reshape [1,2,7,2,7,8] -> transpose(0,1,3,2,4,5) -> [1,4,7,7,8]
    {
        auto in_buf = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat32, { 1, H, W, C });
        WriteTyped(in_buf, in_data);
        auto outputs = ExecuteGraph(BuildWindowRollPermuteBlock(), {}, { in_buf }, 4, 0x9201ULL);
        ASSERT_EQ(outputs.size(), 1U);
        const auto actual = ReadTyped<float>(outputs.front());
        ASSERT_EQ(actual.size(), in_data.size());
        for (int64_t wh = 0; wh < H / kWin; ++wh) {
            for (int64_t ww = 0; ww < W / kWin; ++ww) {
                for (int64_t lh = 0; lh < kWin; ++lh) {
                    for (int64_t lw = 0; lw < kWin; ++lw) {
                        const int64_t rh = (wh * kWin + lh + kShift) % H;
                        const int64_t rw = (ww * kWin + lw + kShift) % W;
                        for (int64_t c = 0; c < C; ++c) {
                            const float   want = 2.0f * in_data[(rh * W + rw) * C + c];
                            const int64_t idx  = ((((wh * (W / kWin) + ww) * kWin + lh) * kWin + lw) * C) + c;
                            EXPECT_FLOAT_EQ(actual[static_cast<size_t>(idx)], want) << "window_roll idx=" << idx;
                        }
                    }
                }
            }
        }
    }
    // Reverse window roll: Add(x,x) [1,196,8] -> unwindow [1,14,14,8] -> roll(+3,+3) -> Add(flat, res)
    {
        std::vector<float> res_data(H * W * C);
        for (size_t i = 0; i < res_data.size(); ++i) {
            res_data[i] = static_cast<float>((static_cast<int>(i) * 7 % 29) - 14) * 0.5f;
        }
        auto in_buf  = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat32, { 1, H * W, C });
        auto res_buf = HostTensorBuffer::Make("res", ::spacemit::core::dtype::kFloat32, { 1, H * W, C });
        WriteTyped(in_buf, in_data);
        WriteTyped(res_buf, res_data);
        auto outputs = ExecuteGraph(BuildReverseWindowRollPermuteBlock(), {}, { in_buf, res_buf }, 4, 0x9202ULL);
        ASSERT_EQ(outputs.size(), 1U);
        const auto actual = ReadTyped<float>(outputs.front());
        ASSERT_EQ(actual.size(), in_data.size());
        std::vector<float> unwindowed(H * W * C, 0.0f);
        for (int64_t wh = 0; wh < H / kWin; ++wh) {
            for (int64_t ww = 0; ww < W / kWin; ++ww) {
                for (int64_t lh = 0; lh < kWin; ++lh) {
                    for (int64_t lw = 0; lw < kWin; ++lw) {
                        for (int64_t c = 0; c < C; ++c) {
                            const int64_t src_idx = ((((wh * (W / kWin) + ww) * kWin + lh) * kWin + lw) * C) + c;
                            const int64_t oh      = wh * kWin + lh;
                            const int64_t ow      = ww * kWin + lw;
                            unwindowed[(oh * W + ow) * C + c] = 2.0f * in_data[static_cast<size_t>(src_idx)];
                        }
                    }
                }
            }
        }
        for (int64_t h = 0; h < H; ++h) {
            const int64_t src_h = (h + H - kShift) % H;
            for (int64_t w = 0; w < W; ++w) {
                const int64_t src_w = (w + W - kShift) % W;
                for (int64_t c = 0; c < C; ++c) {
                    const int64_t idx  = (h * W + w) * C + c;
                    const float   want = unwindowed[(src_h * W + src_w) * C + c] + res_data[static_cast<size_t>(idx)];
                    EXPECT_FLOAT_EQ(actual[static_cast<size_t>(idx)], want) << "reverse_window_roll idx=" << idx;
                }
            }
        }
    }
}

TEST(TileCompilerZeroCopyTest, CopyDestinationsPropagateThroughViewsWithSafeFallbacks) {
    for (const auto scenario :
         { DestinationConstraintCase::kExport, DestinationConstraintCase::kConcat,
           DestinationConstraintCase::kSideSplit, DestinationConstraintCase::kAnchoredSource,
           DestinationConstraintCase::kExternalSource, DestinationConstraintCase::kPartialSource,
           DestinationConstraintCase::kSideSlice, DestinationConstraintCase::kIncompatiblePitch }) {
        SCOPED_TRACE(static_cast<int>(scenario));
        auto         graph    = BuildDestinationConstraintBlock(scenario);
        const auto   payloads = BuildDestinationConstraintInitializerData(scenario);
        auto         planned  = PlanGraph(*graph, payloads);
        const auto & plan     = planned.plan;

        std::ostringstream dump;
        plan.Dump(dump);
        const bool accepted =
            scenario == DestinationConstraintCase::kExport || scenario == DestinationConstraintCase::kConcat ||
            scenario == DestinationConstraintCase::kSideSplit || scenario == DestinationConstraintCase::kSideSlice;
        const auto & output = plan.View(plan.ViewId(planned.imported.outputs.front()));
        bool         found  = false;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() != "pd_op.permute_single_axis") {
                    continue;
                }
                const auto & writer = plan.View(plan.ViewId(op->result(0)));
                EXPECT_EQ(writer.buffer_id == output.buffer_id, accepted) << dump.str();
                if (accepted) {
                    EXPECT_EQ(writer.offset_bytes, output.offset_bytes);
                    EXPECT_EQ(writer.strides_elements[1], scenario == DestinationConstraintCase::kExport ? 3 : 13);
                    EXPECT_NE(dump.str().find("destination_constraint writer="), std::string::npos);
                }
                found = true;
            }
        }
        EXPECT_EQ(found, scenario != DestinationConstraintCase::kExternalSource);
    }
}

// Regression for TrySectionFamily committing while Run() iterates result_.groups_:
// two consecutive DDR Split -> Concat families (each Concat fanned out to both
// Conv1x1 and GlobalAveragePool, whose incompatible iteration grids prevent
// group-local Concat fusion and keep cat1/cat2 as kForward DDR buffers) force
// TrySectionFamily to commit and continue the outer reverse-group traversal
// without invalidating iterators.
TEST(TileCompilerZeroCopyTest, SectionFamilyRedirectionCommitsWithoutInvalidatingGroupIteration) {
    auto build = []() {
        SpineGraphTestBuilder b("section_family_redirect");
        const auto            f32 = ::spacemit::core::dtype::kFloat32;
        b.AddInput("x", { 1, 4, 4, 8 }, f32);
        b.AddInput("y", { 1, 4, 4, 4 }, f32);
        b.AddInitializer("w1", { 12, 12, 1, 1 }, f32);
        b.AddInitializer("w2", { 16, 16, 1, 1 }, f32);
        auto add_conv1x1 = [&](const std::string & name, const std::string & in, const std::string & w,
                               const std::string & out) {
            auto & conv = b.AddNode(name, "Conv", { in, w }, { out });
            conv.AddAttribute("kernel_shape", std::vector<int64_t>{ 1, 1 });
            conv.AddAttribute("strides", std::vector<int64_t>{ 1, 1 });
            conv.AddAttribute("pads", std::vector<int64_t>{ 0, 0, 0, 0 });
            conv.AddAttribute("dilations", std::vector<int64_t>{ 1, 1 });
            conv.AddAttribute("group", 1);
            conv.AddAttribute("data_format", std::string("NHWC"));
        };
        b.AddTensor("rx", { 1, 4, 4, 8 }, f32);
        b.AddNode("relu_x", "Relu", { "x" }, { "rx" });
        b.AddTensor("s0", { 1, 4, 4, 4 }, f32);
        b.AddTensor("s1", { 1, 4, 4, 4 }, f32);
        b.AddNode("split_x", "Split", { "rx" }, { "s0", "s1" }).AddAttribute("axis", 3);
        b.AddTensor("ry", { 1, 4, 4, 4 }, f32);
        b.AddNode("relu_y", "Relu", { "y" }, { "ry" });
        b.AddTensor("cat1", { 1, 4, 4, 12 }, f32);
        b.AddNode("concat1", "Concat", { "s0", "s1", "ry" }, { "cat1" }).AddAttribute("axis", 3);
        b.AddTensor("c1", { 1, 4, 4, 12 }, f32);
        add_conv1x1("conv1", "cat1", "w1", "c1");
        b.AddTensor("g1", { 1, 1, 1, 12 }, f32);
        b.AddNode("gap1", "GlobalAveragePool", { "cat1" }, { "g1" }).AddAttribute("data_format", std::string("NHWC"));
        b.AddTensor("r1", { 1, 4, 4, 12 }, f32);
        b.AddNode("add1", "Add", { "c1", "g1" }, { "r1" });
        b.AddTensor("t0", { 1, 4, 4, 6 }, f32);
        b.AddTensor("t1", { 1, 4, 4, 6 }, f32);
        b.AddNode("split1", "Split", { "r1" }, { "t0", "t1" }).AddAttribute("axis", 3);
        b.AddTensor("cat2", { 1, 4, 4, 16 }, f32);
        b.AddNode("concat2", "Concat", { "t0", "t1", "ry" }, { "cat2" }).AddAttribute("axis", 3);
        b.AddTensor("c2", { 1, 4, 4, 16 }, f32);
        add_conv1x1("conv2", "cat2", "w2", "c2");
        b.AddTensor("g2", { 1, 1, 1, 16 }, f32);
        b.AddNode("gap2", "GlobalAveragePool", { "cat2" }, { "g2" }).AddAttribute("data_format", std::string("NHWC"));
        b.AddOutput("out", { 1, 4, 4, 16 }, f32);
        b.AddNode("add2", "Add", { "c2", "g2" }, { "out" });
        return b.Build();
    };

    std::unordered_map<std::string, std::vector<uint8_t>> payloads;
    for (const auto & [name, dim] : {
             std::pair<std::string, int>{ "w1", 12 },
              { "w2", 16 }
    }) {
        std::vector<float> eye(dim * dim, 0.0f);
        for (int i = 0; i < dim; ++i) {
            eye[i * dim + i] = 1.0f;
        }
        payloads[name].resize(eye.size() * sizeof(float));
        std::memcpy(payloads[name].data(), eye.data(), payloads[name].size());
    }

    auto               graph   = build();
    auto               planned = PlanGraph(*graph, payloads);
    std::ostringstream dump;
    planned.plan.Dump(dump);
    const std::string dump_str = dump.str();
    size_t            accepted = 0;
    for (size_t pos = 0; (pos = dump_str.find(" accepted", pos)) != std::string::npos; pos += 9) {
        ++accepted;
    }
    EXPECT_GE(accepted, 2u) << "Both Split -> Concat section families must commit via TrySectionFamily\n" << dump_str;

    // Execute numerically to confirm both redirected families match reference.
    std::vector<float> x_vals(4 * 4 * 8), y_vals(4 * 4 * 4);
    for (size_t i = 0; i < x_vals.size(); ++i) {
        x_vals[i] = static_cast<float>(static_cast<int>(i) - 50) * 0.0625f;
    }
    for (size_t i = 0; i < y_vals.size(); ++i) {
        y_vals[i] = static_cast<float>(static_cast<int>(i) - 20) * 0.125f;
    }
    auto x_buf = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat32, { 1, 4, 4, 8 });
    auto y_buf = HostTensorBuffer::Make("y", ::spacemit::core::dtype::kFloat32, { 1, 4, 4, 4 });
    WriteTyped(x_buf, x_vals);
    WriteTyped(y_buf, y_vals);
    auto outputs = ExecuteGraph(build(), payloads, { x_buf, y_buf }, 4, 0x9301ULL);
    ASSERT_EQ(outputs.size(), 1U);
    const auto actual = ReadTyped<float>(outputs.front());
    ASSERT_EQ(actual.size(), 4u * 4u * 16u);
    auto add_gap = [](const std::vector<float> & in, int C) {
        std::vector<float> mean(C, 0.0f);
        for (int p = 0; p < 16; ++p) {
            for (int c = 0; c < C; ++c) {
                mean[c] += in[p * C + c] / 16.0f;
            }
        }
        std::vector<float> out(16 * C);
        for (int p = 0; p < 16; ++p) {
            for (int c = 0; c < C; ++c) {
                out[p * C + c] = in[p * C + c] + mean[c];
            }
        }
        return out;
    };
    std::vector<float> cat1(16 * 12);
    for (int p = 0; p < 16; ++p) {
        for (int c = 0; c < 8; ++c) {
            cat1[p * 12 + c] = std::max(0.0f, x_vals[p * 8 + c]);
        }
        for (int c = 0; c < 4; ++c) {
            cat1[p * 12 + 8 + c] = std::max(0.0f, y_vals[p * 4 + c]);
        }
    }
    const auto         r1 = add_gap(cat1, 12);
    std::vector<float> cat2(16 * 16);
    for (int p = 0; p < 16; ++p) {
        for (int c = 0; c < 12; ++c) {
            cat2[p * 16 + c] = r1[p * 12 + c];
        }
        for (int c = 0; c < 4; ++c) {
            cat2[p * 16 + 12 + c] = std::max(0.0f, y_vals[p * 4 + c]);
        }
    }
    const auto want = add_gap(cat2, 16);
    for (size_t i = 0; i < want.size(); ++i) {
        EXPECT_NEAR(actual[i], want[i], 1e-4f) << "at index " << i;
    }
}

TEST(TileCompilerZeroCopyTest, BufferViewsDisjointHandlesSingleAndMultiRowSymmetrically) {
    const auto f32 = ::cinn::common::Float(32);

    framework::SpineBufferView single_row;
    single_row.buffer_id        = 1;
    single_row.offset_bytes     = 16;
    single_row.dtype            = f32;
    single_row.shape            = { 1, 1, 2 };
    single_row.strides_elements = { 2, 2, 1 };

    framework::SpineBufferView multi_row;
    multi_row.buffer_id        = 1;
    multi_row.offset_bytes     = 8;
    multi_row.dtype            = f32;
    multi_row.shape            = { 1, 3, 2 };
    multi_row.strides_elements = { 24, 8, 1 };

    EXPECT_TRUE(framework::BufferViewsDisjoint(single_row, multi_row));
    EXPECT_TRUE(framework::BufferViewsDisjoint(multi_row, single_row));

    framework::SpineBufferView rank4;
    rank4.buffer_id        = 1;
    rank4.offset_bytes     = 0;
    rank4.dtype            = f32;
    rank4.shape            = { 1, 2, 2, 2 };
    rank4.strides_elements = { 32, 16, 8, 1 };

    framework::SpineBufferView rank3;
    rank3.buffer_id        = 1;
    rank3.offset_bytes     = 12;
    rank3.dtype            = f32;
    rank3.shape            = { 1, 4, 3 };
    rank3.strides_elements = { 32, 8, 1 };

    EXPECT_TRUE(framework::BufferViewsDisjoint(rank4, rank3));
    EXPECT_TRUE(framework::BufferViewsDisjoint(rank3, rank4));

    auto overlap         = multi_row;
    overlap.offset_bytes = 12;
    EXPECT_FALSE(framework::BufferViewsDisjoint(multi_row, overlap));
    EXPECT_FALSE(framework::BufferViewsDisjoint(overlap, multi_row));
}

// Verify [1,640,4] -> [1,4,640] permute redirects directly into the stride-656
// concat destination for float32, float16, AND int8 (direct 1-byte permute uses
// spe.permute_vector_only and staged permute scatters with DDR row pitch), and
// numerically verify int8 transposed output plus untouched adjacent 16 channels.
TEST(TileCompilerZeroCopyTest, PermuteMoveRedirectsIntoPitchedConcatForFloatAndInt8) {
    for (const auto dtype :
         { ::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kInt8 }) {
        SCOPED_TRACE(::spacemit::core::DTypeName(dtype));
        auto                                  graph   = BuildPermuteMoveConcatBlock(dtype);
        auto                                  planned = PlanGraph(*graph, {});
        const auto &                          plan    = planned.plan;
        const auto &                          output  = plan.View(plan.ViewId(planned.imported.outputs.front()));
        std::vector<const ::pir::Operation *> ops;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.permute_single_axis") {
                    ops.push_back(op);
                }
            }
        }
        ASSERT_EQ(ops.size(), 1U);
        const auto & writer = plan.View(plan.ViewId(ops.front()->result(0)));
        EXPECT_EQ(writer.buffer_id, output.buffer_id);
        EXPECT_EQ(writer.strides_elements[1], 656);
    }

    std::vector<int8_t> x_vals(640 * 4);
    for (size_t i = 0; i < x_vals.size(); ++i) {
        x_vals[i] = static_cast<int8_t>((static_cast<int>(i) * 37 % 251) - 125);
    }
    std::vector<int8_t> other_vals(4 * 16);
    for (size_t i = 0; i < other_vals.size(); ++i) {
        other_vals[i] = static_cast<int8_t>(100 - static_cast<int>(i));
    }
    for (int64_t threads : { 1, 4 }) {
        SCOPED_TRACE(::testing::Message() << "int8 permute+concat threads=" << threads);
        auto x_buf     = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kInt8, { 1, 640, 4 });
        auto other_buf = HostTensorBuffer::Make("other", ::spacemit::core::dtype::kInt8, { 1, 4, 16 });
        WriteTyped(x_buf, x_vals);
        WriteTyped(other_buf, other_vals);
        auto outputs = ExecuteGraph(BuildPermuteMoveConcatBlock(::spacemit::core::dtype::kInt8), {},
                                    { x_buf, other_buf }, threads, 0x9400ULL + static_cast<uint64_t>(threads));
        ASSERT_EQ(outputs.size(), 1U);
        const auto actual = ReadTyped<int8_t>(outputs.front());
        ASSERT_EQ(actual.size(), 4u * 656u);
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 640; ++col) {
                EXPECT_EQ(actual[row * 656 + col], x_vals[col * 4 + row]) << "row=" << row << " col=" << col;
            }
            for (int col = 0; col < 16; ++col) {
                EXPECT_EQ(actual[row * 656 + 640 + col], other_vals[row * 16 + col])
                    << "adjacent channel corrupted at row=" << row << " col=" << col;
            }
        }
    }
}

// Verify PermuteExpandSingleAxis supports pixel-pitched outputs (e.g. C=3 -> CA=4
// written directly into a stride-8 channel concat buffer) while rejecting non-unit
// channel strides, and confirm execution leaves the adjacent 4 channels untouched.
TEST(TileCompilerZeroCopyTest, PermuteExpandSingleAxisAllowsChannelConcatPitchAndPreservesNeighbors) {
    auto graph    = BuildExpandHead(3, 3, { 1, 1, 1, 1 });
    auto imported = SpineGraphImporter::ImportForAnalysis(*graph, BuildQdqModelInitializerData(*graph));
    RunPassesFrontendCommon(imported);
    framework::RunPassesTargetSpecialization(imported, HostOption(4));
    const auto producers = FindOps(*imported.program, "pd_op.permute_expand_single_axis");
    ASSERT_EQ(producers.size(), 1U);
    const auto * op   = producers.front();
    const auto   type = op->result(0).type().dyn_cast<::pir::DenseTensorType>();
    ASSERT_TRUE(type);
    const auto shape = ::common::vectorize<int64_t>(type.dims());
    ASSERT_EQ(shape.size(), 4U);
    const auto dense = framework::DenseElementStrides(shape);

    EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op, shape, dense));

    auto outer_pitched = dense;
    outer_pitched[1] += shape[3];
    outer_pitched[0] = shape[1] * outer_pitched[1] + outer_pitched[1];
    EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op, shape, outer_pitched));

    auto channel_concat_pitched = dense;
    channel_concat_pitched[2] += 4;
    channel_concat_pitched[1] = shape[2] * channel_concat_pitched[2];
    channel_concat_pitched[0] = shape[1] * channel_concat_pitched[1];
    EXPECT_TRUE(spe::SupportsStridedWholeOperatorOutput(*op, shape, channel_concat_pitched));

    auto non_unit_channel_stride = dense;
    for (auto & s : non_unit_channel_stride) {
        s *= 2;
    }
    EXPECT_FALSE(spe::SupportsStridedWholeOperatorOutput(*op, shape, non_unit_channel_stride));
    EXPECT_TRUE(spe::AcceptsSectionStorage(*op, 0, false, ::cinn::common::I8(), shape, dense));
    EXPECT_FALSE(spe::AcceptsSectionStorage(*op, 0, false, ::cinn::common::I8(), shape, non_unit_channel_stride));

    // Directly execute PermuteExpandSingleAxisForward on C=3, W=8 -> CA=4 into
    // a pixel-stride-8 buffer (adjacent 4 channels prefilled with sentinels).
    constexpr int64_t   N = 1, C = 3, H = 2, W = 8, CA = 4, kStrideC = 8;
    constexpr int8_t    kPadFill = -17;
    std::vector<int8_t> in_data(N * C * H * W);
    for (size_t i = 0; i < in_data.size(); ++i) {
        in_data[i] = static_cast<int8_t>((static_cast<int>(i) * 11 % 100) - 50);
    }
    std::vector<int8_t> out_data(N * H * W * kStrideC);
    for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
            for (int64_t c = 0; c < kStrideC; ++c) {
                out_data[(h * W + w) * kStrideC + c] = static_cast<int8_t>(60 + ((h * W + w + c) % 40));
            }
        }
    }
    const auto saved_out = out_data;

    int64_t        in_shape[4]{ N, C, H, W };
    int64_t        in_strides[4]{ C * H * W, H * W, W, 1 };
    int64_t        fill_shape[1]{ 1 };
    int64_t        fill_strides[1]{ 1 };
    int8_t         fill_val = kPadFill;
    int64_t        out_shape[4]{ N, H, W, CA };
    int64_t        out_strides[4]{ H * W * kStrideC, W * kStrideC, kStrideC, 1 };
    const DLTensor prepare_inputs[2]{
        ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kInt8, 4, in_shape, in_strides),
        ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kInt8, 1, fill_shape, fill_strides),
    };
    const DLTensor prepare_out =
        ::spacemit::core::MakeTensor(nullptr, ::spacemit::core::dtype::kInt8, 4, out_shape, out_strides);
    const DLTensor inputs[2]{
        ::spacemit::core::MakeTensor(in_data.data(), ::spacemit::core::dtype::kInt8, 4, in_shape, in_strides),
        ::spacemit::core::MakeTensor(&fill_val, ::spacemit::core::dtype::kInt8, 1, fill_shape, fill_strides),
    };
    const DLTensor out_tensor =
        ::spacemit::core::MakeTensor(out_data.data(), ::spacemit::core::dtype::kInt8, 4, out_shape, out_strides);

    mlir::speir::SpineCompilerRuntimeContext rt{};
    void *                                   site_slot = nullptr;
    rt.num_threads                                     = 1;
    rt.contrib_operator_ctx                            = &site_slot;
    rt.contrib_operator_ctx_count                      = 1;
    rt.alloc_fn                                        = [](int64_t, int64_t size, int64_t) noexcept -> void * {
        return spert::Alloc(static_cast<size_t>(size));
    };
    rt.free_fn = [](int64_t, void * ptr, int64_t) noexcept {
        spert::Free(ptr);
    };

    const int32_t rc =
        mlir::speir::speoperator::PermuteExpandSingleAxisPrepare(&rt, 0, prepare_inputs, 2, &prepare_out, 1, "");
    ASSERT_EQ(rc, 0);
    ASSERT_NE(site_slot, nullptr);
    spert::Stream stream(spert::default_backend());
    auto          fut = stream.launch(spert::Grid{ 1 }, [&](spert::Context * worker) {
        mlir::speir::speoperator::PermuteExpandSingleAxisForward(worker, site_slot, inputs, 2, &out_tensor, 1);
    });
    ASSERT_TRUE(fut.valid());
    ASSERT_EQ(fut.sync(), spert::Status::Ok);
    rt.free_fn(0, site_slot, 0);

    for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
            const int64_t base = (h * W + w) * kStrideC;
            for (int64_t c = 0; c < C; ++c) {
                EXPECT_EQ(out_data[base + c], in_data[(c * H + h) * W + w]) << "h=" << h << " w=" << w << " c=" << c;
            }
            EXPECT_EQ(out_data[base + 3], kPadFill) << "padded align channel mismatch at h=" << h << " w=" << w;
            for (int64_t c = CA; c < kStrideC; ++c) {
                EXPECT_EQ(out_data[base + c], saved_out[base + c])
                    << "adjacent channel overwritten at h=" << h << " w=" << w << " c=" << c;
            }
        }
    }
}

TEST(TileCompilerZeroCopyTest, RedirectConcatPreservesWholeOperatorInputOutputDisjointness) {
    constexpr int64_t S = 19, H = 3, D = 5, C = H * D;
    for (bool reverse_order : { false, true }) {
        SCOPED_TRACE(::testing::Message() << "reverse_order=" << reverse_order);
        SpineGraphTestBuilder b("concat_whole_op_rw_overlap");
        const auto            f32 = ::spacemit::core::dtype::kFloat32;
        b.AddInput("a", { 1, S, C }, f32);
        b.AddInput("b", { 1, S, C }, f32);
        b.AddInitializer("divisor", {}, f32);
        b.AddTensor("x", { 1, S, C }, f32);
        b.AddNode("add_x", "Add", { "a", "b" }, { "x" });
        for (const std::string name : { "q", "k", "v" }) {
            b.AddTensor(name + "_split", { 1, S, H, D }, f32);
            b.AddNode(name + "_split", "Reshape", { "x" }, { name + "_split" })
                .AddAttribute("shape", std::vector<int64_t>{ 1, S, H, D });
            b.AddTensor(name + "_head",
                        name == "k" ? std::vector<int64_t>{ 1, H, D, S } : std::vector<int64_t>{ 1, H, S, D }, f32);
            b.AddNode(name + "_head", "Transpose", { name + "_split" }, { name + "_head" })
                .AddAttribute("perm",
                              name == "k" ? std::vector<int64_t>{ 0, 2, 3, 1 } : std::vector<int64_t>{ 0, 2, 1, 3 });
        }
        b.AddTensor("scaled_q", { 1, H, S, D }, f32);
        b.AddNode("scale", "Div", { "q_head", "divisor" }, { "scaled_q" });
        b.AddTensor("scores", { 1, H, S, S }, f32);
        b.AddNode("qk", "MatMul", { "scaled_q", "k_head" }, { "scores" });
        b.AddTensor("prob", { 1, H, S, S }, f32);
        b.AddNode("softmax", "Softmax", { "scores" }, { "prob" }).AddAttribute("axis", -1);
        b.AddTensor("head_out", { 1, H, S, D }, f32);
        b.AddNode("pv", "MatMul", { "prob", "v_head" }, { "head_out" });
        b.AddTensor("merge", { 1, S, H, D }, f32);
        b.AddNode("merge", "Transpose", { "head_out" }, { "merge" })
            .AddAttribute("perm", std::vector<int64_t>{ 0, 2, 1, 3 });
        b.AddTensor("y", { 1, S, C }, f32);
        b.AddNode("y", "Reshape", { "merge" }, { "y" }).AddAttribute("shape", std::vector<int64_t>{ 1, S, C });
        b.AddTensor("cat", { 1, S, 2 * C }, f32);
        b.AddNode("concat", "Concat",
                  reverse_order ? std::vector<std::string>{ "y", "x" } : std::vector<std::string>{ "x", "y" },
                  { "cat" })
            .AddAttribute("axis", 2);
        b.AddOutput("out", { 1, S, 2 * C }, f32);
        b.AddNode("relu", "Relu", { "cat" }, { "out" });

        std::unordered_map<std::string, std::vector<uint8_t>> payloads;
        const float                                           divisor = 8.0f;
        payloads["divisor"].resize(sizeof(divisor));
        std::memcpy(payloads["divisor"].data(), &divisor, sizeof(divisor));

        auto         graph   = b.Build();
        auto         planned = PlanGraph(*graph, payloads, 4);
        const auto & plan    = planned.plan;

        const ::pir::Operation * attn = nullptr;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.attention") {
                    attn = op;
                }
            }
        }
        ASSERT_NE(attn, nullptr);
        const auto & in_view  = plan.View(plan.ViewId(attn->operand_source(0)));
        const auto & out_view = plan.View(plan.ViewId(attn->result(0)));
        const auto   span_end = [](const framework::SpineBufferView & v) {
            return v.offset_bytes + v.SpanBytes();
        };
        EXPECT_TRUE(in_view.buffer_id != out_view.buffer_id || span_end(in_view) <= out_view.offset_bytes ||
                    span_end(out_view) <= in_view.offset_bytes);

        const framework::SpineValueNames    names(plan, *planned.imported.program);
        framework::SpineGroupLoweringDriver driver(HostOption(4).target, 4);
        driver.SetAxisRoleMap(planned.roles);
        EXPECT_NO_THROW(driver.Run(planned.imported.program.get(), plan, names));
    }
}

TEST(TileCompilerZeroCopyTest, ThreeDimensionalQkvSplitAliasesAttentionInputsAndMatchesReference) {
    constexpr int64_t B = 1, S = 19, H = 3, D = 5, C = H * D;
    for (auto precision : { ModelPrecision::kF32, ModelPrecision::kF16 }) {
        SCOPED_TRACE(::testing::Message() << "precision=" << static_cast<int>(precision));
        const int64_t elem_bytes = precision == ModelPrecision::kF16 ? 2 : 4;
        const auto    payloads   = BuildPackedQkvAttentionInitializerData(precision);
        auto          graph      = BuildPackedQkvAttentionBlock(precision, B);
        auto          planned    = PlanGraph(*graph, payloads, 4);
        const auto &  plan       = planned.plan;

        const ::pir::Operation *split = nullptr, *attn = nullptr;
        for (const auto & group : plan.groups()) {
            for (const auto * op : group.compute_ops) {
                if (op->name() == "pd_op.split") {
                    split = op;
                } else if (op->name() == "pd_op.attention") {
                    attn = op;
                }
            }
        }
        ASSERT_NE(split, nullptr);
        ASSERT_NE(attn, nullptr);

        EXPECT_TRUE(plan.Copies(split).empty()) << "3D QKV Split -> Attention must alias without forward DDR copies";
        const auto &               src_view = plan.View(plan.ViewId(split->operand_source(0)));
        const std::vector<int64_t> expected_strides{ S * 3 * C, 3 * C, 1 };
        for (uint32_t slot = 0; slot < 3; ++slot) {
            const auto & view = plan.View(plan.ViewId(split->result(slot)));
            EXPECT_EQ(view.buffer_id, src_view.buffer_id);
            EXPECT_EQ(view.strides_elements, expected_strides);
            EXPECT_EQ(view.offset_bytes, src_view.offset_bytes + static_cast<int64_t>(slot) * C * elem_bytes);
            EXPECT_EQ(plan.ViewId(attn->operand_source(slot)), plan.ViewId(split->result(slot)));
        }

        const auto cinn_dtype = precision == ModelPrecision::kF16 ? ::cinn::common::F16() : ::cinn::common::F32();
        for (uint32_t slot = 0; slot < 3; ++slot) {
            EXPECT_TRUE(
                spe::AcceptsSectionStorage(*attn, slot, false, cinn_dtype, { 2, S, C }, { S * 3 * C, 3 * C, 1 }));
            EXPECT_FALSE(
                spe::AcceptsSectionStorage(*attn, slot, false, cinn_dtype, { 2, S, C }, { S * 6 * C, 6 * C, 2 }));
            EXPECT_FALSE(spe::AcceptsSectionStorage(*attn, slot, false, cinn_dtype, { 2, S, C }, { S * 10, 10, 1 }));
            EXPECT_FALSE(spe::AcceptsSectionStorage(*attn, slot, false, cinn_dtype, { 2, 1, C }, { C, 0, 1 }));
            EXPECT_FALSE(spe::AcceptsSectionStorage(*attn, slot, false, cinn_dtype, { S, C }, { 3 * C, 1 }));
        }
        EXPECT_TRUE(spe::AcceptsSectionStorage(*attn, 0, true, cinn_dtype, { 2, S, C }, { S * 6 * C, 6 * C, 2 }));

        // Numerically verify F32 execution via real SpineTileCompilerGraphExecutor.
        if (precision == ModelPrecision::kF32) {
            std::vector<float> x(B * S * C);
            for (size_t i = 0; i < x.size(); ++i) {
                x[i] = static_cast<float>((static_cast<int>(i) * 19 % 37) - 18) * 0.05f;
            }
            std::vector<float> w(C * 3 * C);
            std::memcpy(w.data(), payloads.at("qkv_w").data(), w.size() * sizeof(float));

            std::vector<float> qkv(B * S * 3 * C, 0.0f);
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t col = 0; col < 3 * C; ++col) {
                    float acc = 0.0f;
                    for (int64_t k = 0; k < C; ++k) {
                        acc += x[s * C + k] * w[k * (3 * C) + col];
                    }
                    qkv[s * (3 * C) + col] = acc;
                }
            }
            const auto qkv_at = [&](int64_t s, int64_t section, int64_t h, int64_t d) {
                return qkv[s * (3 * C) + section * C + h * D + d];
            };
            std::vector<float> expected(B * S * C, 0.0f);
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t row = 0; row < S; ++row) {
                    std::vector<float> scores(S), probs(S);
                    for (int64_t col = 0; col < S; ++col) {
                        float sum = 0.0f;
                        for (int64_t d = 0; d < D; ++d) {
                            sum += (qkv_at(row, 0, h, d) / 8.0f) * qkv_at(col, 1, h, d);
                        }
                        scores[col] = sum;
                    }
                    const float max_s = *std::max_element(scores.begin(), scores.end());
                    float       denom = 0.0f;
                    for (int64_t col = 0; col < S; ++col) {
                        probs[col] = std::exp(scores[col] - max_s);
                        denom += probs[col];
                    }
                    for (auto & p : probs) {
                        p /= denom;
                    }
                    for (int64_t d = 0; d < D; ++d) {
                        float sum = 0.0f;
                        for (int64_t col = 0; col < S; ++col) {
                            sum += probs[col] * qkv_at(col, 2, h, d);
                        }
                        expected[(row * H + h) * D + d] = sum;
                    }
                }
            }

            for (int64_t threads : { 1, 3 }) {
                SCOPED_TRACE(::testing::Message() << "qkv attention threads=" << threads);
                auto in_buf = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat32, { B, S, C });
                WriteTyped(in_buf, x);
                auto outputs = ExecuteGraph(BuildPackedQkvAttentionBlock(precision, B), payloads, { in_buf }, threads,
                                            0x9500ULL + static_cast<uint64_t>(threads));
                ASSERT_EQ(outputs.size(), 1U);
                const auto actual = ReadTyped<float>(outputs.front());
                ASSERT_EQ(actual.size(), expected.size());
                for (size_t i = 0; i < expected.size(); ++i) {
                    EXPECT_NEAR(actual[i], expected[i], 1e-4f) << "at index " << i;
                }
            }
        }
    }
}

}  // namespace
}  // namespace spacemit
}  // namespace onnxruntime
