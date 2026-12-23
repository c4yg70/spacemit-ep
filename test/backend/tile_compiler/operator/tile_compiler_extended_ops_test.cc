// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Capability, lowering, and compiled E2E execution tests for extended operators
// on the TileCompiler backend: ConstantOfShape, Transpose (12 dtypes), Cast (12x12),
// Abs / Clip / ReduceSum (11 numeric dtypes), Logical (Not/And/Or/Xor),
// Bitwise (BitwiseNot/And/Or/Xor), and GatherElements (1/2/4/8-byte widths).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/tile_compiler/spine_tile_compiler_capability.h"
#include "backend/tile_compiler/spine_tile_compiler_graph_executor.h"
#include "core/core.h"
#include "framework/spine_graph.h"
#include "paddle/cinn/backends/codegen_c_spine_ir.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/framework/spine_bufferization.h"
#include "paddle/cinn/hlir/framework/spine_zero_copy_analysis.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/frontend/passes_frontend_common.h"
#include "paddle/frontend/spine_graph_importer.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/program.h"
#include "spacemit_ep_core.h"
#include "spe_kernel_cxx.h"
#include "spert_arch_info.h"
#include "spine_graph_test_builder.h"

namespace onnxruntime::spacemit {
namespace {

namespace framework = ::cinn::hlir::framework;
using ::spacemit::backend::SpineTileCompilerCapability;
using ::spacemit::backend::SpineTileCompilerGraphExecutor;
using ::spacemit::core::SpineDims;
using ::spacemit::framework::SpineExecutorOptions;
using ::spacemit::framework::SpineGraph;

void AttachTensorAttr(::spacemit::framework::SpineNode &   node,
                      const std::string &                  attr_name,
                      ONNX_NAMESPACE::TensorProto_DataType onnx_dtype,
                      const void *                         data,
                      size_t                               nbytes) {
    auto & attr = node.Attributes()[attr_name];
    attr.set_name(attr_name);
    attr.set_type(ONNX_NAMESPACE::AttributeProto_AttributeType_TENSOR);
    auto * t = attr.mutable_t();
    t->set_data_type(onnx_dtype);
    t->add_dims(1);
    t->set_raw_data(data, nbytes);
}

template <typename T> std::vector<uint8_t> PackBytes(const std::vector<T> & values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    return bytes;
}

void AttachInitializers(SpineGraph & graph, const std::unordered_map<std::string, std::vector<uint8_t>> & payloads) {
    for (const auto & [name, bytes] : payloads) {
        const auto * tensor = graph.GetSpineTensor(name);
        ASSERT_NE(tensor, nullptr) << "Missing initializer tensor: " << name;
        auto proto = std::make_shared<ONNX_NAMESPACE::TensorProto>();
        proto->set_name(name);
        proto->set_data_type(::spacemit::framework::SpineTensor::ConvertToOnnxDataType(tensor->Type()));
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

std::string DiscoverCcpkgDir() {
    if (const char * env = std::getenv("SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR"); env && *env) {
        return env;
    }
    std::error_code ec;
    auto            dir = std::filesystem::canonical("/proc/self/exe", ec).parent_path();
#if defined(__riscv)
    const char * arch_dir = "riscv64";
#else
    const char * arch_dir = "x86_64";
#endif
    for (int level = 0; level < 6 && !dir.empty(); ++level, dir = dir.parent_path()) {
        const auto kit = dir / "ccpkg";
        if (std::filesystem::is_regular_file(kit / "lib" / arch_dir / "target.txt", ec)) {
            return kit.string();
        }
    }
    return {};
}

std::vector<HostTensorBuffer> ExecuteGraph(std::unique_ptr<SpineGraph>                                   graph,
                                           const std::unordered_map<std::string, std::vector<uint8_t>> & init_payloads,
                                           std::vector<HostTensorBuffer>                                 inputs,
                                           int64_t                                                       num_threads,
                                           uint64_t                                                      hash_seed,
                                           bool disable_quick_gelu = false) {
    AttachInitializers(*graph, init_payloads);
    SpineTileCompilerCapability::CheckAndLegalizeGraph(*graph);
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
    compile_options.disable_quick_gelu      = disable_quick_gelu;
    compile_options.tile_compiler_ccpkg_dir = DiscoverCcpkgDir();
    EXPECT_FALSE(compile_options.tile_compiler_ccpkg_dir.empty()) << "ccpkg not found for TileCompiler E2E execution";

    SpineTileCompilerGraphExecutor executor(std::move(graph), options, compile_options);
    executor.SetOrderedInputs(in_names);
    executor.SetOrderedOutputs(out_names);
    executor.BindInputs(in_ptrs);
    executor.Compile();
    for (const auto & output : outputs) {
        const auto & info = executor.GetOutputInfo(output.name);
        EXPECT_EQ(info.dtype, output.dtype);
        EXPECT_EQ(info.shape, output.shape);
    }
    executor.BindOutputs(out_ptrs);
    const auto status = executor.Predict();
    EXPECT_TRUE(status.ok()) << status.message();
    return outputs;
}

TEST(TileCompilerExtendedOps, CapabilityContractsForNewAndExtendedOperators) {
    // 1. ConstantOfShape: constant 1D positive shape (rank 1..4) accepted; dynamic & rank-0 rejected.
    {
        SpineGraphTestBuilder b("tc_cos_ok");
        b.AddInitializer("shape", { 2 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat16);
        auto &           node = b.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        const _spe_fp16_ val  = static_cast<_spe_fp16_>(2.5f);
        AttachTensorAttr(node, "value", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16, &val, sizeof(val));
        auto graph = b.Build();
        AttachInitializers(*graph, {
                                       { "shape", PackBytes<int64_t>({ 2, 3 }) }
        });
        EXPECT_TRUE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }
    {
        SpineGraphTestBuilder b("tc_cos_dynamic");
        b.AddInput("shape", { 2 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", { -1, -1 }, ::spacemit::core::dtype::kFloat32);
        b.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }
    {
        SpineGraphTestBuilder b("tc_cos_rank0");
        b.AddInitializer("shape", { 0 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", {}, ::spacemit::core::dtype::kFloat32);
        b.AddNode("cos", "ConstantOfShape", { "shape" }, { "y" });
        auto graph = b.Build();
        AttachInitializers(*graph, {
                                       { "shape", {} }
        });
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }

    // 2. Bitwise ops require opset >= 18 and integer dtypes (reject float/bool).
    {
        SpineGraphTestBuilder b("tc_bw_old");
        b.AddInput("x", { 4 }, ::spacemit::core::dtype::kInt32);
        b.AddOutput("y", { 4 }, ::spacemit::core::dtype::kInt32);
        b.AddNode("bw", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(17);
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }
    {
        SpineGraphTestBuilder b("tc_bw_float");
        b.AddInput("a", { 4 }, ::spacemit::core::dtype::kFloat32);
        b.AddInput("b", { 4 }, ::spacemit::core::dtype::kFloat32);
        b.AddOutput("y", { 4 }, ::spacemit::core::dtype::kFloat32);
        b.AddNode("bw", "BitwiseOr", { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }

    // 3. Logical ops reject non-BOOL.
    {
        SpineGraphTestBuilder b("tc_logic_byte");
        b.AddInput("x", { 4 }, ::spacemit::core::dtype::kUInt8);
        b.AddOutput("y", { 4 }, ::spacemit::core::dtype::kUInt8);
        b.AddNode("n", "Not", { "x" }, { "y" });
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }

    // 4. Abs / Clip / ReduceSum reject BOOL.
    for (const std::string & op : { "Abs", "Clip", "ReduceSum" }) {
        SpineGraphTestBuilder b("tc_num_bool_" + op);
        b.AddInput("x", { 2, 3 }, ::spacemit::core::dtype::kBool);
        b.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kBool);
        b.AddNode("op", op, { "x" }, { "y" });
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get())) << op;
    }

    // 5. GatherElements rejects non-int indices and rank > 4.
    {
        SpineGraphTestBuilder b("tc_ge_float_idx");
        b.AddInput("data", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        b.AddInput("idx", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        b.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kFloat32);
        b.AddNode("ge", "GatherElements", { "data", "idx" }, { "y" }).AddAttribute("axis", 1);
        auto graph = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*graph->GetSpineNodes().front(), graph.get()));
    }
}

TEST(TileCompilerExtendedOps, CapabilityKeepsBoolViewsAndStaticGather) {
    namespace dtype = ::spacemit::core::dtype;
    SpineGraphTestBuilder builder("bool_views");
    builder.AddInput("one", { 1 }, dtype::kBool);
    builder.AddTensor("flag", {}, dtype::kBool);
    builder.AddOutput("restored", { 1 }, dtype::kBool);
    builder.AddInput("x", { 2, 3 }, dtype::kBool);
    builder.AddInitializer("index", {}, dtype::kInt64);
    builder.AddOutput("picked", { 3 }, dtype::kBool);
    builder.AddNode("drop", "Squeeze", { "one" }, { "flag" }).AddAttribute("axes", SpineDims{ 0 });
    builder.AddNode("restore", "Unsqueeze", { "flag" }, { "restored" }).AddAttribute("axes", SpineDims{ 0 });
    builder.AddNode("pick", "Gather", { "x", "index" }, { "picked" });
    auto graph = builder.Build();
    AttachInitializers(*graph, {
                                   { "index", PackBytes<int64_t>({ 1 }) }
    });
    EXPECT_NO_THROW(SpineTileCompilerCapability::CheckAndLegalizeGraph(*graph));
}

TEST(TileCompilerExtendedOps, ExecuteConstantOfShapeConsumedByBitwiseAndLargeUInt64) {
    // ConstantOfShape(UINT64 > INT64_MAX) XOR runtime UINT64 input
    SpineGraphTestBuilder b("tc_e2e_cos_u64_xor");
    b.AddInitializer("shape", { 2 }, ::spacemit::core::dtype::kInt64);
    b.AddInput("x", { 2, 4 }, ::spacemit::core::dtype::kUInt64);
    b.AddTensor("mask", { 2, 4 }, ::spacemit::core::dtype::kUInt64);
    b.AddOutput("y", { 2, 4 }, ::spacemit::core::dtype::kUInt64);

    auto &             cos   = b.AddNode("cos", "ConstantOfShape", { "shape" }, { "mask" });
    constexpr uint64_t kFill = 0xf0e1d2c3b4a59687ULL;  // > INT64_MAX
    AttachTensorAttr(cos, "value", ONNX_NAMESPACE::TensorProto_DataType_UINT64, &kFill, sizeof(kFill));
    b.AddNode("bxor", "BitwiseXor", { "x", "mask" }, { "y" }).SetSinceVersion(18);

    auto                        in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kUInt64, { 2, 4 });
    const std::vector<uint64_t> x_vals{ 0ULL,
                                        1ULL,
                                        ~0ULL,
                                        0x0123456789abcdefULL,
                                        0x8000000000000000ULL,
                                        42ULL,
                                        0xaaaaaaaaaaaaaaaaULL,
                                        0x5555555555555555ULL };
    WriteTyped(in, x_vals);

    const auto outputs = ExecuteGraph(b.Build(),
                                      {
                                          { "shape", PackBytes<int64_t>({ 2, 4 }) }
    },
                                      { in }, 4, 0x7101ULL);
    ASSERT_EQ(outputs.size(), 1u);
    const auto actual = ReadTyped<uint64_t>(outputs[0]);
    for (size_t i = 0; i < x_vals.size(); ++i) {
        EXPECT_EQ(actual[i], x_vals[i] ^ kFill) << "i=" << i;
    }
}

TEST(TileCompilerExtendedOps, ExecuteLogicalChainWithBroadcastAndOrtBoolBoundary) {
    // Split into two 2-op graphs (Not+And, Or+Xor) so Debug CI stays fast while
    // exercising all four logical ops, broadcasting, non-canonical bool bytes,
    // and the logical BOOL type on both graph boundaries.
    auto                 a     = HostTensorBuffer::Make("a", ::spacemit::core::dtype::kBool, { 2, 3, 4 });
    auto                 b_buf = HostTensorBuffer::Make("b", ::spacemit::core::dtype::kBool, { 1, 1, 4 });
    std::vector<uint8_t> a_vals(24);
    for (size_t i = 0; i < 24; ++i) {
        a_vals[i] = (i % 3 == 0) ? 0 : static_cast<uint8_t>(2 + (i % 5));  // non-canonical nonzero
    }
    const std::vector<uint8_t> b_vals{ 0, 1, 7, 255 };
    WriteTyped(a, a_vals);
    WriteTyped(b_buf, b_vals);

    {
        SpineGraphTestBuilder b("tc_e2e_logical_not_and");
        b.AddInput("a", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddInput("b", { 1, 1, 4 }, ::spacemit::core::dtype::kBool);
        b.AddTensor("na", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddOutput("y", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddNode("not_a", "Not", { "a" }, { "na" });
        b.AddNode("and_nab", "And", { "na", "b" }, { "y" });

        const auto outputs = ExecuteGraph(b.Build(), {}, { a, b_buf }, 4, 0x7102ULL);
        const auto actual  = ReadTyped<uint8_t>(outputs[0]);
        for (size_t i = 0; i < 24; ++i) {
            const bool expected = (!(a_vals[i] != 0)) && (b_vals[i % 4] != 0);
            EXPECT_EQ(actual[i], expected ? uint8_t{ 1 } : uint8_t{ 0 }) << "i=" << i;
        }
    }
    {
        SpineGraphTestBuilder b("tc_e2e_logical_or_xor");
        b.AddInput("a", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddInput("b", { 1, 1, 4 }, ::spacemit::core::dtype::kBool);
        b.AddTensor("oab", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddOutput("y", { 2, 3, 4 }, ::spacemit::core::dtype::kBool);
        b.AddNode("or_ab", "Or", { "a", "b" }, { "oab" });
        b.AddNode("xor_out", "Xor", { "oab", "a" }, { "y" });

        const auto outputs = ExecuteGraph(b.Build(), {}, { a, b_buf }, 4, 0x7112ULL);
        const auto actual  = ReadTyped<uint8_t>(outputs[0]);
        for (size_t i = 0; i < 24; ++i) {
            const bool av       = a_vals[i] != 0;
            const bool bv       = b_vals[i % 4] != 0;
            const bool expected = (av || bv) != av;
            EXPECT_EQ(actual[i], expected ? uint8_t{ 1 } : uint8_t{ 0 }) << "i=" << i;
        }
    }
}

TEST(TileCompilerExtendedOps, ExecuteBitwiseChainAcrossSignedAndUnsignedWidths) {
    // Exercise BitwiseNot, BitwiseAnd, BitwiseOr, BitwiseXor with broadcast on INT16 and UINT32.
    auto                 a     = HostTensorBuffer::Make("a", ::spacemit::core::dtype::kInt16, { 2, 3, 4 });
    auto                 b_buf = HostTensorBuffer::Make("b", ::spacemit::core::dtype::kInt16, { 1, 3, 1 });
    std::vector<int16_t> a_vals(24);
    for (size_t i = 0; i < 24; ++i) {
        a_vals[i] = static_cast<int16_t>((i * 2573) - 16384);
    }
    const std::vector<int16_t> b_vals{ static_cast<int16_t>(0x0f0f), static_cast<int16_t>(0xf0f0),
                                       static_cast<int16_t>(0x8001) };
    WriteTyped(a, a_vals);
    WriteTyped(b_buf, b_vals);

    {
        SpineGraphTestBuilder b("tc_e2e_bw_i16_not_and");
        b.AddInput("a", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddInput("b", { 1, 3, 1 }, ::spacemit::core::dtype::kInt16);
        b.AddTensor("t1", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddOutput("y", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddNode("bn", "BitwiseNot", { "a" }, { "t1" }).SetSinceVersion(18);
        b.AddNode("ba", "BitwiseAnd", { "t1", "b" }, { "y" }).SetSinceVersion(18);

        const auto outputs = ExecuteGraph(b.Build(), {}, { a, b_buf }, 4, 0x7103ULL);
        const auto actual  = ReadTyped<int16_t>(outputs[0]);
        for (size_t i = 0; i < 24; ++i) {
            const int16_t exp = static_cast<int16_t>((~a_vals[i]) & b_vals[(i / 4) % 3]);
            EXPECT_EQ(actual[i], exp) << "i=" << i;
        }
    }
    {
        SpineGraphTestBuilder b("tc_e2e_bw_i16_or_xor");
        b.AddInput("a", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddInput("b", { 1, 3, 1 }, ::spacemit::core::dtype::kInt16);
        b.AddTensor("t1", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddOutput("y", { 2, 3, 4 }, ::spacemit::core::dtype::kInt16);
        b.AddNode("bo", "BitwiseOr", { "a", "b" }, { "t1" }).SetSinceVersion(18);
        b.AddNode("bx", "BitwiseXor", { "t1", "b" }, { "y" }).SetSinceVersion(18);

        const auto outputs = ExecuteGraph(b.Build(), {}, { a, b_buf }, 4, 0x7113ULL);
        const auto actual  = ReadTyped<int16_t>(outputs[0]);
        for (size_t i = 0; i < 24; ++i) {
            const int16_t bv  = b_vals[(i / 4) % 3];
            const int16_t exp = static_cast<int16_t>((a_vals[i] | bv) ^ bv);
            EXPECT_EQ(actual[i], exp) << "i=" << i;
        }
    }
    {
        SpineGraphTestBuilder b("tc_e2e_bw_u32");
        b.AddInput("a", { 4, 4 }, ::spacemit::core::dtype::kUInt32);
        b.AddInput("b", { 1, 4 }, ::spacemit::core::dtype::kUInt32);
        b.AddOutput("y", { 4, 4 }, ::spacemit::core::dtype::kUInt32);
        b.AddNode("ba", "BitwiseAnd", { "a", "b" }, { "y" }).SetSinceVersion(18);

        auto                  a_u32 = HostTensorBuffer::Make("a", ::spacemit::core::dtype::kUInt32, { 4, 4 });
        auto                  b_u32 = HostTensorBuffer::Make("b", ::spacemit::core::dtype::kUInt32, { 1, 4 });
        std::vector<uint32_t> a_u32_vals(16);
        for (size_t i = 0; i < 16; ++i) {
            a_u32_vals[i] = 0x80000000U + static_cast<uint32_t>(i * 0x1010101U);
        }
        const std::vector<uint32_t> b_u32_vals{ 0xffffffffU, 0x00ff00ffU, 0xf0f0f0f0U, 0x80000001U };
        WriteTyped(a_u32, a_u32_vals);
        WriteTyped(b_u32, b_u32_vals);

        const auto outputs = ExecuteGraph(b.Build(), {}, { a_u32, b_u32 }, 4, 0x7104ULL);
        const auto actual  = ReadTyped<uint32_t>(outputs[0]);
        for (size_t i = 0; i < 16; ++i) {
            EXPECT_EQ(actual[i], a_u32_vals[i] & b_u32_vals[i % 4]) << "i=" << i;
        }
    }
}

TEST(TileCompilerExtendedOps, ExecuteTransposeEightByteAndCastMatrix) {
    // 1a. 8-byte FLOAT64 matrix Transpose (exercises spekernel::*::spe_permute<8> M8 + M1 tail)
    {
        SpineGraphTestBuilder b("tc_e2e_transpose_f64_matrix");
        b.AddInput("x", { 2, 11, 13 }, ::spacemit::core::dtype::kFloat64);
        b.AddOutput("y", { 2, 13, 11 }, ::spacemit::core::dtype::kFloat64);
        b.AddNode("tr", "Transpose", { "x" }, { "y" }).AddAttribute("perm", std::vector<int>{ 0, 2, 1 });

        auto                in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat64, { 2, 11, 13 });
        std::vector<double> vals(2 * 11 * 13);
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<double>(i) * 0.75 - 19.25;
        }
        WriteTyped(in, vals);
        const auto outputs = ExecuteGraph(b.Build(), {}, { in }, 4, 0x7115ULL);
        const auto actual  = ReadTyped<double>(outputs[0]);
        for (int b0 = 0; b0 < 2; ++b0) {
            for (int m = 0; m < 11; ++m) {
                for (int n = 0; n < 13; ++n) {
                    EXPECT_DOUBLE_EQ(actual[(b0 * 13 + n) * 11 + m], vals[(b0 * 11 + m) * 13 + n]);
                }
            }
        }
    }
    // 1b. 8-byte FLOAT64 non-matrix axis rotation (exercises general copy path)
    {
        SpineGraphTestBuilder b("tc_e2e_transpose_f64");
        b.AddInput("x", { 2, 3, 4 }, ::spacemit::core::dtype::kFloat64);
        b.AddOutput("y", { 4, 2, 3 }, ::spacemit::core::dtype::kFloat64);
        b.AddNode("tr", "Transpose", { "x" }, { "y" }).AddAttribute("perm", std::vector<int>{ 2, 0, 1 });

        auto                in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat64, { 2, 3, 4 });
        std::vector<double> vals(24);
        for (size_t i = 0; i < 24; ++i) {
            vals[i] = static_cast<double>(i) * 1.125 - 7.5;
        }
        WriteTyped(in, vals);
        const auto outputs = ExecuteGraph(b.Build(), {}, { in }, 4, 0x7105ULL);
        const auto actual  = ReadTyped<double>(outputs[0]);
        for (int i0 = 0; i0 < 2; ++i0) {
            for (int i1 = 0; i1 < 3; ++i1) {
                for (int i2 = 0; i2 < 4; ++i2) {
                    EXPECT_DOUBLE_EQ(actual[(i2 * 2 + i0) * 3 + i1], vals[(i0 * 3 + i1) * 4 + i2]);
                }
            }
        }
    }

    // 2. Two 3-hop Cast chains exercising newly opened dtypes:
    //    (a) FLOAT64 -> FLOAT16 -> UINT16 -> UINT32
    //    (b) UINT32 -> INT64 -> BOOL -> UINT64
    {
        SpineGraphTestBuilder b("tc_e2e_cast_chain_a");
        const SpineDims       shape{ 2, 4 };
        b.AddInput("x", shape, ::spacemit::core::dtype::kFloat64);
        b.AddTensor("c1", shape, ::spacemit::core::dtype::kFloat16);
        b.AddTensor("c2", shape, ::spacemit::core::dtype::kUInt16);
        b.AddOutput("y", shape, ::spacemit::core::dtype::kUInt32);

        b.AddNode("n1", "Cast", { "x" }, { "c1" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_FLOAT16);
        b.AddNode("n2", "Cast", { "c1" }, { "c2" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_UINT16);
        b.AddNode("n3", "Cast", { "c2" }, { "y" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_UINT32);

        auto in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat64, shape);
        WriteTyped<double>(in, { 0.0, 1.0, 256.0, 0.25, 512.0, 3.5, 0.0, 1024.0 });
        const auto outputs = ExecuteGraph(b.Build(), {}, { in }, 4, 0x7106ULL);
        EXPECT_EQ(ReadTyped<uint32_t>(outputs[0]), (std::vector<uint32_t>{ 0, 1, 256, 0, 512, 3, 0, 1024 }));
    }
    {
        SpineGraphTestBuilder b("tc_e2e_cast_chain_b");
        const SpineDims       shape{ 2, 4 };
        b.AddInput("x", shape, ::spacemit::core::dtype::kUInt32);
        b.AddTensor("c1", shape, ::spacemit::core::dtype::kInt64);
        b.AddTensor("c2", shape, ::spacemit::core::dtype::kBool);
        b.AddOutput("y", shape, ::spacemit::core::dtype::kUInt64);

        b.AddNode("n1", "Cast", { "x" }, { "c1" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_INT64);
        b.AddNode("n2", "Cast", { "c1" }, { "c2" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_BOOL);
        b.AddNode("n3", "Cast", { "c2" }, { "y" }).AddAttribute("to", ONNX_NAMESPACE::TensorProto_DataType_UINT64);

        auto in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kUInt32, shape);
        WriteTyped<uint32_t>(in, { 0, 1, 256, 0, 512, 3, 0, 1024 });
        const auto outputs = ExecuteGraph(b.Build(), {}, { in }, 4, 0x7116ULL);
        // 256 -> int64(256) -> bool(true) -> uint64(1) (verifies nonzero test before narrowing).
        EXPECT_EQ(ReadTyped<uint64_t>(outputs[0]), (std::vector<uint64_t>{ 0, 1, 1, 0, 1, 1, 0, 1 }));
    }
}

TEST(TileCompilerExtendedOps, ExecuteWindowAverageWithBoundedClip) {
    // A plain pool would return [-3, -.5, 4], its legacy ReLU [0, 0, 4].
    // Neither implements a Clip with two finite nonzero bounds.
    const auto            dtype = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("window_average_clip");
    builder.AddInput("x", { 1, 4, 5, 3 }, dtype);
    builder.AddTensor("avg", { 1, 2, 3, 3 }, dtype);
    builder.AddInitializer("lower", { 1 }, dtype);
    builder.AddInitializer("upper", { 1 }, dtype);
    builder.AddOutput("y", { 1, 2, 3, 3 }, dtype);
    auto & pool = builder.AddNode("pool", "AveragePool", { "x" }, { "avg" });
    pool.AddAttribute("kernel_shape", std::vector<int64_t>{ 3, 3 });
    pool.AddAttribute("strides", std::vector<int64_t>{ 1, 1 });
    pool.AddAttribute("data_format", std::string("NHWC"));
    builder.AddNode("clip", "Clip", { "avg", "lower", "upper" }, { "y" }).SetSinceVersion(13);
    std::vector<float> input, expected;
    for (int pixel = 0; pixel < 20; ++pixel) {
        input.insert(input.end(), { -3.f, -.5f, 4.f });
    }
    for (int pixel = 0; pixel < 6; ++pixel) {
        expected.insert(expected.end(), { -1.f, -.5f, 2.f });
    }

    auto in = HostTensorBuffer::Make("x", dtype, { 1, 4, 5, 3 });
    WriteTyped(in, input);
    const auto outputs =
        ExecuteGraph(builder.Build(),
                     {
                         { "lower", PackBytes<float>({ -1.f }) },
                         { "upper", PackBytes<float>({ 2.f })  }
    },
                     { in }, 1, 0x7120ULL);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(ReadTyped<float>(outputs.front()), expected);
}

TEST(TileCompilerExtendedOps, ExecuteFloatingClipForHalfAndFloat) {
    for (const bool half : { false, true }) {
        SCOPED_TRACE(half ? "fp16" : "fp32");
        const auto            dtype = half ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
        SpineGraphTestBuilder b(half ? "tc_e2e_clip_f16" : "tc_e2e_clip_f32");
        const SpineDims       shape{ 2, 4 };
        b.AddInput("x", shape, dtype);
        b.AddInitializer("hi", {}, dtype);
        b.AddOutput("y", shape, dtype);
        b.AddNode("clip", "Clip", { "x", "", "hi" }, { "y" }).SetSinceVersion(13);

        auto                                                  in = HostTensorBuffer::Make("x", dtype, shape);
        std::unordered_map<std::string, std::vector<uint8_t>> init;
        if (half) {
            WriteTyped<_spe_fp16_>(in, { _spe_fp16_(-100.f), _spe_fp16_(-1.5f), _spe_fp16_(0.f), _spe_fp16_(2.5f),
                                         _spe_fp16_(3.f), _spe_fp16_(6.f), _spe_fp16_(100.f), _spe_fp16_(-0.25f) });
            init.emplace("hi", PackBytes<_spe_fp16_>({ _spe_fp16_(2.5f) }));
        } else {
            WriteTyped<float>(in, { -100.f, -1.5f, 0.f, 2.5f, 3.f, 6.f, 100.f, -0.25f });
            init.emplace("hi", PackBytes<float>({ 2.5f }));
        }
        const auto outputs = ExecuteGraph(b.Build(), init, { in }, 1, half ? 0x7122ULL : 0x7123ULL);
        ASSERT_EQ(outputs.size(), 1U);
        if (half) {
            const auto               actual = ReadTyped<_spe_fp16_>(outputs.front());
            const std::vector<float> expected{ -100.f, -1.5f, 0.f, 2.5f, 2.5f, 2.5f, 2.5f, -0.25f };
            ASSERT_EQ(actual.size(), expected.size());
            for (size_t i = 0; i < expected.size(); ++i) {
                EXPECT_FLOAT_EQ(static_cast<float>(actual[i]), expected[i]);
            }
        } else {
            EXPECT_EQ(ReadTyped<float>(outputs.front()),
                      (std::vector<float>{ -100.f, -1.5f, 0.f, 2.5f, 2.5f, 2.5f, 2.5f, -0.25f }));
        }
    }
}

TEST(TileCompilerExtendedOps, ExecuteQuantizedGlobalAverageWithLegacyAbi) {
    const auto            i8  = ::spacemit::core::dtype::kInt8;
    const auto            f32 = ::spacemit::core::dtype::kFloat32;
    SpineGraphTestBuilder builder("quantized_global_average");
    const SpineDims       shape{ 1, 1, 2, 3 };
    builder.AddInput("x", shape, i8);
    builder.AddInitializer("xs", { 1 }, f32);
    builder.AddInitializer("xz", { 1 }, i8);
    builder.AddInitializer("ys", { 1 }, f32);
    builder.AddInitializer("yz", { 1 }, i8);
    builder.AddTensor("decoded", shape, f32);
    builder.AddTensor("avg", { 1, 1, 1, 3 }, f32);
    builder.AddOutput("y", { 1, 1, 1, 3 }, i8);
    builder.AddNode("decode", "DequantizeLinear", { "x", "xs", "xz" }, { "decoded" });
    builder.AddNode("pool", "GlobalAveragePool", { "decoded" }, { "avg" }).AddAttribute("data_format", "NHWC");
    builder.AddNode("encode", "QuantizeLinear", { "avg", "ys", "yz" }, { "y" });

    auto in = HostTensorBuffer::Make("x", i8, shape);
    WriteTyped<int8_t>(in, { 1, 2, 3, 10, 20, 30 });
    const auto outputs = ExecuteGraph(builder.Build(),
                                      {
                                          { "xs", PackBytes<float>({ .25f }) },
                                          { "xz", PackBytes<int8_t>({ 1 })   },
                                          { "ys", PackBytes<float>({ .5f })  },
                                          { "yz", PackBytes<int8_t>({ -3 })  }
    },
                                      { in }, 4, 0x7121ULL);
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(ReadTyped<int8_t>(outputs.front()), (std::vector<int8_t>{ -1, 2, 5 }));
}

TEST(TileCompilerExtendedOps, ExecuteAbsClipInt64MinAndReduceSumNumeric) {
    // 1. Clip(INT64) with omitted min (verifies INT64_MIN C codegen!) followed by Abs(INT64)
    {
        SpineGraphTestBuilder b("tc_e2e_clip_i64_abs");
        const SpineDims       shape{ 2, 4 };
        b.AddInput("x", shape, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("hi", {}, ::spacemit::core::dtype::kInt64);
        b.AddTensor("clipped", shape, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", shape, ::spacemit::core::dtype::kInt64);

        b.AddNode("clip", "Clip", { "x", "", "hi" }, { "clipped" }).SetSinceVersion(13);
        b.AddNode("abs", "Abs", { "clipped" }, { "y" });

        auto in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kInt64, shape);
        WriteTyped<int64_t>(in, { -10000000000LL, -50, -1, 0, 1, 10, 50, 10000000000LL });
        const auto outputs = ExecuteGraph(b.Build(),
                                          {
                                              { "hi", PackBytes<int64_t>({ 25 }) }
        },
                                          { in }, 4, 0x7107ULL);
        const auto actual  = ReadTyped<int64_t>(outputs[0]);
        EXPECT_EQ(actual, (std::vector<int64_t>{ 10000000000LL, 50, 1, 0, 1, 10, 25, 25 }));
    }

    // 2. Clip(UINT32) with omitted max (verifies UINT32_MAX u-suffix C codegen!)
    {
        SpineGraphTestBuilder b("tc_e2e_clip_u32");
        const SpineDims       shape{ 4 };
        b.AddInput("x", shape, ::spacemit::core::dtype::kUInt32);
        b.AddInitializer("lo", {}, ::spacemit::core::dtype::kUInt32);
        b.AddOutput("y", shape, ::spacemit::core::dtype::kUInt32);
        b.AddNode("clip", "Clip", { "x", "lo" }, { "y" }).SetSinceVersion(13);

        auto in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kUInt32, shape);
        WriteTyped<uint32_t>(in, { 0U, 10U, 100U, 4000000000U });
        const auto outputs = ExecuteGraph(b.Build(),
                                          {
                                              { "lo", PackBytes<uint32_t>({ 50U }) }
        },
                                          { in }, 2, 0x7108ULL);
        EXPECT_EQ(ReadTyped<uint32_t>(outputs[0]), (std::vector<uint32_t>{ 50U, 50U, 100U, 4000000000U }));
    }

    // 3. ReduceSum on raw INT8 (non-QDQ) and FLOAT64 (trailing & non-trailing axes)
    {
        SpineGraphTestBuilder b("tc_e2e_rsum_i8");
        b.AddInput("x", { 2, 3, 4 }, ::spacemit::core::dtype::kInt8);
        b.AddInitializer("axes", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", { 2, 3 }, ::spacemit::core::dtype::kInt8);
        auto & n = b.AddNode("rs", "ReduceSum", { "x", "axes" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("keepdims", 0);

        auto                in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kInt8, { 2, 3, 4 });
        std::vector<int8_t> vals(24);
        for (size_t i = 0; i < 24; ++i) {
            vals[i] = static_cast<int8_t>(static_cast<int>(i % 7) - 3);
        }
        WriteTyped(in, vals);
        const auto outputs = ExecuteGraph(b.Build(),
                                          {
                                              { "axes", PackBytes<int64_t>({ -1 }) }
        },
                                          { in }, 4, 0x7109ULL);
        const auto actual  = ReadTyped<int8_t>(outputs[0]);
        for (int i = 0; i < 6; ++i) {
            int sum = 0;
            for (int k = 0; k < 4; ++k) {
                sum += vals[i * 4 + k];
            }
            EXPECT_EQ(actual[i], static_cast<int8_t>(sum)) << "i=" << i;
        }
    }
    {
        SpineGraphTestBuilder b("tc_e2e_rsum_f64_axis0");
        b.AddInput("x", { 3, 4 }, ::spacemit::core::dtype::kFloat64);
        b.AddInitializer("axes", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddOutput("y", { 4 }, ::spacemit::core::dtype::kFloat64);
        auto & n = b.AddNode("rs", "ReduceSum", { "x", "axes" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("keepdims", 0);

        auto in = HostTensorBuffer::Make("x", ::spacemit::core::dtype::kFloat64, { 3, 4 });
        WriteTyped<double>(in, { 1.5, -2.0, 3.25, 4.0, 0.5, 5.0, -1.25, 2.0, 2.0, 1.0, 0.0, -6.0 });
        const auto outputs = ExecuteGraph(b.Build(),
                                          {
                                              { "axes", PackBytes<int64_t>({ 0 }) }
        },
                                          { in }, 4, 0x710aULL);
        const auto actual  = ReadTyped<double>(outputs[0]);
        EXPECT_EQ(actual, (std::vector<double>{ 4.0, 4.0, 2.0, 0.0 }));
    }
}

TEST(TileCompilerExtendedOps, ExecuteGatherElementsAcrossAllFourWidthsAndThreads) {
    auto run_ge = []<typename DataT, typename IdxT>(DLDataType data_dtype, DLDataType idx_dtype, int axis,
                                                    int64_t num_threads, uint64_t seed) {
        const SpineDims data_shape{ 2, 4, 5 };
        const SpineDims idx_shape{ 2, 3, 4 };
        const int       norm_axis = axis < 0 ? axis + 3 : axis;
        const int64_t   axis_dim  = data_shape[norm_axis];

        SpineGraphTestBuilder b("tc_e2e_ge");
        b.AddInput("data", data_shape, data_dtype);
        b.AddInput("indices", idx_shape, idx_dtype);
        b.AddOutput("y", idx_shape, data_dtype);
        b.AddNode("ge", "GatherElements", { "data", "indices" }, { "y" }).AddAttribute("axis", axis);

        auto data_buf = HostTensorBuffer::Make("data", data_dtype, data_shape);
        auto idx_buf  = HostTensorBuffer::Make("indices", idx_dtype, idx_shape);

        std::vector<DataT> data_vals(40);
        for (size_t i = 0; i < data_vals.size(); ++i) {
            data_vals[i] = static_cast<DataT>(static_cast<int32_t>(i + 10));
        }
        std::vector<IdxT> idx_vals(24);
        for (size_t i = 0; i < idx_vals.size(); ++i) {
            idx_vals[i] = static_cast<IdxT>(static_cast<int64_t>((i * 3 + 1) % (2 * axis_dim)) - axis_dim);
        }
        WriteTyped(data_buf, data_vals);
        WriteTyped(idx_buf, idx_vals);

        const auto outputs = ExecuteGraph(b.Build(), {}, { data_buf, idx_buf }, num_threads, seed);
        const auto actual  = ReadTyped<DataT>(outputs[0]);

        const std::array<int64_t, 3> strides{ 20, 5, 1 };
        for (int i0 = 0; i0 < 2; ++i0) {
            for (int i1 = 0; i1 < 3; ++i1) {
                for (int i2 = 0; i2 < 4; ++i2) {
                    const size_t linear = static_cast<size_t>((i0 * 3 + i1) * 4 + i2);
                    int64_t      idx    = static_cast<int64_t>(idx_vals[linear]);
                    if (idx < 0) {
                        idx += axis_dim;
                    }
                    std::array<int64_t, 3> c{ i0, i1, i2 };
                    c[norm_axis]     = idx;
                    const size_t src = static_cast<size_t>(c[0] * strides[0] + c[1] * strides[1] + c[2] * strides[2]);
                    EXPECT_EQ(actual[linear], data_vals[src]) << "axis=" << axis << " linear=" << linear;
                }
            }
        }
    };

    // 1-byte (UINT8), 2-byte (FLOAT16), 4-byte (FLOAT32), 8-byte (INT64) across INT32/INT64 indices & 1/4 threads.
    run_ge.template operator()<uint8_t, int32_t>(::spacemit::core::dtype::kUInt8, ::spacemit::core::dtype::kInt32, 0, 1,
                                                 0x710bULL);
    run_ge.template operator()<_spe_fp16_, int64_t>(::spacemit::core::dtype::kFloat16, ::spacemit::core::dtype::kInt64,
                                                    1, 4, 0x710cULL);
    run_ge.template operator()<float, int32_t>(::spacemit::core::dtype::kFloat32, ::spacemit::core::dtype::kInt32, -1,
                                               4, 0x710dULL);
    run_ge.template operator()<int64_t, int64_t>(::spacemit::core::dtype::kInt64, ::spacemit::core::dtype::kInt64, 1, 4,
                                                 0x710eULL);
}

TEST(TileCompilerExtendedOps, ExecuteStandaloneGluNodes) {
    using namespace ::spacemit::core::dtype;
    const SpineDims       shape{ 2, 7 };
    SpineGraphTestBuilder builder("tc_standalone_glu");
    builder.AddInput("a", shape, kFloat32);
    builder.AddInput("b", shape, kFloat32);
    builder.AddOutput("swish", shape, kFloat32);
    builder.AddOutput("erf", shape, kFloat32);
    builder.AddOutput("tanh", shape, kFloat32);
    builder.AddNode("swi", "SwiGLU", { "a", "b" }, { "swish" }).SetSinceVersion(28);
    builder.AddNode("ge", "GeGLU", { "a", "b" }, { "erf" }).SetSinceVersion(29);
    auto & approx = builder.AddNode("ge_tanh", "GeGLU", { "a", "b" }, { "tanh" });
    approx.SetSinceVersion(29);
    approx.AddAttribute("approximate", std::string("tanh"));

    auto                     a = HostTensorBuffer::Make("a", kFloat32, shape);
    auto                     b = HostTensorBuffer::Make("b", kFloat32, shape);
    const std::vector<float> x{ -3, -2, -1, -.5, 0, .5, 1, 2, 3, .25, 1.5, 2.5, -1.5, -2.5 };
    const std::vector<float> gate{ 2, -3, .25, 1, 2, 0, -3, 1, -1, .25, -2, .5, 3, -1 };
    WriteTyped(a, x);
    WriteTyped(b, gate);
    const auto outputs = ExecuteGraph(builder.Build(), {}, { a, b }, 2, 0x71ffULL);
    ASSERT_EQ(outputs.size(), 3u);
    const auto swish = ReadTyped<float>(outputs[0]);
    const auto erf   = ReadTyped<float>(outputs[1]);
    const auto tanh  = ReadTyped<float>(outputs[2]);
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = x[i], product = v * gate[i];
        EXPECT_NEAR(swish[i], product / (1 + std::exp(-v)), 1e-5);
        EXPECT_NEAR(erf[i], 0.5 * product * (1 + std::erf(v / std::sqrt(2.0))), 1e-5);
        EXPECT_NEAR(tanh[i], 0.5 * product * (1 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v))), 1e-5);
    }
}

TEST(TileCompilerExtendedOps, ExecuteSliceSplitGeGLUAcrossPrecisionAndVariants) {
    constexpr double  kInvSqrt2    = 0.70710678118654752440;
    constexpr double  kSqrt2OverPi = 0.79788456080286535588;
    constexpr double  kGeluCoefA   = 0.044715;
    constexpr int64_t B = 2, S = 5, W = 32, H = 16;

    uint64_t seed     = 0x7200ULL;
    auto     run_case = [&]<typename T>(DLDataType dtype, const std::string & approx, bool gelu_on_rhs,
                                        int64_t num_threads) {
        SCOPED_TRACE(std::string(dtype == ::spacemit::core::dtype::kFloat16 ? "f16_" : "f32_") + approx +
                         (gelu_on_rhs ? "_rhs_" : "_lhs_") + std::to_string(num_threads) + "t");
        SpineGraphTestBuilder b("tc_e2e_slice_geglu_" + approx);
        b.AddInput("x", { B, S, W }, dtype);
        b.AddInitializer("st0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("st1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("ax", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("sp", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddTensor("gate", { B, S, H }, dtype);
        b.AddTensor("act", { B, S, H }, dtype);
        b.AddTensor("g", { B, S, H }, dtype);
        b.AddOutput("y", { B, S, H }, dtype);
        b.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        b.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        b.AddNode("gelu", "Gelu", { "act" }, { "g" }).AddAttribute("approximate", approx);
        b.AddNode("mul", "Mul",
                  gelu_on_rhs ? std::vector<std::string>{ "gate", "g" } : std::vector<std::string>{ "g", "gate" },
                      { "y" });

        auto           in = HostTensorBuffer::Make("x", dtype, { B, S, W });
        std::vector<T> vals(static_cast<size_t>(B * S * W));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<T>(-3.0f + static_cast<float>((i * 7) % 61) * 0.1f);
        }
        WriteTyped(in, vals);
        const std::unordered_map<std::string, std::vector<uint8_t>> inits = {
            { "st0", PackBytes<int64_t>({ H }) },
            { "en0", PackBytes<int64_t>({ W }) },
            { "st1", PackBytes<int64_t>({ 0 }) },
            { "en1", PackBytes<int64_t>({ H }) },
            { "ax",  PackBytes<int64_t>({ 2 }) },
            { "sp",  PackBytes<int64_t>({ 1 }) },
        };
        const auto outputs = ExecuteGraph(b.Build(), inits, { in }, num_threads, seed++);
        const auto actual  = ReadTyped<T>(outputs[0]);
        ASSERT_EQ(actual.size(), static_cast<size_t>(B * S * H));
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 1e-5;
        for (int64_t r = 0; r < B * S; ++r) {
            for (int64_t c = 0; c < H; ++c) {
                const float xv = static_cast<float>(vals[static_cast<size_t>(r * W + c)]);
                const float gv = static_cast<float>(vals[static_cast<size_t>(r * W + H + c)]);
                const float gu =
                    approx == "none" ?
                            0.5f * xv * (1.0f + static_cast<float>(std::erf(xv * kInvSqrt2))) :
                            0.5f * xv *
                            (1.0f + static_cast<float>(std::tanh(kSqrt2OverPi * (xv + kGeluCoefA * xv * xv * xv))));
                const float exp_v = static_cast<float>(static_cast<T>(gu * gv));
                const float act_v = static_cast<float>(actual[static_cast<size_t>(r * H + c)]);
                EXPECT_NEAR(act_v, exp_v, tol + tol * std::abs(exp_v)) << "r=" << r << " c=" << c;
            }
        }
    };

    for (const std::string approx : { "none", "tanh" }) {
        for (bool gelu_on_rhs : { false, true }) {
            for (int64_t threads : { 1, 4 }) {
                run_case.template operator()<float>(::spacemit::core::dtype::kFloat32, approx, gelu_on_rhs, threads);
                run_case.template operator()<_spe_fp16_>(::spacemit::core::dtype::kFloat16, approx, gelu_on_rhs,
                                                         threads);
            }
        }
    }

    // Multi-op fused TileCompiler group: Slice+Slice -> Gelu+Mul -> Add -> Relu
    // (lowered as Split -> GeGLU -> Add -> Relu, exercising group scratch staging).
    auto run_fused_chain = [&]<typename T>(DLDataType dtype, const std::string & approx) {
        SCOPED_TRACE(std::string("tc_fused_chain_") + (dtype == ::spacemit::core::dtype::kFloat16 ? "f16_" : "f32_") +
                     approx);
        SpineGraphTestBuilder b("tc_fused_geglu_chain_" + approx);
        b.AddInput("x", { B, S, W }, dtype);
        b.AddInput("bias", { B, S, H }, dtype);
        b.AddInitializer("st0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("st1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("ax", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("sp", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddTensor("gate", { B, S, H }, dtype);
        b.AddTensor("act", { B, S, H }, dtype);
        b.AddTensor("g", { B, S, H }, dtype);
        b.AddTensor("geglu_out", { B, S, H }, dtype);
        b.AddTensor("added", { B, S, H }, dtype);
        b.AddOutput("y", { B, S, H }, dtype);
        b.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        b.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        b.AddNode("gelu", "Gelu", { "act" }, { "g" }).AddAttribute("approximate", approx);
        b.AddNode("mul", "Mul", { "g", "gate" }, { "geglu_out" });
        b.AddNode("add", "Add", { "geglu_out", "bias" }, { "added" });
        b.AddNode("relu", "Relu", { "added" }, { "y" });

        auto           in   = HostTensorBuffer::Make("x", dtype, { B, S, W });
        auto           bias = HostTensorBuffer::Make("bias", dtype, { B, S, H });
        std::vector<T> vals(static_cast<size_t>(B * S * W)), bvals(static_cast<size_t>(B * S * H));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<T>(-2.5f + static_cast<float>((i * 5) % 51) * 0.1f);
        }
        for (size_t i = 0; i < bvals.size(); ++i) {
            bvals[i] = static_cast<T>(-0.5f + static_cast<float>((i * 3) % 15) * 0.1f);
        }
        WriteTyped(in, vals);
        WriteTyped(bias, bvals);
        const std::unordered_map<std::string, std::vector<uint8_t>> inits = {
            { "st0", PackBytes<int64_t>({ H }) },
            { "en0", PackBytes<int64_t>({ W }) },
            { "st1", PackBytes<int64_t>({ 0 }) },
            { "en1", PackBytes<int64_t>({ H }) },
            { "ax",  PackBytes<int64_t>({ 2 }) },
            { "sp",  PackBytes<int64_t>({ 1 }) },
        };
        const auto outputs = ExecuteGraph(b.Build(), inits, { in, bias }, 4, seed++);
        const auto actual  = ReadTyped<T>(outputs[0]);
        ASSERT_EQ(actual.size(), static_cast<size_t>(B * S * H));
        const double tol = std::is_same_v<T, _spe_fp16_> ? 3e-3 : 1e-5;
        for (int64_t r = 0; r < B * S; ++r) {
            for (int64_t c = 0; c < H; ++c) {
                const float xv = static_cast<float>(vals[static_cast<size_t>(r * W + c)]);
                const float gv = static_cast<float>(vals[static_cast<size_t>(r * W + H + c)]);
                const float bv = static_cast<float>(bvals[static_cast<size_t>(r * H + c)]);
                const float gu =
                    approx == "none" ?
                        0.5f * xv * (1.0f + static_cast<float>(std::erf(xv * kInvSqrt2))) :
                        0.5f * xv *
                            (1.0f + static_cast<float>(std::tanh(kSqrt2OverPi * (xv + kGeluCoefA * xv * xv * xv))));
                const float exp_v = std::max(0.0f, static_cast<float>(static_cast<T>(gu * gv)) + bv);
                const float act_v = static_cast<float>(actual[static_cast<size_t>(r * H + c)]);
                EXPECT_NEAR(act_v, exp_v, tol + tol * std::abs(exp_v)) << "r=" << r << " c=" << c;
            }
        }
    };
    run_fused_chain.template operator()<float>(::spacemit::core::dtype::kFloat32, "none");
    run_fused_chain.template operator()<_spe_fp16_>(::spacemit::core::dtype::kFloat16, "tanh");
}

TEST(TileCompilerExtendedOps, ExecuteSliceSplitSwiGLUAcrossPrecisionAndChains) {
    constexpr int64_t B = 2, S = 4, H = 24, W = 48;
    uint32_t          seed = 0x55170001u;

    auto run_case = [&]<typename T>(DLDataType dtype, bool swish_on_rhs, int64_t num_threads) {
        SCOPED_TRACE(std::string("tc_swiglu_") + (dtype == ::spacemit::core::dtype::kFloat16 ? "f16" : "f32") +
                     (swish_on_rhs ? "_rhs" : "_lhs") + "_t" + std::to_string(num_threads));
        SpineGraphTestBuilder b("tc_slice_split_swiglu");
        b.AddInput("x", { B, S, W }, dtype);
        b.AddInitializer("st0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("st1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("ax", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("sp", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddTensor("gate", { B, S, H }, dtype);
        b.AddTensor("act", { B, S, H }, dtype);
        b.AddTensor("sig", { B, S, H }, dtype);
        b.AddTensor("sw", { B, S, H }, dtype);
        b.AddOutput("y", { B, S, H }, dtype);
        b.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        b.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        b.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
        b.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
        b.AddNode("mul", "Mul",
                  swish_on_rhs ? std::vector<std::string>{ "gate", "sw" } : std::vector<std::string>{ "sw", "gate" },
                  { "y" });

        auto           in = HostTensorBuffer::Make("x", dtype, { B, S, W });
        std::vector<T> vals(static_cast<size_t>(B * S * W));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<T>(-3.0f + static_cast<float>((i * 7) % 61) * 0.1f);
        }
        WriteTyped(in, vals);
        const std::unordered_map<std::string, std::vector<uint8_t>> inits = {
            { "st0", PackBytes<int64_t>({ H }) },
            { "en0", PackBytes<int64_t>({ W }) },
            { "st1", PackBytes<int64_t>({ 0 }) },
            { "en1", PackBytes<int64_t>({ H }) },
            { "ax",  PackBytes<int64_t>({ 2 }) },
            { "sp",  PackBytes<int64_t>({ 1 }) },
        };
        const auto outputs = ExecuteGraph(b.Build(), inits, { in }, num_threads, seed++);
        const auto actual  = ReadTyped<T>(outputs[0]);
        ASSERT_EQ(actual.size(), static_cast<size_t>(B * S * H));
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 1e-5;
        for (int64_t r = 0; r < B * S; ++r) {
            for (int64_t c = 0; c < H; ++c) {
                const float xv    = static_cast<float>(vals[static_cast<size_t>(r * W + c)]);
                const float gv    = static_cast<float>(vals[static_cast<size_t>(r * W + H + c)]);
                const float sw    = xv / (1.0f + std::exp(-xv));
                const float exp_v = static_cast<float>(static_cast<T>(sw * gv));
                const float act_v = static_cast<float>(actual[static_cast<size_t>(r * H + c)]);
                EXPECT_NEAR(act_v, exp_v, tol + tol * std::abs(exp_v)) << "r=" << r << " c=" << c;
            }
        }
    };

    for (bool swish_on_rhs : { false, true }) {
        for (int64_t threads : { 1, 4 }) {
            run_case.template operator()<float>(::spacemit::core::dtype::kFloat32, swish_on_rhs, threads);
            run_case.template operator()<_spe_fp16_>(::spacemit::core::dtype::kFloat16, swish_on_rhs, threads);
        }
    }

    // Multi-op fused TileCompiler group: Split -> SwiGLU -> Add -> Relu.
    auto run_fused_chain = [&]<typename T>(DLDataType dtype) {
        SCOPED_TRACE(std::string("tc_swiglu_chain_") + (dtype == ::spacemit::core::dtype::kFloat16 ? "f16" : "f32"));
        SpineGraphTestBuilder b("tc_fused_swiglu_chain");
        b.AddInput("x", { B, S, W }, dtype);
        b.AddInput("bias", { B, S, H }, dtype);
        b.AddInitializer("st0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en0", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("st1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("en1", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("ax", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddInitializer("sp", { 1 }, ::spacemit::core::dtype::kInt64);
        b.AddTensor("gate", { B, S, H }, dtype);
        b.AddTensor("act", { B, S, H }, dtype);
        b.AddTensor("sig", { B, S, H }, dtype);
        b.AddTensor("sw", { B, S, H }, dtype);
        b.AddTensor("swiglu_out", { B, S, H }, dtype);
        b.AddTensor("added", { B, S, H }, dtype);
        b.AddOutput("y", { B, S, H }, dtype);
        b.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
        b.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
        b.AddNode("sigmoid", "Sigmoid", { "act" }, { "sig" });
        b.AddNode("swish_mul", "Mul", { "act", "sig" }, { "sw" });
        b.AddNode("mul", "Mul", { "sw", "gate" }, { "swiglu_out" });
        b.AddNode("add", "Add", { "swiglu_out", "bias" }, { "added" });
        b.AddNode("relu", "Relu", { "added" }, { "y" });

        auto           in   = HostTensorBuffer::Make("x", dtype, { B, S, W });
        auto           bias = HostTensorBuffer::Make("bias", dtype, { B, S, H });
        std::vector<T> vals(static_cast<size_t>(B * S * W)), bvals(static_cast<size_t>(B * S * H));
        for (size_t i = 0; i < vals.size(); ++i) {
            vals[i] = static_cast<T>(-2.5f + static_cast<float>((i * 5) % 51) * 0.1f);
        }
        for (size_t i = 0; i < bvals.size(); ++i) {
            bvals[i] = static_cast<T>(-0.5f + static_cast<float>((i * 3) % 15) * 0.1f);
        }
        WriteTyped(in, vals);
        WriteTyped(bias, bvals);
        const std::unordered_map<std::string, std::vector<uint8_t>> inits = {
            { "st0", PackBytes<int64_t>({ H }) },
            { "en0", PackBytes<int64_t>({ W }) },
            { "st1", PackBytes<int64_t>({ 0 }) },
            { "en1", PackBytes<int64_t>({ H }) },
            { "ax",  PackBytes<int64_t>({ 2 }) },
            { "sp",  PackBytes<int64_t>({ 1 }) },
        };
        const auto outputs = ExecuteGraph(b.Build(), inits, { in, bias }, 4, seed++);
        const auto actual  = ReadTyped<T>(outputs[0]);
        ASSERT_EQ(actual.size(), static_cast<size_t>(B * S * H));
        const double tol = std::is_same_v<T, _spe_fp16_> ? 3e-3 : 1e-5;
        for (int64_t r = 0; r < B * S; ++r) {
            for (int64_t c = 0; c < H; ++c) {
                const float xv    = static_cast<float>(vals[static_cast<size_t>(r * W + c)]);
                const float gv    = static_cast<float>(vals[static_cast<size_t>(r * W + H + c)]);
                const float bv    = static_cast<float>(bvals[static_cast<size_t>(r * H + c)]);
                const float sw    = xv / (1.0f + std::exp(-xv));
                const float exp_v = std::max(0.0f, static_cast<float>(static_cast<T>(sw * gv)) + bv);
                const float act_v = static_cast<float>(actual[static_cast<size_t>(r * H + c)]);
                EXPECT_NEAR(act_v, exp_v, tol + tol * std::abs(exp_v)) << "r=" << r << " c=" << c;
            }
        }
    };
    run_fused_chain.template operator()<float>(::spacemit::core::dtype::kFloat32);
    run_fused_chain.template operator()<_spe_fp16_>(::spacemit::core::dtype::kFloat16);
}

TEST(TileCompilerExtendedOps, GLULoweringEmitCAndContractRejection) {
    namespace codegen               = ::cinn::backends;
    constexpr int64_t             B = 2, S = 4, H = 16, W = 32;
    framework::TileCompilerOption option;
    option.num_threads = 2;
    SpineArchInfoDef arch{};
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.rvv = 1;

    // 1. Verify Slice+Slice -> Split and Gelu(none/tanh)/Swish+Mul -> GeGLU/SwiGLU
    //    lower to spe_binary_2d with the exact expected op enum in both scalar and rvv EmitC.
    struct Case {
        const char * name;
        const char * approx;  // nullptr => Swish -> SwiGLU
        const char * enum_name;
    };

    const std::vector<Case> cases = {
        { "geglu_erf",  "none",  "spe_binary_op::GegluErf"  },
        { "geglu_tanh", "tanh",  "spe_binary_op::GegluTanh" },
        { "swiglu",     nullptr, "spe_binary_op::Swiglu"    },
    };
    for (const auto & tc : cases) {
        for (const bool fp16 : { false, true }) {
            const auto   dtype   = fp16 ? ::spacemit::core::dtype::kFloat16 : ::spacemit::core::dtype::kFloat32;
            const char * storage = fp16 ? "_spe_fp16_" : "float";
            SCOPED_TRACE(std::string(tc.name) + "_" + storage);

            SpineGraphTestBuilder b(std::string("tc_emitc_") + tc.name);
            b.AddInput("x", { B, S, W }, dtype);
            b.AddInitializer("st0", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddInitializer("en0", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddInitializer("st1", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddInitializer("en1", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddInitializer("ax", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddInitializer("sp", { 1 }, ::spacemit::core::dtype::kInt64);
            b.AddTensor("gate", { B, S, H }, dtype);
            b.AddTensor("act", { B, S, H }, dtype);
            b.AddTensor("a_out", { B, S, H }, dtype);
            b.AddOutput("y", { B, S, H }, dtype);
            b.AddNode("s0", "Slice", { "x", "st0", "en0", "ax", "sp" }, { "gate" });
            b.AddNode("s1", "Slice", { "x", "st1", "en1", "ax", "sp" }, { "act" });
            if (tc.approx != nullptr) {
                b.AddNode("gelu", "Gelu", { "act" }, { "a_out" }).AddAttribute("approximate", std::string(tc.approx));
            } else {
                b.AddNode("swish", "Swish", { "act" }, { "a_out" });
            }
            b.AddNode("mul", "Mul", { "a_out", "gate" }, { "y" });

            const std::unordered_map<std::string, std::vector<uint8_t>> inits = {
                { "st0", PackBytes<int64_t>({ H }) },
                { "en0", PackBytes<int64_t>({ W }) },
                { "st1", PackBytes<int64_t>({ 0 }) },
                { "en1", PackBytes<int64_t>({ H }) },
                { "ax",  PackBytes<int64_t>({ 2 }) },
                { "sp",  PackBytes<int64_t>({ 1 }) },
            };
            auto graph = b.Build();
            AttachInitializers(*graph, inits);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, inits);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported, ::cinn::tile_compiler::TileFrontendOptions(0));

            size_t            splits = 0, slices = 0, fused = 0;
            const std::string expected_op = tc.approx != nullptr ? "pd_op.geglu" : "pd_op.swiglu";
            for (const auto & op : *imported.program->block()) {
                splits += (op.name() == "pd_op.split");
                slices += (op.name() == "pd_op.slice");
                fused += (op.name() == expected_op);
            }
            EXPECT_EQ(slices, 0u);
            EXPECT_EQ(splits, 1u);
            EXPECT_EQ(fused, 1u);

            const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            config.arch                     = arch.value;
            const std::string sig =
                std::string("spe_binary_2d<") + storage + ", " + storage + ", " + storage + ", " + tc.enum_name + ">(";
            for (const bool rvv : { false, true }) {
                config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
                codegen::CodeGenCSpine emitter(option.target);
                const auto             unit =
                    emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
                const std::string ns = rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::";
                EXPECT_NE(unit.forward_source.find(ns + sig), std::string::npos) << unit.forward_source;
            }
        }
    }

    // 2. Direct PIR TileCompiler lowering must reject broadcasted, quantized,
    //    unsupported-dtype, and non-string approximate pd_op.geglu / pd_op.swiglu.
    auto expect_lowering_throws = [&](const char * op_name, ::pir::Type dtype, const std::vector<int64_t> & lhs_dims,
                                      const std::vector<int64_t> & rhs_dims, const std::vector<int64_t> & out_dims,
                                      const ::pir::AttributeMap & attrs) {
        auto * ctx = ::pir::IrContext::Instance();
        ::paddle::dialect::RegisterOperatorDialect();
        auto make_type = [&](const std::vector<int64_t> & dims) {
            return ::pir::DenseTensorType::get(ctx, dtype, ::common::make_ddim(dims));
        };
        ::cinn::tile_compiler::SpineGraphImportResult imported;
        imported.program = std::make_unique<::pir::Program>(ctx);
        auto * block     = imported.program->block();
        auto * in0       = ::pir::Operation::Create(
            {
        },
            { { "parameter_name", ::pir::StrAttribute::get(ctx, "x") } }, { make_type(lhs_dims) },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        auto * in1 = ::pir::Operation::Create(
            {
        },
            { { "parameter_name", ::pir::StrAttribute::get(ctx, "g") } }, { make_type(rhs_dims) },
            ctx->GetRegisteredOpInfo("builtin.parameter"));
        auto * op = ::pir::Operation::Create({ in0->result(0), in1->result(0) }, attrs, { make_type(out_dims) },
                                             ctx->GetRegisteredOpInfo(op_name));
        block->push_back(in0);
        block->push_back(in1);
        block->push_back(op);
        imported.inputs  = { in0->result(0), in1->result(0) };
        imported.outputs = { op->result(0) };
        EXPECT_THROW(framework::TileCompilerLowerWithMetadata(imported, option), std::exception);
    };

    auto *     ctx = ::pir::IrContext::Instance();
    const auto f32 = ::pir::Float32Type::get(ctx);
    const auto i32 = ::pir::Int32Type::get(ctx);
    for (const char * op_name : { "pd_op.geglu", "pd_op.swiglu" }) {
        SCOPED_TRACE(op_name);
        expect_lowering_throws(op_name, f32, { 2, 4, 8 }, { 2, 1, 8 }, { 2, 4, 8 }, {});
        expect_lowering_throws(op_name, f32, { 2, 4, 8 }, { 4, 8 }, { 2, 4, 8 }, {});
        expect_lowering_throws(op_name, i32, { 2, 4, 8 }, { 2, 4, 8 }, { 2, 4, 8 }, {});
        expect_lowering_throws(op_name, f32,
                               {
                                   2, 4, 8
        },
                               { 2, 4, 8 }, { 2, 4, 8 }, { { "precision", ::pir::StrAttribute::get(ctx, "int8") } });
    }
    expect_lowering_throws("pd_op.geglu", f32,
                           {
                               2, 4, 8
    },
                           { 2, 4, 8 }, { 2, 4, 8 }, { { "approximate", ::pir::BoolAttribute::get(ctx, true) } });
    expect_lowering_throws("pd_op.geglu", f32,
                           {
                               2, 4, 8
    },
                           { 2, 4, 8 }, { 2, 4, 8 }, { { "approximate", ::pir::StrAttribute::get(ctx, "bad") } });
}

TEST(TileCompilerExtendedOps, Conv2dGdw2dAnd1dAllDtypesMultipliersAndEmitC) {
    namespace dtype   = ::spacemit::core::dtype;
    namespace codegen = ::cinn::backends;

    auto ref_gdw_2d_float = [](const std::vector<float> & x, const std::vector<float> & w, const std::vector<float> & b,
                               int64_t N, int64_t ih, int64_t iw, int64_t cin, int64_t mult, int64_t kh, int64_t kw,
                               int64_t sh, int64_t sw, int64_t pt, int64_t pl, int64_t pb, int64_t pr, bool relu) {
        const int64_t      cout = cin * mult;
        const int64_t      oh   = (ih + pt + pb - kh) / sh + 1;
        const int64_t      ow   = (iw + pl + pr - kw) / sw + 1;
        std::vector<float> y(static_cast<size_t>(N * oh * ow * cout), 0.0f);
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t ohi = 0; ohi < oh; ++ohi) {
                for (int64_t owi = 0; owi < ow; ++owi) {
                    for (int64_t ic = 0; ic < cin; ++ic) {
                        for (int64_t m = 0; m < mult; ++m) {
                            const int64_t oc  = ic * mult + m;
                            float         acc = b.empty() ? 0.0f : b[oc];
                            for (int64_t khi = 0; khi < kh; ++khi) {
                                const int64_t iy = ohi * sh + khi - pt;
                                if (iy < 0 || iy >= ih) {
                                    continue;
                                }
                                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                    const int64_t ix = owi * sw + kwi - pl;
                                    if (ix < 0 || ix >= iw) {
                                        continue;
                                    }
                                    acc += x[((n * ih + iy) * iw + ix) * cin + ic] * w[(oc * kh + khi) * kw + kwi];
                                }
                            }
                            if (relu) {
                                acc = std::max(acc, 0.0f);
                            }
                            y[((n * oh + ohi) * ow + owi) * cout + oc] = acc;
                        }
                    }
                }
            }
        }
        return y;
    };

    uint64_t seed = 0x6D000100ULL;

    // 1. 2D Float32 & Float16 E2E JIT + EmitC symbol check across M in {2, 4} (including FastVLM 7x7 s2 M=2 & tails).
    struct Float2dCase {
        DLDataType dt;
        int64_t    ih, iw, cin, mult, kh, kw, sh, sw, pad;
        int64_t    threads;
        bool       check_emitc;
    };

    const std::vector<Float2dCase> float_cases = {
        { dtype::kFloat32, 16, 16, 48, 2, 7, 7, 2, 2, 3, 4, true  }, // FastVLM-like 7x7 s2 M=2 FP32
        { dtype::kFloat32, 9,  11, 17, 4, 3, 3, 1, 1, 1, 4, true  }, // Tail C_in=17 M=4 FP32
        { dtype::kFloat16, 16, 16, 48, 2, 7, 7, 2, 2, 3, 4, true  }, // FastVLM-like 7x7 s2 M=2 FP16
        { dtype::kFloat16, 9,  10, 19, 4, 3, 3, 1, 1, 1, 4, true  }, // Tail C_in=19 M=4 FP16
        { dtype::kFloat32, 1,  1,  96, 2, 1, 1, 1, 1, 0, 4, false }, // C-axis SPMD tiling aligned
        { dtype::kFloat32, 1,  1,  35, 4, 1, 1, 1, 1, 0, 8, false }, // C-axis SPMD tiling tail C_in
    };
    for (const auto & tc : float_cases) {
        const bool    fp16 = tc.dt == dtype::kFloat16;
        const int64_t cout = tc.cin * tc.mult;
        const int64_t oh   = (tc.ih + 2 * tc.pad - tc.kh) / tc.sh + 1;
        const int64_t ow   = (tc.iw + 2 * tc.pad - tc.kw) / tc.sw + 1;
        SCOPED_TRACE(::testing::Message() << ::spacemit::core::DTypeName(tc.dt) << " " << tc.ih << "x" << tc.iw
                                          << " cin=" << tc.cin << " M=" << tc.mult << " threads=" << tc.threads);

        auto make_graph = [&]() {
            SpineGraphTestBuilder b("tc_gdw_2d_float");
            b.AddInput("x", { 1, tc.ih, tc.iw, tc.cin }, tc.dt);
            b.AddInitializer("w", { cout, 1, tc.kh, tc.kw }, tc.dt);
            b.AddInitializer("b", { cout }, tc.dt);
            b.AddOutput("y", { 1, oh, ow, cout }, tc.dt);
            auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(tc.cin));
            conv.AddAttribute("kernel_shape", std::vector<int64_t>{ tc.kh, tc.kw });
            conv.AddAttribute("strides", std::vector<int64_t>{ tc.sh, tc.sw });
            conv.AddAttribute("pads", std::vector<int64_t>{ tc.pad, tc.pad, tc.pad, tc.pad });
            return b.Build();
        };

        std::vector<float> xf(static_cast<size_t>(tc.ih * tc.iw * tc.cin));
        std::vector<float> wf(static_cast<size_t>(cout * tc.kh * tc.kw));
        std::vector<float> bf(static_cast<size_t>(cout));
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = (static_cast<int>(i * 17 + 3) % 19 - 9) / 16.0f;
        }
        for (size_t i = 0; i < wf.size(); ++i) {
            wf[i] = (static_cast<int>(i * 13 + 5) % 15 - 7) / 32.0f;
        }
        for (size_t i = 0; i < bf.size(); ++i) {
            bf[i] = (static_cast<int>(i * 7 + 1) % 11 - 5) / 64.0f;
        }

        std::unordered_map<std::string, std::vector<uint8_t>> inits;
        auto x_buf = HostTensorBuffer::Make("x", tc.dt, { 1, tc.ih, tc.iw, tc.cin });
        if (fp16) {
            std::vector<_spe_fp16_> xh(xf.size()), wh(wf.size()), bh(bf.size());
            for (size_t i = 0; i < xf.size(); ++i) {
                xh[i] = static_cast<_spe_fp16_>(xf[i]);
                xf[i] = static_cast<float>(xh[i]);
            }
            for (size_t i = 0; i < wf.size(); ++i) {
                wh[i] = static_cast<_spe_fp16_>(wf[i]);
                wf[i] = static_cast<float>(wh[i]);
            }
            for (size_t i = 0; i < bf.size(); ++i) {
                bh[i] = static_cast<_spe_fp16_>(bf[i]);
                bf[i] = static_cast<float>(bh[i]);
            }
            WriteTyped(x_buf, xh);
            inits["w"] = PackBytes(wh);
            inits["b"] = PackBytes(bh);
        } else {
            WriteTyped(x_buf, xf);
            inits["w"] = PackBytes(wf);
            inits["b"] = PackBytes(bf);
        }

        if (tc.check_emitc) {
            auto g_check = make_graph();
            AttachInitializers(*g_check, inits);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g_check, inits);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported, ::cinn::tile_compiler::TileFrontendOptions(0));
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            framework::TileCompilerOption option;
            option.num_threads                    = tc.threads;
            option.target                         = ::cinn::common::MakeSpacemiTTarget(spert::default_backend());
            const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            config.arch                     = arch.value;
            for (const bool rvv : { false, true }) {
                config.kernel_capabilities = rvv ? codegen::kSpeKernelRvv : 0;
                codegen::CodeGenCSpine emitter(option.target);
                const auto             unit =
                    emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
                const std::string ns = rvv ? "spekernel_ext::rvv::" : "spekernel_ext::scalar::";
                EXPECT_NE(unit.forward_source.find(ns + "spe_conv2d_gdw_nc<"), std::string::npos)
                    << unit.forward_source;
                EXPECT_NE(unit.init_source.find("spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<"),
                          std::string::npos)
                    << unit.init_source;
            }
        }

        const auto outputs = ExecuteGraph(make_graph(), inits, { x_buf }, tc.threads, ++seed);
        ASSERT_EQ(outputs.size(), 1u);
        const auto ref = ref_gdw_2d_float(xf, wf, bf, 1, tc.ih, tc.iw, tc.cin, tc.mult, tc.kh, tc.kw, tc.sh, tc.sw,
                                          tc.pad, tc.pad, tc.pad, tc.pad, false);
        if (fp16) {
            const auto got = ReadTyped<_spe_fp16_>(outputs[0]);
            ASSERT_EQ(got.size(), ref.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                EXPECT_NEAR(static_cast<float>(got[i]), ref[i], 4e-3f) << "idx=" << i;
            }
        } else {
            const auto got = ReadTyped<float>(outputs[0]);
            ASSERT_EQ(got.size(), ref.size());
            for (size_t i = 0; i < ref.size(); ++i) {
                EXPECT_NEAR(got[i], ref[i], 1e-4f) << "idx=" << i;
            }
        }
    }

    // 2. 2D INT8 E2E JIT across M in {2, 4} with tail C_in, nonzero in_zp & out_zp, per-channel weight scale.
    for (const int64_t mult : { int64_t(2), int64_t(4) }) {
        SCOPED_TRACE(::testing::Message() << "INT8 2D M=" << mult);
        constexpr int64_t ih = 9, iw = 10, cin = 35, kh = 3, kw = 3, sh = 1, sw = 1, pad = 1;
        const int64_t     cout = cin * mult;
        const float       xs = 0.125f, ys = 0.125f;
        const int8_t      xz = 3, yz = -7;

        std::vector<int8_t>  xv(ih * iw * cin), wv(cout * kh * kw);
        std::vector<int32_t> bv(cout);
        std::vector<float>   ws(cout), bs(cout);
        for (size_t i = 0; i < xv.size(); ++i) {
            xv[i] = static_cast<int8_t>(xz + (static_cast<int>(i * 7 + 1) % 9 - 4));
        }
        for (size_t i = 0; i < wv.size(); ++i) {
            wv[i] = static_cast<int8_t>(static_cast<int>(i * 5 + 3) % 7 - 3);
        }
        for (int64_t c = 0; c < cout; ++c) {
            bv[c] = static_cast<int32_t>((c * 7) % 17 - 8);
            ws[c] = (c % 2) ? 0.125f : 0.0625f;
            bs[c] = ws[c] * xs;
        }

        SpineGraphTestBuilder b("tc_gdw_2d_int8");
        b.AddInput("x", { 1, ih, iw, cin }, dtype::kInt8);
        b.AddOutput("y", { 1, ih, iw, cout }, dtype::kInt8);
        b.AddInitializer("w", { cout, 1, kh, kw }, dtype::kInt8);
        b.AddInitializer("xs", { 1 }, dtype::kFloat32);
        b.AddInitializer("xz", { 1 }, dtype::kInt8);
        b.AddInitializer("ws", { cout }, dtype::kFloat32);
        b.AddInitializer("wz", { cout }, dtype::kInt8);
        b.AddInitializer("b", { cout }, dtype::kInt32);
        b.AddInitializer("bs", { cout }, dtype::kFloat32);
        b.AddInitializer("bz", { cout }, dtype::kInt32);
        b.AddInitializer("ys", { 1 }, dtype::kFloat32);
        b.AddInitializer("yz", { 1 }, dtype::kInt8);
        b.AddTensor("xr", { 1, ih, iw, cin }, dtype::kFloat32);
        b.AddTensor("wr", { cout, 1, kh, kw }, dtype::kFloat32);
        b.AddTensor("br", { cout }, dtype::kFloat32);
        b.AddTensor("yr", { 1, ih, iw, cout }, dtype::kFloat32);
        b.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
        b.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
        b.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
        auto & conv     = b.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
        conv.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kh, kw });
        conv.AddAttribute("strides", std::vector<int64_t>{ sh, sw });
        conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
        b.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });

        std::unordered_map<std::string, std::vector<uint8_t>> inits = {
            { "w", PackBytes(wv) },
            { "xs", PackBytes<float>({ xs }) },
            { "xz", PackBytes<int8_t>({ xz }) },
            { "ws", PackBytes(ws) },
            { "wz", PackBytes(std::vector<int8_t>(cout, 0)) },
            { "b", PackBytes(bv) },
            { "bs", PackBytes(bs) },
            { "bz", PackBytes(std::vector<int32_t>(cout, 0)) },
            { "ys", PackBytes<float>({ ys }) },
            { "yz", PackBytes<int8_t>({ yz }) },
        };
        auto emit_check = [&](std::unique_ptr<SpineGraph> g_emit, const std::string & fwd_needle,
                              const std::string & init_needle, const std::string & extra_needle = {}) {
            AttachInitializers(*g_emit, inits);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g_emit, inits);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported, ::cinn::tile_compiler::TileFrontendOptions(0));
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            framework::TileCompilerOption option;
            option.num_threads                    = 4;
            option.target                         = ::cinn::common::MakeSpacemiTTarget(spert::default_backend());
            const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            config.arch                     = arch.value;
            config.kernel_capabilities      = codegen::kSpeKernelRvv;
            codegen::CodeGenCSpine emitter(option.target);
            const auto unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
            EXPECT_NE(unit.forward_source.find(fwd_needle), std::string::npos) << unit.forward_source;
            if (!init_needle.empty()) {
                EXPECT_NE(unit.init_source.find(init_needle), std::string::npos) << unit.init_source;
            }
            if (!extra_needle.empty()) {
                EXPECT_NE(unit.forward_source.find(extra_needle), std::string::npos) << unit.forward_source;
            }
        };
        auto build_i8 = [&]() {
            SpineGraphTestBuilder bg("tc_gdw_2d_int8_emit");
            bg.AddInput("x", { 1, ih, iw, cin }, dtype::kInt8);
            bg.AddOutput("y", { 1, ih, iw, cout }, dtype::kInt8);
            bg.AddInitializer("w", { cout, 1, kh, kw }, dtype::kInt8);
            bg.AddInitializer("xs", { 1 }, dtype::kFloat32);
            bg.AddInitializer("xz", { 1 }, dtype::kInt8);
            bg.AddInitializer("ws", { cout }, dtype::kFloat32);
            bg.AddInitializer("wz", { cout }, dtype::kInt8);
            bg.AddInitializer("b", { cout }, dtype::kInt32);
            bg.AddInitializer("bs", { cout }, dtype::kFloat32);
            bg.AddInitializer("bz", { cout }, dtype::kInt32);
            bg.AddInitializer("ys", { 1 }, dtype::kFloat32);
            bg.AddInitializer("yz", { 1 }, dtype::kInt8);
            bg.AddTensor("xr", { 1, ih, iw, cin }, dtype::kFloat32);
            bg.AddTensor("wr", { cout, 1, kh, kw }, dtype::kFloat32);
            bg.AddTensor("br", { cout }, dtype::kFloat32);
            bg.AddTensor("yr", { 1, ih, iw, cout }, dtype::kFloat32);
            bg.AddNode("xdq", "DequantizeLinear", { "x", "xs", "xz" }, { "xr" });
            bg.AddNode("wdq", "DequantizeLinear", { "w", "ws", "wz" }, { "wr" }).AddAttribute("axis", 0);
            bg.AddNode("bdq", "DequantizeLinear", { "b", "bs", "bz" }, { "br" }).AddAttribute("axis", 0);
            auto & c     = bg.AddNode("conv", "Conv", { "xr", "wr", "br" }, { "yr" });
            c.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
            c.AddAttribute("group", static_cast<int>(cin));
            c.AddAttribute("kernel_shape", std::vector<int64_t>{ kh, kw });
            c.AddAttribute("strides", std::vector<int64_t>{ sh, sw });
            c.AddAttribute("pads", std::vector<int64_t>{ pad, pad, pad, pad });
            bg.AddNode("yq", "QuantizeLinear", { "yr", "ys", "yz" }, { "y" });
            return bg.Build();
        };
        emit_check(build_i8(), "spekernel_ext::rvv::spe_conv2d_gdw_nc<int8_t,",
                   "spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<int8_t>",
                   "EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT");

        auto x_buf = HostTensorBuffer::Make("x", dtype::kInt8, { 1, ih, iw, cin });
        WriteTyped(x_buf, xv);
        const auto outputs = ExecuteGraph(b.Build(), inits, { x_buf }, 4, ++seed);
        ASSERT_EQ(outputs.size(), 1u);
        const auto got = ReadTyped<int8_t>(outputs[0]);
        ASSERT_EQ(got.size(), static_cast<size_t>(ih * iw * cout));
        for (int64_t ohi = 0; ohi < ih; ++ohi) {
            for (int64_t owi = 0; owi < iw; ++owi) {
                for (int64_t ic = 0; ic < cin; ++ic) {
                    for (int64_t m = 0; m < mult; ++m) {
                        const int64_t oc  = ic * mult + m;
                        int64_t       acc = bv[oc];
                        for (int64_t khi = 0; khi < kh; ++khi) {
                            const int64_t iy = ohi + khi - pad;
                            if (iy < 0 || iy >= ih) {
                                continue;
                            }
                            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                const int64_t ix = owi + kwi - pad;
                                if (ix < 0 || ix >= iw) {
                                    continue;
                                }
                                acc += static_cast<int64_t>(xv[(iy * iw + ix) * cin + ic] - xz) *
                                       static_cast<int64_t>(wv[(oc * kh + khi) * kw + kwi]);
                            }
                        }
                        const double real = static_cast<double>(acc) * xs * ws[oc];
                        const int    exp  = static_cast<int>(std::clamp(std::nearbyint(real / ys) + yz, -128.0, 127.0));
                        EXPECT_NEAR(static_cast<int>(got[(ohi * iw + owi) * cout + oc]), exp, 1);
                    }
                }
            }
        }
    }

    // 3. 1D NWC GDW E2E JIT + EmitC check (FP32 M=2).
    {
        constexpr int64_t width = 21, cin = 24, mult = 2, kernel = 7, stride = 2, pad = 3;
        constexpr int64_t cout    = cin * mult;
        constexpr int64_t out_w   = (width + 2 * pad - kernel) / stride + 1;
        auto              make_1d = [&]() {
            SpineGraphTestBuilder b("tc_gdw_1d_f32");
            b.AddInput("x", { 1, width, cin }, dtype::kFloat32);
            b.AddInitializer("w", { cout, 1, kernel }, dtype::kFloat32);
            b.AddInitializer("b", { cout }, dtype::kFloat32);
            b.AddOutput("y", { 1, out_w, cout }, dtype::kFloat32);
            auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
            conv.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
            conv.AddAttribute("group", static_cast<int>(cin));
            conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kernel });
            conv.AddAttribute("strides", std::vector<int64_t>{ stride });
            conv.AddAttribute("pads", std::vector<int64_t>{ pad, pad });
            return b.Build();
        };

        std::vector<float> xf(width * cin), wf(cout * kernel), bf(cout);
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = (static_cast<int>(i * 11 + 2) % 17 - 8) / 8.0f;
        }
        for (size_t i = 0; i < wf.size(); ++i) {
            wf[i] = (static_cast<int>(i * 7 + 5) % 13 - 6) / 16.0f;
        }
        for (size_t i = 0; i < bf.size(); ++i) {
            bf[i] = (static_cast<int>(i * 3) % 9 - 4) / 32.0f;
        }
        const std::unordered_map<std::string, std::vector<uint8_t>> inits_1d = {
            { "w", PackBytes(wf) },
            { "b", PackBytes(bf) }
        };
        {
            auto g_1d = make_1d();
            AttachInitializers(*g_1d, inits_1d);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g_1d, inits_1d);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported, ::cinn::tile_compiler::TileFrontendOptions(0));
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            framework::TileCompilerOption option;
            option.num_threads                    = 4;
            option.target                         = ::cinn::common::MakeSpacemiTTarget(spert::default_backend());
            const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            config.arch                     = arch.value;
            config.kernel_capabilities      = codegen::kSpeKernelRvv;
            codegen::CodeGenCSpine emitter(option.target);
            const auto unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
            EXPECT_NE(unit.forward_source.find("spekernel_ext::rvv::spe_conv2d_gdw_nc<float, 16, 2,"),
                      std::string::npos)
                << unit.forward_source;
            EXPECT_NE(unit.init_source.find("spekernel_ext::scalar::spe_conv2d_gdw_pack_weight<float>"),
                      std::string::npos)
                << unit.init_source;
        }
        auto x_buf = HostTensorBuffer::Make("x", dtype::kFloat32, { 1, width, cin });
        WriteTyped(x_buf, xf);
        const auto outputs = ExecuteGraph(make_1d(), inits_1d, { x_buf }, 4, ++seed);
        const auto got     = ReadTyped<float>(outputs[0]);
        const auto ref =
            ref_gdw_2d_float(xf, wf, bf, 1, 1, width, cin, mult, 1, kernel, 1, stride, 0, pad, 0, pad, false);
        ASSERT_EQ(got.size(), ref.size());
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], 1e-4f);
        }
    }

    // 4. Spatial fusion with halo (Conv 1x1 -> Conv2dGdw 3x3 s1 p1 + Clip) + zero-copy Concat strided output,
    //    verified both structurally in EmitC (single fused kernel + ow_stride == cout*2) and numerically.
    {
        constexpr int64_t ih = 8, iw = 8, c0 = 16, cin = 16, mult = 2, cout = cin * mult;
        auto              make_halo_concat = [&]() {
            SpineGraphTestBuilder b("tc_gdw_halo_concat");
            b.AddInput("x", { 1, ih, iw, c0 }, dtype::kFloat32);
            b.AddInput("side", { 1, ih, iw, cout }, dtype::kFloat32);
            b.AddInitializer("w1", { cin, c0, 1, 1 }, dtype::kFloat32);
            b.AddInitializer("w2", { cout, 1, 3, 3 }, dtype::kFloat32);
            b.AddInitializer("b2", { cout }, dtype::kFloat32);
            b.AddInitializer("lo", {}, dtype::kFloat32);
            b.AddInitializer("hi", {}, dtype::kFloat32);
            b.AddTensor("mid", { 1, ih, iw, cin }, dtype::kFloat32);
            b.AddTensor("gdw_y", { 1, ih, iw, cout }, dtype::kFloat32);
            b.AddTensor("clip_y", { 1, ih, iw, cout }, dtype::kFloat32);
            b.AddOutput("out", { 1, ih, iw, cout * 2 }, dtype::kFloat32);
            auto & c1     = b.AddNode("c1", "Conv", { "x", "w1" }, { "mid" });
            c1.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
            auto & c2     = b.AddNode("c2", "Conv", { "mid", "w2", "b2" }, { "gdw_y" });
            c2.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
            c2.AddAttribute("group", static_cast<int>(cin));
            c2.AddAttribute("kernel_shape", std::vector<int64_t>{ 3, 3 });
            c2.AddAttribute("pads", std::vector<int64_t>{ 1, 1, 1, 1 });
            b.AddNode("clip", "Clip", { "gdw_y", "lo", "hi" }, { "clip_y" });
            b.AddNode("cat", "Concat", { "clip_y", "side" }, { "out" }).AddAttribute("axis", 3);
            return b.Build();
        };

        std::vector<float> xf(ih * iw * c0), sf(ih * iw * cout), w1(cin * c0), w2(cout * 9), b2(cout);
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = (static_cast<int>(i * 13 + 1) % 15 - 7) / 8.0f;
        }
        for (size_t i = 0; i < sf.size(); ++i) {
            sf[i] = (static_cast<int>(i * 5 + 3) % 11 - 5) / 8.0f;
        }
        for (size_t i = 0; i < w1.size(); ++i) {
            w1[i] = (static_cast<int>(i * 7 + 2) % 9 - 4) / 16.0f;
        }
        for (size_t i = 0; i < w2.size(); ++i) {
            w2[i] = (static_cast<int>(i * 11 + 5) % 13 - 6) / 16.0f;
        }
        for (size_t i = 0; i < b2.size(); ++i) {
            b2[i] = (static_cast<int>(i * 3 + 1) % 7 - 3) / 16.0f;
        }
        const std::unordered_map<std::string, std::vector<uint8_t>> inits_hc = {
            { "w1", PackBytes(w1)              },
            { "w2", PackBytes(w2)              },
            { "b2", PackBytes(b2)              },
            { "lo", PackBytes<float>({ 0.0f }) },
            { "hi", PackBytes<float>({ 6.0f }) }
        };

        {
            auto g_hc = make_halo_concat();
            AttachInitializers(*g_hc, inits_hc);
            auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*g_hc, inits_hc);
            ::cinn::tile_compiler::RunPassesFrontendCommon(imported, ::cinn::tile_compiler::TileFrontendOptions(0));
            SpineArchInfoDef arch{};
            arch.fields.vector_info              = 128;
            arch.fields.core_ext_info.fields.rvv = 1;
            framework::TileCompilerOption option;
            option.num_threads                    = 4;
            option.target                         = ::cinn::common::MakeSpacemiTTarget(spert::default_backend());
            const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
            codegen::SpineEmitCHostConfig config;
            config.region_id                = 1;
            config.grid_size                = option.num_threads;
            config.input_tensor_count       = imported.inputs.size();
            config.initializer_tensor_count = imported.constant_bindings.sources.size();
            config.output_tensor_count      = imported.outputs.size();
            config.arch                     = arch.value;
            config.kernel_capabilities      = codegen::kSpeKernelRvv;
            codegen::CodeGenCSpine emitter(option.target);
            const auto unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
            EXPECT_NE(unit.forward_source.find("spekernel_ext::rvv::spe_conv2d_gdw_nc<float, 16, 2,"),
                      std::string::npos)
                << unit.forward_source;
            // Zero-copy Concat along C redirects GDW output directly to pitched output (oh_stride=512, ow_stride=64).
            EXPECT_NE(unit.forward_source.find("512ll, 64ll, 3ll, 3ll"), std::string::npos) << unit.forward_source;
        }

        auto x_buf = HostTensorBuffer::Make("x", dtype::kFloat32, { 1, ih, iw, c0 });
        auto s_buf = HostTensorBuffer::Make("side", dtype::kFloat32, { 1, ih, iw, cout });
        WriteTyped(x_buf, xf);
        WriteTyped(s_buf, sf);
        const auto outputs = ExecuteGraph(make_halo_concat(), inits_hc, { x_buf, s_buf }, 4, ++seed);
        ASSERT_EQ(outputs.size(), 1u);
        std::vector<float> mid(ih * iw * cin, 0.0f);
        for (int64_t p = 0; p < ih * iw; ++p) {
            for (int64_t oc = 0; oc < cin; ++oc) {
                float acc = 0.0f;
                for (int64_t ic = 0; ic < c0; ++ic) {
                    acc += xf[p * c0 + ic] * w1[oc * c0 + ic];
                }
                mid[p * cin + oc] = acc;
            }
        }
        auto gdw_ref = ref_gdw_2d_float(mid, w2, b2, 1, ih, iw, cin, mult, 3, 3, 1, 1, 1, 1, 1, 1, true);
        for (float & v : gdw_ref) {
            v = std::min(v, 6.0f);
        }
        const auto got = ReadTyped<float>(outputs[0]);
        ASSERT_EQ(got.size(), static_cast<size_t>(ih * iw * cout * 2));
        for (int64_t p = 0; p < ih * iw; ++p) {
            for (int64_t c = 0; c < cout; ++c) {
                EXPECT_NEAR(got[p * cout * 2 + c], gdw_ref[p * cout + c], 1e-4f);
                EXPECT_NEAR(got[p * cout * 2 + cout + c], sf[p * cout + c], 1e-6f);
            }
        }
    }

    // 5. Asymmetric padding + dilation > 1 on TileCompiler E2E JIT (FP32 M=4 tail C_in=17).
    {
        constexpr int64_t     ih = 9, iw = 10, cin = 17, mult = 4, cout = cin * mult;
        constexpr int64_t     kh = 3, kw = 3, sh = 1, sw = 2, dh = 2, dw = 2;
        constexpr int64_t     pt = 1, pl = 2, pb = 2, pr = 3;
        constexpr int64_t     oh = (ih + pt + pb - ((kh - 1) * dh + 1)) / sh + 1;
        constexpr int64_t     ow = (iw + pl + pr - ((kw - 1) * dw + 1)) / sw + 1;
        SpineGraphTestBuilder b("tc_gdw_asym_dilated");
        b.AddInput("x", { 1, ih, iw, cin }, dtype::kFloat32);
        b.AddInitializer("w", { cout, 1, kh, kw }, dtype::kFloat32);
        b.AddInitializer("b", { cout }, dtype::kFloat32);
        b.AddOutput("y", { 1, oh, ow, cout }, dtype::kFloat32);
        auto & conv     = b.AddNode("conv", "Conv", { "x", "w", "b" }, { "y" });
        conv.OpDomain() = ::spacemit::framework::kMSInternalNHWCDomain;
        conv.AddAttribute("group", static_cast<int>(cin));
        conv.AddAttribute("kernel_shape", std::vector<int64_t>{ kh, kw });
        conv.AddAttribute("strides", std::vector<int64_t>{ sh, sw });
        conv.AddAttribute("dilations", std::vector<int64_t>{ dh, dw });
        conv.AddAttribute("pads", std::vector<int64_t>{ pt, pl, pb, pr });

        std::vector<float> xf(ih * iw * cin), wf(cout * kh * kw), bf(cout);
        for (size_t i = 0; i < xf.size(); ++i) {
            xf[i] = (static_cast<int>(i * 19 + 3) % 21 - 10) / 16.0f;
        }
        for (size_t i = 0; i < wf.size(); ++i) {
            wf[i] = (static_cast<int>(i * 13 + 7) % 17 - 8) / 32.0f;
        }
        for (size_t i = 0; i < bf.size(); ++i) {
            bf[i] = (static_cast<int>(i * 5 + 1) % 11 - 5) / 32.0f;
        }
        auto x_buf = HostTensorBuffer::Make("x", dtype::kFloat32, { 1, ih, iw, cin });
        WriteTyped(x_buf, xf);
        const auto outputs = ExecuteGraph(b.Build(),
                                          {
                                              { "w", PackBytes(wf) },
                                              { "b", PackBytes(bf) }
        },
                                          { x_buf }, 4, ++seed);
        const auto got     = ReadTyped<float>(outputs[0]);
        ASSERT_EQ(got.size(), static_cast<size_t>(oh * ow * cout));
        for (int64_t ohi = 0; ohi < oh; ++ohi) {
            for (int64_t owi = 0; owi < ow; ++owi) {
                for (int64_t ic = 0; ic < cin; ++ic) {
                    for (int64_t m = 0; m < mult; ++m) {
                        const int64_t oc  = ic * mult + m;
                        float         acc = bf[oc];
                        for (int64_t khi = 0; khi < kh; ++khi) {
                            const int64_t iy = ohi * sh + khi * dh - pt;
                            if (iy < 0 || iy >= ih) {
                                continue;
                            }
                            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                const int64_t ix = owi * sw + kwi * dw - pl;
                                if (ix < 0 || ix >= iw) {
                                    continue;
                                }
                                acc += xf[(iy * iw + ix) * cin + ic] * wf[(oc * kh + khi) * kw + kwi];
                            }
                        }
                        EXPECT_NEAR(got[(ohi * ow + owi) * cout + oc], acc, 1e-4f);
                    }
                }
            }
        }
    }
}

TEST(TileCompilerExtendedOps, FloatingGeluPrecisionModeDefaultsToQuickGeluAndHonorsDisableOption) {
    namespace codegen     = ::cinn::backends;
    const auto quick_gelu = [](double x) {
        return x / (1.0 + std::exp(-1.702 * x));
    };
    const auto exact_gelu = [](double x) {
        return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    };
    const auto tanh_gelu = [](double x) {
        const double sqrt_two_over_pi = std::sqrt(2.0 / std::acos(-1.0));
        return 0.5 * x * (1.0 + std::tanh(sqrt_two_over_pi * (x + 0.044715 * x * x * x)));
    };
    const std::vector<float> input_vals{ -2.0f, -1.5f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, -1.0f, 1.0f, 2.0f };
    uint64_t                 seed = 0x7900ULL;

    auto verify_lowered_mode = [](std::unique_ptr<SpineGraph> graph, bool disable_quick_gelu, int expected_mode,
                                  const std::string &                                           expected_call_token,
                                  const std::unordered_map<std::string, std::vector<uint8_t>> & inits = {}) {
        auto imported = ::cinn::tile_compiler::SpineGraphImporter::ImportForAnalysis(*graph, inits);
        ::cinn::tile_compiler::RunPassesFrontendCommon(imported);
        framework::TileCompilerOption option;
        option.target = ::cinn::common::MakeSpacemiTTarget(spert::default_backend(), ::cinn::common::Target::OS::Linux);
        option.num_threads                    = 1;
        option.disable_quick_gelu             = disable_quick_gelu;
        const auto                    lowered = framework::TileCompilerLowerWithMetadata(imported, option);
        codegen::SpineEmitCHostConfig config;
        config.region_id                = 1;
        config.grid_size                = 1;
        config.input_tensor_count       = static_cast<int64_t>(imported.inputs.size());
        config.initializer_tensor_count = static_cast<int64_t>(imported.constant_bindings.sources.size());
        config.output_tensor_count      = static_cast<int64_t>(imported.outputs.size());
        codegen::CodeGenCSpine emitter(option.target);
        const auto        unit = emitter.CompileSpine(lowered.module, codegen::BuildSpineEmitCRequest(lowered, config));
        const std::string cfg  = "MakeSpineUnaryConfig(spe_unary_op::GeluErf, 0.0f, 0.0f, 1.0f, 0.0f, " +
                                std::to_string(expected_mode) + ")";
        EXPECT_NE(unit.forward_source.find(cfg), std::string::npos) << unit.forward_source;
        EXPECT_NE(unit.forward_source.find(expected_call_token), std::string::npos) << unit.forward_source;
    };

    auto run_float = [&]<typename T>(DLDataType dtype, const std::string & approx) {
        auto build = [&]() {
            SpineGraphTestBuilder b("tc_gelu_precision_" + approx);
            b.AddInput("x", { 2, 6 }, dtype);
            b.AddOutput("y", { 2, 6 }, dtype);
            b.AddNode("gelu", "Gelu", { "x" }, { "y" }).AddAttribute("approximate", approx);
            return b.Build();
        };

        const std::string kernel_tok = approx == "tanh" ? "spe_unary_op::GeluTanh" : "spe_unary_op::GeluErf";
        verify_lowered_mode(build(), false, approx == "tanh" ? 0 : 1, kernel_tok);
        verify_lowered_mode(build(), true, 0, kernel_tok);

        auto           in = HostTensorBuffer::Make("x", dtype, { 2, 6 });
        std::vector<T> typed(input_vals.size());
        for (size_t i = 0; i < input_vals.size(); ++i) {
            typed[i] = static_cast<T>(input_vals[i]);
        }
        WriteTyped(in, typed);
        const auto   out_default  = ExecuteGraph(build(), {}, { in }, 2, seed++, /*disable_quick_gelu=*/false);
        const auto   out_disabled = ExecuteGraph(build(), {}, { in }, 2, seed++, /*disable_quick_gelu=*/true);
        const auto   v_default    = ReadTyped<T>(out_default[0]);
        const auto   v_disabled   = ReadTyped<T>(out_disabled[0]);
        const double tol          = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 2e-5;
        for (size_t i = 0; i < typed.size(); ++i) {
            const double xv = static_cast<double>(typed[i]);
            if (approx == "tanh") {
                const float exp_v = static_cast<float>(static_cast<T>(tanh_gelu(xv)));
                EXPECT_NEAR(static_cast<float>(v_default[i]), exp_v, tol + tol * std::abs(exp_v));
                EXPECT_NEAR(static_cast<float>(v_disabled[i]), exp_v, tol + tol * std::abs(exp_v));
                EXPECT_EQ(static_cast<float>(v_default[i]), static_cast<float>(v_disabled[i]));
            } else {
                const float exp_quick = static_cast<float>(static_cast<T>(quick_gelu(xv)));
                const float exp_exact = static_cast<float>(static_cast<T>(exact_gelu(xv)));
                EXPECT_NEAR(static_cast<float>(v_default[i]), exp_quick, tol + tol * std::abs(exp_quick));
                EXPECT_NEAR(static_cast<float>(v_disabled[i]), exp_exact, tol + tol * std::abs(exp_exact));
            }
        }
        if (approx == "none") {
            // Discriminating checks at x = -1.0 (index 2), x = 1.0 (index 6), x = 2.0 (index 8).
            EXPECT_GT(std::abs(static_cast<float>(v_default[2]) - static_cast<float>(v_disabled[2])), 3e-3f);
            EXPECT_GT(std::abs(static_cast<float>(v_default[6]) - static_cast<float>(v_disabled[6])), 3e-3f);
            EXPECT_GT(std::abs(static_cast<float>(v_default[8]) - static_cast<float>(v_disabled[8])), 1e-2f);
        }
    };

    for (const std::string approx : { "none", "tanh" }) {
        run_float.template operator()<float>(::spacemit::core::dtype::kFloat32, approx);
        run_float.template operator()<_spe_fp16_>(::spacemit::core::dtype::kFloat16, approx);
    }

    // Quantized INT8 Gelu keeps kSpeUnaryTableMode (1) regardless of disable_quick_gelu.
    for (bool disable : { false, true }) {
        SpineGraphTestBuilder b("tc_quant_gelu_precision");
        b.AddInput("x", { 2, 6 }, ::spacemit::core::dtype::kInt8);
        b.AddInitializer("xs", { 1 }, ::spacemit::core::dtype::kFloat32);
        b.AddInitializer("xz", { 1 }, ::spacemit::core::dtype::kInt8);
        b.AddInitializer("ys", { 1 }, ::spacemit::core::dtype::kFloat32);
        b.AddInitializer("yz", { 1 }, ::spacemit::core::dtype::kInt8);
        b.AddTensor("x_f32", { 2, 6 }, ::spacemit::core::dtype::kFloat32);
        b.AddTensor("y_f32", { 2, 6 }, ::spacemit::core::dtype::kFloat32);
        b.AddOutput("y", { 2, 6 }, ::spacemit::core::dtype::kInt8);
        b.AddNode("dq", "DequantizeLinear", { "x", "xs", "xz" }, { "x_f32" });
        b.AddNode("gelu", "Gelu", { "x_f32" }, { "y_f32" }).AddAttribute("approximate", std::string("none"));
        b.AddNode("q", "QuantizeLinear", { "y_f32", "ys", "yz" }, { "y" });
        auto                                                        graph = b.Build();
        const std::unordered_map<std::string, std::vector<uint8_t>> inits{
            { "xs", PackBytes<float>({ 0.0625f })  },
            { "ys", PackBytes<float>({ 0.03125f }) },
            { "xz", PackBytes<int8_t>({ 0 })       },
            { "yz", PackBytes<int8_t>({ 0 })       },
        };
        verify_lowered_mode(std::move(graph), disable, 1, "spe_unary_2d_quantize", inits);
    }
}

TEST(TileCompilerExtendedOps, ExpCapabilityAndExecutionAndNaryRejected) {
    using namespace ::spacemit::core::dtype;
    uint64_t seed = 0x7A10ULL;

    // Capability checks: Exp accepts FP32/FP16, rejects FP64/INT32; N-ary ops remain Default-only.
    for (const auto dtype : { kFloat32, kFloat16, kFloat64, kInt32 }) {
        SpineGraphTestBuilder b("tc_cap_exp");
        b.AddInput("x", { 2, 6 }, dtype);
        b.AddOutput("y", { 2, 6 }, dtype);
        b.AddNode("exp", "Exp", { "x" }, { "y" }).SetSinceVersion(13);
        auto       g  = b.Build();
        const bool ok = SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get());
        EXPECT_EQ(ok, dtype == kFloat32 || dtype == kFloat16);
    }
    for (const char * op : { "Sum", "Mean", "Max", "Min" }) {
        SpineGraphTestBuilder b("tc_cap_" + std::string(op));
        b.AddInput("x0", { 2, 6 }, kFloat32);
        b.AddInput("x1", { 2, 6 }, kFloat32);
        b.AddOutput("y", { 2, 6 }, kFloat32);
        b.AddNode("n", op, { "x0", "x1" }, { "y" }).SetSinceVersion(13);
        auto g = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get())) << op;
    }

    const std::vector<float> vals{ -3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, -0.125f };
    auto                     run_exp = [&]<typename T>(DLDataType dtype) {
        SpineGraphTestBuilder b("tc_exp");
        b.AddInput("x", { 2, 6 }, dtype);
        b.AddOutput("y", { 2, 6 }, dtype);
        b.AddNode("exp", "Exp", { "x" }, { "y" }).SetSinceVersion(13);
        auto           in = HostTensorBuffer::Make("x", dtype, { 2, 6 });
        std::vector<T> typed(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            typed[i] = static_cast<T>(vals[i]);
        }
        WriteTyped(in, typed);
        const auto   out = ExecuteGraph(b.Build(), {}, { in }, 2, seed++);
        const auto   got = ReadTyped<T>(out[0]);
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 2e-5;
        ASSERT_EQ(got.size(), typed.size());
        for (size_t i = 0; i < typed.size(); ++i) {
            const float expected = static_cast<float>(static_cast<T>(std::exp(static_cast<double>(typed[i]))));
            EXPECT_NEAR(static_cast<float>(got[i]), expected, tol + tol * std::abs(expected));
        }
    };
    run_exp.template operator()<float>(kFloat32);
    run_exp.template operator()<_spe_fp16_>(kFloat16);
}

TEST(TileCompilerExtendedOps, RoundSignMishShrinkThresholdedReluExecutionAndCapability) {
    using namespace ::spacemit::core::dtype;
    uint64_t seed = 0x7B10ULL;

    // Capability rejection checks: FP64, BOOL, non-finite attributes.
    for (const char * op : { "Round", "Sign", "Mish", "Shrink", "ThresholdedRelu" }) {
        for (const auto bad_dtype : { kFloat64, kBool }) {
            SpineGraphTestBuilder b("tc_bad_" + std::string(op));
            b.AddInput("x", { 2, 4 }, bad_dtype);
            b.AddOutput("y", { 2, 4 }, bad_dtype);
            b.AddNode("u", op, { "x" }, { "y" }).SetSinceVersion(18);
            auto g = b.Build();
            EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get())) << op;
        }
    }

    // Float execution for Round, Mish, ThresholdedRelu, Sign, Shrink (F32 & F16)
    const std::vector<float> fvals{ -2.5f, -1.5f, -0.75f, -0.5f, 0.0f, 0.25f, 0.5f, 0.75f, 1.5f, 2.5f, 3.0f, -3.0f };
    auto                     run_float_op = [&]<typename T>(DLDataType dtype, const std::string & op) {
        SpineGraphTestBuilder b("tc_" + op);
        b.AddInput("x", { 2, 6 }, dtype);
        b.AddOutput("y", { 2, 6 }, dtype);
        auto & node = b.AddNode("u", op, { "x" }, { "y" });
        node.SetSinceVersion(18);
        if (op == "Shrink") {
            node.AddAttribute("bias", 0.25f);
            node.AddAttribute("lambd", 1.0f);
        } else if (op == "ThresholdedRelu") {
            node.AddAttribute("alpha", 0.5f);
        }
        auto           in = HostTensorBuffer::Make("x", dtype, { 2, 6 });
        std::vector<T> typed(fvals.size());
        for (size_t i = 0; i < fvals.size(); ++i) {
            typed[i] = static_cast<T>(fvals[i]);
        }
        WriteTyped(in, typed);
        const auto   out = ExecuteGraph(b.Build(), {}, { in }, 2, seed++);
        const auto   got = ReadTyped<T>(out[0]);
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 2e-5;
        ASSERT_EQ(got.size(), typed.size());
        for (size_t i = 0; i < typed.size(); ++i) {
            const double x   = static_cast<double>(typed[i]);
            double       ref = 0.0;
            if (op == "Round") {
                const double fl = std::floor(x);
                const double fr = x - fl;
                ref = fr > 0.5 ? fl + 1.0 : (fr < 0.5 ? fl : (std::fmod(fl, 2.0) == 0.0 ? fl : fl + 1.0));
            } else if (op == "Sign") {
                ref = x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
            } else if (op == "Mish") {
                const double sp = std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x)));
                ref             = x * std::tanh(sp);
            } else if (op == "Shrink") {
                ref = x < -1.0 ? x + 0.25 : (x > 1.0 ? x - 0.25 : 0.0);
            } else {
                ref = x > 0.5 ? x : 0.0;
            }
            const float expected = static_cast<float>(static_cast<T>(ref));
            EXPECT_NEAR(static_cast<float>(got[i]), expected, tol + tol * std::abs(expected)) << op << " i=" << i;
        }
    };
    for (const std::string op : { "Round", "Sign", "Mish", "Shrink", "ThresholdedRelu" }) {
        run_float_op.template operator()<float>(kFloat32, op);
        run_float_op.template operator()<_spe_fp16_>(kFloat16, op);
    }

    // Integer execution for Sign and Shrink on TileCompiler
    auto run_int_op = [&]<typename T>(DLDataType dtype, const std::vector<T> & vals) {
        for (const std::string op : { "Sign", "Shrink" }) {
            SpineGraphTestBuilder b("tc_int_" + op);
            b.AddInput("x", { 2, 4 }, dtype);
            b.AddOutput("y", { 2, 4 }, dtype);
            auto & node = b.AddNode("u", op, { "x" }, { "y" });
            node.SetSinceVersion(13);
            if (op == "Shrink") {
                node.AddAttribute("bias", 1.0f);
                node.AddAttribute("lambd", 2.0f);
            }
            auto in = HostTensorBuffer::Make("x", dtype, { 2, 4 });
            WriteTyped(in, vals);
            const auto out = ExecuteGraph(b.Build(), {}, { in }, 2, seed++);
            const auto got = ReadTyped<T>(out[0]);
            ASSERT_EQ(got.size(), vals.size());
            for (size_t i = 0; i < vals.size(); ++i) {
                T ref{};
                if (op == "Sign") {
                    ref = vals[i] > T(0) ? T(1) : (vals[i] < T(0) ? static_cast<T>(-1) : T(0));
                } else {
                    const float fv = static_cast<float>(vals[i]);
                    ref            = fv < -2.0f ? static_cast<T>(fv + 1.0f) :
                                     fv > 2.0f  ? static_cast<T>(fv - 1.0f) :
                                                  static_cast<T>(0.0f);
                }
                EXPECT_EQ(got[i], ref) << op << " idx=" << i;
            }
        }
    };
    run_int_op.template operator()<int8_t>(kInt8, { -128, -5, -2, -1, 0, 1, 2, 127 });
    run_int_op.template operator()<int32_t>(kInt32, { -1000, -3, -2, 0, 1, 2, 3, 1000 });
    run_int_op.template operator()<uint16_t>(kUInt16, { 0, 1, 2, 3, 10, 100, 1000, 65535 });
}

TEST(TileCompilerExtendedOps, ModAndBitShiftExecutionAndCapability) {
    using namespace ::spacemit::core::dtype;
    uint64_t seed = 0x7C10ULL;

    // Capability rejection checks
    {
        SpineGraphTestBuilder b("tc_bad_mod_float_fmod0");
        b.AddInput("a", { 2, 4 }, kFloat32);
        b.AddInput("b", { 2, 4 }, kFloat32);
        b.AddOutput("y", { 2, 4 }, kFloat32);
        auto & n = b.AddNode("m", "Mod", { "a", "b" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("fmod", 0);
        auto g = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get()));
    }
    {
        SpineGraphTestBuilder b("tc_bad_bitshift_signed");
        b.AddInput("a", { 2, 4 }, kInt32);
        b.AddInput("b", { 2, 4 }, kInt32);
        b.AddOutput("y", { 2, 4 }, kInt32);
        auto & n = b.AddNode("s", "BitShift", { "a", "b" }, { "y" });
        n.SetSinceVersion(11);
        n.AddAttribute("direction", std::string("LEFT"));
        auto g = b.Build();
        EXPECT_FALSE(SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get()));
    }

    // Integer Mod (fmod=0 and fmod=1) on int32 and int8 with broadcast
    for (int fmod : { 0, 1 }) {
        SpineGraphTestBuilder b("tc_mod_i32");
        b.AddInput("a", { 2, 4 }, kInt32);
        b.AddInput("b", { 1, 4 }, kInt32);
        b.AddOutput("y", { 2, 4 }, kInt32);
        auto & n = b.AddNode("m", "Mod", { "a", "b" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("fmod", fmod);
        auto                       in_a = HostTensorBuffer::Make("a", kInt32, { 2, 4 });
        auto                       in_b = HostTensorBuffer::Make("b", kInt32, { 1, 4 });
        const std::vector<int32_t> av{ INT32_MIN, -7, -7, 7, 7, 0, INT32_MAX, -1 };
        const std::vector<int32_t> bv{ -1, 3, -3, -3 };
        WriteTyped(in_a, av);
        WriteTyped(in_b, bv);
        const auto out = ExecuteGraph(b.Build(), {}, { in_a, in_b }, 2, seed++);
        const auto got = ReadTyped<int32_t>(out[0]);
        ASSERT_EQ(got.size(), 8u);
        for (size_t i = 0; i < 8; ++i) {
            const int32_t x   = av[i];
            const int32_t y   = bv[i % 4];
            int32_t       ref = 0;
            if (!(x == INT32_MIN && y == -1)) {
                const int32_t rem = x % y;
                ref               = (fmod == 0 && rem != 0 && ((rem < 0) != (y < 0))) ? rem + y : rem;
            }
            EXPECT_EQ(got[i], ref) << "fmod=" << fmod << " i=" << i;
        }
    }

    // Float Mod (fmod=1) on F32 and F16 with broadcast
    auto run_float_mod = [&]<typename T>(DLDataType dtype) {
        SpineGraphTestBuilder b("tc_mod_float");
        b.AddInput("a", { 2, 4 }, dtype);
        b.AddInput("b", { 1, 4 }, dtype);
        b.AddOutput("y", { 2, 4 }, dtype);
        auto & n = b.AddNode("m", "Mod", { "a", "b" }, { "y" });
        n.SetSinceVersion(13);
        n.AddAttribute("fmod", 1);
        auto           in_a = HostTensorBuffer::Make("a", dtype, { 2, 4 });
        auto           in_b = HostTensorBuffer::Make("b", dtype, { 1, 4 });
        std::vector<T> av{
            static_cast<T>(-5.5f), static_cast<T>(-2.25f), static_cast<T>(7.5f),  static_cast<T>(4.25f),
            static_cast<T>(-3.5f), static_cast<T>(0.0f),   static_cast<T>(1.25f), static_cast<T>(-0.5f)
        };
        std::vector<T> bv{ static_cast<T>(2.0f), static_cast<T>(-1.5f), static_cast<T>(2.5f), static_cast<T>(-2.0f) };
        WriteTyped(in_a, av);
        WriteTyped(in_b, bv);
        const auto   out = ExecuteGraph(b.Build(), {}, { in_a, in_b }, 2, seed++);
        const auto   got = ReadTyped<T>(out[0]);
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 1e-5;
        ASSERT_EQ(got.size(), 8u);
        for (size_t i = 0; i < 8; ++i) {
            const float expected =
                static_cast<float>(static_cast<T>(std::fmod(static_cast<float>(av[i]), static_cast<float>(bv[i % 4]))));
            EXPECT_NEAR(static_cast<float>(got[i]), expected, tol);
        }
    };
    run_float_mod.template operator()<float>(kFloat32);
    run_float_mod.template operator()<_spe_fp16_>(kFloat16);

    // BitShift LEFT & RIGHT on uint8, uint32, uint64 with broadcast & shift >= bitwidth
    auto run_bitshift = [&]<typename T>(DLDataType dtype) {
        constexpr unsigned kBits = sizeof(T) * 8;
        for (const std::string dir : { "LEFT", "RIGHT" }) {
            SpineGraphTestBuilder b("tc_bitshift_" + dir);
            b.AddInput("a", { 2, 4 }, dtype);
            b.AddInput("b", { 1, 4 }, dtype);
            b.AddOutput("y", { 2, 4 }, dtype);
            auto & n = b.AddNode("s", "BitShift", { "a", "b" }, { "y" });
            n.SetSinceVersion(11);
            n.AddAttribute("direction", dir);
            auto           in_a = HostTensorBuffer::Make("a", dtype, { 2, 4 });
            auto           in_b = HostTensorBuffer::Make("b", dtype, { 1, 4 });
            std::vector<T> av{ static_cast<T>(0x01ULL), static_cast<T>(0xA5A5A5A5A5A5A5A5ULL),
                               static_cast<T>(~0ULL),   static_cast<T>(1ULL << (kBits - 1)),
                               static_cast<T>(0x5AULL), static_cast<T>(0xF0ULL),
                               static_cast<T>(7ULL),    static_cast<T>(0ULL) };
            std::vector<T> bv{ T(0), T(1), static_cast<T>(kBits - 1), static_cast<T>(kBits) };
            WriteTyped(in_a, av);
            WriteTyped(in_b, bv);
            const auto out = ExecuteGraph(b.Build(), {}, { in_a, in_b }, 2, seed++);
            const auto got = ReadTyped<T>(out[0]);
            ASSERT_EQ(got.size(), 8u);
            for (size_t i = 0; i < 8; ++i) {
                const T s   = bv[i % 4];
                const T ref = static_cast<uint64_t>(s) >= kBits ?
                                  T(0) :
                                  (dir == "LEFT" ? static_cast<T>(av[i] << s) : static_cast<T>(av[i] >> s));
                EXPECT_EQ(got[i], ref) << dir << " i=" << i;
            }
        }
    };
    run_bitshift.template operator()<uint8_t>(kUInt8);
    run_bitshift.template operator()<uint32_t>(kUInt32);
    run_bitshift.template operator()<uint64_t>(kUInt64);
}

TEST(TileCompilerExtendedOps, Expm1AndLog1pExecutionAndCapability) {
    using namespace ::spacemit::core::dtype;
    uint64_t seed = 0x7D10ULL;

    for (const char * op : { "Expm1", "Log1p" }) {
        // Opset < 29 and FP64 rejected; opset 29 FP32/FP16 accepted.
        for (const auto & [dtype, opset, expected_ok] : std::vector<std::tuple<DLDataType, int, bool>>{
                 { kFloat32, 29, true  },
                 { kFloat16, 29, true  },
                 { kFloat32, 28, false },
                 { kFloat64, 29, false },
                 { kInt32,   29, false }
        }) {
            SpineGraphTestBuilder b("tc_cap_" + std::string(op));
            b.AddInput("x", { 2, 4 }, dtype);
            b.AddOutput("y", { 2, 4 }, dtype);
            b.AddNode("u", op, { "x" }, { "y" }).SetSinceVersion(opset);
            auto g = b.Build();
            EXPECT_EQ(SpineTileCompilerCapability::Support(*g->GetSpineNodes().front(), g.get()), expected_ok)
                << op << " opset=" << opset;
        }
    }

    auto run_op = [&]<typename T>(DLDataType dtype, const std::string & op, const std::vector<float> & vals) {
        SpineGraphTestBuilder b("tc_" + op);
        b.AddInput("x", { 2, 4 }, dtype);
        b.AddOutput("y", { 2, 4 }, dtype);
        b.AddNode("u", op, { "x" }, { "y" }).SetSinceVersion(29);
        auto           in = HostTensorBuffer::Make("x", dtype, { 2, 4 });
        std::vector<T> typed(vals.size());
        for (size_t i = 0; i < vals.size(); ++i) {
            typed[i] = static_cast<T>(vals[i]);
        }
        WriteTyped(in, typed);
        const auto   out = ExecuteGraph(b.Build(), {}, { in }, 2, seed++);
        const auto   got = ReadTyped<T>(out[0]);
        const double tol = std::is_same_v<T, _spe_fp16_> ? 2e-3 : 1e-6;
        ASSERT_EQ(got.size(), typed.size());
        for (size_t i = 0; i < typed.size(); ++i) {
            const double x = static_cast<double>(typed[i]);
            const double r = op == "Expm1" ? std::expm1(x) : std::log1p(x);
            const float  e = static_cast<float>(static_cast<T>(r));
            EXPECT_NEAR(static_cast<float>(got[i]), e, tol + tol * std::abs(e)) << op << " i=" << i;
        }
    };

    const std::vector<float> expm1_vals{ -2.0f, -0.5f, -1e-5f, 0.0f, 1e-5f, 0.25f, 0.75f, 1.5f };
    const std::vector<float> log1p_vals{ -0.75f, -0.25f, -1e-5f, 0.0f, 1e-5f, 0.5f, 1.5f, 3.0f };
    run_op.template          operator()<float>(kFloat32, "Expm1", expm1_vals);
    run_op.template          operator()<_spe_fp16_>(kFloat16, "Expm1", expm1_vals);
    run_op.template          operator()<float>(kFloat32, "Log1p", log1p_vals);
    run_op.template          operator()<_spe_fp16_>(kFloat16, "Log1p", log1p_vals);
}

}  // namespace
}  // namespace onnxruntime::spacemit
