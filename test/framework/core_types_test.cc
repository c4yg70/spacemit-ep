// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/spine_compiled_memory.h"
#include "core/core.h"
#include "epc_runtime/spine_epc_format.h"
#include "framework/constant_buffer.h"
#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "spacemit_ep_plugin.h"
#include "spine_graph_test_builder.h"

#include <gtest/gtest.h>

#include <limits>
#include <set>
#include <utility>
#include <vector>

namespace spacemit::core {

// The DLPack triplets are the values carried by the shared ABI.
static_assert(dtype::kFloat16 == DLDataType{ kDLFloat, 16, 1 });
static_assert(dtype::kFloat32 == DLDataType{ kDLFloat, 32, 1 });
static_assert(dtype::kInt8 == DLDataType{ kDLInt, 8, 1 });
static_assert(dtype::kUInt8 == DLDataType{ kDLUInt, 8, 1 });
static_assert(dtype::kInt16 == DLDataType{ kDLInt, 16, 1 });
static_assert(dtype::kInt32 == DLDataType{ kDLInt, 32, 1 });
static_assert(dtype::kInt64 == DLDataType{ kDLInt, 64, 1 });
static_assert(dtype::kFloat64 == DLDataType{ kDLFloat, 64, 1 });
static_assert(dtype::kBFloat16 == DLDataType{ kDLBfloat, 16, 1 });
static_assert(static_cast<int64_t>(spert::MemType::Default) == 0);
static_assert(static_cast<int64_t>(spert::MemType::MMZ) == 2);

TEST(CoreTypesTest, PackedAndVariableWidthTypesRejectWholeElementSizing) {
    for (auto dtype : {
             dtype::kUndefined,
             DLDataType{ kDLInt,  4, 1 },
             DLDataType{ kDLUInt, 4, 1 },
             DLDataType{ 255,     8, 1 },
    }) {
        EXPECT_EQ(DTypeByteSize(dtype), 0u);
        EXPECT_EQ(::spacemit::plugin::DataTypeByteSize(dtype), 0u);
        EXPECT_THROW(DTypeBytes(dtype), std::invalid_argument);
    }
}

TEST(CoreTypesTest, ExtendedVocabularyHasExplicitStorageWidths) {
    EXPECT_EQ(DTypeBytes(dtype::kFloat8E5M2), 1);
    EXPECT_EQ(DTypeBytes(dtype::kFloat8E4M3), 1);
    EXPECT_EQ(DTypeBytes(dtype::kInt16), 2);
    EXPECT_EQ(DTypeBytes(dtype::kBFloat16), 2);
    EXPECT_EQ(DTypeBytes(dtype::kComplex128), 16);
    EXPECT_EQ(DTypeName(dtype::kInt16), "s16");
    EXPECT_EQ(DTypeName(dtype::kFloat8E5M2), "f8_e5m2");
    EXPECT_EQ(DTypeName((DLDataType{ kDLUInt, 4, 1 })), "(1,4,1)");
}

TEST(CoreTypesTest, ShapeProductsPreserveScalarEmptyAndLargeTensors) {
    EXPECT_EQ(ShapeSize(SpineDims{}), 1);
    EXPECT_EQ(::spacemit::epc::EpcCompactTensorBytes(MakeTensor(nullptr, dtype::kBool, 0, nullptr)), 0U);
    int64_t one = 1;
    for (const auto type : { dtype::kBool, dtype::kUInt8 }) {
        EXPECT_EQ(::spacemit::epc::EpcCompactTensorBytes(MakeTensor(nullptr, type, 1, &one)), 1U);
    }
    EXPECT_EQ(ShapeSize(SpineDims{ 2, 0, 3 }), 0);
    const SpineDims shape{ 65536, 65536, 2 };
    EXPECT_EQ(ShapeSize(shape), int64_t{ 1 } << 33);
    EXPECT_EQ(ShapeSize(shape.begin(), shape.end() - 1), int64_t{ 1 } << 32);
}

TEST(CoreTypesTest, ExtendedVocabularyDoesNotChangeTheEpcManifest) {
    EXPECT_STREQ(::spacemit::epc::EpcDTypeName(dtype::kInt8), "int8");
    EXPECT_EQ(::spacemit::epc::EpcDTypeBytes(dtype::kFloat32), 4);
    EXPECT_EQ(DTypeByteSize(dtype::kFloat8E5M2), 1u);
    EXPECT_EQ(::spacemit::epc::EpcDTypeBytes(dtype::kFloat8E5M2), -1);
    EXPECT_EQ(::spacemit::epc::EpcDTypeName(dtype::kFloat8E5M2), nullptr);
    DLDataType parsed = dtype::kUndefined;
    EXPECT_FALSE(::spacemit::epc::ParseEpcDType("f8_e5m2", &parsed));
    EXPECT_TRUE(::spacemit::epc::ParseEpcDType("int16", &parsed));
    EXPECT_EQ(parsed, dtype::kInt16);
}

TEST(CoreMemoryTest, CompiledBuffersReuseIdsAndRejectUnknownKinds) {
    backend::SpineCompiledMemory memory;
    auto *                       block = memory.AllocateDataWithId(5, 65, spert::kMemDefault);
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(block) % SPINE_CACHE_LINE, 0u);
    EXPECT_EQ(memory.AllocateDataWithId(5, 65, spert::kMemDefault), block);
    // A different kind cannot reuse the cached host address, even at the same size.
    EXPECT_THROW(memory.AllocateDataWithId(5, 65, 1), std::exception);
    EXPECT_EQ(memory.AllocateDataWithId(5, 65, spert::kMemDefault), block);
    EXPECT_THROW(memory.AllocateDataWithId(6, -1, spert::kMemDefault), std::exception);
}

TEST(CoreMemoryTest, ConstantSlicesRejectInvalidRanges) {
    EXPECT_THROW(framework::OwnedSlice(nullptr, 64, 0, 64), std::invalid_argument);
    EXPECT_THROW(framework::OwnedSlice(nullptr, 0, 1, 0), std::invalid_argument);
}

TEST(CoreMemoryTest, ConstantWriterStaggersOnlyLargeConstantsAndPreservesBounds) {
    {
        framework::ConstantWriter empty_writer(0);
        EXPECT_EQ(empty_writer.data(), nullptr);
        const auto empty = std::move(empty_writer).Finish();
        EXPECT_TRUE(empty.IsStandalone());
        EXPECT_EQ(empty.Base(), nullptr);
        EXPECT_EQ(empty.Capacity(), 0u);
        EXPECT_TRUE(empty.View().empty());
    }
    // Single-argument constructor stays exact-sized with no hidden global stagger state.
    {
        const size_t              size = framework::kLargeConstantStaggerThreshold;
        framework::ConstantWriter writer(size);
        ASSERT_NE(writer.data(), nullptr);
        const auto slice = std::move(writer).Finish();
        EXPECT_TRUE(slice.IsStandalone());
        EXPECT_EQ(slice.Base(), slice.View().data());
        EXPECT_EQ(slice.Capacity(), size);
        EXPECT_EQ(slice.View().size(), size);
    }
    for (const size_t size : { size_t{ 64 }, size_t{ 128 * 1024 }, framework::kLargeConstantStaggerThreshold - 1 }) {
        framework::ConstantWriter writer(size, 0);
        ASSERT_NE(writer.data(), nullptr);
        const auto address = reinterpret_cast<uintptr_t>(writer.data());
        EXPECT_EQ(address % SPINE_CACHE_LINE, 0u);
        writer.data()[0]        = 0x11;
        writer.data()[size - 1] = 0x22;
        const auto slice        = std::move(writer).Finish();
        EXPECT_TRUE(slice.IsStandalone());
        EXPECT_EQ(slice.Base(), slice.View().data());
        EXPECT_EQ(slice.Capacity(), size);
        EXPECT_EQ(slice.View().size(), size);
        EXPECT_EQ(slice.View().front(), 0x11);
        EXPECT_EQ(slice.View().back(), 0x22);
    }

    EXPECT_EQ(framework::kLargeConstantStaggerThreshold, 512u * 1024u);
    EXPECT_EQ(framework::kConstantStaggerUnit, 256u);
    EXPECT_EQ(framework::kConstantStaggerSlots, 32u);
    EXPECT_EQ(framework::kConstantStaggerPeriod, 16384u);

    std::vector<framework::OwnedSlice> slices;
    std::set<uintptr_t>                bands;
    slices.reserve(framework::kConstantStaggerSlots);
    for (size_t i = 0; i < framework::kConstantStaggerSlots; ++i) {
        const size_t size =
            (i % 2 == 0) ? framework::kLargeConstantStaggerThreshold : 2 * framework::kLargeConstantStaggerThreshold;
        framework::ConstantWriter writer(size, i);
        ASSERT_NE(writer.data(), nullptr);
        const auto * data    = writer.data();
        const auto   address = reinterpret_cast<uintptr_t>(data);
        EXPECT_EQ(address % SPINE_CACHE_LINE, 0u);
        EXPECT_EQ(address % framework::kConstantStaggerUnit, 0u);
        EXPECT_EQ(address % (2 * framework::kConstantStaggerUnit), framework::kConstantStaggerUnit);
        EXPECT_NE(address % 4096u, 0u);
        EXPECT_EQ(address % framework::kConstantStaggerPeriod, framework::ConstantStaggerTargetMod(i));
        bands.insert(address % framework::kConstantStaggerPeriod);
        writer.data()[0]        = static_cast<uint8_t>(i + 1);
        writer.data()[size - 1] = static_cast<uint8_t>(0xf0 - i);
        const auto slice        = std::move(writer).Finish();
        EXPECT_TRUE(slice.IsStandalone());
        EXPECT_EQ(slice.View().data(), data);
        EXPECT_EQ(slice.View().size(), size);
        EXPECT_EQ(slice.Capacity(), size + framework::kConstantStaggerPeriod);
        ASSERT_NE(slice.Base(), nullptr);
        ASSERT_GE(slice.View().data(), slice.Base());
        const auto offset = static_cast<size_t>(slice.View().data() - slice.Base());
        EXPECT_LT(offset, framework::kConstantStaggerPeriod);
        EXPECT_LE(offset + slice.View().size(), slice.Capacity());
        EXPECT_EQ(slice.View().front(), static_cast<uint8_t>(i + 1));
        EXPECT_EQ(slice.View().back(), static_cast<uint8_t>(0xf0 - i));
        slices.push_back(slice);
    }
    EXPECT_EQ(bands.size(), framework::kConstantStaggerSlots);

    EXPECT_THROW(framework::ConstantWriter(static_cast<size_t>(std::numeric_limits<int64_t>::max()), 0),
                 std::overflow_error);
    EXPECT_THROW(framework::ConstantWriter(static_cast<size_t>(std::numeric_limits<int64_t>::max()) + 1),
                 std::overflow_error);
    EXPECT_THROW(framework::ConstantWriter(std::numeric_limits<size_t>::max(), 0), std::overflow_error);
}

TEST(CoreMemoryTest, ThreadBufferRetainsCapacityForSmallerRequests) {
    SpineThreadedBufAlloc(65);
    void * buffer = SpineThreadedBufGet();
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer) % SPINE_CACHE_LINE, 0u);
    SpineThreadedBufAlloc(64);
    EXPECT_EQ(SpineThreadedBufGet(), buffer);
}

}  // namespace spacemit::core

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
