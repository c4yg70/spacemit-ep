// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/spine_compiled_memory.h"
#include "core/core.h"
#include "epc_runtime/spine_epc_format.h"
#include "framework/constant_buffer.h"
#include "spacemit_ep_core.h"
#include "spacemit_ep_plugin.h"
#include "utils/utils.h"

#include <gtest/gtest.h>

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
             dtype::kUndefined, DLDataType{ kDLInt,  4, 1 },
              DLDataType{ kDLUInt, 4, 1 },
              DLDataType{ 255,     8, 1 }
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

TEST(CoreOptionsTest, PreservesSpacesInStringPaths) {
    constexpr const char * name = "SPACEMIT_EP_TEST_EPC_PATH";
    ASSERT_EQ(std::getenv(name), nullptr);
    ASSERT_EQ(setenv(name, "artifacts/model bundles", 1), 0);
    const auto path = ::spacemit::utils::ParseEnvironmentVariable<std::string>(name);
    EXPECT_EQ(unsetenv(name), 0);
    EXPECT_EQ(path, std::optional<std::string>("artifacts/model bundles"));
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

TEST(CoreMemoryTest, ThreadBufferRetainsCapacityForSmallerRequests) {
    SpineThreadedBufAlloc(65);
    void * buffer = SpineThreadedBufGet();
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer) % SPINE_CACHE_LINE, 0u);
    SpineThreadedBufAlloc(64);
    EXPECT_EQ(SpineThreadedBufGet(), buffer);
}

}  // namespace spacemit::core
