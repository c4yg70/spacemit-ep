// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/memory.h"
#include "epc_runtime/spine_epc_format.h"
#include "spacemit_ep_core.h"
#include "spacemit_ep_plugin.h"

#include <gtest/gtest.h>

namespace spacemit::core {

// Existing descriptors and generated DSOs carry these values across the ABI.
static_assert(static_cast<uint32_t>(SpineDType::kFloat16) == 1);
static_assert(static_cast<uint32_t>(SpineDType::kFloat32) == 2);
static_assert(static_cast<uint32_t>(SpineDType::kInt8) == 3);
static_assert(static_cast<uint32_t>(SpineDType::kUInt8) == 4);
static_assert(static_cast<uint32_t>(SpineDType::kInt16) == 5);
static_assert(static_cast<uint32_t>(SpineDType::kInt32) == 6);
static_assert(static_cast<uint32_t>(SpineDType::kInt64) == 7);
static_assert(static_cast<uint32_t>(SpineDType::kFloat64) == 8);
static_assert(static_cast<uint32_t>(SpineDType::kBFloat16) == 16);
static_assert(static_cast<int64_t>(SpineMemoryType::Default) == 0);
static_assert(static_cast<int64_t>(SpineMemoryType::MMZ) == 2);

TEST(CoreTypesTest, PackedAndVariableWidthTypesRejectWholeElementSizing) {
    for (auto dtype : { SpineDType::kUndefined, SpineDType::kString, SpineDType::kInt4, SpineDType::kUInt4,
                        static_cast<SpineDType>(999) }) {
        EXPECT_EQ(SpineDTypeByteSize(dtype), 0u);
        EXPECT_EQ(::spacemit::plugin::DataTypeByteSize(dtype), 0u);
        EXPECT_THROW(SpineDTypeToBytes(dtype), std::runtime_error);
    }
}

TEST(CoreTypesTest, ExtendedVocabularyHasExplicitStorageWidths) {
    EXPECT_EQ(SpineDTypeToBytes(SpineDType::kFloat8E5M2), 1);
    EXPECT_EQ(SpineDTypeToBytes(SpineDType::kFloat8E4M3), 1);
    EXPECT_EQ(SpineDTypeToBytes(SpineDType::kInt16), 2);
    EXPECT_EQ(SpineDTypeToBytes(SpineDType::kBFloat16), 2);
    EXPECT_EQ(SpineDTypeToBytes(SpineDType::kComplex128), 16);
    EXPECT_EQ(SpineDTypeToString(SpineDType::kInt16), "s16");
    EXPECT_EQ(SpineDTypeToString(SpineDType::kFloat8E5M2), "f8_e5m2");
    EXPECT_EQ(SpineDTypeToString(SpineDType::kUInt4), "u4");
}

TEST(CoreTypesTest, ShapeProductsPreserveScalarEmptyAndLargeTensors) {
    EXPECT_EQ(ShapeSize(SpineDims{}), 1);
    EXPECT_EQ(ShapeSize(SpineDims{ 2, 0, 3 }), 0);
    const SpineDims shape{ 65536, 65536, 2 };
    EXPECT_EQ(ShapeSize(shape), int64_t{ 1 } << 33);
    EXPECT_EQ(ShapeSize(shape.begin(), shape.end() - 1), int64_t{ 1 } << 32);
}

TEST(CoreTypesTest, ExtendedVocabularyDoesNotChangeTheEpcManifest) {
    EXPECT_STREQ(::spacemit::epc::SpineDTypeName(SpineDType::kInt8), "i8");
    EXPECT_EQ(::spacemit::epc::SpineDTypeWidthBytes(SpineDType::kFloat32), 4);
    EXPECT_EQ(SpineDTypeByteSize(SpineDType::kFloat8E5M2), 1u);
    EXPECT_EQ(::spacemit::epc::SpineDTypeWidthBytes(SpineDType::kFloat8E5M2), -1);
    EXPECT_EQ(::spacemit::epc::SpineDTypeName(SpineDType::kFloat8E5M2), nullptr);
    SpineDType parsed = SpineDType::kUndefined;
    EXPECT_FALSE(::spacemit::epc::ParseSpineDType("f8_e5m2", &parsed));
    EXPECT_TRUE(::spacemit::epc::ParseSpineDType("i16", &parsed));
    EXPECT_EQ(parsed, SpineDType::kInt16);
}

TEST(CoreMemoryTest, RetiredKindCannotAllocateOrAliasMmz) {
    // Removing TCM must not renumber MMZ to the retired wire value 1.
    EXPECT_EQ(Alloc(64, 1), nullptr);
    EXPECT_EQ(Alloc(64, -1), nullptr);
    EXPECT_EQ(Alloc(0), nullptr);
    EXPECT_EQ(Alloc(-1), nullptr);
    Free(nullptr, 1);
}

TEST(CoreMemoryTest, DefaultHeapKeepsAlignmentAndNonThrowingFailure) {
    void * buffer = Alloc(65);
    ASSERT_NE(buffer, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(buffer) % kSpineMemoryAlignment, 0u);
    EXPECT_TRUE(SpineMemoryCheck());
    Free(buffer);
    SetAllocFailureCountdownForTesting(0);
    EXPECT_EQ(Alloc(65), nullptr);
    SetAllocFailureCountdownForTesting(-1);
    EXPECT_TRUE(SpineMemoryCheck());
}

}  // namespace spacemit::core
