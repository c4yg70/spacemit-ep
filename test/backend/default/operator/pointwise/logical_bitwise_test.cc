// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default/operator_manager.h"
#include "backend/default/spine_default_capability.h"
#include "operator_test_utils.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace spacemit::test {
namespace {

TEST(OperatorLogical, OperatorFamiliesRemainDisjointBeforeDispatch) {
    namespace ext    = mlir::speir::spekernel_ext;
    namespace be     = cinn::backends;
    const auto check = [](const char * name, ext::spe_logical_op logical, ext::spe_bitwise_op bitwise) {
        const auto l = std::string("pd_op.logical_") + name;
        const auto b = std::string("pd_op.bitwise_") + name;
        EXPECT_TRUE(operator_impl::OperatorManager::Has(l));
        EXPECT_TRUE(operator_impl::OperatorManager::Has(b));
        EXPECT_EQ(be::SpeKernelLogicalOpId(l), static_cast<int>(logical));
        EXPECT_EQ(be::SpeKernelBitwiseOpId(b), static_cast<int>(bitwise));
        EXPECT_EQ(be::SpeKernelLogicalOpId(b), -1);
        EXPECT_EQ(be::SpeKernelBitwiseOpId(l), -1);
    };
    check("not", ext::spe_logical_op::Not, ext::spe_bitwise_op::Not);
    check("and", ext::spe_logical_op::And, ext::spe_bitwise_op::And);
    check("or", ext::spe_logical_op::Or, ext::spe_bitwise_op::Or);
    check("xor", ext::spe_logical_op::Xor, ext::spe_bitwise_op::Xor);
    EXPECT_THROW(
        be::SelectSpeBitwiseBinary2DNs(0, be::SpeKernelDTypeId("bool"), be::SpeKernelBitwiseOpId("pd_op.bitwise_and")),
        std::invalid_argument);
}

void SetDeclaredBool(framework::SpineTensor & tensor, const Dims & shape) {
    ONNX_NAMESPACE::TypeProto type;
    type.mutable_tensor_type()->set_elem_type(ONNX_NAMESPACE::TensorProto_DataType_BOOL);
    for (int64_t dim : shape) {
        auto * d = type.mutable_tensor_type()->mutable_shape()->add_dim();
        if (dim >= 0) {
            d->set_dim_value(dim);
        }
    }
    tensor.SetDeclaredType(std::move(type));
}

size_t BroadcastIndex(const Dims & out_coords, const Dims & in_shape) {
    const size_t offset = out_coords.size() - in_shape.size();
    size_t       flat   = 0;
    for (size_t i = 0; i < in_shape.size(); ++i) {
        const int64_t coord = in_shape[i] == 1 ? 0 : out_coords[offset + i];
        flat                = flat * static_cast<size_t>(in_shape[i]) + static_cast<size_t>(coord);
    }
    return flat;
}

std::vector<Dims> EnumerateCoords(const Dims & shape) {
    const int64_t     total = core::ShapeSize(shape);
    std::vector<Dims> coords(static_cast<size_t>(total), Dims(shape.size(), 0));
    for (int64_t idx = 0; idx < total; ++idx) {
        int64_t rem = idx;
        for (size_t axis = shape.size(); axis-- > 0;) {
            coords[static_cast<size_t>(idx)][axis] = rem % shape[axis];
            rem /= shape[axis];
        }
    }
    return coords;
}

TEST(OperatorLogical, NotCanonicalizesNonZeroBytesAndSupportsOrtBoolBoundary) {
    const Dims   shape{ 2, 3, 7 };
    GraphBuilder builder("logical_not_ort_bool");
    // Legacy callers may still supply a byte carrier with a BOOL declaration.
    SetDeclaredBool(builder.AddInput("x", shape, core::dtype::kUInt8), shape);
    SetDeclaredBool(builder.AddOutput("y", shape, core::dtype::kUInt8), shape);
    builder.AddNode("not_op", "Not", { "x" }, { "y" });

    auto graph = builder.Build();
    ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

    const size_t                 count = static_cast<size_t>(core::ShapeSize(shape));
    Tensor                       input{ core::dtype::kUInt8, shape, std::vector<uint8_t>(count) };
    std::vector<uint8_t>         expected(count);
    const std::array<uint8_t, 5> pattern{ 0, 1, 2, 7, 255 };
    for (size_t i = 0; i < count; ++i) {
        input.bytes[i] = pattern[i % pattern.size()];
        expected[i]    = input.bytes[i] == 0 ? 1 : 0;
    }

    const auto actual = RunGraph(std::move(graph),
                                 {
                                     { "x", input }
    },
                                 {}, 3, "logical_unary");
    EXPECT_EQ(actual.at("y").shape, shape);
    EXPECT_EQ(actual.at("y").dtype, core::dtype::kBool);
    EXPECT_EQ(actual.at("y").bytes, expected);
}

TEST(OperatorLogical, BinaryAndOrXorBroadcastAndDynamicRebind) {
    for (const std::string & op : { "And", "Or", "Xor" }) {
        constexpr auto dynamic = core::kSpineDynamicDim;
        GraphBuilder   builder("logical_" + op);
        SetDeclaredBool(builder.AddInput("a", { dynamic, 3, 5 }, core::dtype::kUInt8), { dynamic, 3, 5 });
        SetDeclaredBool(builder.AddInput("b", { 1, 5 }, core::dtype::kUInt8), { 1, 5 });
        SetDeclaredBool(builder.AddOutput("y", { dynamic, 3, 5 }, core::dtype::kUInt8), { dynamic, 3, 5 });
        builder.AddNode("op", op, { "a", "b" }, { "y" });

        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));

        std::vector<TensorMap>            frames;
        std::vector<std::vector<uint8_t>> expected_frames;
        for (int64_t batch : { 2, 4, 1 }) {
            const Dims a_shape{ batch, 3, 5 };
            const Dims b_shape{ 1, 5 };
            Tensor     a{ core::dtype::kUInt8, a_shape, std::vector<uint8_t>(static_cast<size_t>(batch * 15)) };
            Tensor     b{ core::dtype::kUInt8, b_shape, std::vector<uint8_t>(5) };
            for (size_t i = 0; i < a.bytes.size(); ++i) {
                a.bytes[i] = (i % 3 == 0) ? 0 : static_cast<uint8_t>(1 + (i % 4));
            }
            for (size_t i = 0; i < b.bytes.size(); ++i) {
                b.bytes[i] = (i % 2 == 0) ? 0 : static_cast<uint8_t>(10 + i);
            }
            std::vector<uint8_t> expected;
            for (const auto & c : EnumerateCoords(a_shape)) {
                const bool lhs = a.bytes[BroadcastIndex(c, a_shape)] != 0;
                const bool rhs = b.bytes[BroadcastIndex(c, b_shape)] != 0;
                bool       res = false;
                if (op == "And") {
                    res = lhs && rhs;
                } else if (op == "Or") {
                    res = lhs || rhs;
                } else {
                    res = lhs != rhs;
                }
                expected.push_back(res ? 1 : 0);
            }
            frames.push_back({
                { "a", a },
                { "b", b }
            });
            expected_frames.push_back(std::move(expected));
        }

        const auto results = RunGraphSequence(std::move(graph), frames, {}, 3);
        ASSERT_EQ(results.size(), expected_frames.size());
        for (size_t i = 0; i < results.size(); ++i) {
            EXPECT_EQ(results[i].at("y").dtype, core::dtype::kBool);
            EXPECT_EQ(results[i].at("y").bytes, expected_frames[i]) << "op=" << op << " frame=" << i;
        }
    }
}

TEST(OperatorLogical, CapabilityRejectsNonBoolInputs) {
    for (const std::string & op : { "Not", "And", "Or", "Xor" }) {
        GraphBuilder builder("bad_logical_" + op);
        builder.AddInput("a", { 2, 4 }, core::dtype::kUInt8);
        std::vector<std::string> inputs{ "a" };
        if (op != "Not") {
            builder.AddInput("b", { 2, 4 }, core::dtype::kUInt8);
            inputs.push_back("b");
        }
        builder.AddOutput("y", { 2, 4 }, core::dtype::kUInt8);
        builder.AddNode("op", op, inputs, { "y" });
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph)) << op;
    }
}

template <typename T> void VerifyBitwiseForType(DType dtype) {
    const Dims   shape{ 2, 3, 5 };
    const Dims   b_shape{ 3, 1 };
    const size_t n_a = static_cast<size_t>(core::ShapeSize(shape));
    const size_t n_b = static_cast<size_t>(core::ShapeSize(b_shape));

    std::vector<T> a_vals(n_a);
    std::vector<T> b_vals(n_b);
    for (size_t i = 0; i < n_a; ++i) {
        const uint64_t bits = (i == 0) ? 0ULL :
                              (i == 1) ? ~0ULL :
                              (i == 2) ? (1ULL << (sizeof(T) * 8 - 1)) :
                                         (0x5a3c96f1a5c3690fULL ^ (i * 0x9e3779b97f4a7c15ULL));
        a_vals[i]           = static_cast<T>(bits);
    }
    for (size_t i = 0; i < n_b; ++i) {
        const uint64_t bits = (i == 0) ? 0x0f0f0f0f0f0f0f0fULL :
                              (i == 1) ? 0xf0f0f0f0f0f0f0f0ULL :
                                         0xaa55aa55aa55aa55ULL;
        b_vals[i]           = static_cast<T>(bits);
    }

    auto make_raw = [&](const Dims & s, const std::vector<T> & vals) {
        Tensor t{ dtype, s, std::vector<uint8_t>(vals.size() * sizeof(T)) };
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        return t;
    };

    const Tensor a_tensor = make_raw(shape, a_vals);
    const Tensor b_tensor = make_raw(b_shape, b_vals);

    // Unary BitwiseNot
    {
        GraphBuilder builder("bitwise_not");
        builder.AddInput("x", shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto     actual = RunGraph(std::move(graph),
                                         {
                                         { "x", a_tensor }
        },
                                         {}, 3, "bitwise_unary");
        std::vector<T> expected(n_a);
        for (size_t i = 0; i < n_a; ++i) {
            expected[i] = static_cast<T>(~a_vals[i]);
        }
        EXPECT_EQ(actual.at("y").dtype, dtype);
        EXPECT_EQ(actual.at("y").shape, shape);
        EXPECT_EQ(actual.at("y").bytes, make_raw(shape, expected).bytes);
    }

    // Binary BitwiseAnd / BitwiseOr / BitwiseXor with broadcast
    for (const std::string & op : { "BitwiseAnd", "BitwiseOr", "BitwiseXor" }) {
        GraphBuilder builder("bitwise_" + op);
        builder.AddInput("a", shape, dtype);
        builder.AddInput("b", b_shape, dtype);
        builder.AddOutput("y", shape, dtype);
        builder.AddNode("op", op, { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        ASSERT_NO_THROW(operator_impl::CheckAndLegalizeDefaultGraph(*graph));
        const auto actual = RunGraph(std::move(graph),
                                     {
                                         { "a", a_tensor },
                                         { "b", b_tensor }
        },
                                     {}, 3);

        std::vector<T> expected;
        expected.reserve(n_a);
        for (const auto & c : EnumerateCoords(shape)) {
            const T lhs = a_vals[BroadcastIndex(c, shape)];
            const T rhs = b_vals[BroadcastIndex(c, b_shape)];
            if (op == "BitwiseAnd") {
                expected.push_back(static_cast<T>(lhs & rhs));
            } else if (op == "BitwiseOr") {
                expected.push_back(static_cast<T>(lhs | rhs));
            } else {
                expected.push_back(static_cast<T>(lhs ^ rhs));
            }
        }
        EXPECT_EQ(actual.at("y").dtype, dtype) << op;
        EXPECT_EQ(actual.at("y").shape, shape) << op;
        EXPECT_EQ(actual.at("y").bytes, make_raw(shape, expected).bytes) << op;
    }
}

TEST(OperatorBitwise, AllEightIntegerTypesUnaryAndBroadcastBinary) {
    VerifyBitwiseForType<int8_t>(core::dtype::kInt8);
    VerifyBitwiseForType<uint8_t>(core::dtype::kUInt8);
    VerifyBitwiseForType<int16_t>(core::dtype::kInt16);
    VerifyBitwiseForType<uint16_t>(core::dtype::kUInt16);
    VerifyBitwiseForType<int32_t>(core::dtype::kInt32);
    VerifyBitwiseForType<uint32_t>(core::dtype::kUInt32);
    VerifyBitwiseForType<int64_t>(core::dtype::kInt64);
    VerifyBitwiseForType<uint64_t>(core::dtype::kUInt64);
}

TEST(OperatorBitwise, CapabilityRejectsUnsupportedOpsetOrDtype) {
    // Opset < 18 rejected
    {
        GraphBuilder builder("bitwise_old_opset");
        builder.AddInput("x", { 4 }, core::dtype::kInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(17);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Float32 rejected
    {
        GraphBuilder builder("bitwise_float");
        builder.AddInput("a", { 4 }, core::dtype::kFloat32);
        builder.AddInput("b", { 4 }, core::dtype::kFloat32);
        builder.AddOutput("y", { 4 }, core::dtype::kFloat32);
        builder.AddNode("op", "BitwiseAnd", { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Bool rejected
    {
        GraphBuilder builder("bitwise_bool");
        SetDeclaredBool(builder.AddInput("x", { 4 }, core::dtype::kUInt8), { 4 });
        SetDeclaredBool(builder.AddOutput("y", { 4 }, core::dtype::kUInt8), { 4 });
        builder.AddNode("op", "BitwiseNot", { "x" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
    // Mismatched dtypes rejected
    {
        GraphBuilder builder("bitwise_mismatch");
        builder.AddInput("a", { 4 }, core::dtype::kInt32);
        builder.AddInput("b", { 4 }, core::dtype::kUInt32);
        builder.AddOutput("y", { 4 }, core::dtype::kInt32);
        builder.AddNode("op", "BitwiseXor", { "a", "b" }, { "y" }).SetSinceVersion(18);
        auto graph = builder.Build();
        EXPECT_FALSE(operator_impl::IsDefaultNodeSupported(*graph->GetSpineNodes().front(), *graph));
    }
}

template <typename T> void VerifyBitShiftForType(DType dtype) {
    constexpr unsigned kBits    = sizeof(T) * 8;
    auto               make_raw = [&](const Dims & s, const std::vector<T> & vals) {
        Tensor t{ dtype, s, std::vector<uint8_t>(vals.size() * sizeof(T)) };
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        return t;
    };
    const auto shift_ref = [](T x, T s, bool left) -> T {
        if (static_cast<uint64_t>(s) >= kBits) {
            return T(0);
        }
        return left ? static_cast<T>(x << s) : static_cast<T>(x >> s);
    };

    // Test both LEFT and RIGHT with (a) 2D broadcast rhs, (b) scalar lhs broadcast to vector rhs (non-commutative xv!).
    for (const std::string & dir : { "LEFT", "RIGHT" }) {
        const bool left = dir == "LEFT";
        // Case A: lhs {2, 6}, rhs {1, 6} (includes shift == 0, 1, kBits-1, kBits, kBits+5)
        {
            const Dims     a_shape{ 2, 6 }, b_shape{ 1, 6 };
            std::vector<T> a_vals{ static_cast<T>(0x01ULL),
                                   static_cast<T>(0xA5A5A5A5A5A5A5A5ULL),
                                   static_cast<T>(~0ULL),
                                   static_cast<T>(1ULL << (kBits - 1)),
                                   static_cast<T>(0x5A3C96F1A5C3690FULL),
                                   static_cast<T>(0x80ULL),
                                   static_cast<T>(0x0FULL),
                                   static_cast<T>(0xF0F0F0F0F0F0F0F0ULL),
                                   static_cast<T>(0x123456789ABCDEF0ULL),
                                   static_cast<T>(7ULL),
                                   static_cast<T>(0ULL),
                                   static_cast<T>(~0ULL) };
            std::vector<T> b_vals{
                T(0), T(1), T(3), static_cast<T>(kBits - 1), static_cast<T>(kBits), static_cast<T>(kBits + 5)
            };
            GraphBuilder builder("bitshift_" + dir);
            builder.AddInput("a", a_shape, dtype);
            builder.AddInput("b", b_shape, dtype);
            builder.AddOutput("y", a_shape, dtype);
            auto & n = builder.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
            n.SetSinceVersion(11);
            n.AddAttribute("direction", dir);

            const auto     out = RunGraph(builder.Build(),
                                          {
                                          { "a", make_raw(a_shape, a_vals) },
                                          { "b", make_raw(b_shape, b_vals) }
            },
                                          {}, 3, "bitwise_binary");
            std::vector<T> expected(a_vals.size());
            for (size_t i = 0; i < a_vals.size(); ++i) {
                expected[i] = shift_ref(a_vals[i], b_vals[i % 6], left);
            }
            EXPECT_EQ(out.at("y").bytes, make_raw(a_shape, expected).bytes) << dir;
        }
        // Case B: scalar lhs {}, vector rhs {6} (non-commutative xv path)
        {
            const Dims     a_shape{}, b_shape{ 6 };
            std::vector<T> a_vals{ static_cast<T>(0xA5A5A5A5A5A5A5A5ULL) };
            std::vector<T> b_vals{
                T(0), T(1), T(2), static_cast<T>(kBits - 1), static_cast<T>(kBits), static_cast<T>(kBits + 3)
            };
            GraphBuilder builder("bitshift_xv_" + dir);
            builder.AddInput("a", a_shape, dtype);
            builder.AddInput("b", b_shape, dtype);
            builder.AddOutput("y", b_shape, dtype);
            auto & n = builder.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
            n.SetSinceVersion(11);
            n.AddAttribute("direction", dir);

            const auto     out = RunGraph(builder.Build(),
                                          {
                                          { "a", make_raw(a_shape, a_vals) },
                                          { "b", make_raw(b_shape, b_vals) }
            },
                                          {}, 2, "bitwise_binary");
            std::vector<T> expected(b_vals.size());
            for (size_t i = 0; i < b_vals.size(); ++i) {
                expected[i] = shift_ref(a_vals[0], b_vals[i], left);
            }
            EXPECT_EQ(out.at("y").bytes, make_raw(b_shape, expected).bytes) << dir << " xv";
        }
    }
}

TEST(OperatorBitShift, ExecutesAllFourUnsignedTypesAndEnforcesCapability) {
    VerifyBitShiftForType<uint8_t>(core::dtype::kUInt8);
    VerifyBitShiftForType<uint16_t>(core::dtype::kUInt16);
    VerifyBitShiftForType<uint32_t>(core::dtype::kUInt32);
    VerifyBitShiftForType<uint64_t>(core::dtype::kUInt64);

    auto cap = [](DType dtype, const std::string & dir, int opset) {
        GraphBuilder b("cap_bitshift");
        b.AddInput("a", { 4 }, dtype);
        b.AddInput("b", { 4 }, dtype);
        b.AddOutput("y", { 4 }, dtype);
        auto & n = b.AddNode("sh", "BitShift", { "a", "b" }, { "y" });
        n.SetSinceVersion(opset);
        if (!dir.empty()) {
            n.AddAttribute("direction", dir);
        }
        auto g = b.Build();
        return operator_impl::IsDefaultNodeSupported(*g->GetSpineNodes().front(), *g);
    };
    EXPECT_TRUE(cap(core::dtype::kUInt32, "LEFT", 11));
    EXPECT_TRUE(cap(core::dtype::kUInt64, "RIGHT", 11));
    EXPECT_FALSE(cap(core::dtype::kInt32, "LEFT", 11));
    EXPECT_FALSE(cap(core::dtype::kInt8, "RIGHT", 11));
    EXPECT_FALSE(cap(core::dtype::kFloat32, "LEFT", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "UP", 11));
    EXPECT_FALSE(cap(core::dtype::kUInt32, "LEFT", 10));
}

}  // namespace
}  // namespace spacemit::test
