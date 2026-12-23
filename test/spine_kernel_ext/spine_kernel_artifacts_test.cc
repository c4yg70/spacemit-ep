// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include "spe_kernel_artifacts.h"
#include "spe_kernel_data_types.h"
#include "spe_kernel_op_types.h"
#include "spert_arch_info.h"

namespace {

using cinn::backends::SelectSpeConv2dDirectPackNs;
using cinn::backends::SelectSpeIm2col2dNcCommonNs;
using cinn::backends::SelectSpeIm2col2dNcNs;
using cinn::backends::SelectSpeMvNs;
using cinn::backends::SelectSpeReduceCnExtNs;
using cinn::backends::SelectSpeReduceNcExtNs;
using cinn::backends::SelectSpeReduceQuantizeCnNs;
using cinn::backends::SelectSpeReduceQuantizeNcNs;
using cinn::backends::SelectSpeResize2dLinearNcNs;
using cinn::backends::SelectSpeResize2dNearestNcNs;
using cinn::backends::SelectSpeTileCpyNcNs;
using cinn::backends::SelectSpeUnaryNs;
using cinn::backends::SpeKernelArch;
using cinn::backends::SpeKernelDTypeId;
using cinn::backends::SpeKernelReduceOpId;
using cinn::backends::SpeKernelScope;
using cinn::backends::SpeKernelTarget;

SpineArchInfoDef RvvArch() {
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.vector_info              = 32;
    arch.fields.core_ext_info.fields.rvv = 1;
    return arch;
}

SpineArchInfoDef Ime2Arch() {
    SpineArchInfoDef arch{ .value = 0 };
    arch.fields.vector_info              = 128;
    arch.fields.core_ext_info.fields.ime = 2;
    return arch;
}

void ExpectExtensionArch(const cinn::backends::SpeKernelNs & selected, SpeKernelArch arch) {
    EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
    EXPECT_EQ(selected.arch, arch);
}

TEST(SpineKernelArtifactsTest, QuantizedBinaryUsesRegisteredPublicArtifacts) {
    const int i8 = SpeKernelDTypeId("int8_t");
    for (const auto op : { mlir::speir::spekernel::spe_binary_op::ADD, mlir::speir::spekernel::spe_binary_op::MUL }) {
        for (const bool scalar_input : { false, true }) {
            const auto selected = cinn::backends::SelectSpeBinaryQuantizeNs(RvvArch().value, i8, i8, i8,
                                                                            static_cast<int>(op), scalar_input);
            EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(selected.arch, SpeKernelArch::kRvv);
            EXPECT_EQ(cinn::backends::SelectSpeBinaryQuantizeNs(0, i8, i8, i8, static_cast<int>(op), scalar_input).arch,
                      SpeKernelArch::kScalar);
        }
    }
}

TEST(SpineKernelArtifactsTest, AveragePoolSelectsPlainAndReluArtifacts) {
    for (const auto * dtype_name : { "float", "_spe_fp16_" }) {
        for (const auto epilogue : { EPILOGUE_TYPE_NONE, EPILOGUE_TYPE_MINMAXCLIP }) {
            const int dtype = SpeKernelDTypeId(dtype_name);
            ExpectExtensionArch(
                cinn::backends::SelectSpePool2dAvgNcV2Ns(RvvArch().value, dtype, 32, 3, 3, 1, 1, 1, 1, epilogue),
                SpeKernelArch::kRvv);
            ExpectExtensionArch(cinn::backends::SelectSpePool2dAvgNcV2Ns(0, dtype, 32, 3, 3, 1, 1, 1, 1, epilogue),
                                SpeKernelArch::kScalar);
        }
    }
    EXPECT_THROW(cinn::backends::SelectSpePool2dAvgNcV2Ns(RvvArch().value, SpeKernelDTypeId("float"), 32, 3, 3, 1, 1, 1,
                                                          1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
}

TEST(SpineKernelArtifactsTest, SignedInt8MaxPoolSelectsOnlyExportedRvvTuples) {
    const int i8 = SpeKernelDTypeId("int8_t");

    struct Geometry {
        int kh, kw, sh, sw, dh, dw;
    };

    constexpr Geometry geometries[] = {
        { 2, 2, 2, 2, 1, 1 },
        { 3, 3, 1, 1, 1, 1 },
        { 3, 3, 2, 2, 1, 1 },
        { 5, 5, 1, 1, 1, 1 },
        { 5, 5, 2, 2, 1, 1 },
        { 7, 7, 2, 2, 1, 1 },
        { 3, 3, 1, 1, 2, 2 }
    };
    // Vector-info changes check wildcard selection, not execution on a smaller
    // VLEN machine. Every match must remain in extension scope.
    for (const int vector_bytes : { 32, 128 }) {
        auto arch               = RvvArch();
        arch.fields.vector_info = vector_bytes;
        for (const int nb : { 32, 128 }) {
            for (const auto & g : geometries) {
                SCOPED_TRACE(::testing::Message() << "nb=" << nb << " kh=" << g.kh << " sh=" << g.sh << " dh=" << g.dh
                                                  << " vector_bytes=" << vector_bytes);
                ExpectExtensionArch(cinn::backends::SelectSpePool2dMaxNcV2Ns(arch.value, i8, nb, g.kh, g.kw, g.sh, g.sw,
                                                                             g.dh, g.dw, EPILOGUE_TYPE_NONE),
                                    SpeKernelArch::kRvv);
                ExpectExtensionArch(cinn::backends::SelectSpePool2dMaxNcV2Ns(0, i8, nb, g.kh, g.kw, g.sh, g.sw, g.dh,
                                                                             g.dw, EPILOGUE_TYPE_NONE),
                                    SpeKernelArch::kScalar);
            }
        }
    }
    // Existing float/half geometry selection must not be displaced by i8.
    for (const auto * dtype : { "float", "_spe_fp16_" }) {
        for (const auto & g : { geometries[1], geometries[2], geometries[3], geometries[6] }) {
            ExpectExtensionArch(
                cinn::backends::SelectSpePool2dMaxNcV2Ns(RvvArch().value, SpeKernelDTypeId(dtype), 32, g.kh, g.kw, g.sh,
                                                         g.sw, g.dh, g.dw, EPILOGUE_TYPE_NONE),
                SpeKernelArch::kRvv);
        }
    }

    struct Unsupported {
        int      dtype, nb, kh, kw, sh, sw, dh, dw;
        uint64_t epilogue;
    };

    const Unsupported unsupported[] = {
        { SpeKernelDTypeId("uint8_t"), 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE       },
        { i8,                          64,  3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE       },
        { i8,                          128, 4, 4, 2, 2, 1, 1, EPILOGUE_TYPE_NONE       },
        { i8,                          128, 3, 3, 2, 1, 1, 1, EPILOGUE_TYPE_NONE       },
        { i8,                          128, 3, 3, 1, 1, 3, 3, EPILOGUE_TYPE_NONE       },
        { i8,                          128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP }
    };
    for (const auto & g : unsupported) {
        // Selector fallback is not a promise that an unsupported scalar
        // template is exported. These negative cases never invoke a kernel.
        ExpectExtensionArch(cinn::backends::SelectSpePool2dMaxNcV2Ns(RvvArch().value, g.dtype, g.nb, g.kh, g.kw, g.sh,
                                                                     g.sw, g.dh, g.dw, g.epilogue),
                            SpeKernelArch::kScalar);
    }
}

TEST(SpineKernelArtifactsTest, SelectsOnlySupportedRvvMvTypes) {
    const auto arch = RvvArch().value;
    ExpectExtensionArch(SelectSpeMvNs(arch, SpeKernelDTypeId("float"), EPILOGUE_TYPE_NONE, 1, 1, false),
                        SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeMvNs(arch, SpeKernelDTypeId("_spe_fp16_"), EPILOGUE_TYPE_MINMAXCLIP, 1, 1, false),
                        SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeMvNs(arch, SpeKernelDTypeId("int8_t"), EPILOGUE_TYPE_NONE, 1, 1, false),
                        SpeKernelArch::kScalar);
    ExpectExtensionArch(SelectSpeMvNs(0, SpeKernelDTypeId("float"), EPILOGUE_TYPE_NONE, 1, 1, false),
                        SpeKernelArch::kScalar);
}

TEST(SpineKernelArtifactsTest, TransposedInnerMvSelectsOnlyMatchingArtifacts) {
    for (const auto * dtype : { "float", "_spe_fp16_" }) {
        const int nb = SpeKernelDTypeId(dtype) == SpeKernelDTypeId("float") ? 16 : 32;
        for (auto epilogue : { EPILOGUE_TYPE_NONE, EPILOGUE_TYPE_MINMAXCLIP }) {
            ExpectExtensionArch(SelectSpeMvNs(RvvArch().value, SpeKernelDTypeId(dtype), epilogue, nb, 8, true),
                                SpeKernelArch::kRvv);
            ExpectExtensionArch(SelectSpeMvNs(0, SpeKernelDTypeId(dtype), epilogue, nb, 8, true),
                                SpeKernelArch::kScalar);
        }
        EXPECT_THROW(
            SelectSpeMvNs(RvvArch().value, SpeKernelDTypeId(dtype), EPILOGUE_TYPE_NONE, nb == 16 ? 32 : 16, 8, true),
            std::invalid_argument);
    }
}

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
TEST(SpineKernelArtifactsTest, Fp16PackedMvUsesIme2WithItsInnerKLayout) {
    auto arch                            = Ime2Arch();
    arch.fields.core_ext_info.fields.rvv = 1;
    ExpectExtensionArch(SelectSpeMvNs(arch.value, SpeKernelDTypeId("_spe_fp16_"), EPILOGUE_TYPE_NONE, 32, 8, false),
                        SpeKernelArch::kIme2);
    ExpectExtensionArch(SelectSpeMvNs(arch.value, SpeKernelDTypeId("_spe_fp16_"), EPILOGUE_TYPE_NONE, 32, 8, true),
                        SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeMvNs(arch.value, SpeKernelDTypeId("float"), EPILOGUE_TYPE_NONE, 16, 8, true),
                        SpeKernelArch::kRvv);
}
#endif

// The packed weight layout (nb=32, kb=8) only matches the ime2 artifacts; an
// arch without the matrix engine must fall back to the scalar reference
// implementation — never a row-major rvv kernel over packed weights.
TEST(SpineKernelArtifactsTest, PackedMvNeverSelectsRowMajorKernels) {
    const auto arch = RvvArch().value;
    ExpectExtensionArch(SelectSpeMvNs(arch, SpeKernelDTypeId("_spe_fp16_"), EPILOGUE_TYPE_NONE, 32, 8, false),
                        SpeKernelArch::kScalar);
    ExpectExtensionArch(SelectSpeMvNs(0, SpeKernelDTypeId("_spe_fp16_"), EPILOGUE_TYPE_MINMAXCLIP, 32, 8, false),
                        SpeKernelArch::kScalar);
}

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
TEST(SpineKernelArtifactsTest, SelectsIme2DirectFeaturePack) {
    const auto arch = Ime2Arch().value;
    ExpectExtensionArch(SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId("_spe_fp16_"), 16, 8), SpeKernelArch::kIme2);
    ExpectExtensionArch(SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId("int8_t"), 16, 16), SpeKernelArch::kIme2);
    EXPECT_THROW(SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId("float"), 16, 8), std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dDirectPackNs(arch, SpeKernelDTypeId("_spe_fp16_"), 8, 8), std::invalid_argument);
    ExpectExtensionArch(SelectSpeConv2dDirectPackNs(RvvArch().value, SpeKernelDTypeId("_spe_fp16_"), 16, 8),
                        SpeKernelArch::kScalar);
}
#endif

TEST(SpineKernelArtifactsTest, SelectsOnlyRankTwoRvvTileCopy) {
    const auto arch = RvvArch().value;
    ExpectExtensionArch(SelectSpeTileCpyNcNs(arch, SpeKernelDTypeId("float"), 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeTileCpyNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeTileCpyNcNs(arch, SpeKernelDTypeId("float"), 3), SpeKernelArch::kScalar);
}

TEST(SpineKernelArtifactsTest, SelectsOnlySupportedRvvIm2colGeometry) {
    const auto arch = RvvArch().value;
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("float"), 1, 1, 2, 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 3, 3, 2, 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("float"), 3, 3, 1, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 3, 3, 1, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("float"), 7, 7, 2, 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 7, 7, 2, 2), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("int8_t"), 3, 3, 1, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("float"), 7, 7, 1, 1), SpeKernelArch::kScalar);
    for (const auto [kh, kw, sh, sw] : {
             std::array{ 1, 7, 1, 1 },
             std::array{ 7, 1, 1, 1 },
             std::array{ 1, 3, 1, 1 },
             std::array{ 3, 1, 1, 1 },
             std::array{ 5, 5, 2, 2 },
             std::array{ 5, 5, 1, 1 }
    }) {
        ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("float"), kh, kw, sh, sw),
                            SpeKernelArch::kRvv);
        ExpectExtensionArch(SelectSpeIm2col2dNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), kh, kw, sh, sw),
                            SpeKernelArch::kRvv);
    }
}

// The runtime-geometry im2col rides rvv wherever the target carries it: its
// tiled body (patch extraction, K == S) measured 1.49-1.95x faster than the
// reference on K3 for K = 4/8/16/32, which is what pays for the ~10% the
// remaining geometries trail by (perf_test rows `scalar|rvv/spe_im2col_*`,
// doc/benchmark.md). This test is the tripwire for that trade-off -- changing
// the routing without re-measuring fails here. A target without rvv still
// resolves, to the scalar reference.
TEST(SpineKernelArtifactsTest, CommonIm2colResolvesToRvvWhereCarried) {
    const auto rvv = RvvArch().value;
    for (const auto dtype : { SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_"), SpeKernelDTypeId("int8_t") }) {
        ExpectExtensionArch(SelectSpeIm2col2dNcCommonNs(rvv, dtype), SpeKernelArch::kRvv);
    }
    const SpeKernelTarget scalar_only(0, 0);
    for (const auto dtype : { SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_"), SpeKernelDTypeId("int8_t") }) {
        ExpectExtensionArch(SelectSpeIm2col2dNcCommonNs(scalar_only, dtype), SpeKernelArch::kScalar);
    }
}

TEST(SpineKernelArtifactsTest, SelectsResize2dRvvAndScalarFallbacks) {
    const auto arch = RvvArch().value;
    // linear: float/fp16 on rvv (both coordinate modes), int8 falls back to
    // scalar (the i8->f32 conversion chain costs more than the blend).
    ExpectExtensionArch(SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId("float"), 32, 0), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId("float"), 32, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 32, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeResize2dLinearNcNs(arch, SpeKernelDTypeId("int8_t"), 32, 0), SpeKernelArch::kScalar);
    // nearest: all dtypes on rvv across every (coordinate, nearest) mode pair.
    ExpectExtensionArch(SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId("int8_t"), 32, 1, 1), SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId("_spe_fp16_"), 32, 0, 0),
                        SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId("float"), 32, 1, 0), SpeKernelArch::kRvv);
    // no-arch or a mismatched nb key falls back to scalar.
    ExpectExtensionArch(SelectSpeResize2dNearestNcNs(0, SpeKernelDTypeId("float"), 32, 0, 0), SpeKernelArch::kScalar);
    ExpectExtensionArch(SelectSpeResize2dNearestNcNs(arch, SpeKernelDTypeId("float"), 16, 0, 0),
                        SpeKernelArch::kScalar);
    ExpectExtensionArch(SelectSpeResize2dLinearNcNs(0, SpeKernelDTypeId("float"), 32, 0), SpeKernelArch::kScalar);
}

// Ordinary and fused-SE lowering both declare the public unary scope. Pin
// the selector's matching scalar/RVV route, including neighbouring ops,
// so an obsolete precise-extension expectation cannot drift from codegen.
TEST(SpineKernelArtifactsTest, SelectsPublicUnaryFamilyForSigmoidAndSwish) {
    using mlr_unary_op = mlir::speir::spekernel::spe_unary_op;
    const auto arch    = RvvArch().value;
    for (const auto dtype : { SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_") }) {
        for (const auto op : { static_cast<int>(mlr_unary_op::Sigmoid), static_cast<int>(mlr_unary_op::Swish) }) {
            const auto rvv = SelectSpeUnaryNs(arch, dtype, dtype, op);
            EXPECT_EQ(rvv.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(rvv.arch, SpeKernelArch::kRvv);
            const auto scalar = SelectSpeUnaryNs(0, dtype, dtype, op);
            EXPECT_EQ(scalar.scope, SpeKernelScope::kSpeKernel);
            EXPECT_EQ(scalar.arch, SpeKernelArch::kScalar);
        }
    }
    const auto third_party = [arch](int op) {
        return SelectSpeUnaryNs(arch, SpeKernelDTypeId("float"), SpeKernelDTypeId("float"), op).scope;
    };
    EXPECT_EQ(third_party(static_cast<int>(mlr_unary_op::Tanh)), SpeKernelScope::kSpeKernel);
    EXPECT_EQ(third_party(static_cast<int>(mlr_unary_op::Relu)), SpeKernelScope::kSpeKernel);
    EXPECT_EQ(third_party(static_cast<int>(mlr_unary_op::Clip)), SpeKernelScope::kSpeKernel);
    EXPECT_EQ(third_party(static_cast<int>(mlr_unary_op::HardSigmoid)), SpeKernelScope::kSpeKernel);
    EXPECT_EQ(third_party(static_cast<int>(mlr_unary_op::HardSwish)), SpeKernelScope::kSpeKernel);
}

TEST(SpineKernelArtifactsTest, SelectsAllNumericReductionsInBothDirections) {
    using mlir::speir::spekernel::spe_reduce_op;
    const auto arch = RvvArch().value;
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.sum"), static_cast<int>(spe_reduce_op::ReduceSum));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.mean"), static_cast<int>(spe_reduce_op::ReduceMean));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.max"), static_cast<int>(spe_reduce_op::ReduceMax));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.min"), static_cast<int>(spe_reduce_op::ReduceMin));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.reduce_l2"), static_cast<int>(spe_reduce_op::ReduceL2));
    EXPECT_EQ(SpeKernelReduceOpId("pd_op.l2"), static_cast<int>(spe_reduce_op::REDUCE_NONE));
    for (auto selector : { SelectSpeReduceNcExtNs, SelectSpeReduceCnExtNs }) {
        for (const auto op : { spe_reduce_op::ReduceMean, spe_reduce_op::ReduceSum, spe_reduce_op::ReduceMin,
                               spe_reduce_op::ReduceMax }) {
            const int op_id = static_cast<int>(op);
            for (auto name : { "float", "_spe_fp16_", "double", "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t",
                               "uint32_t", "int64_t", "uint64_t" }) {
                SCOPED_TRACE(name);
                const auto dtype = SpeKernelDTypeId(name);
                ExpectExtensionArch(selector(arch, dtype, dtype, op_id), SpeKernelArch::kRvv);
                ExpectExtensionArch(selector({ arch, 0 }, dtype, dtype, op_id), SpeKernelArch::kScalar);
                ExpectExtensionArch(selector(0, dtype, dtype, op_id), SpeKernelArch::kScalar);
            }
            EXPECT_THROW(selector(arch, SpeKernelDTypeId("bool"), SpeKernelDTypeId("bool"), op_id),
                         std::invalid_argument);
            EXPECT_THROW(selector(0, SpeKernelDTypeId("float"), SpeKernelDTypeId("double"), op_id),
                         std::invalid_argument);
        }
        const int l2 = static_cast<int>(spe_reduce_op::ReduceL2);
        for (auto name : { "float", "_spe_fp16_" }) {
            const int type = SpeKernelDTypeId(name);
            ExpectExtensionArch(selector(arch, type, type, l2), SpeKernelArch::kRvv);
            ExpectExtensionArch(selector(0, type, type, l2), SpeKernelArch::kScalar);
        }
        for (auto name : { "double", "int8_t", "int32_t", "bool" }) {
            const int type = SpeKernelDTypeId(name);
            EXPECT_THROW(selector(arch, type, type, l2), std::invalid_argument);
        }
        EXPECT_THROW(selector(0, SpeKernelDTypeId("float"), SpeKernelDTypeId("_spe_fp16_"), l2), std::invalid_argument);
        EXPECT_THROW(selector(0, SpeKernelDTypeId("float"), SpeKernelDTypeId("float"),
                              static_cast<int>(spe_reduce_op::REDUCE_NONE)),
                     std::invalid_argument);
    }
}

TEST(SpineKernelArtifactsTest, SelectsPublicPermuteForEightByteElements) {
    const auto arch = RvvArch().value;
    const auto rvv  = cinn::backends::SelectSpePermuteNs(arch, 8);
    EXPECT_EQ(rvv.scope, SpeKernelScope::kSpeKernel);
    EXPECT_EQ(rvv.arch, SpeKernelArch::kRvv);
    const auto scalar = cinn::backends::SelectSpePermuteNs(0, 8);
    EXPECT_EQ(scalar.scope, SpeKernelScope::kSpeKernel);
    EXPECT_EQ(scalar.arch, SpeKernelArch::kScalar);
    for (int bytes : { 1, 2, 4 }) {
        EXPECT_EQ(cinn::backends::SelectSpePermuteNs(arch, bytes).scope, SpeKernelScope::kSpeKernel);
        EXPECT_EQ(cinn::backends::SelectSpePermuteNs(0, bytes).scope, SpeKernelScope::kSpeKernel);
    }
}

TEST(SpineKernelArtifactsTest, AllInt8Im2colExportsSelectRvv) {
    const int geometries[][4] = {
        { 1, 1, 1, 1 },
        { 1, 1, 2, 2 },
        { 3, 3, 1, 1 },
        { 3, 3, 2, 2 },
        { 5, 5, 1, 1 },
        { 5, 5, 2, 2 },
        { 7, 7, 2, 2 },
        { 1, 3, 1, 1 },
        { 3, 1, 1, 1 },
        { 1, 7, 1, 1 },
        { 7, 1, 1, 1 },
    };
    for (const auto & g : geometries) {
        ExpectExtensionArch(SelectSpeIm2col2dNcNs(RvvArch().value, SpeKernelDTypeId("int8_t"), g[0], g[1], g[2], g[3]),
                            SpeKernelArch::kRvv);
        ExpectExtensionArch(SelectSpeIm2col2dNcNs(0, SpeKernelDTypeId("int8_t"), g[0], g[1], g[2], g[3]),
                            SpeKernelArch::kScalar);
    }
    ExpectExtensionArch(SelectSpeIm2col2dNcNs(RvvArch().value, SpeKernelDTypeId("int8_t"), 7, 7, 1, 1),
                        SpeKernelArch::kScalar);
}

TEST(SpineKernelArtifactsTest, QuantizedReductionsSelectRvvWithScalarFallback) {
    using namespace cinn::backends;
    using mlir::speir::spekernel::spe_reduce_op;
    const int i8   = SpeKernelDTypeId("int8_t");
    const int mean = static_cast<int>(spe_reduce_op::ReduceMean);
    const int sum  = static_cast<int>(spe_reduce_op::ReduceSum);
    for (auto selector : { SelectSpeReduceQuantizeCnNs, SelectSpeReduceQuantizeNcNs }) {
        for (auto name : { "int8_t", "float", "_spe_fp16_" }) {
            const auto dtype = SpeKernelDTypeId(name);
            ExpectExtensionArch(selector(RvvArch().value, i8, dtype, mean), SpeKernelArch::kRvv);
            ExpectExtensionArch(selector({ RvvArch().value, 0 }, i8, dtype, mean), SpeKernelArch::kScalar);
        }
        ExpectExtensionArch(selector(RvvArch().value, i8, i8, sum), SpeKernelArch::kRvv);
        ExpectExtensionArch(selector(0, i8, i8, sum), SpeKernelArch::kScalar);
        EXPECT_THROW(selector(0, i8, SpeKernelDTypeId("float"), sum), std::invalid_argument);
        EXPECT_THROW(selector(RvvArch().value, i8, i8, static_cast<int>(spe_reduce_op::ReduceMax)),
                     std::invalid_argument);
    }
}

TEST(SpineKernelArtifactsTest, QuantizedWindowAverageSelectsRvvWithScalarFallback) {
    using namespace cinn::backends;
    for (int nb : { 32, 128 }) {
        for (auto epi : { EPILOGUE_TYPE_NONE, EPILOGUE_TYPE_MINMAXCLIP }) {
            ExpectExtensionArch(SelectSpePool2dAvgQuantizeNcV2Ns(RvvArch().value, SpeKernelDTypeId("int8_t"), nb, 3, 3,
                                                                 1, 1, 2, 2, epi),
                                SpeKernelArch::kRvv);
            ExpectExtensionArch(
                SelectSpePool2dAvgQuantizeNcV2Ns(0, SpeKernelDTypeId("int8_t"), nb, 3, 3, 1, 1, 2, 2, epi),
                SpeKernelArch::kScalar);
        }
    }
}

TEST(SpineKernelArtifactsTest, DepthwiseChannelBlocksRespectTargetLmul2) {
    using cinn::backends::kSpeKernelRvv;
    using cinn::backends::SelectSpeConv2dDwNcV2Ns;
    const int shapes[][6] = {
        { 3, 3, 1, 1, 1, 1 },
        { 3, 3, 2, 2, 1, 1 },
        { 5, 5, 1, 1, 1, 1 },
        { 5, 5, 2, 2, 1, 1 },
        { 7, 7, 1, 1, 1, 1 },
        { 3, 3, 1, 1, 2, 2 }
    };

    struct DtypeCase {
        const char * spelling;
        int          k1_max;
        int          k3_max;
        uint64_t     epilogue;
    };

    const DtypeCase types[] = {
        { "float",      16, 64,  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP         },
        { "_spe_fp16_", 32, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP         },
        { "int8_t",     64, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT }
    };
    const auto k1         = RvvArch();
    auto       k3         = k1;
    k3.fields.vector_info = 128;
    for (const auto & type : types) {
        for (const auto & g : shapes) {
            for (int nb : { 16, 32, 64, 128 }) {
                SCOPED_TRACE(::testing::Message() << type.spelling << " nb=" << nb);
                const auto select = [&](SpeKernelTarget target) {
                    return SelectSpeConv2dDwNcV2Ns(target, SpeKernelDTypeId(type.spelling), nb, g[0], g[1], g[2], g[3],
                                                   g[4], g[5], type.epilogue);
                };
                ExpectExtensionArch(select(0), SpeKernelArch::kScalar);
                for (const auto & [arch, max_nb] : {
                         std::pair{ k1.value, type.k1_max },
                         std::pair{ k3.value, type.k3_max }
                }) {
                    if (nb <= max_nb) {
                        ExpectExtensionArch(select({ arch, kSpeKernelRvv }), SpeKernelArch::kRvv);
                        ExpectExtensionArch(select({ arch, 0 }), SpeKernelArch::kScalar);
                    } else {
                        EXPECT_THROW(select({ arch, kSpeKernelRvv }), std::invalid_argument);
                        EXPECT_THROW(select({ arch, 0 }), std::invalid_argument);
                    }
                }
            }
        }
    }

    const auto i8 = SpeKernelDTypeId("int8_t");
    EXPECT_THROW(
        SelectSpeConv2dDwNcV2Ns(k3.value, i8, 256, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
        std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dDwNcV2Ns(k3.value, i8, 24, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeConv2dDwNcV2Ns(k3.value, i8, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
}

TEST(SpineKernelArtifactsTest, DepthwiseCommonSupportsArbitraryDilationAndRespectsLmul2) {
    using cinn::backends::kSpeKernelRvv;
    using cinn::backends::SelectSpeConv2dDwNcCommonNs;
    using cinn::backends::SupportsSpeConv2dDwNcCommon;
    const auto k1         = RvvArch();
    auto       k3         = k1;
    k3.fields.vector_info = 128;

    const auto f16 = SpeKernelDTypeId("_spe_fp16_");
    const auto i8  = SpeKernelDTypeId("int8_t");
    EXPECT_TRUE(SupportsSpeConv2dDwNcCommon(f16, 128, 5, 5, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_TRUE(SupportsSpeConv2dDwNcCommon(i8, 128, 3, 3, 1, 1, 18, 18, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT));
    EXPECT_TRUE(SupportsSpeConv2dDwNcCommon(f16, 32, 3, 5, 1, 2, 3, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dDwNcCommon(f16, 32, 3, 3, 1, 1, 0, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));
    EXPECT_FALSE(SupportsSpeConv2dDwNcCommon(i8, 32, 3, 3, 1, 1, 6, 6, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP));

    ExpectExtensionArch(
        SelectSpeConv2dDwNcCommonNs({ k3.value, kSpeKernelRvv }, f16, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        SpeKernelArch::kRvv);
    ExpectExtensionArch(
        SelectSpeConv2dDwNcCommonNs({ k3.value, kSpeKernelRvv }, i8, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
        SpeKernelArch::kRvv);
    ExpectExtensionArch(SelectSpeConv2dDwNcCommonNs(0, i8, 128, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                        SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeConv2dDwNcCommonNs({ k1.value, kSpeKernelRvv }, f16, 64, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                 std::invalid_argument);
    EXPECT_THROW(
        SelectSpeConv2dDwNcCommonNs({ k3.value, kSpeKernelRvv }, i8, 24, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
        std::invalid_argument);
}

}  // namespace

TEST(SpineKernelArtifactsTest, QuantizedReductionChecksTypesBeforeIsaSelection) {
    using namespace cinn::backends;
    using mlir::speir::spekernel::spe_reduce_op;
    const int i8 = SpeKernelDTypeId("int8_t");
    for (auto selector : { SelectSpeReduceQuantizeCnNs, SelectSpeReduceQuantizeNcNs }) {
        for (const auto op : { spe_reduce_op::ReduceMean, spe_reduce_op::ReduceSum }) {
            const int op_id = static_cast<int>(op);
            for (auto arch : { uint64_t(0), RvvArch().value }) {
                EXPECT_THROW(selector(arch, SpeKernelDTypeId("float"), i8, op_id), std::invalid_argument);
                EXPECT_THROW(selector(arch, i8, SpeKernelDTypeId("uint8_t"), op_id), std::invalid_argument);
                EXPECT_THROW(selector(arch, i8, SpeKernelDTypeId("double"), op_id), std::invalid_argument);
            }
        }
    }
}

TEST(SpineKernelArtifactsTest, QuantizedUnaryUsesPublicArtifacts) {
    using namespace cinn::backends;
    const int i8 = SpeKernelDTypeId("int8_t");
    for (auto op : { mlir::speir::spekernel::spe_unary_op::Swish, mlir::speir::spekernel::spe_unary_op::HardSwish,
                     mlir::speir::spekernel::spe_unary_op::Sigmoid }) {
        for (uint64_t arch : { uint64_t(0), RvvArch().value }) {
            const auto selected = SelectSpeUnaryQuantizeNs(arch, i8, i8, static_cast<int>(op));
            EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernel);
        }
    }
}

TEST(SpineKernelArtifactsTest, ConvMmt4dWeightPackSelectsOnlyExportedCommonCoreTuples) {
    using namespace cinn::backends;
    for (uint64_t arch : { uint64_t(0), RvvArch().value }) {
        const auto reduction = SelectSpeConv2dMmt4dPackWeightNs(arch, SpeKernelDTypeId("float"), 1, 1, false);
        EXPECT_EQ(reduction.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(reduction.arch, SpeKernelArch::kScalar);
        EXPECT_THROW(SelectSpeConv2dMmt4dPackWeightNs(arch, SpeKernelDTypeId("float"), 1, 1, true),
                     std::invalid_argument);
        for (const char * type : { "float", "_spe_fp16_", "int8_t" }) {
            const int dtype = SpeKernelDTypeId(type);
            if (dtype != SpeKernelDTypeId("float")) {
                EXPECT_THROW(SelectSpeConv2dMmt4dPackWeightNs(arch, dtype, 1, 1, false), std::invalid_argument);
            }
            const bool perm_inner = dtype != SpeKernelDTypeId("int8_t");
            const auto selected   = SelectSpeConv2dMmt4dPackWeightNs(arch, dtype, 16, 8, perm_inner);
            EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
            EXPECT_EQ(selected.arch, SpeKernelArch::kScalar);
            EXPECT_THROW(SelectSpeConv2dMmt4dPackWeightNs(arch, dtype, 16, 8, !perm_inner), std::invalid_argument);
            EXPECT_THROW(SelectSpeConv2dMmt4dPackWeightNs(arch, dtype, 16, 16, perm_inner), std::invalid_argument);
        }
    }
}

TEST(SpineKernelArtifactsTest, DirectWeightPackSelectsOnlyExportedCommonCoreTuples) {
    using namespace cinn::backends;
    for (uint64_t arch : { uint64_t(0), RvvArch().value }) {
        const auto selected = SelectSpeConv2dDirectPackWeightNs(arch, SpeKernelDTypeId("int8_t"), 16, 8);
        EXPECT_EQ(selected.scope, SpeKernelScope::kSpeKernelExt);
        EXPECT_EQ(selected.arch, SpeKernelArch::kScalar);
        EXPECT_THROW(SelectSpeConv2dDirectPackWeightNs(arch, SpeKernelDTypeId("int8_t"), 16, 16),
                     std::invalid_argument);
        EXPECT_THROW(SelectSpeConv2dDirectPackWeightNs(arch, SpeKernelDTypeId("float"), 16, 8), std::invalid_argument);
    }
}

TEST(SpineKernelArtifactsTest, DirectQuantizedSelectionKeepsBlockGeometryAndOutputTogether) {
    using namespace cinn::backends;
    const auto            i8 = SpeKernelDTypeId("int8_t"), f32 = SpeKernelDTypeId("float");
    const SpeKernelTarget scalar{ 0, 0 };
    EXPECT_EQ(SelectSpeDirectConv2dQuantizeNs(scalar, i8, f32, 8, 16, 8, 3, 3, 2, 2,
                                              EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT)
                  .arch,
              SpeKernelArch::kScalar);
    EXPECT_THROW(SelectSpeDirectConv2dQuantizeNs(scalar, i8, f32, 16, 32, 16, 3, 3, 1, 1,
                                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT),
                 std::invalid_argument);
    EXPECT_THROW(SelectSpeDirectConv2dQuantizeNs(scalar, i8, i8, 16, 32, 16, 5, 5, 1, 1,
                                                 EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                 std::invalid_argument);
    EXPECT_EQ(SelectSpeConv2dDirectPackNs(scalar, i8, 8, 8).arch, SpeKernelArch::kScalar);
}
