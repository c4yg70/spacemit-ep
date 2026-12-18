// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/common/target.h"
#include "paddle/cinn/hlir/framework/target_capabilities.h"
#include "paddle/cinn/hlir/framework/tile_compiler.h"

#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/op_dialect.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/spine_op.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builder.h"
#include "paddle/pir/include/core/program.h"
#include "spe_kernel_ext.h"

#include <gtest/gtest.h>

namespace cinn::common {
namespace {
#if defined(__x86_64__)
struct BackendCase {
    const char * name;
    Target (*make_named_target)();
    SpineCoreArchID arch;
    int64_t         vlen_bits;
    bool            ime2;
    int64_t         tcm_bytes;
    int64_t         l1d_bytes;
    int64_t         cluster_l2_bytes;
    bool            has_hw_tcm;
    double          ddr_bw;
    double          tcm_bw;
    double          l2_bw;
    double          cluster_l2_bw;
    double          fp32_flops;
    double          int8_flops;
    double          fp16_flops;
};

class TileCompilerNamedTarget : public ::testing::TestWithParam<BackendCase> {};

// Named backends initialize their own worker/TCM resources. Run this metadata
// matrix on the host, not by initializing foreign SoC backends on a real board.
TEST_P(TileCompilerNamedTarget, PreservesNamedBackendAndArchitectureCapabilities) {
    const auto test   = GetParam();
    const auto named  = test.make_named_target();
    const auto handle = spert::backend(test.name);
    ASSERT_TRUE(handle.valid());
    EXPECT_EQ(named.backend_handle().raw(), handle.raw());
    const auto selected = MakeSpacemiTTarget(handle, Target::OS::Windows);
    EXPECT_EQ(selected.backend_handle().raw(), handle.raw());
    EXPECT_EQ(named.os, Target::OS::Linux);
    EXPECT_EQ(selected.os, Target::OS::Windows);
    for (const auto & target : { named, selected }) {
        EXPECT_EQ(target.bits, Target::Bit::k64);
        const auto caps = hlir::framework::MakeTargetCapabilities(target);
        EXPECT_EQ(caps.arch_info.fields.core_arch_id, test.arch);
        EXPECT_TRUE(caps.HasRvv());
        EXPECT_TRUE(caps.HasIme1());
        EXPECT_EQ(caps.HasIme2(), test.ime2);
        EXPECT_EQ(caps.VlenBits(), test.vlen_bits);
        EXPECT_EQ(caps.PerCoreTcmBytes(), test.tcm_bytes);
        EXPECT_EQ(caps.hardware_profile.l1d_bytes, test.l1d_bytes);
        EXPECT_EQ(caps.hardware_profile.cluster_l2_bytes, test.cluster_l2_bytes);
        EXPECT_EQ(caps.hardware_profile.has_hardware_tcm, test.has_hw_tcm);
        EXPECT_DOUBLE_EQ(caps.ddr_bandwidth_bytes_per_sec, test.ddr_bw);
        EXPECT_DOUBLE_EQ(caps.tcm_bandwidth_bytes_per_sec, test.tcm_bw);
        EXPECT_DOUBLE_EQ(caps.hardware_profile.l2_bandwidth_bytes_per_sec, test.l2_bw);
        EXPECT_DOUBLE_EQ(caps.hardware_profile.cluster_l2_bandwidth_bytes_per_sec, test.cluster_l2_bw);
        EXPECT_DOUBLE_EQ(caps.per_core_flops_per_sec, test.fp32_flops);
        EXPECT_DOUBLE_EQ(caps.per_core_int8_matrix_flops_per_sec, test.int8_flops);
        EXPECT_DOUBLE_EQ(caps.per_core_fp16_matrix_flops_per_sec, test.fp16_flops);

        // Verify ComputeFlopsPerSecond across INT8/FP16/FP32 MatMul and ConvTranspose.
        paddle::dialect::RegisterOperatorDialect();
        ::pir::IrContext * ctx = ::pir::IrContext::Instance();
        ::pir::Program     program(ctx);
        auto &             block   = program.module_op().block();
        auto               f32     = ::pir::Float32Type::get(ctx);
        auto               f16     = ::pir::Float16Type::get(ctx);
        auto               i8      = ::pir::Int8Type::get(ctx);
        auto               a_f32   = block.AddArg(::pir::MakeTensorType(ctx, f32, { 16, 32 }));
        auto               a_f16   = block.AddArg(::pir::MakeTensorType(ctx, f16, { 16, 32 }));
        auto               a_i8    = block.AddArg(::pir::MakeTensorType(ctx, i8, { 16, 32 }));
        auto               make_op = [&](const std::string & name, ::pir::Value in, ::pir::Type out_dtype,
                           ::pir::AttributeMap attrs = {}) {
            auto * op = ::pir::Operation::Create({ in }, attrs, { ::pir::MakeTensorType(ctx, out_dtype, { 16, 32 }) },
                                                               ctx->GetRegisteredOpInfo(name));
            block.push_back(op);
            return op;
        };
        auto * mm_f32 = make_op("pd_op.matmul_mmt4d_constant", a_f32, f32);
        auto * mm_f16 = make_op("pd_op.matmul_mmt4d_constant", a_f16, f16);
        auto * mm_i8  = make_op("pd_op.matmul_mmt4d_constant", a_i8, i8);
        EXPECT_DOUBLE_EQ(caps.ComputeFlopsPerSecond(*mm_f32), test.fp32_flops);
        EXPECT_DOUBLE_EQ(caps.ComputeFlopsPerSecond(*mm_f16), test.fp16_flops);
        EXPECT_DOUBLE_EQ(caps.ComputeFlopsPerSecond(*mm_i8), test.int8_flops);

        auto sim_caps                = caps;
        sim_caps.kernel_capabilities = test.ime2 ? (backends::kSpeKernelIme2 | backends::kSpeKernelRvv) :
                                                   (backends::kSpeKernelIme1 | backends::kSpeKernelRvv);
        const auto ct_f16_cfg        = hlir::framework::DecideConvTransposeMmt4d(sim_caps, f16);
        auto *     ct_f16            = make_op("pd_op.conv2d_transpose_mmt4d", a_f16, f16,
                                               {
                                    { "matrix_kernel", ::pir::StrAttribute::get(ctx,   ct_f16_cfg.matrix_kernel) },
                                    { "mb",            ::pir::Int64Attribute::get(ctx, ct_f16_cfg.tile.mb)       },
                                    { "nb",            ::pir::Int64Attribute::get(ctx, ct_f16_cfg.tile.nb)       },
                                    { "kb",            ::pir::Int64Attribute::get(ctx, ct_f16_cfg.tile.kb)       }
        });
        EXPECT_DOUBLE_EQ(sim_caps.ComputeFlopsPerSecond(*ct_f16), test.fp16_flops);
    }
}

INSTANTIATE_TEST_SUITE_P(
    BackendProfiles,
    TileCompilerNamedTarget,
    ::testing::Values(BackendCase{ "spacemit-k1", []() -> Target { return SpacemiTK1Target{}; },
                                   SpineCoreArchID::CoreArchA60, 256, false, 128 * 1024, 32 * 1024, 512 * 1024, true,
                                   6.0e9, 25.0e9, 8.0e9, 20.0e9, 6.0e9, 80.0e9, 12.0e9 },
                      BackendCase{ "spacemit-k3", []() -> Target { return SpacemiTK3Target{}; },
                                   SpineCoreArchID::CoreArchA100, 1024, true, 384 * 1024, 64 * 1024, 1024 * 1024, true,
                                   30.0e9, 100.0e9, 45.0e9, 100.0e9, 20.0e9, 600.0e9, 400.0e9 },
                      BackendCase{ "spacemit-k3-x100", []() -> Target { return SpacemiTK3X100Target{}; },
                                   SpineCoreArchID::CoreArchX100, 256, false, 384 * 1024, 64 * 1024, 4096 * 1024, false,
                                   20.0e9, 40.0e9, 15.0e9, 35.0e9, 10.0e9, 120.0e9, 20.0e9 }),
    [](const ::testing::TestParamInfo<BackendCase> & info) {
        return info.param.arch == SpineCoreArchID::CoreArchA60  ? "K1" :
               info.param.arch == SpineCoreArchID::CoreArchX100 ? "K3X100" :
                                                                  "K3";
    });
#endif

TEST(TileCompilerTarget, KeepsTheSuppliedRuntimeInstanceIncludingGenericSimulation) {
    // Separate host processes can select each simulated SoC through the
    // existing SPERT_BACKEND switch. The selector must retain that generic
    // instance instead of initializing a named real-board backend from its ID.
    const auto handle = spert::default_backend();
    ASSERT_TRUE(handle.valid());
    const auto target = MakeSpacemiTTarget(handle);
    EXPECT_EQ(target.backend_handle().raw(), handle.raw());
    EXPECT_EQ(MakeSpacemiTTarget().backend_handle().raw(), handle.raw());
    EXPECT_EQ(hlir::framework::TileCompilerOption{}.target.backend_handle().raw(), handle.raw());
    const auto info = spert::backend_info(handle);
    const auto caps = hlir::framework::MakeTargetCapabilities(target);
    EXPECT_EQ(static_cast<int64_t>(caps.arch_info.fields.core_arch_id), info.core_arch_id);
    EXPECT_EQ(caps.VlenBytes(), info.vlen);
    EXPECT_EQ(caps.PerCoreTcmBytes(), info.shared_mem_size);
}

TEST(TileCompilerTarget, MatrixAndDirectRequireMatchingPackingAndEpilogues) {
    using namespace backends;
    hlir::framework::TargetCapabilities caps;
    caps.arch_info.fields.core_ext_info.fields.ime = 2;
    caps.arch_info.fields.vector_info              = 128;
    caps.kernel_capabilities                       = kSpeKernelIme2;
    const int  i8 = SpeKernelDTypeId("int8_t"), f16 = SpeKernelDTypeId("_spe_fp16_");
    const auto requant = EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    const auto hp      = EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT;
    // A valid weight block does not imply that the requested M and epilogue agree.
    EXPECT_TRUE(SupportsSpeConv2dMmt4dPackWeight(i8, 32, 16, false, true));
    EXPECT_FALSE(SupportsSpeConv2dMmt4dPackWeight(i8, 32, 16, true, true));
    EXPECT_TRUE(SupportsSpeMmt4d(caps.KernelTarget(), i8, i8, 32, 32, 16, false, hp));
    EXPECT_FALSE(SupportsSpeMmt4d(caps.KernelTarget(), i8, i8, 16, 32, 16, false, hp));
    EXPECT_FALSE(SupportsSpeMmt4d(caps.KernelTarget(), i8, i8, 32, 32, 16, false, requant));
    EXPECT_EQ(SelectSpeMmt4dQuantizeNs(caps.KernelTarget(), i8, i8, i8, 32, 32, 16, hp).arch, SpeKernelArch::kIme2);
    EXPECT_TRUE(SupportsSpeConv2dDirectPackWeight(i8, 32, 16));
    EXPECT_FALSE(SupportsSpeConv2dDirectPackWeight(i8, 16, 16));
    EXPECT_FALSE(SupportsSpeConv2dDirectPack(f16, 8, 8));
    EXPECT_TRUE(SupportsSpeDirectConv2d(caps.KernelTarget(), i8, i8, 16, 32, 16, 5, 5, 1, 1, requant));

    // Keep the same hardware profile while removing IME2 from the device kit.
    // 5x5 Direct has no scalar export. 3x3 and the ordinary matrix still do.
    caps.kernel_capabilities = 0;
    EXPECT_FALSE(SupportsSpeDirectConv2d(caps.KernelTarget(), i8, i8, 16, 32, 16, 5, 5, 1, 1, requant));
    EXPECT_TRUE(SupportsSpeDirectConv2d(caps.KernelTarget(), i8, i8, 16, 32, 16, 3, 3, 1, 1, requant));
    EXPECT_TRUE(SupportsSpeMmt4d(caps.KernelTarget(), i8, i8, 16, 32, 16, false, requant));
    EXPECT_TRUE(SupportsSpePack(caps.KernelTarget(), 1, 16, 16, false, false));
    EXPECT_FALSE(SupportsSpePack(caps.KernelTarget(), 1, 16, 8, true, false));
    EXPECT_FALSE(SupportsSpeMmt4d(caps.KernelTarget(), f16, f16, 8, 16, 8, true, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP));
}

TEST(TileCompilerTarget, DirectAndDepthwiseCheckTheirOwnPackingContracts) {
    using namespace backends;
    EXPECT_TRUE(SupportsSpeConv1dDirectPack(8, 8, 1));
    EXPECT_FALSE(SupportsSpeConv1dDirectPack(8, 8, 3));
    EXPECT_TRUE(SupportsSpeConv1dDirectPack(16, 16, 3));
    EXPECT_TRUE(SupportsSpeDirectConv1dDequant(16, 32, 16, 7, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT));
    EXPECT_FALSE(SupportsSpeDirectConv1dDequant(16, 32, 16, 5, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT));
    EXPECT_TRUE(SupportsSpeConv2dDwPackWeight(SpeKernelDTypeId("int8_t")));
    EXPECT_FALSE(SupportsSpeConv2dDwPackWeight(SpeKernelDTypeId("uint8_t")));
    EXPECT_THROW(SelectSpeConv2dDwPackWeightNs(0, SpeKernelDTypeId("uint8_t")), std::invalid_argument);
}

TEST(TileCompilerTarget, PoolUsesExportedBlocksAndRejectsMissingScalarTemplates) {
    using namespace backends;
    paddle::dialect::RegisterOperatorDialect();
    auto *         ctx = ::pir::IrContext::Instance();
    ::pir::Program program(ctx);
    ::pir::Builder builder(ctx);
    builder.SetInsertionPointToBlockEnd(program.block());
    const std::vector<int64_t> input_shape{ 1, 7, 7, 13 }, output_shape{ 1, 3, 3, 13 };
    const std::vector<int64_t> kernel{ 3, 3 }, strides{ 2, 2 }, pad{ 0, 0 }, dilation{ 1, 1 };
    const auto input = program.block()->AddArg(::pir::MakeTensorType(ctx, ::pir::Float16Type::get(ctx), input_shape));
    const auto pool  = builder.Build<paddle::dialect::Pool2DAvgOp>(input, ::pir::Value{}, output_shape, 8, 16, kernel,
                                                                   strides, pad, "NHWC", dilation, 0, 0);
    hlir::framework::TargetCapabilities caps;
    caps.arch_info.fields.core_ext_info.fields.rvv = 1;
    caps.arch_info.fields.vector_info              = 32;
    caps.kernel_capabilities                       = kSpeKernelRvv;
    // On VLEN256 the one-vector block is 16. The FP16 stride-two scalar
    // instance has NB64. MaxPool with the same shape has NB32.
    EXPECT_EQ(hlir::framework::DecideInnerTilePool2d(caps, pool.operation(), true, kernel, strides, dilation).nb, 64);
    EXPECT_EQ(hlir::framework::DecideInnerTilePool2d(caps, pool.operation(), false, kernel, strides, dilation).nb, 32);
    auto         encoded = hlir::spe::MakeSpeCall("spe_pool2d_avg_nc", std::vector<ir::Expr>(12, ir::Expr(0)),
                                                  {
    },
                                                  { { "spe.name_space", "spekernel_ext" },
                                                    { "spe.dtype", "_spe_fp16_" },
                                                    { "spe.nb", 64 },
                                                    { "spe.kh", 3 },
                                                    { "spe.kw", 3 },
                                                    { "spe.sh", 2 },
                                                    { "spe.sw", 2 },
                                                    { "spe.epilogue_type", static_cast<int>(EPILOGUE_TYPE_NONE) } });
    auto *       call    = encoded.As<ir::Call>();
    const auto * abi     = GetKernelAbi("spekernel_ext", call->name);
    ASSERT_NE(abi, nullptr);
    EXPECT_EQ(abi->selector(caps.KernelTarget(), call).arch, SpeKernelArch::kScalar);
    call->attrs["spe.nb"] = 16;
    EXPECT_ANY_THROW(abi->selector(caps.KernelTarget(), call));
    call->attrs["spe.nb"] = 32;
    call->attrs["spe.sh"] = call->attrs["spe.sw"] = 1;
    EXPECT_EQ(abi->selector(caps.KernelTarget(), call).arch, SpeKernelArch::kRvv);
    EXPECT_FALSE(
        SupportsSpePool2dNcV2(false, SpeKernelDTypeId("int8_t"), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP));
}

TEST(TileCompilerTarget, SEKeepsOneCompatibleLayoutForBothMatrixVectorCalls) {
    using namespace backends;
    auto *                              ctx = ::pir::IrContext::Instance();
    hlir::framework::TargetCapabilities caps;
    caps.arch_info.fields.core_ext_info.fields.ime = 2;
    caps.arch_info.fields.vector_info              = 128;
    caps.kernel_capabilities                       = 0;
    const auto tile = hlir::framework::DecideSEWeightTile(caps, ::pir::Int8Type::get(ctx), "relu", "sigmoid");
    EXPECT_EQ(tile.nb, 32);
    EXPECT_EQ(tile.kb, 8);
    EXPECT_FALSE(tile.perm_inner);
    const int f16 = SpeKernelDTypeId("_spe_fp16_");
    EXPECT_TRUE(SupportsSpeMv(f16, EPILOGUE_TYPE_NONE, tile.nb, tile.kb, tile.perm_inner));
    EXPECT_EQ(SelectSpeMvNs(caps.KernelTarget(), f16, EPILOGUE_TYPE_NONE, tile.nb, tile.kb, tile.perm_inner).arch,
              SpeKernelArch::kScalar);
    EXPECT_FALSE(SupportsSpeMv(f16, EPILOGUE_TYPE_NONE, 16, 8, false));
    EXPECT_FALSE(SupportsSpeMv(f16, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP, 32, 8, true));
    EXPECT_ANY_THROW(hlir::framework::DecideSEWeightTile(caps, ::pir::Float32Type::get(ctx), "unknown", "sigmoid"));
}

TEST(TileCompilerTarget, DecideMvWeightTileMatchesTargetAndDType) {
    auto *                              ctx = ::pir::IrContext::Instance();
    hlir::framework::TargetCapabilities k3_caps;
    k3_caps.arch_info.fields.core_ext_info.fields.ime = 2;
    k3_caps.arch_info.fields.vector_info              = 128;  // 1024-bit VLEN
    const auto k3_f16 = hlir::framework::DecideMvWeightTile(k3_caps, ::pir::Float16Type::get(ctx));
    EXPECT_EQ(k3_f16.nb, 32);
    EXPECT_EQ(k3_f16.kb, 8);
    EXPECT_FALSE(k3_f16.perm_inner);
    const auto k3_f32 = hlir::framework::DecideMvWeightTile(k3_caps, ::pir::Float32Type::get(ctx));
    EXPECT_EQ(k3_f32.nb, 16);
    EXPECT_EQ(k3_f32.kb, 8);
    EXPECT_TRUE(k3_f32.perm_inner);

    hlir::framework::TargetCapabilities k1_caps;
    k1_caps.arch_info.fields.core_ext_info.fields.rvv = 1;
    k1_caps.arch_info.fields.core_ext_info.fields.ime = 1;
    k1_caps.arch_info.fields.vector_info              = 32;  // 256-bit VLEN
    const auto k1_f16 = hlir::framework::DecideMvWeightTile(k1_caps, ::pir::Float16Type::get(ctx));
    EXPECT_EQ(k1_f16.nb, 32);
    EXPECT_EQ(k1_f16.kb, 8);
    EXPECT_TRUE(k1_f16.perm_inner);
    const auto k1_f32 = hlir::framework::DecideMvWeightTile(k1_caps, ::pir::Float32Type::get(ctx));
    EXPECT_EQ(k1_f32.nb, 16);
    EXPECT_EQ(k1_f32.kb, 8);
    EXPECT_TRUE(k1_f32.perm_inner);

    // Unsupported dtype returns 1x1 unpacked sentinel.
    const auto i8_tile = hlir::framework::DecideMvWeightTile(k3_caps, ::pir::Int8Type::get(ctx));
    EXPECT_EQ(i8_tile.nb, 1);
    EXPECT_EQ(i8_tile.kb, 1);
    EXPECT_FALSE(i8_tile.perm_inner);
}

TEST(TileCompilerTarget, RejectsMissingBackendInsteadOfAssumingK3) {
    EXPECT_ANY_THROW(MakeSpacemiTTarget(spert::BackendHandle{}));
}
}  // namespace
}  // namespace cinn::common
