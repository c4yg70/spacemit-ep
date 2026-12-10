// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/cinn/hlir/framework/target_capabilities.h"

#include <algorithm>
#include <limits>

#include "paddle/common/enforce.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/operation.h"
#include "spert.hpp"
#include "spe_kernel_ext.h"
#include "spe_kernel_artifacts.h"

namespace cinn::hlir::framework {
namespace {
constexpr int64_t kHpMaxInputChannels = 256;
}  // namespace

double TargetCapabilities::ComputeFlopsPerSecond(const ::pir::Operation & op) const {
    if (op.name() == "pd_op.conv2d_transpose_mmt4d") {
        const auto family = op.attribute<::pir::StrAttribute>("matrix_kernel");
        if (family && family.AsString() == "spe_mmt4d_quantize") {
            const auto mb = op.attribute<::pir::Int64Attribute>("mb").data();
            const auto nb = op.attribute<::pir::Int64Attribute>("nb").data();
            const auto kb = op.attribute<::pir::Int64Attribute>("kb").data();
            const auto ns = backends::SelectSpeMmt4dQuantizeNs(
                KernelTarget(), backends::SpeKernelDTypeId("int8_t"), backends::SpeKernelDTypeId("int8_t"),
                backends::SpeKernelDTypeId("int32_t"), mb, nb, kb, EPILOGUE_TYPE_NONE);
            return ns.arch == backends::SpeKernelArch::kIme2 ? per_core_int8_matrix_flops_per_sec : per_core_flops_per_sec;
        }
        const int dtype = backends::SpeKernelDTypeId("_spe_fp16_");
        const bool ime2 = family && family.AsString() == "spe_mmt4d" &&
            backends::SelectSpeMmt4dNs(KernelTarget(), dtype, dtype, dtype, 16, 32, 8, EPILOGUE_TYPE_NONE).arch ==
                backends::SpeKernelArch::kIme2;
        return ime2 ? per_core_fp16_matrix_flops_per_sec : per_core_flops_per_sec;
    }
    const bool matrix = op.name() == "pd_op.conv2d_direct" || op.name() == "pd_op.conv2d_im2col_mmt4d" ||
                        op.name() == "pd_op.matmul_mmt4d_constant";
    const auto type = op.num_operands() && op.operand_source(0) ?
                          op.operand_source(0).type().dyn_cast<::pir::DenseTensorType>() :
                          ::pir::DenseTensorType{};
    if (HasIme2() && matrix && type) {
        if (type.dtype().isa<::pir::Int8Type>()) return per_core_int8_matrix_flops_per_sec;
        if (type.dtype().isa<::pir::Float16Type>()) return per_core_fp16_matrix_flops_per_sec;
    }
    return per_core_flops_per_sec;
}

ConvTransposeMmt4dConfig DecideConvTransposeMmt4d(const TargetCapabilities & caps, ::pir::Type dtype) {
    using backends::SpeKernelArch;
    using backends::SpeKernelDType;
    const auto target = caps.KernelTarget();

    if (dtype.isa<::pir::Int8Type>()) {
        // Each tap produces INT32. Requantization follows overlap accumulation.
        const int in = static_cast<int>(SpeKernelDType::kInt8);
        const int out = static_cast<int>(SpeKernelDType::kInt32);
        const InnerTile ime1_tile{ 8, 16, 8, false };
        const auto matrix = backends::SelectSpeMmt4dQuantizeNs(
            target, in, in, out, ime1_tile.mb, ime1_tile.nb, ime1_tile.kb, EPILOGUE_TYPE_NONE);
        const auto tile = matrix.arch == SpeKernelArch::kIme1 ? ime1_tile : InnerTile{ 16, 32, 16, false };
        return { tile, "spe_mmt4d_quantize", true };
    }

    const bool half = dtype.isa<::pir::Float16Type>();
    PADDLE_ENFORCE_EQ(half || dtype.isa<::pir::Float32Type>(), true,
        ::common::errors::InvalidArgument("ConvTranspose requires f16/f32/i8"));
    // Both floating dtypes have an RVV transb kernel at VLEN256.
    const int floating_dtype = static_cast<int>(half ? SpeKernelDType::kFloat16 : SpeKernelDType::kFloat32);
    const InnerTile rvv_tile{ 8, 16, 8, true };
    const auto matrix = backends::SelectSpeMmt4dTransbNs(
        target, floating_dtype, floating_dtype, floating_dtype, rvv_tile.mb, rvv_tile.nb, rvv_tile.kb,
        EPILOGUE_TYPE_NONE);
    if (matrix.arch == SpeKernelArch::kRvv) {
        return { rvv_tile, "spe_mmt4d_transb", false };
    }
    if (half) {
        // The wide FP16 layout serves both the IME2 kernel and its scalar fallback.
        return { { 16, 32, 8, false }, "spe_mmt4d", true };
    }
    return { { 8, 32, 8, true }, "spe_mmt4d_transb", false };
}

int64_t DecideSoftmaxColumnTile(const TargetCapabilities & caps, int64_t reduction_extent, int64_t columns) {
    PADDLE_ENFORCE_EQ(reduction_extent > 0 && columns > 0, true,
                      ::common::errors::InvalidArgument("softmax requires positive static extents"));
    const int64_t float_capacity = caps.PerCoreTcmBytes() / sizeof(float);
    const int64_t column_elements = mlir::speir::spekernel_ext::SoftmaxWorkspaceElements(false, 1, reduction_extent);
    PADDLE_ENFORCE_LE(column_elements, float_capacity,
                      ::common::errors::ResourceExhausted("one softmax column exceeds TCM capacity"));
    return std::min(columns, float_capacity / column_elements);
}

std::optional<InnerTile> DecideConvInplaceAddTile(const TargetCapabilities & caps,
                                                  int64_t                    input_channels,
                                                  bool                       hp_scale_safe,
                                                  bool                       disable_float16_epilogue) {
    const bool hp = !disable_float16_epilogue && input_channels > 0 && input_channels <= kHpMaxInputChannels &&
                    hp_scale_safe;
    if (caps.HasIme2() && caps.VlenBits() == 1024) {
        InnerTile tile;
        tile.mb          = hp ? 32 : 16;
        tile.nb          = 32;
        tile.kb          = 16;
        tile.hp_epilogue = hp;
        return tile;
    }
    if (caps.HasIme1() && caps.VlenBits() == 256) {
        InnerTile tile;
        tile.mb          = 8;
        tile.nb          = 16;
        tile.kb          = 8;
        tile.hp_epilogue = hp;
        return tile;
    }
    return {};
}

InnerTile DecideInnerTileMMT4D(const TargetCapabilities & caps, pir::Operation * op, Mmt4dAlgorithm algorithm,
                                bool int8_hp_scale_safe, bool disable_float16_epilogue) {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("DecideInnerTileMMT4D requires an operation"));
    PADDLE_ENFORCE_GE(op->num_operands(), 2U,
                      ::common::errors::InvalidArgument("mmt4d op requires at least input and filter operands"));

    // The mmt4d kernel is typed by A == B, so the input and filter share one
    // dtype; output storage also selects the available DEQUANT contract.
    // `filter` is not read separately because mixed A/B dtypes are unsupported.
    const ::pir::Value input        = op->operand_source(0);
    const auto         input_tensor = input.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_tensor), true,
                      ::common::errors::InvalidArgument("mmt4d input must be a dense tensor"));
    const ::pir::Type dtype     = input_tensor.dtype();
    const auto output_tensor = op->num_results() == 1 ? op->result(0).type().dyn_cast<::pir::DenseTensorType>() :
                                                     ::pir::DenseTensorType{};
    const bool real_output_int8 = dtype.isa<::pir::Int8Type>() && output_tensor &&
        (output_tensor.dtype().isa<::pir::Float32Type>() || output_tensor.dtype().isa<::pir::Float16Type>());
    const int64_t     vlen_bits = caps.VlenBits();
    const bool expanded = algorithm == Mmt4dAlgorithm::kExpandedConv;
    PADDLE_ENFORCE_EQ(!expanded || (op->name() == "pd_op.conv2d" && dtype.isa<::pir::Int8Type>()), true,
                      ::common::errors::InvalidArgument("expanded mmt4d requires an int8 convolution"));

    InnerTile tile;
    if ((op->name() == "pd_op.conv1d" || op->name() == "pd_op.conv2d" || op->name() == "pd_op.conv3d") && caps.HasIme2() && vlen_bits == 1024 &&
        (dtype.isa<::pir::Int8Type>() || dtype.isa<::pir::Float16Type>())) {
        const auto format = op->attribute<::pir::StrAttribute>("data_format");
        const bool last = !format || format.AsString() == "NWC" || format.AsString() == "NHWC" || format.AsString() == "NDHWC";
        const auto channel_axis = last ? input_tensor.dims().size() - 1 : 1;
        PADDLE_ENFORCE_GT(input_tensor.dims().size(), channel_axis,
                          ::common::errors::InvalidArgument("conv input must contain its channel axis"));
        // Use the original total IC, not the per-group or expanded reduction.
        int64_t channels = input_tensor.dims()[channel_axis];
        if (channels < 0) {
            const auto weight = op->operand_source(1).type().dyn_cast<::pir::DenseTensorType>();
            const auto group_attr = op->attribute<::pir::Int64Attribute>("group");
            const int64_t group = group_attr ? group_attr.data() : 1;
            if (weight && weight.dims().size() >= 3 && weight.dims()[1] > 0 && group > 0 &&
                weight.dims()[1] <= std::numeric_limits<int64_t>::max() / group) {
                channels = weight.dims()[1] * group;
            }
        }
        tile.hp_epilogue = channels > 0 && channels <= kHpMaxInputChannels &&
                           (!dtype.isa<::pir::Int8Type>() || int8_hp_scale_safe);
    } else if (op->name() == "pd_op.matmul" && caps.HasIme2() && vlen_bits == 1024 &&
               dtype.isa<::pir::Int8Type>()) {
        // The proof includes constant RHS and requant output eligibility.
        // MatMul uses logical K in the scale proof, not Conv's IC threshold.
        tile.hp_epilogue = int8_hp_scale_safe;
    }
    // Precision policy participates in blocking selection; changing only the
    // epilogue after packing would violate the selected kernel ABI.
    if (disable_float16_epilogue || real_output_int8) tile.hp_epilogue = false;
    if (dtype.isa<::pir::Int8Type>()) {
        // Match the legacy MMT4D dispatch for ordinary and expanded Conv.
        // Output dtype cannot silently switch a narrow target to a wide tile.
        if (caps.HasIme2() && vlen_bits == 1024) {
            // The exported INT8 HP instance uses m32n32k16.
            tile.mb = tile.hp_epilogue ? 32 : 16;
            tile.nb = 32;
            tile.kb = 16;
        } else if (caps.HasIme1() && vlen_bits == 256) {
            tile.mb = 8;
            tile.nb = 16;
            tile.kb = 8;

        } else {
            PADDLE_THROW(
                ::common::errors::InvalidArgument("s8 mmt4d is unsupported on this target (vlen {} bits)", vlen_bits));
        }
    } else if (dtype.isa<::pir::Float16Type>()) {
        // fp16 x fp16 — IME on the wide vector, RVV on the narrow one.
        if (caps.HasIme2() && vlen_bits == 1024) {
            tile.mb = 16;
            tile.nb = 32;
            tile.kb = 8;
        } else if (caps.HasRvv() && vlen_bits == 256) {
            tile.mb         = 8;
            tile.nb         = 16;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("fp16 mmt4d is unsupported on this target (vlen {} bits)",
                                                           vlen_bits));
        }
    } else if (dtype.isa<::pir::Float32Type>()) {
        // fp32 x fp32 — RVV only.
        if (caps.HasRvv() && vlen_bits == 1024) {
            tile.mb         = 8;
            tile.nb         = 32;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else if (caps.HasRvv() && vlen_bits == 256) {
            tile.mb         = 8;
            tile.nb         = 16;
            tile.kb         = 8;
            tile.perm_inner = true;
        } else {
            PADDLE_THROW(::common::errors::InvalidArgument("fp32 mmt4d is unsupported on this target (vlen {} bits)",
                                                           vlen_bits));
        }
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unsupported mmt4d input dtype"));
    }
    return tile;
}

std::optional<DirectConvCapability> QueryDirectConvCapability(const TargetCapabilities & caps,
                                                              ::pir::Type dtype,
                                                              ::pir::Type output_dtype,
                                                              const std::vector<int64_t> & kernel_size,
                                                              const std::vector<int64_t> & strides,
                                                              const std::vector<int64_t> & dilations,
                                                              int64_t group,
                                                              int64_t group_input_channels) {
    // Migrate the legacy Direct support list, intersected with concrete kernel
    // artifacts. Missing types/geometries retain the ordinary MMT4D path.
    const auto rank = kernel_size.size();
    if ((rank != 1 && rank != 2) || strides.size() != rank || dilations.size() != rank ||
        group <= 0 || group_input_channels <= 0) return std::nullopt;
    const bool integer = dtype.isa<::pir::Int8Type>();
    const bool requant = integer && output_dtype.isa<::pir::Int8Type>();
    const bool dequant = integer && output_dtype.isa<::pir::Float32Type>();
    const bool half = dtype.isa<::pir::Float16Type>() && output_dtype == dtype;
    const bool k1 = caps.HasIme1() && caps.VlenBits() == 256;
    const bool k3 = caps.HasIme2() && caps.VlenBits() == 1024;
    bool supported = false;
    if (rank == 1) {
        const auto kw = kernel_size[0];
        supported = k1 && requant && (kw == 3 || kw == 5 || kw == 7 || kw == 11) &&
            strides[0] == 1 && dilations[0] == 1;
        supported |= k3 && dequant && (kw == 3 || kw == 7 || kw == 11) &&
            strides[0] == 1 && (dilations[0] == 1 || dilations[0] == 3 || dilations[0] == 5);
    } else if (kernel_size[0] == kernel_size[1] && strides[0] == strides[1] &&
               dilations == std::vector<int64_t>{1, 1}) {
        const auto kw = kernel_size[0], sw = strides[0];
        supported = k1 && (requant || dequant) && kw == 3 && (sw == 1 || sw == 2);
        supported |= k3 && (requant || half) && kw == 3 && (sw == 1 || sw == 2);
        supported |= k3 && requant && kw == 7 && sw == 2;
        // Keep 2D K5S1 on ordinary MMT4D until its Direct path is enabled again.
    }
    if (!supported) return std::nullopt;
    InnerTile tile;
    tile.mb = k1 ? 8 : 16;
    tile.nb = k1 ? 16 : 32;
    tile.kb = k1 || half ? 8 : 16;
    return DirectConvCapability{tile, half ? 2 : 1};
}

InnerTileNC DecideInnerTileNC(const TargetCapabilities & caps, pir::Operation * op) {
    PADDLE_ENFORCE_NOT_NULL(op, ::common::errors::InvalidArgument("DecideInnerTileNC requires an operation"));
    PADDLE_ENFORCE_GE(op->num_operands(), 1U,
                      ::common::errors::InvalidArgument("NC op requires at least one input operand"));

    const ::pir::Value input        = op->operand_source(0);
    const auto         input_tensor = input.type().dyn_cast<::pir::DenseTensorType>();
    PADDLE_ENFORCE_EQ(static_cast<bool>(input_tensor), true,
                      ::common::errors::InvalidArgument("NC input must be a dense tensor"));

    const ::pir::Type dtype = input_tensor.dtype();

    const int64_t vlen_bits = caps.VlenBits();
    PADDLE_ENFORCE_GT(vlen_bits, 0,
                      ::common::errors::InvalidArgument("NC backend must report a non-zero vector length"));
    InnerTileNC tile;
    if (dtype.isa<::pir::Int8Type>()) {
        tile.nb = vlen_bits / 8;
    } else if (dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::BFloat16Type>()) {
        tile.nb = vlen_bits / 16;
    } else if (dtype.isa<::pir::Float32Type>()) {
        tile.nb = vlen_bits / 32;
    } else {
        PADDLE_THROW(::common::errors::InvalidArgument("unsupported NC input dtype"));
    }
    PADDLE_ENFORCE_GT(tile.nb, 0, ::common::errors::InvalidArgument("NC channel block must be positive"));
    tile.mb = 8;
    return tile;
}

InnerTileNC DecideInnerTilePool2d(const TargetCapabilities & caps, pir::Operation * op,
                                  bool average, const std::vector<int64_t> & kernel,
                                  const std::vector<int64_t> & strides,
                                  const std::vector<int64_t> & dilations) {
    auto tile = DecideInnerTileNC(caps, op);
    const auto dtype = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype();
    if (dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Float32Type>()) {
        const bool k3 = kernel == std::vector<int64_t>{3, 3};
        const bool s1 = strides == std::vector<int64_t>{1, 1};
        const bool d1 = dilations == std::vector<int64_t>{1, 1};
        // These scalar/RVV window exports use NB32 independently of VLEN.
        // In particular, FP16 k5s1 has no NB64 scalar fallback.
        const bool nb32 = average ? k3 && s1 && (d1 || dilations == std::vector<int64_t>{2, 2}) :
            (d1 && ((k3 && (s1 || strides == std::vector<int64_t>{2, 2})) ||
                    (kernel == std::vector<int64_t>{5, 5} && s1))) ||
            (k3 && s1 && dilations == std::vector<int64_t>{2, 2});
        if (nb32) tile.nb = 32;
    }
    return tile;
}

InnerTileNC DecideInnerTileDepthwise(const TargetCapabilities & caps, pir::Operation * op, int64_t channels) {
    auto tile = DecideInnerTileNC(caps, op);
    const auto dtype = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>().dtype();
    PADDLE_ENFORCE_EQ(dtype.isa<::pir::Float32Type>() || dtype.isa<::pir::Float16Type>() || dtype.isa<::pir::Int8Type>(),
                      true, ::common::errors::InvalidArgument("unsupported depthwise input dtype"));
    PADDLE_ENFORCE_GT(channels, 0, ::common::errors::InvalidArgument("depthwise channels must be positive"));
    if (!caps.HasRvv()) {
        tile.nb = channels <= 48 ? 32 : 64;
        return tile;
    }

    const int    element_bits = dtype.isa<::pir::Float32Type>() ? 32 : dtype.isa<::pir::Float16Type>() ? 16 : 8;
    const auto   capacity     = backends::DepthwiseLmul2Capacity(caps.VlenBits(), element_bits);
    const auto & blocks       = backends::kDepthwiseChannelBlocks;
    PADDLE_ENFORCE_GE(capacity, blocks.front(),
                      ::common::errors::InvalidArgument("target LMUL=2 cannot fit the minimum depthwise NB"));

    // Move up a tier only after passing the midpoint to the next legal block.
    tile.nb = blocks.front();
    for (size_t i = 1; i < blocks.size(); ++i) {
        const auto block = blocks[i];
        if (block > capacity || channels <= (tile.nb + block) / 2) {
            break;
        }
        tile.nb = block;
    }
    return tile;
}

bool SupportsDepthwiseKernel(const TargetCapabilities & caps, pir::Operation * op, int64_t channels,
                              const std::vector<int64_t> & kernel, const std::vector<int64_t> & strides,
                              const std::vector<int64_t> & dilations) {
    if (kernel.size() != 2 || strides.size() != 2 || dilations.size() != 2) return false;
    for (const auto * dims : { &kernel, &strides, &dilations })
        for (auto dim : *dims) if (dim <= 0 || dim > std::numeric_limits<int>::max()) return false;
    const auto type = op->operand_source(0).type().dyn_cast<::pir::DenseTensorType>();
    const auto dtype = type.dtype();
    if (!dtype.isa<::pir::Float32Type>() && !dtype.isa<::pir::Float16Type>() && !dtype.isa<::pir::Int8Type>()) return false;
    const int kind = backends::SpeKernelDTypeId(dtype.isa<::pir::Float32Type>() ? "float" :
        dtype.isa<::pir::Float16Type>() ? "_spe_fp16_" : dtype.isa<::pir::Int8Type>() ? "int8_t" : "unknown");
    if (kind == static_cast<int>(backends::SpeKernelDType::kUnknown)) return false;
    const auto tile     = DecideInnerTileDepthwise(caps, op, channels);
    const auto epilogue = dtype.isa<::pir::Int8Type>() ? EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT :
                                                         EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP;
    return backends::SupportsSpeConv2dDwNcV2(kind, tile.nb, kernel[0], kernel[1], strides[0], strides[1],
                                             dilations[0], dilations[1], epilogue) ||
           backends::SupportsSpeConv2dDwNcCommon(kind, tile.nb, kernel[0], kernel[1], strides[0], strides[1],
                                                 dilations[0], dilations[1], epilogue);
}

TargetCapabilities MakeTargetCapabilities(const common::Target & target) {
    TargetCapabilities caps;
    // Populate only the backend-exposed fields from spert::backend_info. The
    // bandwidth / FLOPs / cost-weight fields keep their declaration defaults
    // (see target_capabilities.h): BackendInfo has no bandwidth or throughput
    // model, so they are deliberately NOT re-derived here.
    auto               backend_handle = target.backend_handle();
    auto               backend_info   = spert::backend_info(backend_handle);

    caps.per_core_tcm_bytes = backend_info.shared_mem_size;
    caps.kernel_capabilities = target.kernel_capabilities;

    SpineCoreInfo::GetSpineCoreArchInfo(caps.arch_info, static_cast<SpineCoreArchID>(backend_info.core_arch_id));

    return caps;
}

}  // namespace cinn::hlir::framework
