// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spine_kernel_artifacts.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <tuple>

#include "spe_kernel_cxx.h"
#include "spe_kernel_def.h"
#include "spe_kernel_ext.h"
#include "spine_arch_info.h"

namespace cinn {
namespace backends {
namespace {

using mlir::speir::spekernel::spe_binary_op;
using mlir::speir::spekernel::spe_kernel_block_m16n32k8;
using mlir::speir::spekernel::spe_kernel_block_m4n16k8;
using mlir::speir::spekernel::spe_kernel_block_m8n16k8;
using mlir::speir::spekernel::spe_kernel_block_m8n32k8;
using mlir::speir::spekernel::spe_unary_op;

constexpr SpeKernelNs Standard(SpeKernelArch arch = SpeKernelArch::kScalar) {
    return { SpeKernelScope::kSpeKernel, arch };
}

constexpr SpeKernelNs Extension() {
    return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kScalar };
}

constexpr int DType(SpeKernelDType dtype) {
    return static_cast<int>(dtype);
}

SpineArchInfoDef ArchInfo(SpeKernelTarget arch) {
    SpineArchInfoDef info{};
    info.value = arch.arch;
    return info;
}

uint8_t VectorInfo(SpeKernelTarget arch) {
    return ArchInfo(arch).fields.vector_info;
}

bool HasRvv(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelRvv) && ArchInfo(target).fields.core_ext_info.fields.rvv;
}

bool HasIme2(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelIme2) && (ArchInfo(target).fields.core_ext_info.fields.ime & 2U);
}

bool HasIme1(SpeKernelTarget target) {
    return (target.capabilities & kSpeKernelIme1) && (ArchInfo(target).fields.core_ext_info.fields.ime & 1U);
}

bool SupportsKernelArch(SpeKernelTarget arch, SpeKernelArch kernel_arch, uint8_t vector_info) {
    const bool matches_vector = vector_info == 0 || VectorInfo(arch) == vector_info;
    switch (kernel_arch) {
        case SpeKernelArch::kRvv:
            return matches_vector && HasRvv(arch);
        case SpeKernelArch::kIme2:
            return matches_vector && HasIme2(arch);
        case SpeKernelArch::kScalar:
            return true;
        case SpeKernelArch::kIme1:
            return matches_vector && HasIme1(arch);
    }
    return false;
}

template <typename... Params> struct KernelArtifact {
    SpeKernelArch         arch;
    uint8_t               vector_info;
    std::tuple<Params...> params;
};

template <typename... Params>
constexpr KernelArtifact<Params...> Artifact(SpeKernelArch arch, uint8_t vector_info, Params... params) {
    return { arch, vector_info, std::make_tuple(params...) };
}

template <typename... Params, size_t N>
SpeKernelNs SelectKernelArtifact(SpeKernelTarget                                  arch,
                                 const std::array<KernelArtifact<Params...>, N> & artifacts,
                                 Params... params) {
    const auto requested = std::make_tuple(params...);
    for (const auto & artifact : artifacts) {
        if (artifact.params == requested && SupportsKernelArch(arch, artifact.arch, artifact.vector_info)) {
            return Standard(artifact.arch);
        }
    }
    return Standard();
}

template <typename... Params, size_t N>
SpeKernelNs SelectExtensionKernelArtifact(SpeKernelTarget                                  arch,
                                          const std::array<KernelArtifact<Params...>, N> & artifacts,
                                          Params... params) {
    const auto requested = std::make_tuple(params...);
    for (const auto & artifact : artifacts) {
        if (artifact.params == requested && SupportsKernelArch(arch, artifact.arch, artifact.vector_info)) {
            return { SpeKernelScope::kSpeKernelExt, artifact.arch };
        }
    }
    return Extension();
}

template <auto Fn> void RetainKernel() {
    static volatile auto retained = Fn;
    (void) retained;
}

#define RETAIN_PACK(ns, bytes, mb, nb, pi, po) \
    RetainKernel<&mlir::speir::spekernel::ns::spe_pack<bytes, bytes, mb, nb, pi, po>>()

#define RETAIN_UNARY(ns, type, op) RetainKernel<&mlir::speir::spekernel::ns::spe_unary<type, type, spe_unary_op::op>>()

#define RETAIN_UNARY_TYPES(ns, in_type, out_type, op) \
    RetainKernel<&mlir::speir::spekernel::ns::spe_unary<in_type, out_type, spe_unary_op::op>>()

#define RETAIN_BINARY(ns, type, op) \
    RetainKernel<&mlir::speir::spekernel::ns::spe_binary<type, type, type, spe_binary_op::op, false>>()

#define RETAIN_BINARY_TYPES(ns, lhs_type, rhs_type, out_type, op, vector_scalar) \
    RetainKernel<                                                                \
        &mlir::speir::spekernel::ns::spe_binary<lhs_type, rhs_type, out_type, spe_binary_op::op, vector_scalar>>()

#define RETAIN_CAST(ns, in_type, out_type) RetainKernel<&mlir::speir::spekernel::ns::spe_cast<in_type, out_type>>()

#define RETAIN_COL2IM(ns, IN, OUT)                                                          \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 2, 2, 2, 2>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 3, 3, 3, 3>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 4, 4, 4, 4>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 8, 8, 8, 8>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 1, 4, 1, 1>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc<IN, OUT, 1, 8, 1, 8>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_col2im_2d_nc_common<IN, OUT>>();
#define RETAIN_CONVTRANSPOSE(ns, T)                                                                           \
    RETAIN_COL2IM(ns, T, float)                                                                               \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<T, 32, 8, false>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<T, 32, 8, true>>();  \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<T, 16, 8, true>>();  \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_finalize<T>>();
#define RETAIN_CONVTRANSPOSE_I32(ns)                                                                                \
    RETAIN_COL2IM(ns, int32_t, int32_t)                                                                             \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_finalize_quantize>();                        \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<int8_t, 32, 16, false>>(); \
    RetainKernel<&mlir::speir::spekernel_ext::ns::spe_conv2d_transpose_mmt4d_pack_weight<int8_t, 16, 8, false>>();

void RetainScalarKernels() {
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_reduce_sum_quantize_nc<int8_t, int8_t,
                                                                                 EPILOGUE_TYPE_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel::scalar::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel::scalar::spe_im2col_pack_2d<1, 1, 8, 8, 6, 6, 2, 2, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel::scalar::spe_im2col_pack_2d<1, 1, 8, 8, 7, 8, 2, 2, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_conv2d_expand_mmt4d_pack_weight<int8_t, 16, 8, false>>();
    RETAIN_CONVTRANSPOSE_I32(scalar)
    RETAIN_CONVTRANSPOSE(scalar, float)
    RETAIN_CONVTRANSPOSE(scalar, _spe_fp16_)
    RETAIN_COL2IM(scalar, _spe_fp16_, _spe_fp16_)
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_softmax_cn<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_log_softmax_cn<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_col_scale<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_colsum<int8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_colsum_colscale_hp<int8_t, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_reduce_max_nc<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_reduce_max_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_reduce_max_nc<int8_t, int8_t, EPILOGUE_TYPE_NONE>>();
    using namespace mlir::speir::spekernel;

    RetainKernel<
        &scalar::spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &scalar::spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false,
                                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                             EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m8n16k8, false,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&scalar::spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                             EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, false>>();
    RetainKernel<&scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true>>();
    RetainKernel<&scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, false>>();
    RetainKernel<&scalar::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, true>>();

    RetainKernel<&scalar::spe_quantize<float, int8_t>>();
    RetainKernel<&scalar::spe_quantize_with_scale_type<_spe_fp16_, float, int8_t>>();
    RetainKernel<&scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish>>();
    RetainKernel<&scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&scalar::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>();

    RetainKernel<&scalar::spe_dequantize<int8_t, float>>();
    RetainKernel<&scalar::spe_dequantize<int32_t, float>>();

    RetainKernel<&scalar::spe_memcpy>();
    RetainKernel<&scalar::spe_memcpy2d_quantize<int8_t>>();
    RetainKernel<&scalar::spe_memcpy2d_quantize<uint8_t>>();
    RetainKernel<&scalar::spe_memcpy2d<1>>();
    RetainKernel<&scalar::spe_memcpy2d<2>>();
    RetainKernel<&scalar::spe_memcpy2d<4>>();
    RetainKernel<&scalar::spe_memcpy2d<8>>();
    RetainKernel<&scalar::spe_fill_n<1>>();
    RetainKernel<&scalar::spe_fill_n<2>>();
    RetainKernel<&scalar::spe_fill_n<4>>();
    RetainKernel<&scalar::spe_fill_n<8>>();
    RetainKernel<&scalar::spe_permute<1>>();
    RetainKernel<&scalar::spe_permute<2>>();
    RetainKernel<&scalar::spe_permute<4>>();

    RETAIN_PACK(scalar, 1, 8, 8, true, true);
    RETAIN_PACK(scalar, 1, 8, 8, true, false);
    RETAIN_PACK(scalar, 1, 8, 8, false, false);
    RETAIN_PACK(scalar, 1, 8, 8, false, true);
    RETAIN_PACK(scalar, 1, 16, 8, false, false);
    RETAIN_PACK(scalar, 1, 16, 16, false, false);
    RETAIN_PACK(scalar, 1, 16, 16, true, true);
    RETAIN_PACK(scalar, 1, 32, 16, false, false);
    RETAIN_PACK(scalar, 1, 16, 32, true, true);
    RETAIN_PACK(scalar, 2, 8, 8, false, false);
    RETAIN_PACK(scalar, 2, 8, 8, true, false);
    RETAIN_PACK(scalar, 2, 8, 16, false, false);
    RETAIN_PACK(scalar, 2, 16, 8, true, false);
    RETAIN_PACK(scalar, 2, 16, 16, true, false);
    RETAIN_PACK(scalar, 2, 16, 16, false, true);
    RETAIN_PACK(scalar, 2, 16, 8, false, false);
    RETAIN_PACK(scalar, 2, 32, 8, false, false);
    RETAIN_PACK(scalar, 2, 8, 16, true, true);
    RETAIN_PACK(scalar, 2, 8, 32, true, true);
    RETAIN_PACK(scalar, 4, 8, 8, false, false);
    RETAIN_PACK(scalar, 4, 8, 8, true, false);
    RETAIN_PACK(scalar, 4, 8, 16, false, true);
    RETAIN_PACK(scalar, 4, 8, 16, false, false);
    RETAIN_PACK(scalar, 4, 8, 16, true, false);
    RETAIN_PACK(scalar, 4, 8, 16, true, true);
    RETAIN_PACK(scalar, 4, 16, 8, true, false);
    RETAIN_PACK(scalar, 4, 32, 8, true, false);
    RETAIN_PACK(scalar, 4, 16, 8, false, false);

    RetainKernel<&scalar::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<
        &scalar::spe_mmt4d<float, float, float, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();

    RETAIN_UNARY(scalar, float, Relu);
    RETAIN_UNARY(scalar, float, Sigmoid);
    RETAIN_UNARY(scalar, float, Tanh);
    RETAIN_UNARY(scalar, float, Exp);
    RETAIN_UNARY(scalar, float, Clip);
    RETAIN_UNARY(scalar, float, HardSigmoid);
    RETAIN_UNARY(scalar, float, Swish);
    RETAIN_UNARY(scalar, float, HardSwish);
    RETAIN_UNARY(scalar, _spe_fp16_, Relu);
    RETAIN_UNARY(scalar, _spe_fp16_, Sigmoid);
    RETAIN_UNARY(scalar, _spe_fp16_, Tanh);
    RETAIN_UNARY(scalar, _spe_fp16_, Exp);
    RETAIN_UNARY(scalar, _spe_fp16_, Clip);
    RETAIN_UNARY(scalar, _spe_fp16_, HardSigmoid);
    RETAIN_UNARY(scalar, _spe_fp16_, Swish);
    RETAIN_UNARY(scalar, _spe_fp16_, HardSwish);

    RETAIN_BINARY(scalar, float, ADD);
    RETAIN_BINARY(scalar, float, SUB);
    RETAIN_BINARY(scalar, float, MUL);
    RETAIN_BINARY(scalar, float, DIV);
    RETAIN_BINARY(scalar, _spe_fp16_, ADD);
    RETAIN_BINARY(scalar, _spe_fp16_, SUB);
    RETAIN_BINARY(scalar, _spe_fp16_, MUL);
    RETAIN_BINARY(scalar, _spe_fp16_, DIV);

    RetainKernel<&scalar::spe_reduce_max_cn<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&scalar::spe_reduce_max_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&scalar::spe_reduce_avg_cn<float, float, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_reduce_avg_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_reduce_max_nc<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&scalar::spe_reduce_max_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&scalar::spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&scalar::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_rms_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_rms_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_rms_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_rms_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_simplified_layer_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_simplified_layer_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_simplified_layer_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_simplified_layer_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_skip_simplified_layer_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_skip_simplified_layer_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_skip_simplified_layer_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_skip_simplified_layer_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_spatial<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<float, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_spatial<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_spatial<_spe_fp16_, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_instance_norm_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<float, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<float, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<_spe_fp16_, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_group_norm_nc<_spe_fp16_, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_layernorm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_layernorm_quantize_nc<int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_layernorm_nc<_spe_fp16_>>();
    RETAIN_CAST(scalar, uint8_t, float);
    RETAIN_CAST(scalar, uint8_t, int32_t);
    RETAIN_CAST(scalar, uint8_t, int64_t);
    RETAIN_CAST(scalar, int32_t, float);
    RETAIN_CAST(scalar, int32_t, uint8_t);
    RETAIN_CAST(scalar, int32_t, int64_t);
    RETAIN_CAST(scalar, int64_t, float);
    RETAIN_CAST(scalar, int64_t, _spe_fp16_);
    RETAIN_CAST(scalar, int64_t, uint8_t);
    RETAIN_CAST(scalar, int64_t, int32_t);
    RETAIN_CAST(scalar, float, _spe_fp16_);
    RETAIN_CAST(scalar, float, int32_t);
    RETAIN_CAST(scalar, float, int64_t);
    RETAIN_CAST(scalar, _spe_fp16_, float);
    RETAIN_CAST(scalar, _spe_fp16_, int32_t);
    RETAIN_CAST(scalar, _spe_fp16_, int64_t);
}

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
void RetainRvvKernels() {
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_softmax_cn<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_cn<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_log_softmax_cn<_spe_fp16_>>();
    RetainKernel<
        &mlir::speir::spekernel::rvv::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, false>>();
    RetainKernel<&mlir::speir::spekernel::rvv::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD, true>>();
    RetainKernel<
        &mlir::speir::spekernel::rvv::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, false>>();
    RetainKernel<&mlir::speir::spekernel::rvv::spe_binary_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL, true>>();
    using namespace mlir::speir::spekernel;

    RetainKernel<&rvv::spe_quantize<float, int8_t>>();
    RetainKernel<&rvv::spe_quantize_with_scale_type<_spe_fp16_, float, int8_t>>();
    RetainKernel<&rvv::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Swish>>();
    RetainKernel<&rvv::spe_unary_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&rvv::spe_unary_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>();

    RetainKernel<&rvv::spe_dequantize<int8_t, float>>();
    RetainKernel<&rvv::spe_dequantize<int32_t, float>>();

    RetainKernel<&rvv::spe_memcpy>();
    RetainKernel<&rvv::spe_memcpy2d_quantize<int8_t>>();
    RetainKernel<&rvv::spe_memcpy2d_quantize<uint8_t>>();
    RetainKernel<&rvv::spe_memcpy2d<1>>();
    RetainKernel<&rvv::spe_memcpy2d<2>>();
    RetainKernel<&rvv::spe_memcpy2d<4>>();
    RetainKernel<&rvv::spe_memcpy2d<8>>();
    RetainKernel<&rvv::spe_fill_n<1>>();
    RetainKernel<&rvv::spe_fill_n<2>>();
    RetainKernel<&rvv::spe_fill_n<4>>();
    RetainKernel<&rvv::spe_fill_n<8>>();
    RetainKernel<&rvv::spe_permute<1>>();
    RetainKernel<&rvv::spe_permute<2>>();
    RetainKernel<&rvv::spe_permute<4>>();

    RETAIN_PACK(rvv, 1, 8, 8, true, true);
    RETAIN_PACK(rvv, 1, 8, 8, true, false);
    RETAIN_PACK(rvv, 1, 8, 8, false, false);
    RETAIN_PACK(rvv, 1, 8, 8, false, true);
    RETAIN_PACK(rvv, 1, 16, 8, false, false);
    RETAIN_PACK(rvv, 1, 16, 16, false, false);
    RETAIN_PACK(rvv, 2, 8, 8, false, false);
    RETAIN_PACK(rvv, 2, 8, 8, true, false);
    RETAIN_PACK(rvv, 2, 8, 16, false, false);
    RETAIN_PACK(rvv, 2, 16, 16, false, true);
    RETAIN_PACK(rvv, 2, 16, 16, true, false);
    RETAIN_PACK(rvv, 4, 8, 8, false, false);
    RETAIN_PACK(rvv, 4, 8, 8, true, false);
    RETAIN_PACK(rvv, 4, 8, 16, false, true);

    RETAIN_UNARY(rvv, float, Relu);
    RETAIN_UNARY(rvv, float, LeakyRelu);
    RETAIN_UNARY(rvv, float, Tanh);
    RETAIN_UNARY(rvv, float, Sigmoid);
    RETAIN_UNARY(rvv, float, Clip);
    RETAIN_UNARY(rvv, float, HardSigmoid);
    RETAIN_UNARY(rvv, float, Swish);
    RETAIN_UNARY(rvv, float, HardSwish);
    RETAIN_UNARY(rvv, float, Elu);
    RETAIN_UNARY(rvv, float, Selu);
    RETAIN_UNARY(rvv, float, GeluTanh);
    RETAIN_UNARY(rvv, float, GeluErf);
    RETAIN_UNARY(rvv, float, Exp);
    RETAIN_UNARY(rvv, float, Sqrt);
    RETAIN_UNARY(rvv, float, Reciprocal);
    RETAIN_UNARY(rvv, float, RSqrt);
    RETAIN_UNARY(rvv, float, Abs);
    RETAIN_UNARY(rvv, float, Neg);
    RETAIN_UNARY(rvv, float, Log);
    RETAIN_UNARY(rvv, float, Sin);
    RETAIN_UNARY(rvv, float, Cos);
    RETAIN_UNARY(rvv, float, Erf);
    RETAIN_UNARY_TYPES(rvv, _spe_fp16_, float, Exp);
    RETAIN_UNARY(rvv, _spe_fp16_, Relu);
    RETAIN_UNARY(rvv, _spe_fp16_, LeakyRelu);
    RETAIN_UNARY(rvv, _spe_fp16_, Tanh);
    RETAIN_UNARY(rvv, _spe_fp16_, Sigmoid);
    RETAIN_UNARY(rvv, _spe_fp16_, Clip);
    RETAIN_UNARY(rvv, _spe_fp16_, HardSigmoid);
    RETAIN_UNARY(rvv, _spe_fp16_, Swish);
    RETAIN_UNARY(rvv, _spe_fp16_, HardSwish);
    RETAIN_UNARY(rvv, _spe_fp16_, Elu);
    RETAIN_UNARY(rvv, _spe_fp16_, Selu);
    RETAIN_UNARY(rvv, _spe_fp16_, GeluTanh);
    RETAIN_UNARY(rvv, _spe_fp16_, GeluErf);
    RETAIN_UNARY(rvv, _spe_fp16_, Exp);
    RETAIN_UNARY(rvv, _spe_fp16_, Sqrt);
    RETAIN_UNARY(rvv, _spe_fp16_, Reciprocal);
    RETAIN_UNARY(rvv, _spe_fp16_, RSqrt);
    RETAIN_UNARY(rvv, _spe_fp16_, Abs);
    RETAIN_UNARY(rvv, _spe_fp16_, Neg);
    RETAIN_UNARY(rvv, _spe_fp16_, Log);
    RETAIN_UNARY(rvv, _spe_fp16_, Sin);
    RETAIN_UNARY(rvv, _spe_fp16_, Cos);
    RETAIN_UNARY(rvv, _spe_fp16_, Erf);

    RETAIN_BINARY_TYPES(rvv, float, float, float, ADD, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, SUB, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, MUL, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, DIV, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, MUL_ADD, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, POW, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, ADD, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, SUB, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, MUL, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, DIV, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, MUL_ADD, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, POW, true);
    RETAIN_BINARY_TYPES(rvv, float, float, _spe_fp16_, MUL, true);
    RETAIN_BINARY_TYPES(rvv, float, float, float, PReLU, false);
    RETAIN_BINARY_TYPES(rvv, float, float, float, PReLU, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, ADD, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, SUB, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, MUL, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, DIV, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, MUL_ADD, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, POW, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, ADD, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, SUB, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, MUL, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, DIV, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, MUL_ADD, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, POW, true);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, PReLU, false);
    RETAIN_BINARY_TYPES(rvv, _spe_fp16_, _spe_fp16_, _spe_fp16_, PReLU, true);

    RetainKernel<&rvv::spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                        EPILOGUE_TYPE_NONE>>();
    RetainKernel<&rvv::spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                        EPILOGUE_TYPE_MULSCALAR>>();
    RetainKernel<&rvv::spe_mmt4d_transb<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m4n16k8, false,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_MULSCALAR>>();
    RetainKernel<&rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m4n16k8, false,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false,
                                        EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &rvv::spe_mmt4d_transb<float, float, float, spe_kernel_block_m8n32k8, false, EPILOGUE_TYPE_MULSCALAR>>();
    RetainKernel<&rvv::spe_im2col_pack_2d<1, 1, 8, 8, 3, 4, 2, 2, 1, 1>>();
    RetainKernel<&rvv::spe_im2col_pack_2d<1, 1, 8, 8, 7, 8, 2, 2, 1, 1>>();
    RetainKernel<&rvv::spe_reduce_max_cn<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&rvv::spe_reduce_max_cn<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&rvv::spe_reduce_max_nc<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&rvv::spe_reduce_max_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&rvv::spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&rvv::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>>();
    RETAIN_CAST(rvv, uint8_t, float);
    RETAIN_CAST(rvv, uint8_t, int32_t);
    RETAIN_CAST(rvv, uint8_t, int64_t);
    RETAIN_CAST(rvv, int32_t, float);
    RETAIN_CAST(rvv, int32_t, uint8_t);
    RETAIN_CAST(rvv, int32_t, int64_t);
    RETAIN_CAST(rvv, int64_t, float);
    RETAIN_CAST(rvv, int64_t, uint8_t);
    RETAIN_CAST(rvv, int64_t, int32_t);
    RETAIN_CAST(rvv, float, _spe_fp16_);
    RETAIN_CAST(rvv, float, int32_t);
    RETAIN_CAST(rvv, float, int64_t);
    RETAIN_CAST(rvv, _spe_fp16_, float);
    RETAIN_CAST(rvv, _spe_fp16_, int32_t);
    RETAIN_CAST(rvv, _spe_fp16_, int64_t);
}

void RetainRvvExtensionKernels() {
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_col_scale<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_colsum<int8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_colsum_colscale_hp<int8_t, _spe_fp16_>>();
    RETAIN_CONVTRANSPOSE_I32(rvv)
    RETAIN_CONVTRANSPOSE(rvv, float)
    RETAIN_CONVTRANSPOSE(rvv, _spe_fp16_)
    RETAIN_COL2IM(rvv, _spe_fp16_, _spe_fp16_)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 7, 7, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();

    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 32, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<int8_t, 64, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_max_nc<float, float, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_avg_quantize_nc<int8_t, float,
                                                                              EPILOGUE_TYPE_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_max_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_avg_quantize_nc<int8_t, _spe_fp16_,
                                                                              EPILOGUE_TYPE_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_max_nc<int8_t, int8_t, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_rms_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_rms_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_rms_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_rms_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_simplified_layer_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_simplified_layer_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_simplified_layer_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_simplified_layer_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_skip_simplified_layer_norm_nc<float, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_skip_simplified_layer_norm_nc<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_skip_simplified_layer_norm_nc<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_skip_simplified_layer_norm_nc<_spe_fp16_, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_spatial<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<float, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_spatial<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, false, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, false, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, true, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_spatial<_spe_fp16_, true, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_instance_norm_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<float, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<float, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<_spe_fp16_, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_group_norm_nc<_spe_fp16_, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_layernorm_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_layernorm_quantize_nc<int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_layernorm_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_sum_quantize_nc<int8_t, int8_t,
                                                                              EPILOGUE_TYPE_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_avg_quantize_nc<int8_t, int8_t,
                                                                              EPILOGUE_TYPE_MINMAXCLIP_REQUANT>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 1, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 1, 1, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 3, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 3, 3, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 5, 5, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 5, 5, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 7, 7, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 1, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 3, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 1, 7, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<int8_t, 7, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 2, 2, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 2, 2, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 2, 2, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 2, 2, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 5, 5, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 5, 5, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 5, 5, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 5, 5, 1, 1, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 5, 5, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 5, 5, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 5, 5, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 5, 5, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 7, 7, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 7, 7, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 7, 7, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 7, 7, 2, 2, 1, 1,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 1, 1, 2, 2,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 1, 1, 2, 2,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 2, 2,
                                                                              EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_quantize_nc<int8_t, 128, 3, 3, 1, 1, 2, 2,
                                                                              EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_reduce_avg_nc<float, float, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_reduce_avg_nc<_spe_fp16_, _spe_fp16_, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<float, 1, 1, EPILOGUE_TYPE_NONE, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<float, 16, 8, EPILOGUE_TYPE_NONE, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<float, 16, 8, EPILOGUE_TYPE_MINMAXCLIP, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<_spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<_spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, true>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<float, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<_spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_mv<_spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_tile_cpy_nc<float, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_tile_cpy_nc<_spe_fp16_, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 1, 1, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 1, 1, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 3, 3, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 3, 3, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 3, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 3, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 7, 7, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 7, 7, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 1, 7, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 1, 7, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 7, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 7, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 1, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 1, 3, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 3, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 3, 1, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 5, 5, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 5, 5, 2, 2>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<float, 5, 5, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc<_spe_fp16_, 5, 5, 1, 1>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc_common<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc_common<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_im2col_2d_nc_common<int8_t>>();
    // v2 row-table window kernels (design §10): the RVV instantiation surface
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 32, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<float, 64, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 3, 3, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 3, 3, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 5, 5, 1, 1, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 5, 5, 2, 2, 1, 1,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 32, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_conv2d_dw_nc<_spe_fp16_, 64, 3, 3, 1, 1, 2, 2,
                                                                    EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 64, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, 1, 1,
                                                                     EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 64, 7, 7, 2, 2, 1, 1,
                                                                     EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<float, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<_spe_fp16_, 32, 3, 3, 1, 1, 2, 2,
                                                                     EPILOGUE_TYPE_MINMAXCLIP>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<float, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<float, 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<float, 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<float, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<_spe_fp16_, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<_spe_fp16_, 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<_spe_fp16_, 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<_spe_fp16_, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<int8_t, 128, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize1d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize3d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_linear_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_linear_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        float, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        _spe_fp16_, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_FLOOR>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_resize2d_nearest_nc<
        int8_t, 32, mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL,
        mlir::speir::spekernel_ext::spe_resize2d_nearest_mode::NEAREST_MODE_ROUND_PREFER_FLOOR>>();
}
#endif

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
void RetainIme1Kernels() {
    using namespace mlir::speir::spekernel;

    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<uint8_t, uint8_t, float, spe_kernel_block_m8n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m4n16k8, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m4n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m4n16k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n8k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m8n8k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m8n8k8, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n8k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n8k8, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime1::spe_mmt4d_quantize<uint8_t, uint8_t, uint8_t, spe_kernel_block_m16n8k8, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<
        &ime1::spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m8n16k8, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<
        &ime1::spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n8k8, false, EPILOGUE_TYPE_NONE>>();
}
#endif

#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
void RetainIme2Kernels() {
    using namespace mlir::speir::spekernel;

    RetainKernel<&ime2::spe_permute<1>>();
    RetainKernel<&ime2::spe_permute<2>>();
    RetainKernel<&ime2::spe_permute<4>>();

    // Expanded INT8 convolution uses m16 for ordinary requantization and m32
    // for HP. Both MMT4D instances consume kb == 16 == this pack's nb.
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 16, 16, 3, 4, 2, 2, 1, 1>>();
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 16, 16, 6, 8, 2, 2, 1, 1>>();
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 16, 16, 7, 8, 2, 2, 1, 1>>();
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 32, 16, 3, 4, 2, 2, 1, 1>>();
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 32, 16, 6, 8, 2, 2, 1, 1>>();
    RetainKernel<&ime2::spe_im2col_pack_2d<1, 1, 32, 16, 7, 8, 2, 2, 1, 1>>();
    RETAIN_PACK(ime2, 1, 16, 16, false, false);
    RETAIN_PACK(ime2, 1, 16, 16, true, true);
    RETAIN_PACK(ime2, 1, 16, 32, true, true);
    RETAIN_PACK(ime2, 1, 32, 16, false, false);
    RETAIN_PACK(ime2, 2, 16, 8, false, false);
    RETAIN_PACK(ime2, 2, 8, 16, true, true);
    RETAIN_PACK(ime2, 2, 8, 32, true, true);
    RETAIN_PACK(ime2, 2, 32, 8, false, false);
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_conv2d_direct_pack<int8_t, 16, 16>>();
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_conv2d_direct_pack<_spe_fp16_, 16, 8>>();
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_mv<_spe_fp16_, 1, 1, EPILOGUE_TYPE_NONE, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_mv<_spe_fp16_, 1, 1, EPILOGUE_TYPE_MINMAXCLIP, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_mv<_spe_fp16_, 32, 8, EPILOGUE_TYPE_NONE, false>>();
    RetainKernel<&mlir::speir::spekernel_ext::ime2::spe_mv<_spe_fp16_, 32, 8, EPILOGUE_TYPE_MINMAXCLIP, false>>();

    RetainKernel<
        &ime2::spe_mmt4d_quantize<int8_t, int8_t, int32_t, spe_kernel_block_m16n32k16, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, _spe_fp16_, spe_kernel_block_m16n32k16, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, float, spe_kernel_block_m16n32k16, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m16n32k16, false,
                                           EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();
    RetainKernel<&ime2::spe_mmt4d_quantize<int8_t, int8_t, int8_t, spe_kernel_block_m32n32k16, false,
                                           EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT>>();

    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP>>();
    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP>>();
    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP>>();
    RetainKernel<
        &ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false, EPILOGUE_TYPE_NONE>>();
    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD>>();
    RetainKernel<&ime2::spe_mmt4d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_kernel_block_m16n32k8, false,
                                  EPILOGUE_TYPE_MULSCALAR>>();
}
#endif

#undef RETAIN_COL2IM
#undef RETAIN_CONVTRANSPOSE
#undef RETAIN_CONVTRANSPOSE_I32
#undef RETAIN_BINARY
#undef RETAIN_UNARY
#undef RETAIN_PACK

}  // namespace

uint32_t NativeSpeKernelCapabilities() {
    uint32_t caps = 0;
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    caps |= kSpeKernelRvv;
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    caps |= kSpeKernelIme1;
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    caps |= kSpeKernelIme2;
#endif
    return caps;
}

uint64_t HostArch(uint64_t arch) {
    SpineArchInfoDef info{ .value = arch };
    // Init/Prepare run on the host (GP) cores, which only carry IME1 and rvv
    // (vlen=32); the forward tiles run on the CC cores that add IME2. Drop the
    // IME bits and report the GP rvv vector width so init-side weight packing
    // never selects an ime1/ime2 kernel.
    info.fields.core_ext_info.fields.ime = 0;
    info.fields.vector_info              = 32;
    return info.value;
}

int SpeKernelDTypeId(std::string_view dtype) {
    if (dtype == "int16" || dtype == "int16_t") {
        return DType(SpeKernelDType::kInt16);
    }
    if (dtype == "int8_t") {
        return DType(SpeKernelDType::kInt8);
    }
    if (dtype == "uint8_t") {
        return DType(SpeKernelDType::kUInt8);
    }
    if (dtype == "bool") {
        return DType(SpeKernelDType::kBool);
    }
    if (dtype == "int32_t") {
        return DType(SpeKernelDType::kInt32);
    }
    if (dtype == "int64_t") {
        return DType(SpeKernelDType::kInt64);
    }
    if (dtype == "_spe_fp16_") {
        return DType(SpeKernelDType::kFloat16);
    }
    if (dtype == "float") {
        return DType(SpeKernelDType::kFloat32);
    }
    if (dtype == "double") {
        return DType(SpeKernelDType::kFloat64);
    }
    return DType(SpeKernelDType::kUnknown);
}

int SpeKernelUnaryOpId(std::string_view semantic) {
    if (semantic == "pd_op.sin") {
        return static_cast<int>(spe_unary_op::Sin);
    }
    if (semantic == "pd_op.cos") {
        return static_cast<int>(spe_unary_op::Cos);
    }
    if (semantic == "pd_op.neg") {
        return static_cast<int>(spe_unary_op::Neg);
    }
    if (semantic == "pd_op.softplus") {
        return static_cast<int>(spe_unary_op::Softplus);
    }
    if (semantic == "pd_op.log") {
        return static_cast<int>(spe_unary_op::Log);
    }
    if (semantic == "pd_op.erf") {
        return static_cast<int>(spe_unary_op::Erf);
    }
    if (semantic == "pd_op.sqrt") {
        return static_cast<int>(spe_unary_op::Sqrt);
    }
    if (semantic == "pd_op.relu") {
        return static_cast<int>(spe_unary_op::Relu);
    }
    if (semantic == "pd_op.sigmoid") {
        return static_cast<int>(spe_unary_op::Sigmoid);
    }
    if (semantic == "pd_op.tanh") {
        return static_cast<int>(spe_unary_op::Tanh);
    }
    if (semantic == "pd_op.exp") {
        return static_cast<int>(spe_unary_op::Exp);
    }
    if (semantic == "pd_op.clip") {
        return static_cast<int>(spe_unary_op::Clip);
    }
    if (semantic == "pd_op.swish") {
        return static_cast<int>(spe_unary_op::Swish);
    }
    if (semantic == "pd_op.hard_sigmoid") {
        return static_cast<int>(spe_unary_op::HardSigmoid);
    }
    if (semantic == "pd_op.hard_swish") {
        return static_cast<int>(spe_unary_op::HardSwish);
    }
    // pd_op.gelu carries an `approximate` attribute instead of a distinct op
    // name; the lowering tags the tanh variant so the selector can key on the
    // kernel that actually implements that approximation.
    if (semantic == "pd_op.gelu") {
        return static_cast<int>(spe_unary_op::GeluErf);
    }
    if (semantic == "pd_op.gelu_tanh") {
        return static_cast<int>(spe_unary_op::GeluTanh);
    }
    return static_cast<int>(spe_unary_op::UNARY_NONE);
}

int SpeKernelBinaryOpId(std::string_view semantic) {
    if (semantic == "pd_op.prelu") {
        return static_cast<int>(spe_binary_op::PReLU);
    }
    if (semantic == "pd_op.pow") {
        return static_cast<int>(spe_binary_op::POW);
    }
    if (semantic == "pd_op.add") {
        return static_cast<int>(spe_binary_op::ADD);
    }
    if (semantic == "pd_op.subtract") {
        return static_cast<int>(spe_binary_op::SUB);
    }
    if (semantic == "pd_op.multiply") {
        return static_cast<int>(spe_binary_op::MUL);
    }
    if (semantic == "pd_op.divide") {
        return static_cast<int>(spe_binary_op::DIV);
    }
    return static_cast<int>(spe_binary_op::BINARY_NONE);
}

std::string SpeNs(SpeKernelNs ns) {
    const char * scope = ns.scope == SpeKernelScope::kSpeKernelExt ? "spekernel_ext" : "spekernel";
    const char * arch  = "scalar";
    switch (ns.arch) {
        case SpeKernelArch::kRvv:
            arch = "rvv";
            break;
        case SpeKernelArch::kIme1:
            arch = "ime1";
            break;
        case SpeKernelArch::kIme2:
            arch = "ime2";
            break;
        case SpeKernelArch::kScalar:
            break;
    }
    return std::string("mlir::speir::") + scope + "::" + arch + "::";
}

namespace {
SpeKernelNs SelectFloatingTile(SpeKernelTarget arch, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat16) && dtype != DType(SpeKernelDType::kFloat32)) {
        throw std::invalid_argument("floating tile kernels require FP16 or FP32");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
                                              Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)) };
    return SelectExtensionKernelArtifact(arch, artifacts, dtype);
}
}  // namespace

namespace {
bool IsCol2imTypePair(int in_dtype, int out_dtype) {
    const int f16 = DType(SpeKernelDType::kFloat16), f32 = DType(SpeKernelDType::kFloat32);
    const int i32 = DType(SpeKernelDType::kInt32);
    return (in_dtype == f16 && (out_dtype == f16 || out_dtype == f32)) || (in_dtype == f32 && out_dtype == f32) ||
           (in_dtype == i32 && out_dtype == i32);
}
}  // namespace

bool IsSpeCol2im2dNcSpecialized(int in_dtype, int out_dtype, int kh, int kw, int sh, int sw) {
    if (!IsCol2imTypePair(in_dtype, out_dtype)) {
        return false;
    }
    return (kh == kw && kh == sh && kw == sw && (kh == 2 || kh == 3 || kh == 4 || kh == 8)) ||
           (kh == 1 && kw == 4 && sh == 1 && sw == 1) || (kh == 1 && kw == 8 && sh == 1 && sw == 8);
}

SpeKernelNs SelectSpeCol2im2dNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int kh, int kw, int sh, int sw) {
    if (!IsSpeCol2im2dNcSpecialized(in_dtype, out_dtype, kh, kw, sh, sw)) {
        throw std::invalid_argument("unregistered fixed col2im type pair or geometry");
    }
    return SelectSpeCol2im2dNcCommonNs(arch, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeCol2im2dNcCommonNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    if (!IsCol2imTypePair(in_dtype, out_dtype)) {
        throw std::invalid_argument("unregistered col2im type pair");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeConv2dTransposeFinalizeQuantizeNs(SpeKernelTarget arch) {
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeConv2dTransposeMmt4dPackWeightNs(SpeKernelTarget arch,
                                                      int             dtype,
                                                      int             nb,
                                                      int             kb,
                                                      bool            perm_inner) {
    if (dtype == DType(SpeKernelDType::kInt8)) {
        if (!((nb == 32 && kb == 16) || (nb == 16 && kb == 8)) || perm_inner) {
            throw std::invalid_argument("unregistered signed INT8 ConvTranspose weight block");
        }
        static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
        return SelectExtensionKernelArtifact(arch, artifacts);
    }
    if (kb != 8 || (nb != 32 && !(nb == 16 && perm_inner))) {
        throw std::invalid_argument("unregistered ConvTranspose weight block");
    }
    return SelectFloatingTile(arch, dtype);
}

SpeKernelNs SelectSpeConv2dTransposeFinalizeNs(SpeKernelTarget arch, int dtype) {
    return SelectFloatingTile(arch, dtype);
}

SpeKernelNs SelectSpeConv2dMmt4dPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb, bool perm_inner) {
    const bool registered =
        (dtype == DType(SpeKernelDType::kFloat32) &&
         (((nb == 16 || nb == 32) && kb == 8 && perm_inner) || (nb == 1 && kb == 1 && !perm_inner))) ||
        (dtype == DType(SpeKernelDType::kFloat16) && kb == 8 && ((nb == 16 && perm_inner) || nb == 32)) ||
        (dtype == DType(SpeKernelDType::kInt8) &&
         ((nb == 16 && kb == 8 && !perm_inner) || (nb == 32 && (kb == 8 || kb == 16))));
    if (!registered) {
        throw std::invalid_argument("unregistered Conv2d MMT4D weight block");
    }
    return Extension();
}

SpeKernelNs SelectSpeConv2dExpandMmt4dPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb, bool perm_inner) {
    if (dtype != DType(SpeKernelDType::kInt8) || perm_inner || !((nb == 16 && kb == 8) || (nb == 32 && kb == 16))) {
        throw std::invalid_argument("unregistered expanded Conv2d weight block");
    }
    return Extension();
}

SpeKernelNs SelectSpeConv2dDirectPackWeightNs(SpeKernelTarget, int dtype, int nb, int kb) {
    const bool registered =
        (dtype == DType(SpeKernelDType::kFloat16) && nb == 32 && kb == 8) ||
        (dtype == DType(SpeKernelDType::kInt8) && ((nb == 32 && kb == 16) || (nb == 16 && kb == 8)));
    if (!registered) {
        throw std::invalid_argument("unregistered DirectConv weight block");
    }
    return Extension();
}

SpeKernelNs SelectSpeConv2dDirectPackNs(SpeKernelTarget arch, int dtype, int mb, int kb) {
    const bool registered = (dtype == DType(SpeKernelDType::kFloat16) && mb == 16 && kb == 8) ||
                            (dtype == DType(SpeKernelDType::kInt8) && ((mb == 16 && kb == 16) || (mb == 8 && kb == 8)));
    if (!registered) {
        throw std::invalid_argument("unregistered DirectConv feature pack block");
    }

    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kInt8), 16, 16),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 16, 8),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, mb, kb);
}

SpeKernelNs SelectSpeDirectConv2dNs(SpeKernelTarget arch, int dtype) {
    // spe_direct_conv2d lives in thirdparty/spine-kernel: ime2 provides the
    // fp16 16x32c8s3 3x3-s1/s2 specializations on vlen1024 (vector_info 128);
    // everything else falls back to spekernel::scalar. Same dispatch rule as
    // SelectSpeMmt4dNs.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16)),
    };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeConv2dDwPackWeightNs(SpeKernelTarget, int) {
    return Extension();
}

SpeKernelNs SelectSpeIm2col2dNcNs(SpeKernelTarget arch, int dtype, int kh, int kw, int sh, int sw) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 5, 5, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 1, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 3, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 7, 7, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 7, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 7, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 1, 3, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 3, 1, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 5, 5, 2, 2),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 5, 5, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 5, 5, 1, 1)
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, kh, kw, sh, sw);
}

bool IsSpeIm2col2dNcSpecialized(int dtype, int kh, int kw, int sh, int sw) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16) &&
        dtype != DType(SpeKernelDType::kInt8)) {
        return false;
    }
    // All three dtypes have these explicit scalar instantiations in
    // scalar/spe_kernel_ext_im2col_2d_nc.cc. An architecture selector's scalar
    // fallback alone does not establish that a template symbol exists.
    static constexpr std::array kGeometries = {
        std::array{ 1, 1, 1, 1 },
        std::array{ 1, 1, 2, 2 },
        std::array{ 3, 3, 1, 1 },
        std::array{ 3, 3, 2, 2 },
        std::array{ 5, 5, 1, 1 },
        std::array{ 5, 5, 2, 2 },
        std::array{ 7, 7, 2, 2 },
        std::array{ 1, 3, 1, 1 },
        std::array{ 3, 1, 1, 1 },
        std::array{ 1, 7, 1, 1 },
        std::array{ 7, 1, 1, 1 }
    };
    for (const auto & geometry : kGeometries) {
        if (geometry == std::array{ kh, kw, sh, sw }) {
            return true;
        }
    }
    return false;
}

SpeKernelNs SelectSpeIm2col2dNcCommonNs(SpeKernelTarget arch, int dtype) {
    // Dtype-keyed only: the geometry travels as runtime arguments, so every
    // instance is one artifact. All three dtypes ride rvv, and the kernel picks
    // its body from the runtime geometry: patch extraction (K == S, no dilation,
    // no padding, single group) runs the tiled body, which measured 1.49-1.95x
    // faster than the reference on K3 for K = 4/8/16/32, while the remaining
    // geometries (dilation, overlap, split views) stay within ~10% behind it
    // (`perf_test` rows `scalar|rvv/spe_im2col_{common,patch}_*`, numbers in
    // doc/benchmark.md). A target without rvv falls back to the scalar
    // reference, which exports the same three.
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8)) };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpePoolNdMaxNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16) &&
        dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_max_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_max_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_max_nc<int8_t>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_max_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_max_nc<_spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_max_nc<int8_t>>();
#endif
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpePoolNdAvgNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat32) && dtype != DType(SpeKernelDType::kFloat16)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_avg_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_avg_nc<_spe_fp16_>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_avg_nc<float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_avg_nc<_spe_fp16_>>();
#endif
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpePoolNdAvgQuantizeNcNs(SpeKernelTarget target, int dtype) {
    if (dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("unregistered ND pooling dtype");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_poolnd_avg_quantize_nc<int8_t>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_poolnd_avg_quantize_nc<int8_t>>();
#endif
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpeGatherNs(SpeKernelTarget target, int element_bytes, int index_dtype) {
    if ((element_bytes != 1 && element_bytes != 2 && element_bytes != 4 && element_bytes != 8) ||
        (index_dtype != DType(SpeKernelDType::kInt32) && index_dtype != DType(SpeKernelDType::kInt64))) {
        throw std::invalid_argument("unregistered Gather element width or index dtype");
    }
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<1, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<2, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<4, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<8, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<1, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<2, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<4, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_gather<8, int64_t>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<1, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<2, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<4, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<8, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<1, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<2, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<4, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_gather<8, int64_t>>();
#endif
    // Capabilities describe the target package, including cross-EPC targets.
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(target, kArtifacts);
}

SpeKernelNs SelectSpeTileCpyNcNs(SpeKernelTarget arch, int dtype, int rank) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 2),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 2) };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, rank);
}

SpeKernelNs SelectSpeResize1dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize1dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

SpeKernelNs SelectSpeResize3dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize3dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

SpeKernelNs SelectSpeResize2dLinearNcNs(SpeKernelTarget arch, int dtype, int nb, int coordinate_mode) {
    // int8 linear stays scalar: the i8->f32 conversion chain costs more than
    // the blend it serves; revisit with a dedicated integer path if profiling
    // asks. Params tuple: (dtype, nb, coordinate_mode).
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode);
}

SpeKernelNs SelectSpeResize2dNearestNcNs(SpeKernelTarget arch,
                                         int             dtype,
                                         int             nb,
                                         int             coordinate_mode,
                                         int             nearest_mode) {
    // Params tuple: (dtype, nb, coordinate_mode, nearest_mode). All dtypes ride
    // rvv — nearest is a contiguous channel copy.
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 1, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 0),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 1, 1),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, coordinate_mode, nearest_mode);
}

// --- v2 row-table window kernels ------------------------------------------------
//
// Params tuple: (dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type). The tables
// mirror the RVV instantiation surfaces exactly (design §10); every other
// shape or an arch without RVV falls back to the scalar v2 reference — never a
// v1 dense-frame kernel, whose ABI the compiler no longer emits.
namespace {
const auto & Conv2dDwArtifacts() {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 7,
                                                        7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 7,
                                                        7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 7,
                                                        7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 7,
                                                        7, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 7, 7,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 7, 7,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 3, 3,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3,
                                                        2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 3, 3,
                                                        2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 5, 5,
                                                        1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5,
                                                        2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 5, 5,
                                                        2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3,
                                                        1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 64, 3, 3,
                                                        1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3,
                                                        3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 3,
                                                        3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3,
                                                        3, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 3,
                                                        3, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 5,
                                                        5, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 5,
                                                        5, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 5,
                                                        5, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 5,
                                                        5, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3,
                                                        3, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 64, 3,
                                                        3, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3,
                                                        3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 3,
                                                        3, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3,
                                                        3, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 3,
                                                        3, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 5,
                                                        5, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 5,
                                                        5, 1, 1, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 5,
                                                        5, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 5,
                                                        5, 2, 2, 1, 1, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3,
                                                        3, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 3,
                                                        3, 1, 1, 2, 2, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP) };
    return kArtifacts;
}
}  // namespace

bool SupportsSpeConv2dDwNcV2(int      dtype,
                             int      nb,
                             int      kh,
                             int      kw,
                             int      sh,
                             int      sw,
                             int      dh,
                             int      dw,
                             uint64_t epilogue_type) {
    const auto   signature = std::make_tuple(dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
    const auto & artifacts = Conv2dDwArtifacts();
    return std::any_of(artifacts.begin(), artifacts.end(),
                       [&](const auto & artifact) { return artifact.params == signature; });
}

SpeKernelNs SelectSpeConv2dDwNcV2Ns(SpeKernelTarget arch,
                                    int             dtype,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw,
                                    uint64_t        epilogue_type) {
    return SelectExtensionKernelArtifact(arch, Conv2dDwArtifacts(), dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
}

SpeKernelNs SelectSpePool2dAvgNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 2, 2, 2, 2, 1, 1,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 7, 7, 2, 2, 1, 1,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 64, 7, 7, 2, 2, 1, 1,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2,
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2,
                 EPILOGUE_TYPE_MINMAXCLIP)
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
}

SpeKernelNs SelectSpePool2dMaxNcV2Ns(SpeKernelTarget arch,
                                     int             dtype,
                                     int             nb,
                                     int             kh,
                                     int             kw,
                                     int             sh,
                                     int             sw,
                                     int             dh,
                                     int             dw,
                                     uint64_t        epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 32, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 2, 2, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 5, 5, 1, 1, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 5, 5, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 7, 7, 2, 2, 1, 1, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), 128, 3, 3, 1, 1, 2, 2, EPILOGUE_TYPE_NONE)
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, nb, kh, kw, sh, sw, dh, dw, epilogue_type);
}

SpeKernelNs SelectSpeMvNs(SpeKernelTarget arch, int dtype, uint64_t epilogue_type, int nb, int kb, bool perm_inner) {
    if (perm_inner) {
        if (kb != 8 ||
            !((dtype == DType(SpeKernelDType::kFloat32) && nb == 16) ||
              (dtype == DType(SpeKernelDType::kFloat16) && nb == 32)) ||
            (epilogue_type != EPILOGUE_TYPE_NONE && epilogue_type != EPILOGUE_TYPE_MINMAXCLIP)) {
            throw std::invalid_argument("unregistered transposed-inner MV weight block");
        }
        static constexpr std::array kRvvPackedArtifacts = {
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_MINMAXCLIP),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
            Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP)
        };
        return SelectExtensionKernelArtifact(arch, kRvvPackedArtifacts, dtype, epilogue_type);
    }

    // The nb/kb parameters are the WEIGHT LAYOUT the compiler provides: the
    // mmt4d-style packed layout (nb=32, kb=8) has exactly one artifact — the
    // ime2 vfwmadot kernel that motivated the layout — and falls back to the
    // scalar reference implementation on archs without the matrix engine, so a
    // row-major kernel never silently consumes packed weights. Row-major
    // (nb=1, kb=1) keeps the original table: ime2 for fp16 (also vfwmadot, but
    // on the unpacked weight), rvv otherwise.
    static constexpr std::array kPackedArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), 32, 8, EPILOGUE_TYPE_MINMAXCLIP)
    };
    if (nb != 1 || kb != 1) {
        return SelectExtensionKernelArtifact(arch, kPackedArtifacts, dtype, nb, kb, epilogue_type);
    }
    static constexpr std::array kArtifacts = {
        // The ime2 fp16 kernel runs the K loop on the matrix engine's
        // vfwmadot; it needs the 1024-bit register shape (vector_info 128).
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_MINMAXCLIP)
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype, epilogue_type);
}

SpeKernelNs SelectSpeMemcpyNs(SpeKernelTarget arch) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, kArtifacts);
}

SpeKernelNs SelectSpeMemcpy2dNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, 1), Artifact(SpeKernelArch::kRvv, 0, 2),
                                               Artifact(SpeKernelArch::kRvv, 0, 4),
                                               Artifact(SpeKernelArch::kRvv, 0, 8) };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpeMemcpy2dQuantizeNs(SpeKernelTarget arch, int in_dtype) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kUInt8)) };
    if (in_dtype != DType(SpeKernelDType::kInt8) && in_dtype != DType(SpeKernelDType::kUInt8)) {
        throw std::invalid_argument("requantization requires int8 storage");
    }
    return SelectKernelArtifact(arch, kArtifacts, in_dtype);
}

SpeKernelNs SelectSpeFillNNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, 1), Artifact(SpeKernelArch::kRvv, 0, 2),
                                               Artifact(SpeKernelArch::kRvv, 0, 4),
                                               Artifact(SpeKernelArch::kRvv, 0, 8) };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpePermuteNs(SpeKernelTarget arch, int bytes) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 0, 1), Artifact(SpeKernelArch::kIme2, 0, 2),
        Artifact(SpeKernelArch::kIme2, 0, 4), Artifact(SpeKernelArch::kRvv, 0, 1),
        Artifact(SpeKernelArch::kRvv, 0, 2),  Artifact(SpeKernelArch::kRvv, 0, 4)
    };
    return SelectKernelArtifact(arch, kArtifacts, bytes);
}

SpeKernelNs SelectSpePackNs(SpeKernelTarget arch,
                            int             bytes,
                            int             mb,
                            int             nb,
                            bool            perm_inner,
                            bool            perm_outer,
                            bool            contiguous_inner) {
    const bool strided_rvv = (bytes == 2 || bytes == 4) && mb == 8 && nb == 8 && !perm_inner && !perm_outer;
    if (!contiguous_inner && !strided_rvv) {
        arch.capabilities = 0;
    }
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kIme2, 128, 1, 16, 16, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 16, 16, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 16, 32, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 1, 32, 16, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 16, 8, false, false),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 8, 16, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 8, 32, true, true),
                                               Artifact(SpeKernelArch::kIme2, 128, 2, 32, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, true, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 8, 8, false, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 16, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 1, 16, 16, false, false),
                                               Artifact(SpeKernelArch::kRvv, 0, 2, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 8, 16, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 16, 16, false, true),
                                               Artifact(SpeKernelArch::kRvv, 32, 2, 16, 16, true, false),
                                               Artifact(SpeKernelArch::kRvv, 0, 4, 8, 8, false, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 4, 8, 8, true, false),
                                               Artifact(SpeKernelArch::kRvv, 32, 4, 8, 16, false, true) };
    return SelectKernelArtifact(arch, kArtifacts, bytes, mb, nb, perm_inner, perm_outer);
}

SpeKernelNs SelectSpeMmt4dNs(SpeKernelTarget arch,
                             int             lhs_dtype,
                             int             rhs_dtype,
                             int             out_dtype,
                             int             mb,
                             int             nb,
                             int             kb,
                             uint64_t        epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_PRELU_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_LEAKYRELU_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD),
        Artifact(SpeKernelArch::kIme2, 128, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 16, 32, 8, EPILOGUE_TYPE_MULSCALAR)
    };
    return SelectKernelArtifact(arch, kArtifacts, lhs_dtype, rhs_dtype, out_dtype, mb, nb, kb, epilogue_type);
}

SpeKernelNs SelectSpeMmt4dTransbNs(SpeKernelTarget arch,
                                   int             lhs_dtype,
                                   int             rhs_dtype,
                                   int             out_dtype,
                                   int             mb,
                                   int             nb,
                                   int             kb,
                                   uint64_t        epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 8, 16, 8, EPILOGUE_TYPE_MULSCALAR),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 DType(SpeKernelDType::kFloat16), 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 16, 8, EPILOGUE_TYPE_MULSCALAR),
        Artifact(SpeKernelArch::kRvv, 32, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 4, 16, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 128, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 DType(SpeKernelDType::kFloat32), 8, 32, 8, EPILOGUE_TYPE_MULSCALAR)
    };
    return SelectKernelArtifact(arch, kArtifacts, lhs_dtype, rhs_dtype, out_dtype, mb, nb, kb, epilogue_type);
}

SpeKernelNs SelectSpeUnaryNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op) {
    static constexpr std::array kArtifacts = {
#define UNARY_ARTIFACT(dtype, op) \
    Artifact(SpeKernelArch::kRvv, 0, DType(dtype), DType(dtype), static_cast<int>(spe_unary_op::op)),
        UNARY_ARTIFACT(SpeKernelDType::kFloat16, Relu) UNARY_ARTIFACT(
            SpeKernelDType::kFloat16, LeakyRelu) UNARY_ARTIFACT(SpeKernelDType::kFloat16,
                                                                Tanh) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Sigmoid)
            UNARY_ARTIFACT(SpeKernelDType::kFloat16, Clip) UNARY_ARTIFACT(
                SpeKernelDType::kFloat16, HardSigmoid) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Swish)
                UNARY_ARTIFACT(SpeKernelDType::kFloat16, HardSwish) UNARY_ARTIFACT(
                    SpeKernelDType::kFloat16, Elu) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Selu)
                    UNARY_ARTIFACT(SpeKernelDType::kFloat16, GeluTanh) UNARY_ARTIFACT(
                        SpeKernelDType::kFloat16, GeluErf) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Exp)
                        UNARY_ARTIFACT(SpeKernelDType::kFloat16, Sqrt) UNARY_ARTIFACT(
                            SpeKernelDType::kFloat16, Reciprocal) UNARY_ARTIFACT(SpeKernelDType::kFloat16, RSqrt)
                            UNARY_ARTIFACT(SpeKernelDType::kFloat16, Abs) UNARY_ARTIFACT(
                                SpeKernelDType::kFloat16, Neg) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Log)
                                UNARY_ARTIFACT(SpeKernelDType::kFloat16, Sin) UNARY_ARTIFACT(
                                    SpeKernelDType::kFloat16, Cos) UNARY_ARTIFACT(SpeKernelDType::kFloat16, Erf)
                                    UNARY_ARTIFACT(SpeKernelDType::kFloat32, Relu) UNARY_ARTIFACT(
                                        SpeKernelDType::kFloat32, LeakyRelu) UNARY_ARTIFACT(SpeKernelDType::kFloat32,
                                                                                            Tanh)
                                        UNARY_ARTIFACT(SpeKernelDType::kFloat32, Sigmoid) UNARY_ARTIFACT(
                                            SpeKernelDType::kFloat32,
                                            Clip) UNARY_ARTIFACT(SpeKernelDType::kFloat32, HardSigmoid)
                                            UNARY_ARTIFACT(SpeKernelDType::kFloat32, Swish) UNARY_ARTIFACT(
                                                SpeKernelDType::kFloat32,
                                                HardSwish) UNARY_ARTIFACT(SpeKernelDType::kFloat32, Elu)
                                                UNARY_ARTIFACT(SpeKernelDType::kFloat32, Selu) UNARY_ARTIFACT(
                                                    SpeKernelDType::kFloat32,
                                                    GeluTanh) UNARY_ARTIFACT(SpeKernelDType::kFloat32, GeluErf)
                                                    UNARY_ARTIFACT(SpeKernelDType::kFloat32, Exp) UNARY_ARTIFACT(
                                                        SpeKernelDType::kFloat32,
                                                        Sqrt) UNARY_ARTIFACT(SpeKernelDType::kFloat32, Reciprocal)
                                                        UNARY_ARTIFACT(SpeKernelDType::kFloat32, RSqrt) UNARY_ARTIFACT(
                                                            SpeKernelDType::kFloat32,
                                                            Abs) UNARY_ARTIFACT(SpeKernelDType::kFloat32, Neg)
                                                            UNARY_ARTIFACT(SpeKernelDType::kFloat32, Log)
                                                                UNARY_ARTIFACT(SpeKernelDType::kFloat32, Sin)
                                                                    UNARY_ARTIFACT(SpeKernelDType::kFloat32, Cos)
                                                                        UNARY_ARTIFACT(SpeKernelDType::kFloat32, Erf)
#undef UNARY_ARTIFACT
                                                                            Artifact(
                                                                                SpeKernelArch::kRvv, 0,
                                                                                DType(SpeKernelDType::kFloat16),
                                                                                DType(SpeKernelDType::kFloat32),
                                                                                static_cast<int>(spe_unary_op::Exp))
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype, op);
}

SpeKernelNs SelectSpeBinaryNs(SpeKernelTarget arch,
                              int             lhs_dtype,
                              int             rhs_dtype,
                              int             out_dtype,
                              int             op,
                              bool            vector_scalar) {
    static constexpr std::array kArtifacts = {
#define BINARY_ARTIFACT(dtype, op, scalar)                                                                          \
    Artifact(SpeKernelArch::kRvv, 0, DType(dtype), DType(dtype), DType(dtype), static_cast<int>(spe_binary_op::op), \
             scalar),
#define BINARY_FP16(op, scalar) BINARY_ARTIFACT(SpeKernelDType::kFloat16, op, scalar)
#define BINARY_FP32(op, scalar) BINARY_ARTIFACT(SpeKernelDType::kFloat32, op, scalar)
        BINARY_FP16(ADD, false) BINARY_FP16(SUB, false) BINARY_FP16(MUL, false) BINARY_FP16(DIV, false) BINARY_FP16(
            MUL_ADD, false) BINARY_FP16(POW, false) BINARY_FP16(ADD, true) BINARY_FP16(SUB, true) BINARY_FP16(MUL, true)
            BINARY_FP16(DIV, true) BINARY_FP16(MUL_ADD, true) BINARY_FP16(POW, true) BINARY_FP16(PReLU, false)
                BINARY_FP16(PReLU, true) BINARY_FP32(ADD, false) BINARY_FP32(SUB, false) BINARY_FP32(MUL, false)
                    BINARY_FP32(DIV, false) BINARY_FP32(MUL_ADD, false) BINARY_FP32(POW, false) BINARY_FP32(ADD, true)
                        BINARY_FP32(SUB, true) BINARY_FP32(MUL, true) BINARY_FP32(DIV, true) BINARY_FP32(MUL_ADD, true)
                            BINARY_FP32(POW, true) BINARY_FP32(PReLU, false) BINARY_FP32(PReLU, true)
#undef BINARY_FP32
#undef BINARY_FP16
#undef BINARY_ARTIFACT
                                Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
                                         DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16),
                                         static_cast<int>(spe_binary_op::MUL), true)
    };
    return SelectKernelArtifact(arch, kArtifacts, lhs_dtype, rhs_dtype, out_dtype, op, vector_scalar);
}

SpeKernelNs SelectSpeReduceMaxCnNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16),
                                                        DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
                                                        DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE) };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype, epilogue_type);
}

SpeKernelNs SelectSpeReduceAvgCnNs(SpeKernelTarget, int, int, uint64_t) {
    return Standard();
}

SpeKernelNs SelectSpeReduceMaxNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16),
                                                        DType(SpeKernelDType::kFloat16), EPILOGUE_TYPE_NONE),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32),
                                                        DType(SpeKernelDType::kFloat32), EPILOGUE_TYPE_NONE) };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype, epilogue_type);
}

SpeKernelNs SelectSpeRmsNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeSkipSimplifiedLayerNormNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeInstanceNormSpatialNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeGroupNormSpatialNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeInstanceNormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeGroupNormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeLayernormQuantizeNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kInt8)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeLayernormNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
        // The scalar reference is what executes on a target without RVV (the
        // x86 JIT host), so it must stay registered for every supported dtype.
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kScalar, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeReduceAvgNcNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 EPILOGUE_TYPE_MINMAXCLIP),
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype, epilogue_type);
}

SpeKernelNs SelectSpeReduceAvgNcExtNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue_type) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 EPILOGUE_TYPE_MINMAXCLIP),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 EPILOGUE_TYPE_MINMAXCLIP),
    };
    return SelectExtensionKernelArtifact(arch, kArtifacts, in_dtype, out_dtype, epilogue_type);
}

SpeKernelNs SelectSpeReduceMaxNcExtNs(SpeKernelTarget arch, int in_dtype, int out_dtype, uint64_t epilogue) {
    static constexpr std::array artifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                 EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                 EPILOGUE_TYPE_NONE),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                 EPILOGUE_TYPE_NONE),
    };
    return SelectExtensionKernelArtifact(arch, artifacts, in_dtype, out_dtype, epilogue);
}

SpeKernelNs SelectSpeSoftmaxExtNs(SpeKernelTarget arch, int dtype) {
    if (dtype != DType(SpeKernelDType::kFloat16) && dtype != DType(SpeKernelDType::kFloat32)) {
        throw std::invalid_argument("softmax requires float16 or float32 storage");
    }
    static constexpr std::array artifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)),
    };
    return SelectExtensionKernelArtifact(arch, artifacts, dtype);
}

SpeKernelNs SelectSpeLogSoftmaxNcNs(SpeKernelTarget arch, int dtype) {
    return SelectSpeSoftmaxExtNs(arch, dtype);
}

SpeKernelNs SelectSpeLogSoftmaxCnNs(SpeKernelTarget arch, int dtype) {
    return SelectSpeLogSoftmaxNcNs(arch, dtype);
}

// Compatibility selectors for Softmax calls in the original SPE namespace.
SpeKernelNs SelectSpeSoftmaxNcNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)) };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeSoftmaxCnNs(SpeKernelTarget arch, int dtype) {
    static constexpr std::array kArtifacts = { Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16)),
                                               Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32)) };
    return SelectKernelArtifact(arch, kArtifacts, dtype);
}

SpeKernelNs SelectSpeCastNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    static constexpr std::array kArtifacts = {
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt64)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kUInt8)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt64)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kUInt8)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt64)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt32)),
        Artifact(SpeKernelArch::kRvv, 0, DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt64))
    };
    return SelectKernelArtifact(arch, kArtifacts, in_dtype, out_dtype);
}

// 2D artifact support is checked before fallback; the public 1D ABI is never selected.
SpeKernelNs SelectSpeUnary2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Ceil)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Celu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softplus)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Softsign)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tan)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sinh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cosh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Floor)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Ceil)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_unary_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Selu)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Exp)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Reciprocal)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::RSqrt)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Neg)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Log)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Sin)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Cos)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        static_cast<int>(spe_unary_op::Erf)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeBinary2DNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt64),
                        static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt32),
                        static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::PReLU)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_binary_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat32), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::SUB)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::DIV)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL_ADD)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::POW)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat16),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat32),
                        DType(SpeKernelDType::kFloat16), static_cast<int>(spe_binary_op::MUL)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeCast2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kBool)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kBool)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt64)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_cast_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kBool)),
        std::make_tuple(DType(SpeKernelDType::kInt64), DType(SpeKernelDType::kBool)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt64)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt64)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeUnary2DQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Abs)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Erf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_unary_2d_quantize instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Relu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::LeakyRelu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Tanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Sigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Clip)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSigmoid)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Swish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::HardSwish)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::Elu)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluTanh)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_unary_op::GeluErf)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32),
                        static_cast<int>(spe_unary_op::Exp)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeBinary2DQuantizeNs(SpeKernelTarget arch, int lhs_dtype, int rhs_dtype, int out_dtype, int op) {
    const auto                  requested        = std::make_tuple(lhs_dtype, rhs_dtype, out_dtype, op);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::MUL)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_binary_2d_quantize instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::PReLU)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::ADD)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8),
                        static_cast<int>(spe_binary_op::MUL)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8),
                        static_cast<int>(spe_binary_op::MUL)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype, int division_dtype) {
    const bool real =
        division_dtype == DType(SpeKernelDType::kFloat32) || division_dtype == DType(SpeKernelDType::kFloat16);
    if (!real || (out_dtype != DType(SpeKernelDType::kInt8) && out_dtype != DType(SpeKernelDType::kUInt8))) {
        throw std::invalid_argument("unsupported ext spe_quantize_2d division instance");
    }
    return SelectSpeQuantize2DNs(arch, in_dtype, out_dtype);
}

SpeKernelNs SelectSpeQuantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt8)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_quantize_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt16)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt32)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat32), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kUInt8)),
        std::make_tuple(DType(SpeKernelDType::kFloat16), DType(SpeKernelDType::kInt8)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeDequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat16)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat16)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_dequantize_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt16), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt32), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat32)),
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kFloat16)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

SpeKernelNs SelectSpeRequantize2DNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const auto                  requested        = std::make_tuple(in_dtype, out_dtype);
    static constexpr std::array scalar_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8)),
    };
    bool supported = false;
    for (const auto & entry : scalar_instances) {
        supported |= entry == requested;
    }
    if (!supported) {
        throw std::invalid_argument("unsupported ext spe_requantize_2d instance");
    }
    static constexpr std::array rvv_instances = {
        std::make_tuple(DType(SpeKernelDType::kInt8), DType(SpeKernelDType::kInt8)),
        std::make_tuple(DType(SpeKernelDType::kUInt8), DType(SpeKernelDType::kUInt8)),
    };
    if (HasRvv(arch)) {
        for (const auto & entry : rvv_instances) {
            if (entry == requested) {
                return { SpeKernelScope::kSpeKernelExt, SpeKernelArch::kRvv };
            }
        }
    }
    return Extension();
}

namespace {
void RetainPointwise2DKernels() {
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Clip>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Selu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Celu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Reciprocal>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::RSqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Neg>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Log>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Softplus>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Softsign>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sin>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Cos>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Tan>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Sinh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Cosh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Floor>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<float, float, spe_unary_op::Ceil>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Celu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softplus>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Softsign>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tan>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sinh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cosh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Floor>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Ceil>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::SUB>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::DIV>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::POW>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::SUB>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::DIV>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL_ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::POW>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_,
                                                                    spe_binary_op::MUL_ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::SUB>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::DIV>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::MUL_ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, float, spe_binary_op::POW>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::SUB>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::DIV>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::MUL_ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int64_t, int64_t, int64_t, spe_binary_op::POW>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::SUB>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::DIV>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::MUL_ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<int32_t, int32_t, int32_t, spe_binary_op::POW>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_binary_2d<float, float, float, spe_binary_op::PReLU>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<uint8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<uint8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<uint8_t, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int32_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int64_t, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int32_t, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int32_t, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int64_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int64_t, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int64_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int32_t, bool>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<int64_t, bool>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<float, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<float, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<_spe_fp16_, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_cast_2d<_spe_fp16_, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::scalar::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<float, int16_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<float, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<float, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<float, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<_spe_fp16_, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_quantize_2d<_spe_fp16_, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<int16_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<int32_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<uint8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<int8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<int8_t, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_dequantize_2d<uint8_t, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_requantize_2d<int8_t, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::scalar::spe_requantize_2d<uint8_t, uint8_t>>();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Clip>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Selu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Reciprocal>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::RSqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Neg>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Log>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Sin>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Cos>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<float, float, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, float, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Clip>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Selu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Exp>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Reciprocal>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::RSqrt>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Abs>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Neg>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Log>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Sin>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Cos>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d<_spe_fp16_, _spe_fp16_, spe_unary_op::Erf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::SUB>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::DIV>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::MUL_ADD>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::POW>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, float, spe_binary_op::PReLU>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::SUB>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::DIV>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::MUL_ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::POW>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d<_spe_fp16_, _spe_fp16_, _spe_fp16_, spe_binary_op::PReLU>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_binary_2d<float, float, _spe_fp16_, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<uint8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<uint8_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<uint8_t, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int32_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int32_t, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int32_t, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int64_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int64_t, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int64_t, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int32_t, bool>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<int64_t, bool>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<float, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<float, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<float, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<_spe_fp16_, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<_spe_fp16_, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_cast_2d<_spe_fp16_, int64_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Clip>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, int8_t, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Relu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::LeakyRelu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Tanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Sigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Clip>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSigmoid>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Swish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::HardSwish>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::Elu>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluTanh>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<uint8_t, uint8_t, spe_unary_op::GeluErf>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_unary_2d_quantize<int8_t, float, spe_unary_op::Exp>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::PReLU>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::ADD>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d_quantize<int8_t, int8_t, int8_t, spe_binary_op::MUL>>();
    RetainKernel<
        &mlir::speir::spekernel_ext::rvv::spe_binary_2d_quantize<uint8_t, uint8_t, uint8_t, spe_binary_op::MUL>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<float, int16_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<float, int32_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<float, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<float, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<_spe_fp16_, uint8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_quantize_2d<_spe_fp16_, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_dequantize_2d<int16_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_dequantize_2d<int32_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_dequantize_2d<uint8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_dequantize_2d<int8_t, float>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_dequantize_2d<int8_t, _spe_fp16_>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_requantize_2d<int8_t, int8_t>>();
    RetainKernel<&mlir::speir::spekernel_ext::rvv::spe_requantize_2d<uint8_t, uint8_t>>();
#endif
}
}  // namespace

void InitSpeKernelContext() {
    RetainPointwise2DKernels();
    RetainScalarKernels();
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    RetainRvvKernels();
    RetainRvvExtensionKernels();
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    RetainIme2Kernels();
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    RetainIme1Kernels();
#endif
}

SpeKernelNs SelectSpeQuantizeNs(SpeKernelTarget arch, int in_dtype, int out_dtype) {
    const bool quantize =
        (in_dtype == DType(SpeKernelDType::kFloat32) || in_dtype == DType(SpeKernelDType::kFloat16)) &&
        out_dtype == DType(SpeKernelDType::kInt8);
    const bool dequantize = (in_dtype == DType(SpeKernelDType::kInt8) || in_dtype == DType(SpeKernelDType::kInt32)) &&
                            out_dtype == DType(SpeKernelDType::kFloat32);
    if (!quantize && !dequantize) {
        throw std::invalid_argument("unsupported public QDQ boundary dtype");
    }
    return { SpeKernelScope::kSpeKernel, HasRvv(arch) ? SpeKernelArch::kRvv : SpeKernelArch::kScalar };
}

SpeKernelNs SelectSpeBinaryQuantizeNs(SpeKernelTarget arch, int lhs, int rhs, int out, int op, bool vector_scalar) {
    if (lhs != DType(SpeKernelDType::kInt8) || rhs != lhs || out != lhs ||
        (op != static_cast<int>(spe_binary_op::ADD) && op != static_cast<int>(spe_binary_op::MUL))) {
        throw std::invalid_argument("unsupported quantized binary artifact");
    }
    static constexpr std::array artifacts = {
        Artifact(SpeKernelArch::kRvv, 0, static_cast<int>(spe_binary_op::ADD), false),
        Artifact(SpeKernelArch::kRvv, 0, static_cast<int>(spe_binary_op::ADD), true),
        Artifact(SpeKernelArch::kRvv, 0, static_cast<int>(spe_binary_op::MUL), false),
        Artifact(SpeKernelArch::kRvv, 0, static_cast<int>(spe_binary_op::MUL), true)
    };
    return SelectKernelArtifact(arch, artifacts, op, vector_scalar);
}

SpeKernelNs SelectSpeUnaryQuantizeNs(SpeKernelTarget arch, int in, int out, int op) {
    if (in != DType(SpeKernelDType::kInt8) || out != in ||
        (op != static_cast<int>(spe_unary_op::Swish) && op != static_cast<int>(spe_unary_op::HardSwish) &&
         op != static_cast<int>(spe_unary_op::Sigmoid))) {
        throw std::invalid_argument("unsupported quantized unary artifact");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeColScaleNs(SpeKernelTarget, int in_dtype, int out_dtype) {
    if (in_dtype != DType(SpeKernelDType::kFloat32) || out_dtype != in_dtype) {
        throw std::invalid_argument("col_scale requires f32 input and output scales");
    }
    return Extension();
}

SpeKernelNs SelectSpeColsumColscaleHpNs(SpeKernelTarget, int in_dtype, int out_dtype) {
    if (in_dtype != DType(SpeKernelDType::kInt8) || out_dtype != DType(SpeKernelDType::kFloat16)) {
        throw std::invalid_argument("colsum_colscale_hp requires int8 weights and fp16 parameters");
    }
    return Extension();
}

SpeKernelNs SelectSpeColsumNs(SpeKernelTarget, int dtype) {
    if (dtype != DType(SpeKernelDType::kInt8)) {
        throw std::invalid_argument("colsum requires int8 weights");
    }
    return Extension();
}

SpeKernelNs SelectSpeReduceAvgQuantizeNcNs(SpeKernelTarget arch, int in_dtype, int dtype, uint64_t epilogue) {
    const auto expected =
        dtype == DType(SpeKernelDType::kInt8) ? EPILOGUE_TYPE_MINMAXCLIP_REQUANT : EPILOGUE_TYPE_MINMAXCLIP_DEQUANT;
    if (in_dtype != DType(SpeKernelDType::kInt8) || epilogue != expected) {
        throw std::invalid_argument("quantized reduce-average requires int8 input and matching output epilogue");
    }
    if (dtype != DType(SpeKernelDType::kInt8) && dtype != DType(SpeKernelDType::kFloat32) &&
        dtype != DType(SpeKernelDType::kFloat16)) {
        throw std::invalid_argument("unsupported quantized reduce-average output");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeReduceSumQuantizeNcNs(SpeKernelTarget arch, int input, int output, uint64_t epilogue) {
    if (input != DType(SpeKernelDType::kInt8) || output != DType(SpeKernelDType::kInt8) ||
        epilogue != EPILOGUE_TYPE_MINMAXCLIP_REQUANT) {
        throw std::invalid_argument("quantized reduce-sum requires int8 and MINMAXCLIP_REQUANT");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpePool2dAvgQuantizeNcV2Ns(SpeKernelTarget arch,
                                             int             dtype,
                                             int             nb,
                                             int             kh,
                                             int             kw,
                                             int             sh,
                                             int             sw,
                                             int             dh,
                                             int             dw,
                                             uint64_t        epilogue) {
    const bool dense = dh == 1 && dw == 1 && kh == kw && sh == sw &&
                       ((kh == 2 && sh == 2) || ((kh == 3 || kh == 5) && (sh == 1 || sh == 2)) || (kh == 7 && sh == 2));
    const bool dilated = kh == 3 && kw == 3 && sh == 1 && sw == 1 && dh == 2 && dw == 2;
    if (dtype != DType(SpeKernelDType::kInt8) || (nb != 32 && nb != 128) || !(dense || dilated) ||
        (epilogue != EPILOGUE_TYPE_NONE && epilogue != EPILOGUE_TYPE_MINMAXCLIP)) {
        throw std::invalid_argument("unsupported quantized average-pool geometry");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
    return SelectExtensionKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeIm2colPack2dNs(SpeKernelTarget arch,
                                    int             bytes,
                                    int             mb,
                                    int             nb,
                                    int             kh,
                                    int             kw,
                                    int             sh,
                                    int             sw,
                                    int             dh,
                                    int             dw) {
    if (bytes != 1 || sh != 2 || sw != 2 || dh != 1 || dw != 1) {
        throw std::invalid_argument("unsupported fused im2col-pack blocking or geometry");
    }
    if (mb == 8 && nb == 8 && ((kh == 3 && kw == 4) || (kh == 6 && kw == 6) || (kh == 7 && kw == 8))) {
        if (kh == 3) {
            static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 0) };
            return SelectKernelArtifact(arch, artifacts);
        }
        // The existing 7x8 implementation is restricted to VLEN256.
        if (kh == 7) {
            static constexpr std::array artifacts = { Artifact(SpeKernelArch::kRvv, 32) };
            return SelectKernelArtifact(arch, artifacts);
        }
        return Standard();
    }
    if ((mb != 16 && mb != 32) || nb != 16 || !((kh == 3 && kw == 4) || ((kh == 6 || kh == 7) && kw == 8))) {
        throw std::invalid_argument("unsupported fused im2col-pack kernel shape");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme2, 128) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs
SelectSpeMmt4dQuantizeNs(SpeKernelTarget arch, int lhs, int rhs, int out, int mb, int nb, int kb, uint64_t epilogue) {
    if (lhs == DType(SpeKernelDType::kInt8) && rhs == lhs && mb == 8 && nb == 16 && kb == 8) {
        const bool integer = out == DType(SpeKernelDType::kInt32) && epilogue == EPILOGUE_TYPE_NONE;
        const bool requant = out == lhs && (epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                                            epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT ||
                                            epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT);
        const bool dequant = (out == DType(SpeKernelDType::kFloat32) || out == DType(SpeKernelDType::kFloat16)) &&
                             epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
        if (!integer && !requant && !dequant) {
            throw std::invalid_argument("unsupported narrow quantized MMT4D artifact");
        }
        static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme1, 32) };
        return SelectKernelArtifact(arch, artifacts);
    }
    // Blocking and epilogue are one instantiation contract, not independent
    // choices: ordinary requantization is m16, while HP requantization is m32.
    const bool integer  = mb == 16 && epilogue == EPILOGUE_TYPE_NONE && out == DType(SpeKernelDType::kInt32);
    const bool ordinary = mb == 16 && (epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT ||
                                       epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT);
    const bool hp       = mb == 32 && (epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT ||
                                 epilogue == EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_INPLACE_ADD_REQUANT);
    const bool dequant  = mb == 16 && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT &&
                         (out == DType(SpeKernelDType::kFloat16) || out == DType(SpeKernelDType::kFloat32));
    if (lhs != DType(SpeKernelDType::kInt8) || rhs != lhs || nb != 32 || kb != 16 ||
        !(((ordinary || hp) && out == lhs) || dequant || integer)) {
        throw std::invalid_argument("unsupported quantized MMT4D artifact");
    }
    static constexpr std::array artifacts = { Artifact(SpeKernelArch::kIme2, 128) };
    return SelectKernelArtifact(arch, artifacts);
}

SpeKernelNs SelectSpeDirectConv2dQuantizeNs(SpeKernelTarget arch,
                                            int             dtype,
                                            int             out_dtype,
                                            int             mb,
                                            int             nb,
                                            int             kb,
                                            int             kh,
                                            int             kw,
                                            int             sh,
                                            int             sw,
                                            int             epilogue) {
    const bool requant =
        out_dtype == DType(SpeKernelDType::kInt8) && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT;
    const bool dequant =
        out_dtype == DType(SpeKernelDType::kFloat32) && epilogue == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT;
    const bool k1 = mb == 8 && nb == 16 && kb == 8 && (requant || dequant) &&
                    ((kh == 3 && kw == 3 && sh == sw && (sw == 1 || sw == 2)) ||
                     (kh == 1 && (kw == 3 || kw == 5 || kw == 7 || kw == 11) && sh == 1 && sw == 1));
    const bool k3 = mb == 16 && nb == 32 && kb == 16 && requant && kh == kw && sh == sw &&
                    ((kw == 3 && (sw == 1 || sw == 2)) || (kw == 5 && sw == 1) || (kw == 7 && sw == 2));
    if (dtype != DType(SpeKernelDType::kInt8) || (!k1 && !k3)) {
        throw std::invalid_argument("unregistered quantized DirectConv tuple");
    }
    if (k1 && SupportsKernelArch(arch, SpeKernelArch::kIme1, 32)) {
        return Standard(SpeKernelArch::kIme1);
    }
    if (k3 && SupportsKernelArch(arch, SpeKernelArch::kIme2, 128)) {
        return Standard(SpeKernelArch::kIme2);
    }
    if (k3 && kw == 5) {
        throw std::invalid_argument("DirectConv 5x5 requires the IME2 artifact");
    }
    return Standard();
}

std::string SpeKernelArtifactsCaps() {
    std::string caps;
    auto        append = [&caps](const char * name) {
        if (!caps.empty()) {
            caps += ",";
        }
        caps += name;
    };
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_RVV)
    append("rvv");
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME1)
    append("ime1");
#endif
#if defined(SPINE_KERNEL_ARTIFACTS_HAS_IME2)
    append("ime2");
#endif
    if (caps.empty()) {
        caps = "scalar";
    }
    return caps;
}

}  // namespace backends
}  // namespace cinn
