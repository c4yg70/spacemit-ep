// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_dense_impl.h"

#include "backend/default_legacy/impl/spine_compute_dense_analysis.h"
#include "backend/default_legacy/impl/spine_compute_dense_schedule_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"
#include "utils/node_helper.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

// Set Scale for [group, nc, nb]
void SpineGemmDispatchMMT4D::InitDenseQuantParameters(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      SpineOperator *                   operator_impl,
                                                      int64_t                           group,
                                                      bool                              enable_fp16_epilogue) {
    if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
    } else {
        return;
    }

    enable_fp16_epilogue = enable_fp16_epilogue && (!subgraph_executor.GetCompileOptions()->disable_float16_epilogue);

    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    if (operator_impl->IsStaticQuantized()) {
        if (!feature_tensor_pkg.per_tensor) {
            throw std::invalid_argument("feature per_tensor must be true");
        }

        if (!output_tensor_pkg.per_tensor) {
            throw std::invalid_argument("output per_tensor must be true");
        }
    }

    auto * weight_scale_data = weight_tensor_pkg.scale->GetBuffer<float>();
    auto   weight_scale_size = weight_tensor_pkg.scale_size;
    auto   feature_scale     = feature_tensor_pkg.scale_value;
    auto   output_scale      = output_tensor_pkg.scale_value;

    if (operator_impl->IsStaticQuantized() && enable_fp16_epilogue) {
        fp16_epilogue = enable_fp16_epilogue;

        for (int64_t i = 0; i < weight_scale_size; i++) {
            float requant_scale = weight_scale_data[i] * feature_scale / output_scale;
            if (!::spacemit::utils::IsInt8HpRequantScaleSafe(requant_scale, gemm_k)) {
                fp16_epilogue = false;
                break;
            }
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            fp16_epilogue = fused_with_binary > 0 || fp16_epilogue;
        }
    }

    const size_t kernel_col_sum_alloc_size =
        sizeof(int32_t) * group * ::spacemit::utils::ceil_align(gemm_n, int64_t{ 64 });

    auto * temp_allocate_buffer =
        reinterpret_cast<int8_t *>(subgraph_executor.AllocateData(kernel_col_sum_alloc_size * 2));
    kernel_col_sum = reinterpret_cast<int32_t *>(temp_allocate_buffer);
    memset(kernel_col_sum, 0, kernel_col_sum_alloc_size);

    kernel_col_zp = reinterpret_cast<int32_t *>(temp_allocate_buffer + kernel_col_sum_alloc_size);
    memset(kernel_col_zp, 0, kernel_col_sum_alloc_size);
}

void SpineGemmDispatchMMT4D::SetDenseEpilogue(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor & feature_tensor_pkg,
                                              SpineOperatorPackedTensor & weight_tensor_pkg,
                                              SpineOperatorPackedTensor & output_tensor_pkg,
                                              SpineOperatorPackedTensor * bias_tensor_pkg,
                                              SpineOperatorPackedTensor * binary_tensor_pkg,
                                              void *                      weight_src_data,
                                              int64_t                     group,
                                              void *                      epilogue_raw) {
    if (epilogue_raw == nullptr) {
        return;
    }
    auto * epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue_raw);
    auto   weight_type   = weight_tensor_pkg.tensor->tensor_info.data_type;
    auto * weight_data   = weight_src_data != nullptr ? weight_src_data : weight_tensor_pkg.tensor->GetBufferRaw();

    auto    bias_type = SpineDType::kUndefined;
    float * bias_ptr  = nullptr;
    int64_t bias_size = 0;
    if (bias_tensor_pkg) {
        bias_type = bias_tensor_pkg->tensor->tensor_info.data_type;
        bias_ptr  = bias_tensor_pkg->tensor->GetBuffer<float>();
        bias_size = ::spacemit::core::ShapeSize(bias_tensor_pkg->tensor->tensor_info.shape);
    }

    int64_t       gemm_n_stride     = gemm_k * b_byte_size;
    int64_t       gemm_group_stride = gemm_n_stride * gemm_n;
    const int64_t nc                = gemm_n == 1 ? 1 : ::spacemit::utils::ceil_divide(gemm_n, nb);

    if (weight_tensor_pkg.scale) {
        // For quantization
        auto * weight_scale_data = weight_tensor_pkg.scale->GetBuffer<float>();
        auto   weight_scale_size = weight_tensor_pkg.scale_size;
        auto * weight_zp_data    = weight_tensor_pkg.zero_point->GetBufferRaw();
        auto   weight_zp_size    = weight_tensor_pkg.zero_point_size;

        auto feature_zp    = feature_tensor_pkg.zero_point_value;
        auto weight_zp     = weight_tensor_pkg.zero_point_value;
        auto output_zp     = output_tensor_pkg.zero_point_value;
        auto feature_scale = feature_tensor_pkg.scale_value;
        auto output_scale  = output_tensor_pkg.scale_value;

        if (fused_with_binary > 0 && binary_tensor_pkg) {
            auto rhs_scale      = binary_tensor_pkg->scale_value;
            auto rhs_zero_point = binary_tensor_pkg->zero_point_value;

            epilogue_args->parameters.InplaceAddOrMul.rhs_scale      = rhs_scale;
            epilogue_args->parameters.InplaceAddOrMul.rhs_zero_point = rhs_zero_point;
            epilogue_args->parameters.InplaceAddOrMul.out_scale      = 1.0f / output_scale;
            epilogue_args->parameters.InplaceAddOrMul.out_zero_point = output_zp;

            output_scale = 1.0f;
            output_zp    = 0;
        }

        epilogue_args->parameters.ReQuantAndDeQuant.zero_point = output_zp;

        if (!weight_tensor_pkg.tensor->IsConstant()) {
            return;
        }

        if (static_quantized && weight_zp != 0) {
            throw std::invalid_argument("weight zero point must be 0");
        }

        // 分组处理
        for (int64_t gidx = 0; gidx < group; ++gidx) {
            int64_t weight_scale_offset = weight_scale_size > 1 ? gidx * gemm_n : 0;
            int64_t bias_offset         = bias_ptr ? gidx * gemm_n : 0;
            // int8 权重按列求和和计算
            if (weight_type == SpineDType::kInt8) {
                auto * weight_zp_ptr = reinterpret_cast<int8_t *>(weight_zp_data);
                if (weight_zp_size > 1) {
                    weight_zp_ptr += gidx * gemm_n;
                }
                SpineGemmColSumNK<int8_t>(reinterpret_cast<int8_t *>((intptr_t) weight_data + gidx * gemm_group_stride),
                                          gemm_n_stride, b_byte_size, kernel_col_sum + gidx * nc * nb, gemm_n, gemm_k,
                                          nb, kb, weight_zp);
                // 权重零点值按分块布局重新组织
                for (int64_t nci = 0; nci < nc; nci++) {
                    for (int64_t nbi = 0; nbi < nb; nbi++) {
                        auto kernel_col_zp_val = 0;
                        if ((nci * nb + nbi) < gemm_n) {
                            kernel_col_zp_val = weight_zp_size > 1 ? weight_zp_ptr[nci * nb + nbi] : weight_zp;
                        }
                        kernel_col_zp[gidx * nc * nb + nci * nb + nbi] = kernel_col_zp_val;
                    }
                }
            } else {
                SPINE_THROW_EX("weight type {0} is not supported for quantization",
                               ::spacemit::core::SpineDTypeToString(weight_type));
            }

            if (fp16_epilogue) {
                SpineGemmEpilogue<_spe_fp16_>(epilogue_args, weight_scale_data + weight_scale_offset, weight_scale_size,
                                              bias_ptr + bias_offset, bias_size, kernel_col_sum + gidx * nc * nb,
                                              gidx * nc * nb, gemm_n, nb, feature_scale, feature_zp, output_scale,
                                              output_zp);
            } else {
                SpineGemmEpilogue<float>(epilogue_args, weight_scale_data + weight_scale_offset, weight_scale_size,
                                         bias_ptr + bias_offset, bias_size, kernel_col_sum + gidx * nc * nb,
                                         gidx * nc * nb, gemm_n, nb, feature_scale, feature_zp, output_scale,
                                         output_zp);
            }
        }
    } else if (bias_type == SpineDType::kFloat32) {
        for (int64_t gidx = 0; gidx < group; ++gidx) {
            int64_t bias_offset = bias_ptr ? gidx * gemm_n : 0;
            SpineGemmEpilogueFp<float, float>(epilogue_args, bias_ptr + bias_offset, bias_size, gidx * nc * nb, gemm_n,
                                              nb);
        }
    } else if (bias_type == SpineDType::kFloat16) {
        for (int64_t gidx = 0; gidx < group; ++gidx) {
            int64_t bias_offset = bias_ptr ? gidx * gemm_n : 0;
            SpineGemmEpilogueFp<_spe_fp16_, float>(epilogue_args,
                                                   reinterpret_cast<_spe_fp16_ *>(bias_ptr) + bias_offset, bias_size,
                                                   gidx * nc * nb, gemm_n, nb);
        }
    } else {
        for (int64_t gidx = 0; gidx < group; ++gidx) {
            SpineGemmEpilogueFp<float, float>(epilogue_args, bias_ptr, bias_size, gidx * nc * nb, gemm_n, nb);
        }
    }
}

void SpineGemmDispatchMMT4D::InitDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl,
                                               int64_t                           group) {
    auto & weight_tensor_pkg         = operator_impl->GetInputTensor(1);
    auto * packed_weight_tensor      = weight_tensor_pkg.tensor;
    auto & packed_weight_tensor_info = packed_weight_tensor->packed_tensor_info;

    const int64_t nc = ::spacemit::utils::ceil_divide(gemm_n, nb);
    const int64_t kc = ::spacemit::utils::ceil_divide(gemm_k, kb);

    packed_weight_tensor_info.data_type = weight_tensor_pkg.tensor->tensor_info.data_type;
    packed_weight_tensor_info.shape     = { group, nc, kc, nb, kb };

    b_block_ptr.SetDim(0, nc);
    b_block_ptr.SetDim(1, kc);

    b_block_ptr.SetStride(1, b_byte_size * kb * nb);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * kc);

    auto is_quantized = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();

    const int64_t epilogue_byte_size         = fp16_epilogue && is_quantized ? sizeof(uint16_t) : sizeof(float);
    const int64_t epilogue_item_size         = fp16_epilogue && is_quantized ? 2 : (is_quantized ? 3 : 1);
    const int64_t packed_epilogue_blk_stride = epilogue_byte_size * nb * epilogue_item_size;
    int64_t       packed_weight_size         = group * nc * packed_epilogue_blk_stride;

    if (weight_tensor_pkg.tensor->IsConstant()) {
        packed_weight_size += group * b_block_ptr.Stride(0) * b_block_ptr.Dim(0);
    }

    auto * packed_buffer_alloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));
    auto * epilogue_args = new mlir::speir::spekernel::spe_epilogue_params_t<float>();
    operator_impl->SetKernelEpilogue(reinterpret_cast<uint8_t *>(epilogue_args));

    if (is_quantized) {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = fp16_epilogue ? 0 : epilogue_offset[0] + nb * epilogue_byte_size;
        epilogue_offset[2] = epilogue_offset[1] + nb * epilogue_byte_size;
    } else {
        epilogue_offset[0] = 0;
        epilogue_offset[1] = 0;
        epilogue_offset[2] = 0;
    }

    // weight
    if (weight_tensor_pkg.tensor->IsConstant()) {
        weight_tensor_pkg.tensor->SetPackedBufferRaw(packed_buffer_alloc,
                                                     b_block_ptr.Stride(0) * b_block_ptr.Dim(0) * group);

        b_block_ptr.SetAddress(packed_buffer_alloc);
        packed_buffer_alloc += b_block_ptr.Stride(0) * b_block_ptr.Dim(0) * group;
    }

    epilogue_buffer      = packed_buffer_alloc;
    epilogue_buffer_size = packed_epilogue_blk_stride * b_block_ptr.Dim(0) * group;
    // col sum
    epilogue_args->parameters.MMT4D.cols_sum =
        fp16_epilogue ? nullptr : reinterpret_cast<int32_t *>((intptr_t) epilogue_buffer + epilogue_offset[0]);
    epilogue_args->parameters.MMT4D.cols_sum_stride_0 = packed_epilogue_blk_stride;
    epilogue_args->parameters.MMT4D.cols_sum_stride_1 = epilogue_byte_size;
    // scale
    epilogue_args->parameters.ReQuantAndDeQuant.scale =
        reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[1]);
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_0 = packed_epilogue_blk_stride;
    epilogue_args->parameters.ReQuantAndDeQuant.scale_stride_1 = epilogue_byte_size;

    // bias
    bool hasBias = operator_impl->InputTensorCount() > 2 || fp16_epilogue;

    epilogue_args->parameters.AddBias.bias =
        hasBias ? reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[2]) : 0;
    epilogue_args->parameters.AddBias.bias_stride_0 = hasBias ? packed_epilogue_blk_stride : 0;
    epilogue_args->parameters.AddBias.bias_stride_1 = hasBias ? epilogue_byte_size : 0;
}

void SpineGemmDispatchMMT4D::RecompileDenseEpilogue(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                    SpineOperator *                   operator_impl,
                                                    int64_t                           group) {
    if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
        const size_t kernel_col_sum_alloc_size =
            sizeof(int32_t) * group * ::spacemit::utils::ceil_align(gemm_n, int64_t{ 64 });
        if (kernel_col_sum) {
            subgraph_executor.ReleaseData(kernel_col_sum);
            kernel_col_sum = nullptr;
        }
        auto * temp_allocate_buffer =
            reinterpret_cast<int8_t *>(subgraph_executor.AllocateData(kernel_col_sum_alloc_size * 2));
        kernel_col_sum = reinterpret_cast<int32_t *>(temp_allocate_buffer);
        memset(kernel_col_sum, 0, kernel_col_sum_alloc_size);

        kernel_col_zp = reinterpret_cast<int32_t *>(temp_allocate_buffer + kernel_col_sum_alloc_size);
        memset(kernel_col_zp, 0, kernel_col_sum_alloc_size);
    }
    auto & weight_tensor_pkg         = operator_impl->GetInputTensor(1);
    auto * packed_weight_tensor      = weight_tensor_pkg.tensor;
    auto & packed_weight_tensor_info = packed_weight_tensor->packed_tensor_info;
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());

    const int64_t nc = ::spacemit::utils::ceil_divide(gemm_n, nb);
    const int64_t kc = ::spacemit::utils::ceil_divide(gemm_k, kb);

    packed_weight_tensor_info.data_type = weight_tensor_pkg.tensor->tensor_info.data_type;
    packed_weight_tensor_info.shape     = { group, nc, kc, nb, kb };

    auto          is_quantized       = operator_impl->IsDynamicQuantized() || operator_impl->IsStaticQuantized();
    const int64_t epilogue_byte_size = fp16_epilogue && is_quantized ? sizeof(uint16_t) : sizeof(float);
    const int64_t epilogue_item_size = fp16_epilogue && is_quantized ? 2 : (is_quantized ? 3 : 1);
    const int64_t packed_epilogue_blk_stride = epilogue_byte_size * nb * epilogue_item_size;
    int64_t       packed_weight_size         = group * nc * packed_epilogue_blk_stride;

    if (packed_mmz_buffer_realloc) {
        subgraph_executor.ReleaseData(packed_mmz_buffer_realloc, ::spacemit::core::SpineMemoryType::MMZ);
        packed_mmz_buffer_realloc = nullptr;
        epilogue_buffer           = nullptr;
    }
    auto * packed_buffer_realloc = reinterpret_cast<uint8_t *>(
        subgraph_executor.AllocateData(packed_weight_size, ::spacemit::core::SpineMemoryType::MMZ));

    packed_mmz_buffer_realloc = packed_buffer_realloc;
    epilogue_buffer           = packed_buffer_realloc;
    epilogue_buffer_size      = packed_epilogue_blk_stride * b_block_ptr.Dim(0) * group;
    // col sum
    epilogue_args->parameters.MMT4D.cols_sum =
        fp16_epilogue ? nullptr : reinterpret_cast<int32_t *>((intptr_t) epilogue_buffer + epilogue_offset[0]);
    // scale
    epilogue_args->parameters.ReQuantAndDeQuant.scale =
        reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[1]);
    // bias
    bool hasBias = operator_impl->InputTensorCount() > 2 || fp16_epilogue;
    epilogue_args->parameters.AddBias.bias =
        hasBias ? reinterpret_cast<float *>((intptr_t) epilogue_buffer + epilogue_offset[2]) : 0;
}

void SpineGemmDispatchMMT4D::SetMMT4DKernelConfig(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                  SpineOperator *                   operator_impl) {
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);
    auto   feature_type       = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto   output_type        = output_tensor_pkg.tensor->tensor_info.data_type;
    auto   weight_type        = weight_tensor_pkg.tensor->tensor_info.data_type;

    if (weight_type == SpineDType::kFloat32) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 8;
            mb = 8;
            nb = 32;
        }
    } else if (weight_type == SpineDType::kFloat16) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            kb = 8;
            mb = 16;
            nb = 32;
        }
    } else if (weight_type == SpineDType::kInt8) {
        if (vlen == 256) {
            kb = 8;
            mb = 8;
            nb = 16;
        } else if (vlen == 1024) {
            if (fp16_epilogue) {
                kb = 16;
                mb = 32;
                nb = 32;
            } else {
                kb = 16;
                mb = 16;
                nb = 32;
            }
        } else {
            kb = 8;
            mb = 8;
            nb = 16;
        }
    }

    SPINE_EXPECT(kb * mb * nb != 0, "cannot find kernel config for this vlen {0} and weight type {1}.", vlen,
                 ::spacemit::core::SpineDTypeToString(weight_type));
}

void SpineGemmDispatchMMT4D::SetMMT4DTile(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl_raw,
                                          int64_t                           gemm_m,
                                          int64_t                           thread_num) {
    auto *        operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    const int64_t tcm_size      = subgraph_executor.GetSharedMemSize();

    const int64_t per_m_packed_feature_size = ::spacemit::utils::ceil_align(gemm_k, kb) * a_byte_size;
    const int64_t per_nc_packed_weight_size = b_block_ptr.Stride(0);
    const int64_t nc                        = ::spacemit::utils::ceil_divide(gemm_n, nb);

    packed_a_to_tcm = false;
    packed_b_to_tcm = false;

    auto a_to_tcm_size = [&](int64_t cur_m, int64_t cur_k) {
        return ::spacemit::utils::ceil_align(cur_m * per_m_packed_feature_size, int64_t{ SPINE_CACHE_LINE });
    };
    auto b_to_tcm_size = [&](int64_t cur_n, int64_t cur_k) {
        return ::spacemit::utils::ceil_align(::spacemit::utils::ceil_divide(cur_n, nb) * per_nc_packed_weight_size,
                                             int64_t{ SPINE_CACHE_LINE });
    };

    int64_t tcm_remaining_size = 0;
    if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
        tcm_remaining_size = ::spacemit::utils::ceil_align(epilogue_buffer_size, int64_t{ 4 * 1024 });
    }

    auto matmul_analysis =
        MatMulTileAnalysis(gemm_m, gemm_n, ::spacemit::utils::ceil_align(gemm_k, kb), thread_num, a_to_tcm_size,
                           b_to_tcm_size, tcm_size - tcm_remaining_size, subgraph_executor.GetCoreArchID());

    MatMulTileConfig tile_config{ mb, nb, kb, 0, 0 };
    matmul_analysis.BestTileConfig(tile_config);

    gemm_m_tile   = tile_config.m_tile;
    gemm_n_tile   = tile_config.n_tile;
    gemm_m_thread = tile_config.m_thread;
    gemm_n_thread = tile_config.n_thread;

    packed_b_buffer_size = per_nc_packed_weight_size * ::spacemit::utils::ceil_divide(gemm_n_tile, nb);
    packed_a_buffer_size = per_m_packed_feature_size * gemm_m_tile;

    if (packed_b_buffer_size <= tcm_size) {
        packed_b_to_tcm = true;
    }

    extra_tcm_size = tcm_size - packed_b_buffer_size;
    if (packed_a_buffer_size <= extra_tcm_size) {
        packed_a_to_tcm = true;
        extra_tcm_size -= packed_a_buffer_size;
    }

    int64_t tcm_offset = 0;

    if (packed_b_to_tcm) {
        packed_b_offset = tcm_offset;
        tcm_offset += packed_b_buffer_size;
    }

    if (packed_a_to_tcm) {
        packed_a_offset = tcm_offset;
        tcm_offset += packed_a_buffer_size;
    }

    extra_tcm_offset = tcm_offset;
}

void SpineGemmDispatchMMT4D::SetGemmShapeInfo(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl_raw) {
    auto * operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor    = operator_impl->GetInputTensor(0);
    auto & weight_tensor     = operator_impl->GetInputTensor(1);
    auto & feature_shape     = feature_tensor.tensor->tensor_info.shape;
    auto & weight_shape      = weight_tensor.tensor->tensor_info.shape;
    auto   weight_shape_size = ::spacemit::core::ShapeSize(weight_shape);

    gemm_k = feature_shape[feature_shape.size() - 1];

    if (transB) {
        gemm_n = weight_shape.size() > 1 ? weight_shape[weight_shape.size() - 2] : 1;
    } else {
        gemm_n = weight_shape.size() > 1 ? weight_shape[weight_shape.size() - 1] : 1;
    }

    gemm_batch = weight_shape_size / (gemm_n * gemm_k);
}

void SpineGemmDispatchMMT4D::SetFunctionPackB(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl,
                                              const uint64_t                    pack_core_info_u64) {
    auto & weight_tensor_pkg = operator_impl->GetInputTensor(1);
    auto   weight_type       = weight_tensor_pkg.tensor->tensor_info.data_type;

    if (weight_type == SpineDType::kInt8) {
        pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size, b_byte_size,
                                                                        nb, kb, false, false);
    } else if (weight_type == SpineDType::kFloat16) {
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size,
                                                                            b_byte_size, nb, kb, true, false);
        } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size,
                                                                            b_byte_size, nb, kb, false, false);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else if (weight_type == SpineDType::kFloat32) {
        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size,
                                                                            b_byte_size, nb, kb, true, false);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else {
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

void SpineGemmDispatchMMT4D::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                      SpineOperator *                   operator_impl_raw) {
    SpineDenseDispatch::Dispatch(subgraph_executor, operator_impl_raw);

    auto * operator_impl      = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl->GetOutputTensor(0);

    auto feature_type = feature_tensor_pkg.tensor->tensor_info.data_type;
    auto weight_type  = weight_tensor_pkg.tensor->tensor_info.data_type;
    auto output_type  = output_tensor_pkg.tensor->tensor_info.data_type;

    SetGemmShapeInfo(subgraph_executor, operator_impl_raw);
    InitDenseQuantParameters(subgraph_executor, operator_impl, gemm_batch,
                             !dynamic_quantized && weight_tensor_pkg.tensor->IsConstant());
    SetMMT4DKernelConfig(subgraph_executor, operator_impl);

    uint64_t pack_zp_temp = 0;
    if (weight_type == SpineDType::kInt8) {
        *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = weight_tensor_pkg.zero_point_value;
    } else if (weight_type == SpineDType::kFloat16) {
        *(reinterpret_cast<_spe_fp16_ *>(&pack_zp_temp)) = (_spe_fp16_) 0.0f;
    } else if (weight_type == SpineDType::kFloat32) {
        *(reinterpret_cast<float *>(&pack_zp_temp)) = 0.0f;
    } else {
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::SpineDTypeToString(weight_type));
    }

    // pre reorder weight. Constant B with gemm_batch>1 is [batch, K, N]; pack every
    // batch. Packing only the first [K, N] slice leaves the rest as garbage and
    // breaks rank>2 MatMul when B is an initializer (RF-DETR decoder attn@V).
    auto *        weight_src_data   = reinterpret_cast<int8_t *>(weight_tensor_pkg.tensor->GetBufferRaw());
    const int64_t per_batch_b_bytes = gemm_n * gemm_k * b_byte_size;
    if (weight_tensor_pkg.tensor->IsConstant() && !transB) {
        subgraph_executor.AllocateWorkspaceBuffer(gemm_batch * per_batch_b_bytes);
        auto * weight_src_data_temp = reinterpret_cast<int8_t *>(subgraph_executor.GetWorkspaceBuffer());
        for (int64_t b = 0; b < gemm_batch; ++b) {
            auto * src = weight_src_data + b * per_batch_b_bytes;
            auto * dst = weight_src_data_temp + b * per_batch_b_bytes;
            switch (weight_type) {
                case SpineDType::kInt8:
                    SpineReorderConvFilter<int8_t>((const int8_t *) src, (int8_t *) dst, 1, gemm_k, gemm_n);
                    break;
                case SpineDType::kFloat16:
                    SpineReorderConvFilter<_spe_fp16_>((const _spe_fp16_ *) src, (_spe_fp16_ *) dst, 1, gemm_k, gemm_n);
                    break;
                case SpineDType::kFloat32:
                    SpineReorderConvFilter<float>((const float *) src, (float *) dst, 1, gemm_k, gemm_n);
                    break;
                default:
                    break;
            }
        }
        weight_src_data = weight_src_data_temp;
    }

    InitDenseEpilogue(subgraph_executor, operator_impl, gemm_batch);
    auto * epilogue_args =
        reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(operator_impl->GetKernelEpilogue());

    SetActivationEpilogue(subgraph_executor, operator_impl_raw, epilogue_args);
    SetPadBuffer(feature_tensor_pkg);
    auto * bias_tensor_pkg   = operator_impl->InputTensorCount() > 2 ? &(operator_impl->GetInputTensor(2)) : nullptr;
    auto * binary_tensor_pkg = operator_impl->InputTensorCount() > 3 ? &(operator_impl->GetInputTensor(3)) : nullptr;
    SetDenseEpilogue(nullptr, feature_tensor_pkg, weight_tensor_pkg, output_tensor_pkg, bias_tensor_pkg,
                     binary_tensor_pkg, weight_src_data, gemm_batch, epilogue_args);

    const auto core_info_u64        = subgraph_executor.GetCoreInfoU64();
    const auto pack_core_info_u64   = core_info_u64;
    const auto kernel_core_info_u64 = core_info_u64;
    SetFunctionPackB(subgraph_executor, operator_impl_raw, pack_core_info_u64);
    if (weight_tensor_pkg.tensor->IsConstant()) {
        const int64_t weight_src_stride_0 = gemm_k * b_byte_size;
        auto          packed_b            = b_block_ptr;
        for (int64_t b = 0; b < gemm_batch; ++b, packed_b.Advance(packed_b.Dim(0), 0)) {
            auto * src = weight_src_data + b * per_batch_b_bytes;
            pack_b_function(src, 0, { weight_src_stride_0, b_byte_size }, packed_b.GetRawPtr(), 0,
                            { packed_b.Stride(0), packed_b.Stride(1) }, { gemm_n, gemm_k },
                            { packed_b.Dim(0), packed_b.Dim(1), nb, kb }, &pack_zp_temp);
        }
    }

    pack_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, a_byte_size, a_byte_size, mb, kb,
                                                                  false, false);
    if (a_byte_size == c_byte_size) {
        repack_function = mlir::speir::spekernel::get_spe_repack_function(pack_core_info_u64, a_byte_size, mb, kb);
    }
    if ((operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized())) {
        if (feature_type == SpineDType::kInt8 && weight_type == SpineDType::kInt8) {
            size_t epilogue_type = (0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip);

            if (operator_impl->IsDynamicQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::DEQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }

                if (output_type == SpineDType::kFloat32) {
                    kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                        kernel_core_info_u64, typeid(int8_t), typeid(int8_t), typeid(float), { mb, nb, kb }, false,
                        epilogue_type);
                } else if (output_type == SpineDType::kFloat16) {
                    kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                        kernel_core_info_u64, typeid(int8_t), typeid(int8_t), typeid(_spe_fp16_), { mb, nb, kb }, false,
                        epilogue_type);
                } else {
                    SPINE_THROW_EX("dynamic quantized dense output dtype {0} not implemented.",
                                   ::spacemit::core::SpineDTypeToString(output_type));
                }
                SPINE_EXPECT(kernel_function != nullptr,
                             "cannot find dynamic quantized dense kernel for int8 int8 {0} block {1}x{2}x{3}.",
                             ::spacemit::core::SpineDTypeToString(output_type), mb, nb, kb);
            } else if (operator_impl->IsStaticQuantized()) {
                if (fp16_epilogue) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::HP_ADD_BIAS);
                } else {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::REQUANT) |
                                    (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);
                }

                if (fused_with_binary == 1) {
                    epilogue_type = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);
                }

                kernel_repack_function = mlir::speir::spekernel::get_spe_mmt4d_repack_quantize_function(
                    kernel_core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb },
                    epilogue_type);

                kernel_function = mlir::speir::spekernel::get_spe_mmt4d_quantize_function(
                    kernel_core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t), { mb, nb, kb }, false,
                    epilogue_type);
            }
        } else {
            SPINE_THROW_EX("feature dtype {0} not implemented for quantize.",
                           ::spacemit::core::SpineDTypeToString(feature_type));
        }
    } else if (feature_type == SpineDType::kFloat16 && weight_type == SpineDType::kFloat16) {
        size_t epilogue_type = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip;
        epilogue_type        = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

        if (fused_with_binary == 1) {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::InplaceADD);
        }

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                kernel_core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_), { mb, nb, kb }, false,
                epilogue_type);
        } else if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_function(kernel_core_info_u64, typeid(_spe_fp16_),
                                                                             typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                             { mb, nb, kb }, false, epilogue_type);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else if (feature_type == SpineDType::kFloat32 && weight_type == SpineDType::kFloat32) {
        size_t epilogue_type = 0x01 << mlir::speir::spekernel::spe_epilogue_type::MinMaxClip;
        epilogue_type        = epilogue_type | (0x01 << mlir::speir::spekernel::spe_epilogue_type::ADD_BIAS);

        const auto & activation_type = operator_impl->ActivationType();
        if (activation_type == "LeakyRelu") {
            epilogue_type |= (0x01 << mlir::speir::spekernel::spe_epilogue_type::LeakyRelu);
        }

        if (subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX60 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchX100 ||
            subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100) {
            kernel_function = mlir::speir::spekernel::get_spe_mmt4d_transb_function(
                kernel_core_info_u64, typeid(float), typeid(float), typeid(float), { mb, nb, kb }, false,
                epilogue_type);
        } else {
            SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
        }
    } else {
        SPINE_THROW_EX("feature dtype {0} and weight dtype {1} not implemented for conv nd.",
                       ::spacemit::core::SpineDTypeToString(feature_type),
                       ::spacemit::core::SpineDTypeToString(weight_type));
    }
}

bool SpineGemmDispatchMMT4D::SpecialLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl_raw) {
    auto * operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & feature_tensor    = operator_impl->GetInputTensor(0);
    auto & weight_tensor     = operator_impl->GetInputTensor(1);
    auto & output_tensor     = operator_impl->GetOutputTensor(0);
    auto & feature_shape     = feature_tensor.tensor->tensor_info.shape;
    auto & weight_shape      = weight_tensor.tensor->tensor_info.shape;
    auto   feature_type      = feature_tensor.tensor->tensor_info.data_type;
    auto   weight_type       = weight_tensor.tensor->tensor_info.data_type;
    auto   output_type       = output_tensor.tensor->tensor_info.data_type;
    auto   weight_shape_size = ::spacemit::core::ShapeSize(weight_shape);
    auto   gemm_k            = feature_shape[feature_shape.size() - 1];
    auto   gemm_n = operator_impl->TransB() ? (weight_shape.size() > 1 ? weight_shape[weight_shape.size() - 2] : 1) :
                                              (weight_shape.size() > 1 ? weight_shape.back() : 1);
    auto   gemm_batch = weight_shape_size / (gemm_n * gemm_k);

    return subgraph_executor.GetCoreArchID() == SpineCoreArchID::CoreArchA100 &&
           operator_impl_raw->IsStaticQuantized() && feature_type == SpineDType::kInt8 &&
           weight_type == SpineDType::kInt8 && output_type == SpineDType::kInt8 && weight_tensor.tensor->IsConstant() &&
           gemm_batch == 1 && operator_impl->FusedWithBinary() == 0 && mb % PACKED_LAYOUT_M == 0 &&
           nb % PACKED_LAYOUT_N == 0 && repack_function != nullptr && kernel_repack_function != nullptr;
}

void SpineGemmDispatchMMT4D::ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl_raw) {
    auto & input_tensor_pkg  = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape      = output_tensor_pkg.tensor->tensor_info.shape;
    auto   rank              = output_shape.size();

    auto output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + rank - 1);

    auto packed_output_tensor_info =
        OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.data_type,
                       { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                         ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                         PACKED_LAYOUT_M, PACKED_LAYOUT_N });

    if (input_tensor_pkg.tensor->IsPackedLayout()) {
        input_tensor_pkg.use_packed_layout = true;
    }

    output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
}

void SpineGemmDispatchMMT4D::ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                 SpineOperator *                   operator_impl_raw) {
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape      = output_tensor_pkg.tensor->tensor_info.shape;
    auto   rank              = output_shape.size();

    auto output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + rank - 1);

    auto packed_output_tensor_info =
        OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.data_type,
                       { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                         ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                         PACKED_LAYOUT_M, PACKED_LAYOUT_N });

    if (output_tensor_pkg.tensor->IsPackedLayout()) {
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
    }
}

void SpineGemmDispatchMMT4D::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                        SpineOperator *                   operator_impl_raw) {
    auto * operator_impl     = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & weight_tensor_pkg = operator_impl->GetInputTensor(1);
    auto & output_shape      = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    auto previous_gemm_n = gemm_n;
    SetGemmShapeInfo(subgraph_executor, operator_impl_raw);
    bool gemm_n_changed = gemm_n != previous_gemm_n;

    const int64_t nc = ::spacemit::utils::ceil_divide(gemm_n, nb);
    const int64_t kc = ::spacemit::utils::ceil_divide(gemm_k, kb);
    b_block_ptr.SetDim(0, nc);
    b_block_ptr.SetDim(1, kc);
    b_block_ptr.SetStride(1, b_byte_size * kb * nb);
    b_block_ptr.SetStride(0, b_block_ptr.Stride(1) * kc);

    gemm_m = ::spacemit::core::ShapeSize(output_shape) / (gemm_batch * gemm_n);
    if (gemm_n_changed) {
        RecompileDenseEpilogue(subgraph_executor, operator_impl, gemm_batch);
    }

    if (!weight_tensor_pkg.tensor->IsConstant()) {
        int64_t reorder_weight_size =
            ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });
        int64_t packed_weight_size = gemm_batch * b_block_ptr.Stride(0) * b_block_ptr.Dim(0);
        subgraph_executor.AllocateWorkspaceBuffer(reorder_weight_size + packed_weight_size +
                                                  gemm_batch * ::spacemit::utils::ceil_divide(gemm_m, mb) * mb *
                                                      sizeof(int32_t));
    } else if (operator_impl->IsDynamicQuantized() && weight_tensor_pkg.zero_point_value != 0) {
        subgraph_executor.AllocateWorkspaceBuffer(gemm_batch * ::spacemit::utils::ceil_divide(gemm_m, mb) * mb *
                                                  sizeof(int32_t));
    }

    const int64_t thread_num = gemm_batch == 1 ? GetThreadNum(subgraph_executor) : 1;
    SetMMT4DTile(subgraph_executor, operator_impl_raw, gemm_m, thread_num);

    auto n_loop = ::spacemit::utils::ceil_divide(gemm_n, gemm_n_tile);
    if (n_loop > 1) {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineGemmDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::NM>;
    } else {
        gemm_block_function =
            ComputeMMT4DBlockThreaded<SpineGemmDispatchMMT4D, MMT4DPrologueBase, MMT4DScheduleType::MN>;
    }
}

bool SpineGemmDispatchMMT4D::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                     SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineDenseOperator *>(operator_impl_raw);
    auto & kernel_shape  = operator_impl->KernelShape();
    auto & strides       = operator_impl->Strides();
    auto & dilations     = operator_impl->Dilations();
    auto & pads          = operator_impl->Pads();
    auto   group         = operator_impl->Group();
    auto   transA        = operator_impl->TransA();
    auto   transB        = operator_impl->TransB();

    if (operator_impl->IsStaticQuantized() || operator_impl->IsDynamicQuantized()) {
        if (std::all_of(kernel_shape.begin(), kernel_shape.end(), [](const int64_t ki) { return ki == 1; }) &&
            std::all_of(strides.begin(), strides.end(), [](const int64_t si) { return si == 1; }) &&
            std::all_of(dilations.begin(), dilations.end(), [](const int64_t di) { return di == 1; }) &&
            std::all_of(pads.begin(), pads.end(), [](const int64_t pi) { return pi == 0; }) && group == 1 && !transA) {
            return true;
        } else {
            return false;
        }
    } else {
        return true;
    }

    return false;
}

void SpineGemmDispatchMMT4D::PackOnlineWeight(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor * input_tensors) {
    auto & b_tensor_pkg = input_tensors[1];

    auto * workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());

    auto ith = context->tid;
    auto nth = context->tnum;

    auto gemm_batch_thread = gemm_batch == 1 ? 1 : nth;
    auto per_thread_batch  = ::spacemit::utils::ceil_divide(gemm_batch, gemm_batch_thread);
    auto batch_start       = (ith % gemm_batch_thread) * per_thread_batch;
    auto batch_end         = std::min(batch_start + per_thread_batch, gemm_batch);

    auto    weight_type = b_tensor_pkg.tensor->tensor_info.data_type;
    int64_t reorder_weight_size =
        ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });

    auto threaded_b_block_ptr = b_block_ptr;
    threaded_b_block_ptr.SetAddress(workspace_buffer + reorder_weight_size);
    threaded_b_block_ptr.Advance(batch_start * threaded_b_block_ptr.Dim(0), 0);

    auto nc = ::spacemit::utils::ceil_divide(gemm_n, nb);

    for (int64_t b = batch_start; b < batch_end; ++b, threaded_b_block_ptr.Advance(threaded_b_block_ptr.Dim(0), 0)) {
        auto * weight_src_data      = b_tensor_pkg.tensor->GetBuffer<int8_t>() + b * gemm_n * gemm_k * b_byte_size;
        auto * weight_src_data_temp = workspace_buffer + b * gemm_n * gemm_k * b_byte_size;

        SPINE_KERNEL_DEBUG_PROFILE(
            if (weight_type == SpineDType::kInt8) {
                if (!transB) {
                    SpineReorderConvFilter<int8_t>((const int8_t *) weight_src_data, (int8_t *) weight_src_data_temp, 1,
                                                   gemm_k, gemm_n);
                    weight_src_data = weight_src_data_temp;
                }
                SpineGemmColSumNK<int8_t>(weight_src_data,                    //
                                          gemm_k * b_byte_size, b_byte_size,  //
                                          kernel_col_sum + b * nc * nb,       //
                                          gemm_n, gemm_k, nb, kb, b_tensor_pkg.zero_point_value);
            } else if (weight_type == SpineDType::kFloat32) {
                if (!transB) {
                    SpineReorderConvFilter<float>((const float *) weight_src_data, (float *) weight_src_data_temp, 1,
                                                  gemm_k, gemm_n);
                    weight_src_data = weight_src_data_temp;
                }
            } else if (weight_type == SpineDType::kFloat16) {
                if (!transB) {
                    SpineReorderConvFilter<_spe_fp16_>((const _spe_fp16_ *) weight_src_data,
                                                       (_spe_fp16_ *) weight_src_data_temp, 1, gemm_k, gemm_n);
                    weight_src_data = weight_src_data_temp;
                }
            },
            "gemm b reorder and col sum", context, context->tid, {});

        uint64_t pack_zp_temp = 0;
        if (weight_type == SpineDType::kInt8) {
            *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = b_tensor_pkg.zero_point_value;
        } else if (weight_type == SpineDType::kFloat32) {
            *(reinterpret_cast<float *>(&pack_zp_temp)) = 0.0f;
        } else if (weight_type == SpineDType::kFloat16) {
            *(reinterpret_cast<_spe_fp16_ *>(&pack_zp_temp)) = (_spe_fp16_) 0.0f;
        }
        SPINE_KERNEL_DEBUG_PROFILE(
            pack_b_function(weight_src_data, 0, { gemm_k * b_byte_size, b_byte_size }, threaded_b_block_ptr.GetRawPtr(),
                            0, { threaded_b_block_ptr.Stride(0), threaded_b_block_ptr.Stride(1) }, { gemm_n, gemm_k },
                            { threaded_b_block_ptr.Dim(0), threaded_b_block_ptr.Dim(1), nb, kb }, &pack_zp_temp),
            "gemm b pack", context, context->tid, {});
    }
}

void SpineGemmDispatchMMT4D::PackOnlineRowSum(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor * input_tensors,
                                              void *                      epilogue) {
    auto & a_tensor_pkg = input_tensors[0];
    auto & b_tensor_pkg = input_tensors[1];

    auto * epilogue_args    = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto * workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());

    auto ith = context->tid;
    auto nth = context->tnum;

    auto gemm_batch_thread = gemm_batch == 1 ? 1 : nth;
    auto per_thread_batch  = ::spacemit::utils::ceil_divide(gemm_batch, gemm_batch_thread);
    auto batch_start       = (ith % gemm_batch_thread) * per_thread_batch;
    auto batch_end         = std::min(batch_start + per_thread_batch, gemm_batch);

    auto    weight_type    = b_tensor_pkg.tensor->tensor_info.data_type;
    int64_t row_sum_offset = 0;
    if (!b_tensor_pkg.tensor->IsConstant()) {
        int64_t reorder_weight_size =
            ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });
        row_sum_offset = reorder_weight_size + gemm_batch * b_block_ptr.Dim(0) * b_block_ptr.Stride(0);
    }

    epilogue_args->parameters.MMT4D.rows_sum          = reinterpret_cast<int32_t *>(workspace_buffer + row_sum_offset);
    epilogue_args->parameters.MMT4D.rows_sum_stride_1 = sizeof(int32_t);
    epilogue_args->parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    if (a_tensor_pkg.tensor->IsPackedLayout() && a_tensor_pkg.use_packed_layout) {
        a_ptr = a_tensor_pkg.tensor->GetPackedBuffer<int8_t>();
    }
    for (int64_t b = batch_start; b < batch_end; ++b) {
        if (weight_type == SpineDType::kInt8) {
            auto * feature_src_data = a_ptr + b * gemm_m * gemm_k * a_byte_size;
            auto * feature_row_sum  = epilogue_args->parameters.MMT4D.rows_sum;
            SPINE_KERNEL_DEBUG_PROFILE(
                SpineGemmRowSum<int8_t>(feature_src_data, gemm_k * a_byte_size, a_byte_size,
                                        feature_row_sum + b * ::spacemit::utils::ceil_divide(gemm_m, mb) * mb, gemm_m,
                                        gemm_k, mb, kb, a_tensor_pkg.zero_point_value, b_tensor_pkg.zero_point_value);
                , "gemm a row sum", context, context->tid, {});
        }
    }
    return;
}

void SpineGemmDispatchMMT4D::DynamicQuantizeInputUpdate(SpineComputeContext *       context,
                                                        SpineOperatorPackedTensor * input_tensors,
                                                        int64_t                     input_tensor_size) {
    if (context->tid == 0) {
        auto _get_tensor_quantize_info = [](SpineOperatorPackedTensor & input_tensors) {
            auto scale_dtype = input_tensors.scale->tensor_info.data_type;
            auto zp_dtype    = input_tensors.zero_point->tensor_info.data_type;
            if (scale_dtype == SpineDType::kFloat32) {
                input_tensors.scale_value = *input_tensors.scale->GetBuffer<float>();
            }

            if (zp_dtype == SpineDType::kInt8) {
                input_tensors.zero_point_value = *input_tensors.zero_point->GetBuffer<int8_t>();
            } else if (zp_dtype == SpineDType::kUInt8) {
                input_tensors.zero_point_value = *input_tensors.zero_point->GetBuffer<uint8_t>();
            } else if (zp_dtype == SpineDType::kInt32) {
                input_tensors.zero_point_value = *input_tensors.zero_point->GetBuffer<int32_t>();
            }
        };

        _get_tensor_quantize_info(input_tensors[0]);
        if (!input_tensors[1].tensor->IsConstant()) {
            _get_tensor_quantize_info(input_tensors[1]);
        }

        int32_t  feature_zp   = input_tensors[0].zero_point_value;
        uint64_t pack_zp_temp = 0;

        if (input_tensors[0].zero_point->tensor_info.data_type == SpineDType::kInt8) {
            *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = feature_zp;
            spe_fill_n<1>(pad_buffer, pad_buffer_size, &pack_zp_temp);
        } else if (input_tensors[0].zero_point->tensor_info.data_type == SpineDType::kUInt8) {
            *(reinterpret_cast<uint8_t *>(&pack_zp_temp)) = feature_zp;
            spe_fill_n<1>(pad_buffer, pad_buffer_size, &pack_zp_temp);
        } else {
            // TODO
        }
    }

    context->LocalBarrier();
}

void SpineGemmDispatchMMT4D::DynamicQuantizeEpilogueUpdate(SpineComputeContext *       context,
                                                           SpineOperatorPackedTensor * input_tensors,
                                                           int64_t                     input_tensor_size,
                                                           SpineOperatorPackedTensor * output_tensors,
                                                           int64_t                     output_tensor_size,
                                                           int64_t                     group_index,
                                                           int64_t                     n_start,
                                                           int64_t                     n_end,
                                                           void *                      epilogue) {
    auto *  epilogue_args = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(epilogue);
    auto    nc            = ::spacemit::utils::ceil_divide(gemm_n, nb);
    float * bias_ptr      = nullptr;
    int64_t bias_size     = 0;
    if (input_tensor_size > 2) {
        auto & bias_tensor_pkg = input_tensors[2];
        auto & bias_shape      = bias_tensor_pkg.tensor->tensor_info.shape;
        bias_ptr               = bias_tensor_pkg.tensor->GetBuffer<float>();
        bias_size              = ::spacemit::core::ShapeSize(bias_shape);
    }
    auto *  weight_scale_data = input_tensors[1].scale->GetBuffer<float>();
    auto    weight_scale_size = input_tensors[1].scale_size;
    float   feature_scale     = input_tensors[0].scale_value;
    int32_t feature_zp        = input_tensors[0].zero_point_value;
    float   output_scale      = output_tensors[0].scale_value;
    int32_t output_zp         = output_tensors[0].zero_point_value;

    int64_t weight_scale_offset = weight_scale_size > 1 ? (group_index * gemm_n + n_start) % weight_scale_size : 0;
    int64_t bias_offset         = bias_ptr ? (group_index * gemm_n + n_start) % bias_size : 0;
    int64_t n_offset            = group_index * nc * nb + n_start;

    if (fp16_epilogue) {
        SpineGemmEpilogue<_spe_fp16_>(epilogue_args, weight_scale_data + weight_scale_offset, weight_scale_size,
                                      bias_ptr + bias_offset, bias_size, kernel_col_sum + n_offset, n_start,
                                      n_end - n_start, nb, feature_scale, feature_zp, output_scale, output_zp);
    } else {
        SpineGemmEpilogue<float>(epilogue_args, weight_scale_data + weight_scale_offset, weight_scale_size,
                                 bias_ptr + bias_offset, bias_size, kernel_col_sum + n_offset, n_start, n_end - n_start,
                                 nb, feature_scale, feature_zp, output_scale, output_zp);
    }
}

BlockPtr<2> SpineGemmDispatchMMT4D::MakeThreadedABlockPtr(SpineOperatorPackedTensor & a_tensor_pkg,
                                                          int8_t *                    a_ptr,
                                                          int64_t                     batch_index,
                                                          int64_t                     threaded_m_tile) {
    auto threaded_a_block_ptr =
        makeBlockPtr<2>(a_tensor_pkg.tensor->tensor_info.data_type, a_ptr + batch_index * gemm_m * gemm_k * a_byte_size,
                        threaded_m_tile, gemm_k, gemm_k * a_byte_size, a_byte_size);

    if (a_tensor_pkg.tensor->IsPackedLayout() && a_tensor_pkg.use_packed_layout) {
        threaded_a_block_ptr.SetDim(
            0, a_tensor_pkg.tensor->packed_tensor_info.shape[0] * a_tensor_pkg.tensor->packed_tensor_info.shape[2]);
        threaded_a_block_ptr.SetDim(
            1, a_tensor_pkg.tensor->packed_tensor_info.shape[1] * a_tensor_pkg.tensor->packed_tensor_info.shape[3]);
        threaded_a_block_ptr.SetDimStride(0, a_tensor_pkg.tensor->packed_tensor_info.shape[2]);
        threaded_a_block_ptr.SetDimStride(1, a_tensor_pkg.tensor->packed_tensor_info.shape[3]);
        threaded_a_block_ptr.SetStride(0, a_tensor_pkg.tensor->packed_tensor_info.shape[1] *
                                              a_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                              a_tensor_pkg.tensor->packed_tensor_info.shape[3] * a_byte_size);
        threaded_a_block_ptr.SetStride(1, a_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                              a_tensor_pkg.tensor->packed_tensor_info.shape[3] * a_byte_size);
    }

    return threaded_a_block_ptr;
}

BlockPtr<2> SpineGemmDispatchMMT4D::MakeThreadedCBlockPtr(SpineOperatorPackedTensor & c_tensor_pkg,
                                                          int8_t *                    c_ptr,
                                                          int64_t                     batch_index,
                                                          int64_t                     threaded_m_tile,
                                                          int64_t                     threaded_n_tile) {
    auto threaded_c_block_ptr =
        makeBlockPtr<2>(c_tensor_pkg.tensor->tensor_info.data_type, c_ptr + batch_index * gemm_m * gemm_n * c_byte_size,
                        threaded_m_tile, threaded_n_tile, gemm_n * c_byte_size, c_byte_size);

    if (c_tensor_pkg.tensor->IsPackedLayout()) {
        threaded_c_block_ptr.SetDim(
            0, c_tensor_pkg.tensor->packed_tensor_info.shape[0] * c_tensor_pkg.tensor->packed_tensor_info.shape[2]);
        threaded_c_block_ptr.SetDim(
            1, c_tensor_pkg.tensor->packed_tensor_info.shape[1] * c_tensor_pkg.tensor->packed_tensor_info.shape[3]);
        threaded_c_block_ptr.SetDimStride(0, c_tensor_pkg.tensor->packed_tensor_info.shape[2]);
        threaded_c_block_ptr.SetDimStride(1, c_tensor_pkg.tensor->packed_tensor_info.shape[3]);
        threaded_c_block_ptr.SetStride(0, c_tensor_pkg.tensor->packed_tensor_info.shape[1] *
                                              c_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                              c_tensor_pkg.tensor->packed_tensor_info.shape[3] * c_byte_size);
        threaded_c_block_ptr.SetStride(1, c_tensor_pkg.tensor->packed_tensor_info.shape[2] *
                                              c_tensor_pkg.tensor->packed_tensor_info.shape[3] * c_byte_size);
    }

    return threaded_c_block_ptr;
}

void SpineGemmDispatchMMT4D::operator()(SpineComputeContext *       context,
                                        SpineOperatorPackedTensor * input_tensors,
                                        int64_t                     input_tensor_size,
                                        SpineOperatorPackedTensor * output_tensors,
                                        int64_t                     output_tensor_size,
                                        void *                      prologue,
                                        void *                      epilogue) {
    mlir::speir::spekernel::spe_epilogue_params_t<float> threaded_epilogue_params;
    auto *                                               epilogue_args = &threaded_epilogue_params;
    if (epilogue) {
        memcpy(&threaded_epilogue_params, epilogue, sizeof(threaded_epilogue_params));
    } else {
        epilogue_args = nullptr;
    }

    auto ith = context->tid;
    auto nth = context->tnum;

    CopyEpilogueToTCM(context, epilogue_args);

    if (dynamic_quantized) {
        DynamicQuantizeInputUpdate(context, input_tensors, input_tensor_size);
    }

    auto & a_tensor_pkg = input_tensors[0];
    auto & b_tensor_pkg = input_tensors[1];
    auto & c_tensor_pkg = output_tensors[0];

    auto & c_shape = c_tensor_pkg.tensor->tensor_info.shape;

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    auto * c_ptr = c_tensor_pkg.tensor->GetBuffer<int8_t>();

    if (a_tensor_pkg.tensor->IsPackedLayout() && a_tensor_pkg.use_packed_layout) {
        a_ptr = a_tensor_pkg.tensor->GetPackedBuffer<int8_t>();
    }

    if (c_tensor_pkg.tensor->IsPackedLayout()) {
        c_ptr = c_tensor_pkg.tensor->GetPackedBuffer<int8_t>();
    }

    auto * workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());

    bool do_quantize_params_update = dynamic_quantized;
    if (!b_tensor_pkg.tensor->IsConstant()) {
        do_quantize_params_update = dynamic_quantized || static_quantized;
        PackOnlineWeight(context, input_tensors);
        PackOnlineRowSum(context, input_tensors, epilogue_args);
        if (ith == 0) {
            int64_t reorder_weight_size =
                ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });
            b_block_ptr.SetAddress(workspace_buffer + reorder_weight_size);
        }
        context->LocalBarrier();
    } else if (dynamic_quantized && b_tensor_pkg.zero_point_value != 0) {
        PackOnlineRowSum(context, input_tensors, epilogue_args);
        context->LocalBarrier();
    }

    auto mc = ::spacemit::utils::ceil_divide(gemm_m, mb);
    auto nc = ::spacemit::utils::ceil_divide(gemm_n, nb);

    auto per_thread_m = ::spacemit::utils::ceil_divide(mc, gemm_m_thread) * mb;
    auto per_thread_n = ::spacemit::utils::ceil_divide(nc, gemm_n_thread) * nb;

    auto threaded_m_start = (ith % gemm_m_thread) * per_thread_m;
    auto threaded_m_end   = std::min(threaded_m_start + per_thread_m, gemm_m);

    auto threaded_n_start = (ith % gemm_n_thread) * per_thread_n;
    auto threaded_n_end   = std::min(threaded_n_start + per_thread_n, gemm_n);

    auto threaded_m_tile = threaded_m_end - threaded_m_start;
    auto threaded_n_tile = threaded_n_end - threaded_n_start;

    auto gemm_batch_thread = gemm_batch == 1 ? 1 : nth;
    auto per_thread_batch  = ::spacemit::utils::ceil_divide(gemm_batch, gemm_batch_thread);
    auto batch_start       = (ith % gemm_batch_thread) * per_thread_batch;
    auto batch_end         = std::min(batch_start + per_thread_batch, gemm_batch);
    if (batch_start > 0) {
        epilogue_args->Advance(batch_start * mc, batch_start * nc, 0);
    }
    for (int64_t b = batch_start; b < batch_end; ++b, epilogue_args->Advance(mc, nc, 0)) {
        if (do_quantize_params_update) {
            DynamicQuantizeEpilogueUpdate(context, input_tensors, input_tensor_size, output_tensors, output_tensor_size,
                                          b, threaded_n_start, threaded_n_end, epilogue_args);
        }
        auto threaded_a_block_ptr = MakeThreadedABlockPtr(a_tensor_pkg, a_ptr, b, threaded_m_tile);

        auto threaded_b_block_ptr = b_block_ptr;
        threaded_b_block_ptr.Advance(threaded_n_start / nb + b * threaded_b_block_ptr.Dim(0), 0);
        threaded_b_block_ptr.SetAddress(threaded_b_block_ptr.GetRawPtr());

        auto threaded_c_block_ptr = MakeThreadedCBlockPtr(c_tensor_pkg, c_ptr, b, threaded_m_tile, threaded_n_tile);

        threaded_a_block_ptr.Advance(threaded_m_start, 0);
        threaded_a_block_ptr.SetAddress(threaded_a_block_ptr.GetRawPtr());
        threaded_c_block_ptr.Advance(threaded_m_start, threaded_n_start);
        threaded_c_block_ptr.SetAddress(threaded_c_block_ptr.GetRawPtr());

        gemm_block_function(context, this, threaded_a_block_ptr, threaded_b_block_ptr, threaded_c_block_ptr,
                            threaded_m_start, threaded_m_end, threaded_n_start, threaded_n_end, prologue, epilogue_args,
                            workspace_buffer);
    }
}

}  // namespace spacemit::operators
