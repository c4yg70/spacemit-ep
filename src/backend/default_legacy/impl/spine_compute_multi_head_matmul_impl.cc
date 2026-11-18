// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_multi_head_matmul_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_multi_head_matmul.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

void SpineMultiHeadMatMulImpl::SetGemmShapeInfo(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl_raw) {
    auto * operator_impl      = static_cast<SpineMultiHeadMatMulOperator *>(operator_impl_raw);
    auto & feature_tensor_pkg = operator_impl->GetInputTensor(0);
    auto & weight_tensor_pkg  = operator_impl->GetInputTensor(1);

    auto feature_shape =
        InferTransposeShape(feature_tensor_pkg.tensor->tensor_info.shape, operator_impl->TransposeA(), "transA");
    auto weight_shape =
        InferTransposeShape(weight_tensor_pkg.tensor->tensor_info.shape, operator_impl->TransposeB(), "transB");

    gemm_k = feature_shape[feature_shape.size() - 1];
    gemm_n = weight_shape.size() > 1 ? weight_shape[weight_shape.size() - 1] : 1;

    auto weight_shape_size = ::spacemit::core::ShapeSize(weight_shape);
    gemm_batch             = weight_shape_size / (gemm_n * gemm_k);
}

void SpineMultiHeadMatMulImpl::PackOnlineWeight(SpineComputeContext *       context,
                                                SpineOperatorPackedTensor * input_tensors) {
    auto & b_tensor_pkg = input_tensors[1];

    auto * workspace_buffer = reinterpret_cast<int8_t *>(context->GetWorkspaceBuffer());

    auto ith = context->tid;
    auto nth = context->tnum;

    auto pack_task_thread = gemm_batch == 1 ? 1 : nth;
    auto per_thread_task  = ::spacemit::utils::ceil_divide(gemm_batch, pack_task_thread);
    auto task_start       = (ith % pack_task_thread) * per_thread_task;
    auto task_end         = std::min(task_start + per_thread_task, gemm_batch);

    auto    weight_type = b_tensor_pkg.tensor->tensor_info.data_type;
    int64_t reorder_weight_size =
        ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });
    auto nc = ::spacemit::utils::ceil_divide(gemm_n, nb);

    uint64_t pack_zp_temp = 0;
    if (weight_type == SpineDType::kInt8) {
        *(reinterpret_cast<int8_t *>(&pack_zp_temp)) = b_tensor_pkg.zero_point_value;
    } else if (weight_type == SpineDType::kFloat16) {
        *(reinterpret_cast<_spe_fp16_ *>(&pack_zp_temp)) = (_spe_fp16_) 0.0f;
    } else {
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::SpineDTypeToString(weight_type));
    }

    auto * weight_src_data = b_tensor_pkg.tensor->GetBuffer<int8_t>();

    for (int64_t task_id = task_start; task_id < task_end; ++task_id) {
        auto logical_batch = task_id / head_count_;
        auto head_idx      = task_id % head_count_;
        // Fold an upstream axis=0 Gather into PackB: read the permuted source batch
        // while writing to the logical (task_id) position. dst_ptr / col_sum stay
        // on the logical layout so downstream GEMM reads batches in logical order.
        auto src_batch     = batch_index_map_.empty() ? logical_batch : batch_index_map_[logical_batch];

        auto * src_ptr = weight_src_data + src_batch * batch_stride_ + head_idx * head_stride_;
        auto * dst_ptr = workspace_buffer + reorder_weight_size + task_id * b_block_ptr.Dim(0) * b_block_ptr.Stride(0);

        SPINE_KERNEL_DEBUG_PROFILE(
            if (weight_type == SpineDType::kInt8) {
                auto * weight_col_sum = kernel_col_sum + task_id * nc * nb;
                if (transpose_b_case_ == TransposeBCase::Identity || transpose_b_case_ == TransposeBCase::B0213) {
                    SpineGemmColSumNK<int8_t>(src_ptr, n_stride_, k_stride_, weight_col_sum, gemm_n, gemm_k, nb, kb,
                                              b_tensor_pkg.zero_point_value);
                } else {
                    SpineGemmColSumKN<int8_t>(src_ptr, n_stride_, k_stride_, weight_col_sum, gemm_n, gemm_k, nb, kb,
                                              b_tensor_pkg.zero_point_value);
                }
            },
            "multi-head matmul b col sum", context, context->tid, {});

        SPINE_KERNEL_DEBUG_PROFILE(
            if (transpose_b_case_ == TransposeBCase::Identity || transpose_b_case_ == TransposeBCase::B0213) {
                // NK
                pack_b_function(src_ptr, 0, { n_stride_, k_stride_ }, dst_ptr, 0,
                                { b_block_ptr.Stride(0), b_block_ptr.Stride(1) }, { gemm_n, gemm_k },
                                { b_block_ptr.Dim(0), b_block_ptr.Dim(1), nb, kb }, &pack_zp_temp);
            } else {
                // KN
                pack_b_function(src_ptr, 0, { k_stride_, n_stride_ }, dst_ptr, 0,
                                { b_block_ptr.Stride(0), b_block_ptr.Stride(1) }, { gemm_k, gemm_n },
                                { b_block_ptr.Dim(0), b_block_ptr.Dim(1), nb, kb }, &pack_zp_temp);
            },
            "multi-head matmul b pack", context, context->tid, {});
    }
}

void SpineMultiHeadMatMulImpl::SetFunctionPackB(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl,
                                                const uint64_t                    pack_core_info_u64) {
    auto * group_matmul_op   = static_cast<SpineMultiHeadMatMulOperator *>(operator_impl);
    auto & weight_tensor_pkg = group_matmul_op->GetInputTensor(1);
    auto   weight_type       = weight_tensor_pkg.tensor->tensor_info.data_type;

    const auto & transpose_a = group_matmul_op->TransposeA();
    final_transpose_a_       = transpose_a.empty() ? SpineDims{ 0, 1, 2, 3 } : transpose_a;

    if (final_transpose_a_ == SpineDims{ 0, 1, 2, 3 }) {
        transpose_a_case_ = TransposeACase::Identity;
    } else if (final_transpose_a_ == SpineDims{ 0, 2, 1, 3 }) {
        transpose_a_case_ = TransposeACase::A0213;
    } else {
        SPINE_THROW_EX("unsupported transposeA: {}.", final_transpose_a_);
    }

    const auto & transpose_b = group_matmul_op->TransposeB();
    final_transpose_b_       = transpose_b.empty() ? SpineDims{ 0, 1, 2, 3 } : transpose_b;
    auto b_size              = final_transpose_b_.size();
    std::swap(final_transpose_b_[b_size - 1], final_transpose_b_[b_size - 2]);

    if (final_transpose_b_ == SpineDims{ 0, 1, 2, 3 }) {
        transpose_b_case_ = TransposeBCase::Identity;
    } else if (final_transpose_b_ == SpineDims{ 0, 1, 3, 2 }) {
        transpose_b_case_ = TransposeBCase::B0132;
    } else if (final_transpose_b_ == SpineDims{ 0, 2, 1, 3 }) {
        transpose_b_case_ = TransposeBCase::B0213;
    } else if (final_transpose_b_ == SpineDims{ 0, 2, 3, 1 }) {
        transpose_b_case_ = TransposeBCase::B0231;
    } else {
        SPINE_THROW_EX("unsupported final_transpose_b_: {}.", final_transpose_b_);
    }

    const auto & transpose_c = group_matmul_op->TransposeC();
    final_transpose_c_       = transpose_c.empty() ? SpineDims{ 0, 1, 2, 3 } : transpose_c;

    if (final_transpose_c_ == SpineDims{ 0, 1, 2, 3 }) {
        transpose_c_case_ = TransposeCCase::Identity;
    } else if (final_transpose_c_ == SpineDims{ 0, 2, 1, 3 }) {
        transpose_c_case_ = TransposeCCase::C0213;
    } else {
        SPINE_THROW_EX("unsupported transposeC: {}.", final_transpose_c_);
    }

    // Read batch_index_map from operator and assign to impl member
    batch_index_map_ = group_matmul_op->BatchIndexMap();

    if (subgraph_executor.GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        SPINE_THROW_EX("unknown arch 0x{:x}.", (uint16_t) subgraph_executor.GetCoreArchID());
    }

    if (weight_type == SpineDType::kInt8 || weight_type == SpineDType::kFloat16) {
        if (transpose_b_case_ == TransposeBCase::Identity || transpose_b_case_ == TransposeBCase::B0213) {
            // NK
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size,
                                                                            b_byte_size, nb, kb, false, false);
        } else {
            // KN
            pack_b_function = mlir::speir::spekernel::get_spe_pack_function(pack_core_info_u64, b_byte_size,
                                                                            b_byte_size, kb, nb, true, true);
        }
    } else {
        SPINE_THROW_EX("weight dtype {0} not implemented.", ::spacemit::core::SpineDTypeToString(weight_type));
    }

    SPINE_EXPECT(pack_b_function != nullptr, "failed to get multi-head matmul pack b function.");
}

void SpineMultiHeadMatMulImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl) {
    SpineGemmDispatchMMT4D::ReDispatch(subgraph_executor, operator_impl);

    auto * group_matmul_op = static_cast<SpineMultiHeadMatMulOperator *>(operator_impl);
    auto & feature_tensor  = group_matmul_op->GetInputTensor(0);
    auto & weight_tensor   = group_matmul_op->GetInputTensor(1);
    auto   a_shape =
        InferTransposeShape(feature_tensor.tensor->tensor_info.shape, group_matmul_op->TransposeA(), "transA");
    auto & b_shape = weight_tensor.tensor->tensor_info.shape;

    switch (transpose_b_case_) {
        case TransposeBCase::Identity:
            batch_count_  = b_shape[0];
            head_count_   = b_shape[1];
            batch_stride_ = b_shape[1] * b_shape[2] * b_shape[3] * b_byte_size;
            head_stride_  = b_shape[2] * b_shape[3] * b_byte_size;
            n_stride_     = b_shape[3] * b_byte_size;
            k_stride_     = b_byte_size;
            break;
        case TransposeBCase::B0132:
            batch_count_  = b_shape[0];
            head_count_   = b_shape[1];
            batch_stride_ = b_shape[1] * b_shape[2] * b_shape[3] * b_byte_size;
            head_stride_  = b_shape[2] * b_shape[3] * b_byte_size;
            k_stride_     = b_shape[3] * b_byte_size;
            n_stride_     = b_byte_size;
            break;
        case TransposeBCase::B0213:
            batch_count_  = b_shape[0];
            head_count_   = b_shape[2];
            batch_stride_ = b_shape[1] * b_shape[2] * b_shape[3] * b_byte_size;
            n_stride_     = b_shape[2] * b_shape[3] * b_byte_size;
            head_stride_  = b_shape[3] * b_byte_size;
            k_stride_     = b_byte_size;
            break;
        case TransposeBCase::B0231:
            batch_count_  = b_shape[0];
            head_count_   = b_shape[2];
            batch_stride_ = b_shape[1] * b_shape[2] * b_shape[3] * b_byte_size;
            k_stride_     = b_shape[2] * b_shape[3] * b_byte_size;
            head_stride_  = b_shape[3] * b_byte_size;
            n_stride_     = b_byte_size;
            break;
        default:
            SPINE_THROW_EX("unsupported transpose_b_case_.");
    }

    SPINE_EXPECT(batch_count_ * head_count_ == gemm_batch,
                 "multi-head matmul weight batch mismatch: batch {} * head {} != gemm_batch {}.", batch_count_,
                 head_count_, gemm_batch);
    SPINE_EXPECT(a_shape[0] == batch_count_ && a_shape[1] == head_count_,
                 "multi-head matmul feature batch/head mismatch: feature [{}, {}], weight [{}, {}].", a_shape[0],
                 a_shape[1], batch_count_, head_count_);
    SPINE_EXPECT(a_shape[2] == gemm_m && a_shape[3] == gemm_k,
                 "multi-head matmul feature M/K mismatch: feature [{}, {}], gemm [{}, {}].", a_shape[2], a_shape[3],
                 gemm_m, gemm_k);
}

bool SpineMultiHeadMatMulImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl) {
    return true;
}

bool SpineMultiHeadMatMulImpl::SpecialLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl) {
    return false;
}

void SpineMultiHeadMatMulImpl::PackOnlineRowSum(SpineComputeContext *       context,
                                                SpineOperatorPackedTensor * input_tensors,
                                                void *                      epilogue) {
    if (transpose_a_case_ == TransposeACase::Identity) {
        SpineGemmDispatchMMT4D::PackOnlineRowSum(context, input_tensors, epilogue);
        return;
    }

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

    auto    weight_type = b_tensor_pkg.tensor->tensor_info.data_type;
    int64_t reorder_weight_size =
        ::spacemit::utils::ceil_align(gemm_batch * gemm_n * gemm_k * b_byte_size, int64_t{ SPINE_CACHE_LINE });

    epilogue_args->parameters.MMT4D.rows_sum = reinterpret_cast<int32_t *>(
        workspace_buffer + reorder_weight_size + gemm_batch * b_block_ptr.Dim(0) * b_block_ptr.Stride(0));
    epilogue_args->parameters.MMT4D.rows_sum_stride_1 = sizeof(int32_t);
    epilogue_args->parameters.MMT4D.rows_sum_stride_0 = mb * sizeof(int32_t);

    auto * a_ptr = a_tensor_pkg.tensor->GetBuffer<int8_t>();
    for (int64_t b = batch_start; b < batch_end; ++b) {
        if (weight_type == SpineDType::kInt8) {
            auto   batch_idx = b / head_count_;
            auto   head_idx  = b % head_count_;
            auto * feature_src_data =
                a_ptr + (batch_idx * gemm_m * head_count_ * gemm_k + head_idx * gemm_k) * a_byte_size;
            auto * feature_row_sum = epilogue_args->parameters.MMT4D.rows_sum;
            SPINE_KERNEL_DEBUG_PROFILE(
                SpineGemmRowSum<int8_t>(feature_src_data, head_count_ * gemm_k * a_byte_size, a_byte_size,
                                        feature_row_sum + b * ::spacemit::utils::ceil_divide(gemm_m, mb) * mb, gemm_m,
                                        gemm_k, mb, kb, a_tensor_pkg.zero_point_value, b_tensor_pkg.zero_point_value);
                , "multi-head matmul a row sum", context, context->tid, {});
        }
    }
    return;
}

BlockPtr<2> SpineMultiHeadMatMulImpl::MakeThreadedABlockPtr(SpineOperatorPackedTensor & a_tensor_pkg,
                                                            int8_t *                    a_ptr,
                                                            int64_t                     batch_index,
                                                            int64_t                     threaded_m_tile) {
    if (transpose_a_case_ == TransposeACase::Identity) {
        return SpineGemmDispatchMMT4D::MakeThreadedABlockPtr(a_tensor_pkg, a_ptr, batch_index, threaded_m_tile);
    }

    auto batch_idx = batch_index / head_count_;
    auto head_idx  = batch_index % head_count_;

    auto * a_base_ptr = a_ptr + (batch_idx * gemm_m * head_count_ * gemm_k + head_idx * gemm_k) * a_byte_size;

    return makeBlockPtr<2>(a_tensor_pkg.tensor->tensor_info.data_type, a_base_ptr, threaded_m_tile, gemm_k,
                           head_count_ * gemm_k * a_byte_size, a_byte_size);
}

BlockPtr<2> SpineMultiHeadMatMulImpl::MakeThreadedCBlockPtr(SpineOperatorPackedTensor & c_tensor_pkg,
                                                            int8_t *                    c_ptr,
                                                            int64_t                     batch_index,
                                                            int64_t                     threaded_m_tile,
                                                            int64_t                     threaded_n_tile) {
    if (transpose_c_case_ == TransposeCCase::Identity) {
        return SpineGemmDispatchMMT4D::MakeThreadedCBlockPtr(c_tensor_pkg, c_ptr, batch_index, threaded_m_tile,
                                                             threaded_n_tile);
    }

    auto batch_idx = batch_index / head_count_;
    auto head_idx  = batch_index % head_count_;

    auto * c_base_ptr = c_ptr + (batch_idx * gemm_m * head_count_ * gemm_n + head_idx * gemm_n) * c_byte_size;

    return makeBlockPtr<2>(c_tensor_pkg.tensor->tensor_info.data_type, c_base_ptr, threaded_m_tile, threaded_n_tile,
                           head_count_ * gemm_n * c_byte_size, c_byte_size);
}

}  // namespace spacemit::operators
