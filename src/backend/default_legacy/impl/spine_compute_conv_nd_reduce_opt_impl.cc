// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_conv_nd_reduce_opt_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_dense_operator.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

bool IsAllValue(const SpineDims & dims, int64_t value) {
    return std::all_of(dims.begin(), dims.end(), [value](int64_t v) { return v == value; });
}

}  // namespace

void SpineConvNDReduceOptDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl_raw) {
    auto & input_shape     = operator_impl_raw->GetInputTensor(0).tensor->tensor_info.shape;
    auto & output_shape    = operator_impl_raw->GetOutputTensor(0).tensor->tensor_info.shape;
    auto   output_type     = operator_impl_raw->GetOutputTensor(0).tensor->tensor_info.data_type;
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);

    input_channels_  = input_shape.back();
    output_channels_ = output_shape.back();

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    vfmacc_function =
        mlir::speir::spekernel::get_spe_binary_function(core_info_u64, typeid(float), typeid(float), typeid(float),
                                                        mlir::speir::spekernel::spe_binary_op::MUL_ADD, true);

    permute_function = mlir::speir::spekernel::get_spe_permute_function(core_info_u64, input_output_byte_size);
}

bool SpineConvNDReduceOptDispatch::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl_raw) {
    auto * op       = static_cast<SpineDenseOperator *>(operator_impl_raw);
    bool   has_clip = op->ClipMinMax().has_value();

    if (has_clip || op->IsStaticQuantized() || op->IsDynamicQuantized()) {
        return false;
    }

    if (op->FusedWithBinary() > 0) {
        return false;
    }

    if (op->InputTensorCount() != 2 || op->OutputTensorCount() < 1) {
        return false;
    }

    if (subgraph_executor.GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        return false;
    }

    auto & input_tensor_pkg  = op->GetInputTensor(0);
    auto & weight_tensor_pkg = op->GetInputTensor(1);
    auto & output_tensor_pkg = op->GetOutputTensor(0);

    auto * input_tensor  = input_tensor_pkg.tensor;
    auto * weight_tensor = weight_tensor_pkg.tensor;
    auto * output_tensor = output_tensor_pkg.tensor;

    if (input_tensor == nullptr || weight_tensor == nullptr || output_tensor == nullptr) {
        return false;
    }

    if (input_tensor->IsPackedLayout() || output_tensor->IsPackedLayout()) {
        return false;
    }

    if (!weight_tensor->IsConstant()) {
        return false;
    }

    auto input_type  = input_tensor->tensor_info.data_type;
    auto weight_type = weight_tensor->tensor_info.data_type;
    auto output_type = output_tensor->tensor_info.data_type;

    bool fp_supported = input_type == SpineDType::kFloat32 && weight_type == input_type && output_type == input_type;
    if (!fp_supported) {
        return false;
    }

    auto & input_shape  = input_tensor->tensor_info.shape;
    auto & weight_shape = weight_tensor->tensor_info.shape;
    auto & output_shape = output_tensor->tensor_info.shape;

    if (input_shape.size() < 3 || output_shape.size() != input_shape.size()) {
        return false;
    }

    auto & kernel_shape = op->KernelShape();
    auto & strides      = op->Strides();
    auto & dilations    = op->Dilations();
    auto & pads         = op->Pads();

    if (kernel_shape.empty() || weight_shape.size() != kernel_shape.size() + 2) {
        return false;
    }

    if (!IsAllValue(kernel_shape, 1) || !IsAllValue(strides, 1) || !IsAllValue(dilations, 1) || !IsAllValue(pads, 0) ||
        op->Group() != 1) {
        return false;
    }

    int64_t in_channels = input_shape.back();
    if (weight_shape[0] != 1 || output_shape.back() != 1 || weight_shape[1] != in_channels) {
        return false;
    }

    if (in_channels != 16) {
        return false;
    }

    return true;
}

void SpineConvNDReduceOptDispatch::operator()(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor * input_tensors,
                                              int64_t                     input_tensor_size,
                                              SpineOperatorPackedTensor * output_tensors,
                                              int64_t                     output_tensor_size,
                                              void *                      prologue_args,
                                              void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_tensor  = input_tensors[0].tensor;
    auto * weight_tensor = input_tensors[1].tensor;
    auto * output_tensor = output_tensors[0].tensor;

    auto &        output_shape = output_tensor->tensor_info.shape;
    auto          input_type   = input_tensor->tensor_info.data_type;
    const int64_t batch_size   = output_shape[0];
    const int64_t spatial_size = ::spacemit::core::ShapeSize(output_shape.begin() + 1, output_shape.end() - 1);
    auto *        input_data   = input_tensor->GetBuffer<int8_t>();
    auto *        weight_data  = weight_tensor->GetBuffer<int8_t>();
    auto *        output_data  = output_tensor->GetBuffer<int8_t>();
    int64_t       zero_value{ 0 };

    SPINE_EXPECT(input_type == SpineDType::kFloat32, "SpineConvNDReduceOptDispatch only supports f32 fast path");

    auto *        tcm_buffer            = reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith));
    int64_t       tcm_size              = tcm_buffer ? static_cast<int64_t>(context->GetSharedMemSize()) : 0;
    const int64_t permute_inner_tile_n  = 32;
    const int64_t per_tile_input_bytes  = input_channels_ * input_output_byte_size;
    const int64_t per_tile_output_bytes = input_output_byte_size;
    const int64_t per_tile_bytes        = per_tile_input_bytes + per_tile_output_bytes;
    const int64_t tcm_n_tile =
        (tcm_buffer != nullptr && per_tile_bytes > 0) ? std::max<int64_t>(1, tcm_size / per_tile_bytes) : 0;

    std::array<int64_t, 2> parallel_loop_range = { batch_size, spatial_size };
    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            auto b_start = std::get<0>(range_index_cur[0]);
            auto b_end   = std::get<1>(range_index_cur[0]);
            auto n_start = std::get<0>(range_index_cur[1]);
            auto n_end   = std::get<1>(range_index_cur[1]);

            if (b_start >= b_end || n_start >= n_end) {
                return;
            }

            for (int64_t b_idx = b_start; b_idx < b_end; ++b_idx) {
                const int64_t batch_input_offset  = b_idx * spatial_size * input_channels_ * input_output_byte_size;
                const int64_t batch_output_offset = b_idx * spatial_size * input_output_byte_size;

                for (int64_t tile_start = n_start; tile_start < n_end; tile_start += tcm_n_tile) {
                    const int64_t cur_n              = std::min(tcm_n_tile, n_end - tile_start);
                    const int64_t tcm_input_bytes    = cur_n * input_channels_ * input_output_byte_size;
                    const int64_t tcm_result_bytes   = cur_n * input_output_byte_size;
                    auto *        tcm_permute_buffer = tcm_buffer;
                    auto *        tcm_output_buffer  = tcm_buffer + tcm_input_bytes;

                    // step1. ddr -> tcm with permute nc -> cn by inner fixed n=32 blocks
                    SPINE_KERNEL_DEBUG_PROFILE(
                        for (int64_t inner_n_start = 0; inner_n_start < cur_n; inner_n_start += permute_inner_tile_n) {
                            const int64_t cur_inner_n = std::min(permute_inner_tile_n, cur_n - inner_n_start);
                            permute_function(input_data,
                                             batch_input_offset + (tile_start + inner_n_start) * input_channels_ *
                                                                      input_output_byte_size,
                                             { input_channels_ * input_output_byte_size, input_output_byte_size },
                                             tcm_permute_buffer, inner_n_start * input_output_byte_size,
                                             { cur_n * input_output_byte_size, input_output_byte_size },
                                             { cur_inner_n, input_channels_ }, nullptr);
                        },
                        "conv_reduce_permute", context, context->tid, { "cur_n", std::to_string(cur_n) });

                    spe_fill_n<1>(tcm_output_buffer, tcm_result_bytes, &zero_value);

                    // step2. loop c to calc: out += input[c, n] * weight[c]
                    SPINE_KERNEL_DEBUG_PROFILE(
                        for (int64_t c_idx = 0; c_idx < input_channels_; ++c_idx) {
                            vfmacc_function(tcm_permute_buffer, c_idx * cur_n * input_output_byte_size,
                                            input_output_byte_size, weight_data, c_idx * input_output_byte_size,
                                            input_output_byte_size, tcm_output_buffer, 0, input_output_byte_size, cur_n,
                                            1, cur_n);
                        },
                        "conv_reduce_vfmacc", context, context->tid);

                    // step3. tcm -> ddr
                    SPINE_KERNEL_DEBUG_PROFILE(
                        spe_memcpy(output_data + batch_output_offset + tile_start * input_output_byte_size,
                                   tcm_output_buffer, tcm_result_bytes),
                        "conv_reduce_tcm-ddr", context, context->tid);
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
