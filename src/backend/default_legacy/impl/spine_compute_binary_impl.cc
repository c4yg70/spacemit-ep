// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_binary_impl.h"

#include "backend/default_legacy/spine_binary.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

namespace {

OnnxTensorInfo MakePackedBinaryTensorInfo(const SpineOperatorPackedTensor & output_tensor_pkg) {
    auto & output_shape       = output_tensor_pkg.tensor->tensor_info.shape;
    auto   rank               = output_shape.size();
    auto   output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + rank - 1);

    return OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.data_type,
                          { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                            ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                            PACKED_LAYOUT_M, PACKED_LAYOUT_N });
}

bool IsSameExpandShape(const SpineDims & input_expand_dims, const SpineDims & output_expand_dims) {
    if (input_expand_dims.size() != output_expand_dims.size()) {
        return false;
    }

    for (size_t i = 0; i < output_expand_dims.size(); ++i) {
        if (input_expand_dims[i] != output_expand_dims[i]) {
            return false;
        }
    }

    return true;
}

bool IsBiasBroadcastExpandShape(const SpineDims & input_expand_dims, const SpineDims & output_expand_dims) {
    if (input_expand_dims.size() != output_expand_dims.size() || input_expand_dims.empty()) {
        return false;
    }

    auto rank = input_expand_dims.size();
    for (size_t i = 0; i + 1 < rank; ++i) {
        if (input_expand_dims[i] != 1) {
            return false;
        }
    }

    return input_expand_dims[rank - 1] == output_expand_dims[rank - 1];
}

template <typename T>
void PackedBroadcastConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                             SpineOperatorPackedTensor &       const_tensor_pkg,
                             const SpineDims &                 output_shape,
                             const OnnxTensorInfo &            packed_output_tensor_info,
                             void *&                           packed_constant_buffer) {
    auto   output_reduce_size     = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.end() - 1);
    auto   output_inner_size      = output_shape.back();
    auto   output_byte_size       = ::spacemit::core::SpineDTypeToBytes(const_tensor_pkg.tensor->tensor_info.data_type);
    auto * constant_data          = const_tensor_pkg.tensor->GetBuffer<T>();
    auto   expanded_constant_size = static_cast<size_t>(output_reduce_size * output_inner_size * output_byte_size);
    auto * expanded_constant      = static_cast<uint8_t *>(subgraph_executor.AllocateData(expanded_constant_size));

    auto constant_row_size = static_cast<size_t>(output_inner_size * output_byte_size);
    for (int64_t mi = 0; mi < output_reduce_size; ++mi) {
        auto * row_ptr = expanded_constant + mi * constant_row_size;
        spe_memcpy(row_ptr, constant_data, constant_row_size);
    }

    auto packed_buffer_size = packed_output_tensor_info.numel * output_byte_size;
    packed_constant_buffer  = subgraph_executor.AllocateData(packed_buffer_size);

    auto packed_function =
        mlir::speir::spekernel::get_spe_pack_function(subgraph_executor.GetCoreInfoU64(), output_byte_size,
                                                      output_byte_size, PACKED_LAYOUT_M, PACKED_LAYOUT_N, false, false);

    uint64_t pack_pad_value = 0;
    if constexpr (std::is_same_v<T, int8_t>) {
        *(reinterpret_cast<int8_t *>(&pack_pad_value)) = static_cast<int8_t>(const_tensor_pkg.zero_point_value);
    } else {
        static_assert(std::is_same_v<T, int8_t>, "only s8 packed constant materialization is supported");
    }

    auto mc = packed_output_tensor_info.shape[0];
    auto nc = packed_output_tensor_info.shape[1];
    packed_function(
        expanded_constant, 0, { output_inner_size * output_byte_size, output_byte_size }, packed_constant_buffer, 0,
        { nc * PACKED_LAYOUT_M * PACKED_LAYOUT_N * output_byte_size,
          PACKED_LAYOUT_M * PACKED_LAYOUT_N * output_byte_size },
        { output_reduce_size, output_inner_size }, { mc, nc, PACKED_LAYOUT_M, PACKED_LAYOUT_N }, &pack_pad_value);
}

template <bool is_static_quantized>
bool CanUsePackedConstantBranch(SpineOperator *   operator_impl_raw,
                                const SpineDims & lhs_expand_dims,
                                const SpineDims & rhs_expand_dims,
                                const SpineDims & output_expand_dims,
                                bool &            lhs_is_packed_data,
                                bool &            rhs_is_packed_data,
                                bool &            lhs_is_packed_constant,
                                bool &            rhs_is_packed_constant) {
    lhs_is_packed_data     = false;
    rhs_is_packed_data     = false;
    lhs_is_packed_constant = false;
    rhs_is_packed_constant = false;

    if (operator_impl_raw->GetNode()->OpType() != "Add") {
        return false;
    }

    auto & lhs_tensor_pkg = operator_impl_raw->GetInputTensor(0);
    auto & rhs_tensor_pkg = operator_impl_raw->GetInputTensor(1);
    auto   lhs_type       = lhs_tensor_pkg.tensor->tensor_info.data_type;
    auto   rhs_type       = rhs_tensor_pkg.tensor->tensor_info.data_type;

    if (lhs_type != SpineDType::kInt8 || rhs_type != SpineDType::kInt8) {
        return false;
    }

    auto lhs_exact = IsSameExpandShape(lhs_expand_dims, output_expand_dims);
    auto rhs_exact = IsSameExpandShape(rhs_expand_dims, output_expand_dims);
    auto lhs_bias =
        lhs_tensor_pkg.tensor->IsConstant() && IsBiasBroadcastExpandShape(lhs_expand_dims, output_expand_dims);
    auto rhs_bias =
        rhs_tensor_pkg.tensor->IsConstant() && IsBiasBroadcastExpandShape(rhs_expand_dims, output_expand_dims);

    lhs_is_packed_data = lhs_tensor_pkg.tensor->IsPackedLayout() && lhs_exact && !lhs_tensor_pkg.tensor->IsConstant();
    rhs_is_packed_data = rhs_tensor_pkg.tensor->IsPackedLayout() && rhs_exact && !rhs_tensor_pkg.tensor->IsConstant();
    lhs_is_packed_constant = lhs_bias && rhs_is_packed_data;
    rhs_is_packed_constant = rhs_bias && lhs_is_packed_data;

    return lhs_is_packed_constant || rhs_is_packed_constant;
}

SPINE_FORCE_INLINE
int64_t ComputeInputIndex(int64_t           output_index,
                          const SpineDims & input_shape,
                          int64_t           input_shape_numel,
                          const SpineDims & expand_shape_stride,
                          const SpineDims & output_shape) {
    int64_t input_index = 0;
    int64_t temp_index  = output_index;
    for (int64_t i = output_shape.size() - 1; i >= 0; i--) {
        int64_t dim_size = output_shape[i];
        int64_t pos      = temp_index % dim_size;
        temp_index       = temp_index / dim_size;

        input_index += pos * expand_shape_stride[i];
    }

    return input_index % input_shape_numel;
};

template <bool is_static_quantized>
void ComputeBinaryBroadCast(SpineComputeContext *       context,
                            SpineComputeDispatch *      dispatch_raw,
                            SpineOperatorPackedTensor * lhs_tensor_pkg,
                            SpineOperatorPackedTensor * rhs_tensor_pkg,
                            SpineOperatorPackedTensor * output_tensor_pkg) {
    auto * dispatch = static_cast<SpineBinaryImpl<is_static_quantized> *>(dispatch_raw);
    auto   ith      = context->tid;
    auto   nth      = context->tnum;

    void * lhs    = lhs_tensor_pkg->tensor->GetBufferRaw();
    void * rhs    = rhs_tensor_pkg->tensor->GetBufferRaw();
    void * output = output_tensor_pkg->tensor->GetBufferRaw();

    auto input_byte_size  = dispatch->input_byte_size;
    auto output_byte_size = dispatch->output_byte_size;

    if (output_tensor_pkg->tensor->IsPackedLayout()) {
        lhs    = dispatch->lhs_use_packed_constant ? dispatch->packed_constant_buffer :
                                                     lhs_tensor_pkg->tensor->GetPackedBufferRaw();
        rhs    = dispatch->rhs_use_packed_constant ? dispatch->packed_constant_buffer :
                                                     rhs_tensor_pkg->tensor->GetPackedBufferRaw();
        output = output_tensor_pkg->tensor->GetPackedBufferRaw();

        auto packed_numel        = output_tensor_pkg->tensor->packed_tensor_info.numel;
        auto numel_per_thread    = ::spacemit::utils::ceil_divide(packed_numel, nth);
        auto kernel_function_idx = 0;
        for (int64_t i = ith * numel_per_thread; i < packed_numel; i += nth * numel_per_thread) {
            auto cur_numel = std::min(numel_per_thread, packed_numel - i);
            if constexpr (is_static_quantized) {
                dispatch->quantized_kernel_function[kernel_function_idx](
                    lhs, i * input_byte_size, input_byte_size, rhs, i * input_byte_size, input_byte_size, output,
                    i * output_byte_size, output_byte_size, cur_numel, cur_numel, cur_numel,
                    lhs_tensor_pkg->scale_value, lhs_tensor_pkg->zero_point_value, rhs_tensor_pkg->scale_value,
                    rhs_tensor_pkg->zero_point_value, output_tensor_pkg->scale_value,
                    output_tensor_pkg->zero_point_value);
            } else {
                dispatch->kernel_function[kernel_function_idx](
                    lhs, i * input_byte_size, input_byte_size, rhs, i * input_byte_size, input_byte_size, output,
                    i * output_byte_size, output_byte_size, cur_numel, cur_numel, cur_numel);
            }
        }
    } else {
        std::array<int64_t, 2> parallel_loop_range;
        parallel_loop_range[0] = dispatch->outer_shape_size;
        parallel_loop_range[1] = dispatch->inner_shape_size;

        schedule::ParallelScheduleForRange<2>(
            ith, nth, parallel_loop_range,
            [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
                const int64_t out_n_start = std::get<0>(range_index_cur[0]);
                const int64_t out_n_end   = std::get<1>(range_index_cur[0]);
                const int64_t out_c_start = std::get<0>(range_index_cur[1]);
                const int64_t out_c_end   = std::get<1>(range_index_cur[1]);

                int64_t out_c_size = out_c_end - out_c_start;
                int64_t lhs_c_size = std::min(dispatch->lhs_inner_shape_size, out_c_size);
                int64_t rhs_c_size = std::min(dispatch->rhs_inner_shape_size, out_c_size);
                for (int64_t n = out_n_start; n < out_n_end; ++n) {
                    auto lhs_index = ComputeInputIndex(n, dispatch->lhs_dims, dispatch->lhs_outer_shape_size,
                                                       dispatch->lhs_shape_strides, dispatch->out_dims);
                    auto rhs_index = ComputeInputIndex(n, dispatch->rhs_dims, dispatch->rhs_outer_shape_size,
                                                       dispatch->rhs_shape_strides, dispatch->out_dims);

                    int64_t out_offset = (n * dispatch->inner_shape_size + out_c_start % dispatch->inner_shape_size) *
                                         dispatch->output_byte_size;
                    int64_t lhs_offset =
                        (lhs_index * dispatch->lhs_inner_shape_size + out_c_start % dispatch->lhs_inner_shape_size) *
                        dispatch->input_byte_size;
                    int64_t rhs_offset =
                        (rhs_index * dispatch->rhs_inner_shape_size + out_c_start % dispatch->rhs_inner_shape_size) *
                        dispatch->input_byte_size;

                    if constexpr (is_static_quantized) {
                        dispatch->quantized_kernel_function[dispatch->kernel_function_index](
                            lhs, lhs_offset, input_byte_size, rhs, rhs_offset, input_byte_size, output, out_offset,
                            output_byte_size, lhs_c_size, rhs_c_size, out_c_size, lhs_tensor_pkg->scale_value,
                            lhs_tensor_pkg->zero_point_value, rhs_tensor_pkg->scale_value,
                            rhs_tensor_pkg->zero_point_value, output_tensor_pkg->scale_value,
                            output_tensor_pkg->zero_point_value);
                    } else {
                        dispatch->kernel_function[dispatch->kernel_function_index](
                            lhs, lhs_offset, input_byte_size, rhs, rhs_offset, input_byte_size, output, out_offset,
                            output_byte_size, lhs_c_size, rhs_c_size, out_c_size);
                    }
                }
            },
            nullptr);
    }
}

}  // namespace

template <bool is_static_quantized>
void SpineBinaryImpl<is_static_quantized>::operator()(SpineComputeContext *       context,
                                                      SpineOperatorPackedTensor * input_tensors,
                                                      int64_t                     input_tensor_size,
                                                      SpineOperatorPackedTensor * output_tensors,
                                                      int64_t                     output_tensor_size,
                                                      void *                      prologue_args,
                                                      void *                      epilogue_args) {
    if constexpr (is_static_quantized) {
        ComputeBinaryBroadCast<true>(context, this, &input_tensors[0], &input_tensors[1], &output_tensors[0]);
    } else {
        ComputeBinaryBroadCast<false>(context, this, &input_tensors[0], &input_tensors[1], &output_tensors[0]);
    }
};

template <bool is_static_quantized>
void SpineBinaryImpl<is_static_quantized>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                    SpineOperator *                   operator_impl) {
    auto   binary_op_type    = operator_impl->GetNode()->OpType();
    auto & lhs_tensor_pkg    = operator_impl->GetInputTensor(0);
    auto & rhs_tensor_pkg    = operator_impl->GetInputTensor(1);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    lhs_dims.reserve(8);
    rhs_dims.reserve(8);
    out_dims.reserve(8);

    lhs_strides.reserve(8);
    rhs_strides.reserve(8);

    lhs_shape_strides.reserve(8);
    rhs_shape_strides.reserve(8);

    auto * output_memory = operator_impl->GetOutputTensor(0).tensor;
    auto   output_type   = output_memory->tensor_info.data_type;

    input_byte_size  = ::spacemit::core::SpineDTypeToBytes(lhs_tensor_pkg.tensor->tensor_info.data_type);
    output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_tensor_pkg.tensor->tensor_info.data_type);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (binary_op_type == "Add") {
        if constexpr (is_static_quantized) {
            if (output_type == SpineDType::kInt8) {
                quantized_kernel_function[0] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::ADD, false);
                quantized_kernel_function[1] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::ADD, true);
            }
        } else if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::ADD,
                false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::ADD,
                true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::ADD, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::ADD, true);
        }
    } else if (binary_op_type == "Mul") {
        if constexpr (is_static_quantized) {
            if (output_type == SpineDType::kInt8) {
                quantized_kernel_function[0] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::MUL, false);
                quantized_kernel_function[1] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::MUL, true);
            }
        } else if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::MUL,
                false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::MUL,
                true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::MUL, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::MUL, true);
        }
    } else if (binary_op_type == "Sub") {
        if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::SUB,
                false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::SUB,
                true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::SUB, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::SUB, true);
        }
    } else if (binary_op_type == "Div") {
        if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::DIV,
                false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::DIV,
                true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::DIV, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::DIV, true);
        }
    } else if (binary_op_type == "Pow") {
        if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::POW,
                false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float), mlir::speir::spekernel::spe_binary_op::POW,
                true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::POW, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::POW, true);
        }
    } else if (binary_op_type == "PRelu") {
        if constexpr (is_static_quantized) {
            if (output_type == SpineDType::kInt8) {
                quantized_kernel_function[0] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::PReLU, false);
                quantized_kernel_function[1] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), typeid(int8_t),
                    mlir::speir::spekernel::spe_binary_op::PReLU, true);
            } else if (output_type == SpineDType::kUInt8) {
                quantized_kernel_function[0] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
                    mlir::speir::spekernel::spe_binary_op::PReLU, false);
                quantized_kernel_function[1] = mlir::speir::spekernel::get_spe_binary_quantize_function(
                    core_info_u64, typeid(uint8_t), typeid(uint8_t), typeid(uint8_t),
                    mlir::speir::spekernel::spe_binary_op::PReLU, true);
            }
        } else if (output_type == SpineDType::kFloat32) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float),
                mlir::speir::spekernel::spe_binary_op::PReLU, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(float), typeid(float), typeid(float),
                mlir::speir::spekernel::spe_binary_op::PReLU, true);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function[0] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::PReLU, false);
            kernel_function[1] = mlir::speir::spekernel::get_spe_binary_function(
                core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), typeid(_spe_fp16_),
                mlir::speir::spekernel::spe_binary_op::PReLU, true);
        }
    }

    if (kernel_function[0] == nullptr && quantized_kernel_function[0] == nullptr) {
        SPINE_THROW_EX("operator {0} not implemented.", binary_op_type);
    }
    if (kernel_function[1] == nullptr && quantized_kernel_function[1] == nullptr) {
        SPINE_THROW_EX("operator {0} not implemented.", binary_op_type);
    }
}

template <bool is_static_quantized>
bool SpineBinaryImpl<is_static_quantized>::SpecialLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                         SpineOperator *                   operator_impl_raw) {
    auto * binary_operator    = static_cast<SpineBinaryOperator *>(operator_impl_raw);
    auto & lhs_expand_dims    = binary_operator->LhsExpandDims();
    auto & rhs_expand_dims    = binary_operator->RhsExpandDims();
    auto & output_expand_dims = binary_operator->GetOutputTensor(0).tensor->tensor_info.shape;
    bool   lhs_is_packed_data = false;
    bool   rhs_is_packed_data = false;
    bool   lhs_is_const_pack  = false;
    bool   rhs_is_const_pack  = false;

    auto lhs_exact = IsSameExpandShape(lhs_expand_dims, output_expand_dims);
    auto rhs_exact = IsSameExpandShape(rhs_expand_dims, output_expand_dims);

    if (lhs_exact && rhs_exact) {
        return operator_impl_raw->IsStaticQuantized();
    }

    return CanUsePackedConstantBranch<is_static_quantized>(operator_impl_raw, lhs_expand_dims, rhs_expand_dims,
                                                           output_expand_dims, lhs_is_packed_data, rhs_is_packed_data,
                                                           lhs_is_const_pack, rhs_is_const_pack);
}

template <bool is_static_quantized>
void SpineBinaryImpl<is_static_quantized>::ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                           SpineOperator *                   operator_impl_raw) {
    auto * binary_operator    = static_cast<SpineBinaryOperator *>(operator_impl_raw);
    auto & lhs_tensor_pkg     = operator_impl_raw->GetInputTensor(0);
    auto & rhs_tensor_pkg     = operator_impl_raw->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl_raw->GetOutputTensor(0);
    auto & lhs_expand_dims    = binary_operator->LhsExpandDims();
    auto & rhs_expand_dims    = binary_operator->RhsExpandDims();
    auto & output_expand_dims = output_tensor_pkg.tensor->tensor_info.shape;

    auto packed_output_tensor_info = MakePackedBinaryTensorInfo(output_tensor_pkg);

    lhs_use_packed_constant = false;
    rhs_use_packed_constant = false;

    if (lhs_tensor_pkg.tensor->IsPackedLayout() && rhs_tensor_pkg.tensor->IsPackedLayout()) {
        lhs_tensor_pkg.use_packed_layout = true;
        rhs_tensor_pkg.use_packed_layout = true;
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
    } else {
        bool lhs_is_packed_data = false;
        bool rhs_is_packed_data = false;
        bool lhs_is_const_pack  = false;
        bool rhs_is_const_pack  = false;
        if (CanUsePackedConstantBranch<is_static_quantized>(operator_impl_raw, lhs_expand_dims, rhs_expand_dims,
                                                            output_expand_dims, lhs_is_packed_data, rhs_is_packed_data,
                                                            lhs_is_const_pack, rhs_is_const_pack)) {
            output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);

            if (lhs_is_const_pack) {
                rhs_tensor_pkg.use_packed_layout = true;
                lhs_use_packed_constant          = true;
                PackedBroadcastConstant<int8_t>(subgraph_executor, lhs_tensor_pkg, output_expand_dims,
                                                packed_output_tensor_info, packed_constant_buffer);
            } else if (rhs_is_const_pack) {
                lhs_tensor_pkg.use_packed_layout = true;
                rhs_use_packed_constant          = true;
                PackedBroadcastConstant<int8_t>(subgraph_executor, rhs_tensor_pkg, output_expand_dims,
                                                packed_output_tensor_info, packed_constant_buffer);
            }
        }
    }
}

template <bool is_static_quantized>
void SpineBinaryImpl<is_static_quantized>::ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                               SpineOperator *                   operator_impl_raw) {
    auto * binary_operator    = static_cast<SpineBinaryOperator *>(operator_impl_raw);
    auto & lhs_tensor_pkg     = operator_impl_raw->GetInputTensor(0);
    auto & rhs_tensor_pkg     = operator_impl_raw->GetInputTensor(1);
    auto & output_tensor_pkg  = operator_impl_raw->GetOutputTensor(0);
    auto & lhs_expand_dims    = binary_operator->LhsExpandDims();
    auto & rhs_expand_dims    = binary_operator->RhsExpandDims();
    auto & output_expand_dims = output_tensor_pkg.tensor->tensor_info.shape;

    auto packed_output_tensor_info = MakePackedBinaryTensorInfo(output_tensor_pkg);

    if (output_tensor_pkg.tensor->IsPackedLayout()) {
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
        inner_shape_size = packed_output_tensor_info.numel;
    } else if (lhs_tensor_pkg.tensor->IsPackedLayout() && rhs_tensor_pkg.tensor->IsPackedLayout()) {
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
        inner_shape_size = packed_output_tensor_info.numel;

        operator_impl_raw->AppendPostUnpackOperator(subgraph_executor);
    } else {
        bool lhs_is_packed_data = false;
        bool rhs_is_packed_data = false;
        bool lhs_is_const_pack  = false;
        bool rhs_is_const_pack  = false;
        if (CanUsePackedConstantBranch<is_static_quantized>(operator_impl_raw, lhs_expand_dims, rhs_expand_dims,
                                                            output_expand_dims, lhs_is_packed_data, rhs_is_packed_data,
                                                            lhs_is_const_pack, rhs_is_const_pack)) {
            output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
            inner_shape_size = packed_output_tensor_info.numel;

            operator_impl_raw->AppendPostUnpackOperator(subgraph_executor);
        }
    }
}

template <bool is_static_quantized>
void SpineBinaryImpl<is_static_quantized>::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                      SpineOperator *                   operator_impl) {
    auto * binary_operator    = static_cast<SpineBinaryOperator *>(operator_impl);
    auto   binary_op_type     = operator_impl->GetNode()->OpType();
    auto & lhs_expand_dims    = binary_operator->LhsExpandDims();
    auto & rhs_expand_dims    = binary_operator->RhsExpandDims();
    auto & output_expand_dims = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    auto   out_rank           = output_expand_dims.size();

    int64_t broadcast_dim = out_rank - 1;

    lhs_inner_shape_size = lhs_expand_dims[out_rank - 1];
    rhs_inner_shape_size = rhs_expand_dims[out_rank - 1];
    inner_shape_size     = output_expand_dims[out_rank - 1];
    for (int64_t i = 1; i < out_rank; ++i) {
        auto lhs_inner_shape_size_next = lhs_inner_shape_size * lhs_expand_dims[out_rank - 1 - i];
        auto rhs_inner_shape_size_next = rhs_inner_shape_size * rhs_expand_dims[out_rank - 1 - i];
        auto inner_shape_size_next     = inner_shape_size * output_expand_dims[out_rank - 1 - i];
        if ((lhs_inner_shape_size_next != inner_shape_size_next && lhs_inner_shape_size_next != 1) ||
            (rhs_inner_shape_size_next != inner_shape_size_next && rhs_inner_shape_size_next != 1)) {
            break;
        }

        inner_shape_size     = inner_shape_size_next;
        lhs_inner_shape_size = lhs_inner_shape_size_next;
        rhs_inner_shape_size = rhs_inner_shape_size_next;
        broadcast_dim -= 1;
    }

    outer_shape_size     = 1;
    lhs_outer_shape_size = 1;
    rhs_outer_shape_size = 1;
    if (broadcast_dim > 0) {
        lhs_dims.resize(broadcast_dim);
        rhs_dims.resize(broadcast_dim);
        out_dims.resize(broadcast_dim);
        lhs_strides.resize(broadcast_dim);
        rhs_strides.resize(broadcast_dim);
        lhs_shape_strides.resize(broadcast_dim);
        rhs_shape_strides.resize(broadcast_dim);

        for (int64_t i = 0; i < broadcast_dim; ++i) {
            lhs_dims[i] = lhs_expand_dims[i];
            rhs_dims[i] = rhs_expand_dims[i];
            out_dims[i] = output_expand_dims[i];
            outer_shape_size *= out_dims[i];
            lhs_outer_shape_size *= lhs_dims[i];
            rhs_outer_shape_size *= rhs_dims[i];
        }

        lhs_strides[broadcast_dim - 1] = 1;
        rhs_strides[broadcast_dim - 1] = 1;

        for (int64_t i = (broadcast_dim - 2); i >= 0; i--) {
            lhs_strides[i] = lhs_strides[i + 1] * lhs_dims[i + 1];
            rhs_strides[i] = rhs_strides[i + 1] * rhs_dims[i + 1];
        }

        for (int64_t i = 0; i < broadcast_dim; ++i) {
            if (lhs_dims[i] != out_dims[i]) {
                lhs_shape_strides[i] = 0;
            } else {
                lhs_shape_strides[i] = lhs_strides[i];
            }

            if (rhs_dims[i] != out_dims[i]) {
                rhs_shape_strides[i] = 0;
            } else {
                rhs_shape_strides[i] = rhs_strides[i];
            }
        }
    } else {
        lhs_dims.resize(0);
        rhs_dims.resize(0);
        out_dims.resize(0);
        lhs_strides.resize(0);
        rhs_strides.resize(0);
        lhs_shape_strides.resize(0);
        rhs_shape_strides.resize(0);
    }

    kernel_function_index = (lhs_inner_shape_size != rhs_inner_shape_size) ? 1 : 0;
}

template <bool is_static_quantized>
bool SpineBinaryImpl<is_static_quantized>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                   SpineOperator *                   operator_impl) {
    return true;
}

template class SpineBinaryImpl<false>;
template class SpineBinaryImpl<true>;

}  // namespace spacemit::operators
