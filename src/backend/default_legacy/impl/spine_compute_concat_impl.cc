// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_concat_impl.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_concat.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

namespace {
template <QuantMode quant_mode_v>
void ComputeConcatPerThread(SpineComputeDispatch *                dispatch_raw,
                            std::vector<void *> &                 inputs,
                            std::vector<std::array<int64_t, 3>> & input_dims,
                            std::vector<std::array<int64_t, 3>> & input_strides,
                            void *                                output,
                            std::array<int64_t, 3> &              output_dims,
                            std::array<int64_t, 3> &              output_strides,
                            int64_t                               outer_start,
                            int64_t                               outer_end,
                            int64_t                               inner_start,
                            int64_t                               inner_end) {
    int64_t axis_index = 0;
    auto *  dispatch   = static_cast<SpineConcatImpl<quant_mode_v> *>(dispatch_raw);
    auto    inner_size = inner_end - inner_start;
    auto    outer_size = outer_end - outer_start;
    for (size_t i = 0; i < input_dims.size(); ++i) {
        auto & cur_input_stride = input_strides[i];
        auto & cur_input_dim    = input_dims[i];

        int64_t src_offset = inner_start * cur_input_stride[2] + outer_start * cur_input_stride[0];
        int64_t dst_offset =
            inner_start * output_strides[2] + axis_index * output_strides[1] + outer_start * output_strides[0];

        if constexpr (quant_mode_v == QuantMode::QDQRequant) {
            dispatch->kernel_quantize_function(inputs[i], src_offset, cur_input_stride[0], output, dst_offset,
                                               output_strides[0], dispatch->input_scales[i],
                                               dispatch->input_zero_points[i], dispatch->output_scale,
                                               dispatch->output_zero_point, outer_size, cur_input_dim[1] * inner_size);
        } else if constexpr (quant_mode_v == QuantMode::DQOnly) {
            for (int64_t outer_idx = 0; outer_idx < outer_size; ++outer_idx) {
                int64_t loop_in_offset  = outer_idx * cur_input_stride[0];
                int64_t loop_out_offset = outer_idx * output_strides[0];
                dispatch->kernel_dequantize_function(
                    inputs[i], src_offset + loop_in_offset, { cur_input_stride[0], cur_input_stride[2] },
                    &dispatch->input_scales[i], 0, { sizeof(float) }, &dispatch->input_zero_points[i], 0,
                    { cur_input_stride[2] }, output, dst_offset + loop_out_offset,
                    { output_strides[0], output_strides[2] }, 1, cur_input_dim[1] * inner_size);
            }

        } else {
            dispatch->kernel_function(inputs[i], src_offset, cur_input_stride[0], output, dst_offset, output_strides[0],
                                      outer_size, cur_input_dim[1] * inner_size);
        }

        axis_index += cur_input_dim[1];
    }
}
}  // namespace

template <QuantMode quant_mode_v>
void SpineConcatImpl<quant_mode_v>::operator()(SpineComputeContext *       context,
                                               SpineOperatorPackedTensor * input_tensors,
                                               int64_t                     input_tensor_size,
                                               SpineOperatorPackedTensor * output_tensors,
                                               int64_t                     output_tensor_size,
                                               void *                      prologue_args,
                                               void *                      epilogue_args) {
    auto                     ith                 = context->tid;
    auto                     nth                 = context->tnum;
    std::array<int64_t, 2>   parallel_loop_range = { output_dims[0], output_dims[2] };
    std::array<ptrdiff_t, 2> loop_nth            = { nth, 1 };
    std::vector<void *>      input_tensor_ptrs(input_tensor_size, nullptr);
    for (int i = 0; i < input_tensor_size; ++i) {
        input_tensor_ptrs[i] = input_tensors[i].tensor->GetBufferRaw();
    }

    schedule::ParallelScheduleForRange<2>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            auto outer_start = std::get<0>(range_index_cur[0]);
            auto outer_end   = std::get<1>(range_index_cur[0]);
            auto inner_start = std::get<0>(range_index_cur[1]);
            auto inner_end   = std::get<1>(range_index_cur[1]);
            if (outer_start >= outer_end) {
                return;
            }

            ComputeConcatPerThread<quant_mode_v>(this, input_tensor_ptrs, input_dims, input_strides,
                                                 output_tensors[0].tensor->GetBufferRaw(), output_dims, output_strides,
                                                 outer_start, outer_end, inner_start, inner_end);
        },
        nullptr);
}

template <QuantMode quant_mode_v>
void SpineConcatImpl<quant_mode_v>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl) {
    auto *       concat_operator    = static_cast<SpineConcatOperator *>(operator_impl);
    auto &       output_tensor_pkg  = operator_impl->GetOutputTensor(0);
    const auto & output_tensor_info = output_tensor_pkg.tensor->tensor_info;
    const auto   input_data_type    = operator_impl->GetInputTensor(0).tensor->tensor_info.dtype;
    const auto   output_data_type   = output_tensor_info.dtype;
    axis                            = concat_operator->Axis();
    if (axis < 0) {
        axis += output_tensor_info.shape.size();
    }

    int input_count = concat_operator->InputTensorCount();
    input_dims.resize(input_count);
    input_strides.resize(input_count);
    input_scales.resize(input_count);
    input_zero_points.resize(input_count);

    input_byte_size        = ::spacemit::core::DTypeBytes(input_data_type);
    output_byte_size       = ::spacemit::core::DTypeBytes(output_data_type);
    input_output_byte_size = output_byte_size;

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if constexpr (quant_mode_v == QuantMode::QDQRequant) {
        switch (core::DTypeKey(output_data_type)) {
            case core::DTypeKey(core::dtype::kInt8):
                kernel_quantize_function =
                    mlir::speir::spekernel::get_spe_memcpy2d_quantize_function(core_info_u64, typeid(int8_t));
                break;
            default:
                SPINE_THROW_EX("not support dtype for SpineConcatImpl");
        }
    } else if constexpr (quant_mode_v == QuantMode::DQOnly) {
        SPINE_EXPECT(output_data_type == core::dtype::kFloat32, "dq-only concat only supports float output");
        switch (core::DTypeKey(input_data_type)) {
            case core::DTypeKey(core::dtype::kUInt8):
                kernel_dequantize_function =
                    mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(uint8_t), typeid(float));
                break;
            case core::DTypeKey(core::dtype::kInt8):
                kernel_dequantize_function =
                    mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(int8_t), typeid(float));
                break;
            default:
                SPINE_THROW_EX("not support dtype for dq-only SpineConcatImpl");
        }
    } else {
        switch (input_byte_size) {
            case 1:
                kernel_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint8_t));
                break;
            case 2:
                kernel_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint16_t));
                break;
            case 4:
                kernel_function = mlir::speir::spekernel::get_spe_memcpy2d_function(core_info_u64, sizeof(uint32_t));
                break;
            default:
                SPINE_THROW_EX("not support dtype for SpineConcatImpl");
        }
    }
}

template <QuantMode quant_mode_v>
void SpineConcatImpl<quant_mode_v>::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl) {
    if (operator_impl->is_overlap()) {
        auto *  output_tensor         = operator_impl->GetOutputTensor(0).tensor;
        int64_t curr_input_mem_offset = 0;
        for (size_t idx = 0; idx < operator_impl->InputTensorCount(); ++idx) {
            auto & input_tensor = operator_impl->GetInputTensor(idx);

            input_tensor.tensor->SetDominator(output_tensor);
            input_tensor.tensor->SetBufferOffset(curr_input_mem_offset);

            const auto data_type   = input_tensor.tensor->tensor_info.dtype;
            size_t     byte_stride = ::spacemit::core::DTypeBytes(data_type);
            size_t     buffer_size = input_tensor.tensor->tensor_info.ElementCount() * byte_stride;
            curr_input_mem_offset += buffer_size;
        }
        return;
    }

    for (size_t i = 0; i < input_dims.size(); ++i) {
        auto & input_shape = operator_impl->GetInputTensor(i).tensor->tensor_info.shape;
        input_dims[i][0]   = ::spacemit::core::ShapeSize(input_shape.begin(), input_shape.begin() + axis);
        input_dims[i][1]   = input_shape[axis];
        input_dims[i][2]   = ::spacemit::core::ShapeSize(input_shape.begin() + axis + 1, input_shape.end());

        input_strides[i][2] = input_byte_size;
        input_strides[i][1] = input_dims[i][2] * input_strides[i][2];
        input_strides[i][0] = input_strides[i][1] * input_dims[i][1];

        input_scales[i]      = operator_impl->GetInputTensor(i).scale_value;
        input_zero_points[i] = operator_impl->GetInputTensor(i).zero_point_value;
    }

    auto & output_shape = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    output_dims[0]      = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + axis);
    output_dims[1]      = output_shape[axis];
    output_dims[2]      = ::spacemit::core::ShapeSize(output_shape.begin() + axis + 1, output_shape.end());

    output_strides[2] = output_byte_size;
    output_strides[1] = output_dims[2] * output_strides[2];
    output_strides[0] = output_strides[1] * output_dims[1];

    output_scale      = operator_impl->GetOutputTensor(0).scale_value;
    output_zero_point = operator_impl->GetOutputTensor(0).zero_point_value;
}

template <QuantMode quant_mode_v>
bool SpineConcatImpl<quant_mode_v>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl) {
    if constexpr (quant_mode_v == QuantMode::DQOnly) {
        return operator_impl->GetOutputTensor(0).tensor->tensor_info.dtype == core::dtype::kFloat32;
    }
    return true;
}

template struct ::spacemit::operators::SpineConcatImpl<QuantMode::Normal>;
template struct ::spacemit::operators::SpineConcatImpl<QuantMode::QDQRequant>;
template struct ::spacemit::operators::SpineConcatImpl<QuantMode::DQOnly>;

}  // namespace spacemit::operators
