// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_concat_opt_impl.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_concat.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <QuantMode quant_mode_v>
void SpineConcatOptImpl<quant_mode_v>::operator()(SpineComputeContext *       context,
                                                  SpineOperatorPackedTensor * input_tensors,
                                                  int64_t                     input_tensor_size,
                                                  SpineOperatorPackedTensor * output_tensors,
                                                  int64_t                     output_tensor_size,
                                                  void *                      prologue_args,
                                                  void *                      epilogue_args) {
    auto                     ith                 = context->tid;
    auto                     nth                 = context->tnum;
    std::array<int64_t, 1>   parallel_loop_range = { this->output_dims[0] };
    std::array<ptrdiff_t, 1> loop_nth            = { nth };

    std::vector<void *>                 input_tensor_ptrs(input_tensor_size, nullptr);
    std::vector<int64_t>                input_offsets(input_tensor_size, 0);
    std::vector<std::array<int64_t, 2>> input_strides(input_tensor_size);
    std::vector<int64_t>                concat_sizes(input_tensor_size, 0);

    for (int i = 0; i < input_tensor_size; ++i) {
        input_tensor_ptrs[i] = input_tensors[i].tensor->GetBufferRaw();
        input_strides[i][1]  = this->input_strides[i][2];
        input_strides[i][0]  = this->input_strides[i][1];
        concat_sizes[i]      = this->input_dims[i][1];
    }
    void *                       output_tensor_ptr = output_tensors[0].tensor->GetBufferRaw();
    int64_t                      output_offset     = 0;
    const std::array<int64_t, 2> output_stride{ this->output_strides[1], this->output_strides[2] };

    schedule::ParallelScheduleForRange<1>(
        ith, loop_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
            auto outer_start = std::get<0>(range_index_cur[0]);
            auto outer_end   = std::get<1>(range_index_cur[0]);

            int64_t                      outer_size = outer_end - outer_start;
            const std::array<int64_t, 2> output_shape{ outer_size, this->output_dims[1] };
            if constexpr (quant_mode_v == QuantMode::QDQRequant) {
                this->concat_quantize_function_(
                    input_tensor_ptrs.data(), input_offsets.data(), input_strides.data(), output_tensor_ptr,
                    output_offset, output_stride, this->input_scales.data(), this->input_zero_points.data(),
                    this->output_scale, this->output_zero_point, input_tensor_size, concat_sizes.data(), output_shape);
            } else {
                this->concat_function_(input_tensor_ptrs.data(), input_offsets.data(), input_strides.data(),
                                       output_tensor_ptr, output_offset, output_stride, input_tensor_size,
                                       concat_sizes.data(), output_shape);
            }
        },
        nullptr);
}

template <QuantMode quant_mode_v>
void SpineConcatOptImpl<quant_mode_v>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                SpineOperator *                   operator_impl) {
    Base::Dispatch(subgraph_executor, operator_impl);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if constexpr (quant_mode_v == QuantMode::QDQRequant) {
        this->concat_quantize_function_ =
            mlir::speir::spekernel::get_spe_concat_quantize_function(core_info_u64, this->input_output_byte_size);
    } else {
        this->concat_function_ =
            mlir::speir::spekernel::get_spe_concat_function(core_info_u64, this->input_output_byte_size);
    }
}

template <QuantMode quant_mode_v>
bool SpineConcatOptImpl<quant_mode_v>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl) {
    return false;  // TODO
    if constexpr (quant_mode_v != QuantMode::QDQRequant) {
        return false;
    }
    if (subgraph_executor.GetCoreArchID() != SpineCoreArchID::CoreArchA100) {
        return false;
    }

    auto * concat_operator = static_cast<SpineConcatOperator *>(operator_impl);
    auto & output_shape    = concat_operator->GetOutputTensor(0).tensor->tensor_info.shape;
    auto   axis            = concat_operator->Axis();
    auto   format_axis     = axis < 0 ? axis + output_shape.size() : axis;
    bool   is_last_axis    = format_axis + 1 == output_shape.size();
    if (!is_last_axis) {
        return false;
    }
    return true;
}

template struct ::spacemit::operators::SpineConcatOptImpl<QuantMode::QDQRequant>;

}  // namespace spacemit::operators
