// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_grid_sample_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_operator_schedule.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

template <typename T> float LoadInputValue(void * data, int64_t offset) {
    return static_cast<float>(reinterpret_cast<T *>(data)[offset]);
}

template <typename T> float LoadGridValue(void * data, int64_t offset) {
    return static_cast<float>(reinterpret_cast<T *>(data)[offset]);
}

template <typename T> void StoreOutputValue(void * data, int64_t offset, float value) {
    reinterpret_cast<T *>(data)[offset] = static_cast<T>(value);
}

template <GridSampleMode mode_v, bool align_corners_v>
void GridSampleKernel(SpineGridSampleImpl * impl,
                      void *                input_void,
                      void *                grid_void,
                      void *                output_void,
                      int64_t               batch_begin,
                      int64_t               batch_end,
                      int64_t               hw_begin,
                      int64_t               hw_end) {
    for (int64_t n = batch_begin; n < batch_end; ++n) {
        const int64_t batch_offset = n * impl->input_hw_ * impl->channels_;
        for (int64_t hw = hw_begin; hw < hw_end; ++hw) {
            const int64_t h = hw / impl->output_w_;
            const int64_t w = hw % impl->output_w_;

            const int64_t grid_offset = ((n * impl->output_h_ + h) * impl->output_w_ + w) * 2;
            const float   x_normal    = impl->load_grid_value_fn_(grid_void, grid_offset + 0);
            const float   y_normal    = impl->load_grid_value_fn_(grid_void, grid_offset + 1);

            float x = 0.0f;
            float y = 0.0f;
            if constexpr (align_corners_v) {
                x = ((x_normal + 1.0f) * 0.5f) * static_cast<float>(impl->input_w_ - 1);
                y = ((y_normal + 1.0f) * 0.5f) * static_cast<float>(impl->input_h_ - 1);
            } else {
                x = ((x_normal + 1.0f) * static_cast<float>(impl->input_w_) - 1.0f) * 0.5f;
                y = ((y_normal + 1.0f) * static_cast<float>(impl->input_h_) - 1.0f) * 0.5f;
            }

            const int64_t output_offset = ((n * impl->output_h_ + h) * impl->output_w_ + w) * impl->channels_;

            for (int64_t c = 0; c < impl->channels_; ++c) {
                float value = 0.0f;

                if constexpr (mode_v == GridSampleMode::Nearest) {
                    const int64_t nearest_x = static_cast<int64_t>(std::nearbyint(x));
                    const int64_t nearest_y = static_cast<int64_t>(std::nearbyint(y));
                    if (nearest_y >= 0 && nearest_y < impl->input_h_ && nearest_x >= 0 && nearest_x < impl->input_w_) {
                        const int64_t input_offset =
                            batch_offset + (nearest_y * impl->input_w_ + nearest_x) * impl->channels_ + c;
                        value = impl->load_input_value_fn_(input_void, input_offset);
                    }
                } else {
                    const int64_t x0 = static_cast<int64_t>(std::floor(x));
                    const int64_t y0 = static_cast<int64_t>(std::floor(y));
                    const int64_t x1 = x0 + 1;
                    const int64_t y1 = y0 + 1;

                    const float wx1 = x - static_cast<float>(x0);
                    const float wy1 = y - static_cast<float>(y0);
                    const float wx0 = 1.0f - wx1;
                    const float wy0 = 1.0f - wy1;

                    auto accumulate_value = [&](int64_t sample_y, int64_t sample_x, float weight) {
                        if (sample_y < 0 || sample_y >= impl->input_h_ || sample_x < 0 || sample_x >= impl->input_w_) {
                            return;
                        }
                        const int64_t input_offset =
                            batch_offset + (sample_y * impl->input_w_ + sample_x) * impl->channels_ + c;
                        value += impl->load_input_value_fn_(input_void, input_offset) * weight;
                    };

                    accumulate_value(y0, x0, wy0 * wx0);
                    accumulate_value(y0, x1, wy0 * wx1);
                    accumulate_value(y1, x0, wy1 * wx0);
                    accumulate_value(y1, x1, wy1 * wx1);
                }

                impl->store_output_value_fn_(output_void, output_offset + c, value);
            }
        }
    }
}

}  // namespace

void SpineGridSampleImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    (void) subgraph_executor;

    auto * op           = static_cast<SpineGridSampleOperator *>(operator_impl);
    auto & output_shape = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    auto   input_type   = operator_impl->GetInputTensor(0).tensor->tensor_info.data_type;
    auto   grid_type    = operator_impl->GetInputTensor(1).tensor->tensor_info.data_type;

    mode_          = op->GetMode();
    align_corners_ = op->GetAlignCorners();
    batch_         = output_shape[0];
    channels_      = output_shape[3];

    if (input_type == SpineDType::kFloat32) {
        load_input_value_fn_   = &LoadInputValue<float>;
        store_output_value_fn_ = &StoreOutputValue<float>;
    } else {
        load_input_value_fn_   = &LoadInputValue<_spe_fp16_>;
        store_output_value_fn_ = &StoreOutputValue<_spe_fp16_>;
    }

    if (grid_type == SpineDType::kFloat32) {
        load_grid_value_fn_ = &LoadGridValue<float>;
    } else {
        load_grid_value_fn_ = &LoadGridValue<_spe_fp16_>;
    }
}

void SpineGridSampleImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                     SpineOperator *                   operator_impl) {
    (void) subgraph_executor;

    auto & input_shape  = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & output_shape = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    input_h_   = input_shape[1];
    input_w_   = input_shape[2];
    output_h_  = output_shape[1];
    output_w_  = output_shape[2];
    input_hw_  = input_h_ * input_w_;
    output_hw_ = output_h_ * output_w_;
}

bool SpineGridSampleImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * op         = static_cast<SpineGridSampleOperator *>(operator_impl);
    auto * input      = operator_impl->GetInputTensor(0).tensor;
    auto * grid       = operator_impl->GetInputTensor(1).tensor;
    auto * output     = operator_impl->GetOutputTensor(0).tensor;
    auto   input_type = input->tensor_info.data_type;

    if ((op->GetMode() != GridSampleMode::Bilinear && op->GetMode() != GridSampleMode::Nearest) ||
        op->GetPaddingMode() != GridSamplePaddingMode::Zeros) {
        return false;
    }
    if (input->tensor_info.shape.size() != 4 || grid->tensor_info.shape.size() != 4 ||
        output->tensor_info.shape.size() != 4) {
        return false;
    }
    if (grid->tensor_info.data_type != SpineDType::kFloat32 && grid->tensor_info.data_type != SpineDType::kFloat16) {
        return false;
    }
    if (input_type != SpineDType::kFloat32 && input_type != SpineDType::kFloat16) {
        return false;
    }
    if (output->tensor_info.data_type != input_type) {
        return false;
    }

    return true;
}

void SpineGridSampleImpl::operator()(SpineComputeContext *       context,
                                     SpineOperatorPackedTensor * input_tensors,
                                     int64_t                     input_tensor_size,
                                     SpineOperatorPackedTensor * output_tensors,
                                     int64_t                     output_tensor_size,
                                     void *                      prologue_args,
                                     void *                      epilogue_args) {
    (void) input_tensor_size;
    (void) output_tensor_size;
    (void) prologue_args;
    (void) epilogue_args;

    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input  = input_tensors[0].tensor->GetBufferRaw();
    auto * grid   = input_tensors[1].tensor->GetBufferRaw();
    auto * output = output_tensors[0].tensor->GetBufferRaw();

    std::array<int64_t, 2> parallel_loop_range{ batch_, output_hw_ };

    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            const int64_t batch_begin = std::get<0>(range_index_cur[0]);
            const int64_t batch_end   = std::get<1>(range_index_cur[0]);
            const int64_t hw_begin    = std::get<0>(range_index_cur[1]);
            const int64_t hw_end      = std::get<1>(range_index_cur[1]);

            if (batch_begin >= batch_end || hw_begin >= hw_end) {
                return;
            }

            if (mode_ == GridSampleMode::Nearest) {
                if (align_corners_) {
                    GridSampleKernel<GridSampleMode::Nearest, true>(this, input, grid, output, batch_begin, batch_end,
                                                                    hw_begin, hw_end);
                } else {
                    GridSampleKernel<GridSampleMode::Nearest, false>(this, input, grid, output, batch_begin, batch_end,
                                                                     hw_begin, hw_end);
                }
            } else {
                if (align_corners_) {
                    GridSampleKernel<GridSampleMode::Bilinear, true>(this, input, grid, output, batch_begin, batch_end,
                                                                     hw_begin, hw_end);
                } else {
                    GridSampleKernel<GridSampleMode::Bilinear, false>(this, input, grid, output, batch_begin, batch_end,
                                                                      hw_begin, hw_end);
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
