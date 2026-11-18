// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_qdqlinear_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_deqlinear.h"
#include "backend/default_legacy/spine_qlinear.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

#define FloatMinMaxSize 32

struct FloatMinMax {
    float min;
    float max;
};

inline float round_half_to_even(float input) {
    if (!std::isfinite(input)) {
        return input;
    }
    return input - std::remainderf(input, 1.f);
}

template <typename in_type, typename scale_type, typename out_type>
void spe_dynamic_quantize(SpineComputeContext *          context,
                          SpineComputeDispatch *         dispatch_raw,
                          void *                         in,
                          const std::array<int64_t, 2> & in_stride,
                          int64_t                        n,
                          int64_t                        c,
                          void *                         scale,
                          void *                         zero_point) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * dispatch             = static_cast<SpineQDQLinearImpl<SpineQDQLinearImplDynamicQ> *>(dispatch_raw);
    auto   dynamic_min_max_list = static_cast<FloatMinMax *>(context->GetWorkspaceBuffer());
    if (1 == n) {
        const int64_t c_block_size = std::max(
            ::spacemit::utils::ceil_divide(c, std::min(int64_t(nth), int64_t(FloatMinMaxSize))), int64_t(4096));

        const int64_t valid_nth = ::spacemit::utils::ceil_divide(c, c_block_size);

        if (ith < FloatMinMaxSize) {
            dynamic_min_max_list[ith].min = -INFINITY;
            dynamic_min_max_list[ith].max = INFINITY;

            const auto out_c_start = std::min(ith * c_block_size, c);
            const auto out_c_end   = std::min(out_c_start + c_block_size, c);

            if (out_c_end > out_c_start) {
                std::array<in_type, 2> minmax_temp;
                dispatch->reduce_minmax_function(in, out_c_start * in_stride[1], in_stride[1], minmax_temp.data(), 0,
                                                 sizeof(in_type), (out_c_end - out_c_start));

                const float min_value = std::min(static_cast<float>(minmax_temp[0]), 0.0f);
                const float max_value = std::max(static_cast<float>(minmax_temp[1]), 0.0f);

                dynamic_min_max_list[ith].min = min_value;
                dynamic_min_max_list[ith].max = max_value;
            }
        }

        context->LocalBarrier();

        if (0 == ith) {
            float             float_a_min      = dynamic_min_max_list[0].min;
            float             float_a_max      = dynamic_min_max_list[0].max;
            constexpr int32_t quant_min        = std::numeric_limits<out_type>::min();
            constexpr int32_t quant_max        = std::numeric_limits<out_type>::max();
            float             a_scale_tmp      = 1.0f;
            float             a_zero_point_tmp = 0;

            for (int64_t i = 1; i < valid_nth; i++) {
                float_a_min = std::min(dynamic_min_max_list[i].min, float_a_min);
                float_a_max = std::max(dynamic_min_max_list[i].max, float_a_max);
            }

            a_scale_tmp = float_a_max == float_a_min ?
                              1.0f :
                              (float) (float_a_max - float_a_min) / (float) (quant_max - quant_min);

            a_zero_point_tmp = quant_min - float_a_min / a_scale_tmp;
            a_zero_point_tmp = std::max(a_zero_point_tmp, float(quant_min));
            a_zero_point_tmp = std::min(a_zero_point_tmp, float(quant_max));
            a_zero_point_tmp = round_half_to_even(a_zero_point_tmp);

            *((scale_type *) scale)    = static_cast<scale_type>(a_scale_tmp);
            *((out_type *) zero_point) = static_cast<out_type>(a_zero_point_tmp);
        }
    } else {
        throw std::invalid_argument("spe_dynamic_quantize n != 1 not implemented, got " + std::to_string(n));
    }
}

template <size_t qdq_type>
SPINE_FORCE_INLINE void SpineQDQLinearCompute(SpineComputeContext *  context,
                                              SpineComputeDispatch * dispatch_raw,
                                              void *                 input,
                                              void *                 scale,
                                              void *                 zp,
                                              void *                 output) {
    auto * dispatch = static_cast<SpineQDQLinearImpl<qdq_type> *>(dispatch_raw);
    auto   ith      = context->tid;
    auto   nth      = context->tnum;

    std::array<int64_t, 3>   parallel_loop_range;
    std::array<ptrdiff_t, 3> loop_nth;

    parallel_loop_range[0] = dispatch->output_dims_range[0];
    parallel_loop_range[1] = dispatch->output_dims_range[1];
    parallel_loop_range[2] = dispatch->output_dims_range[2];

    auto input_byte_size = dispatch->input_byte_size;
    auto scale_byte_size = dispatch->scale_byte_size;
    auto zp_byte_size    = dispatch->zp_byte_size;

    auto output_byte_size = dispatch->output_byte_size;
    auto input_stride_0   = input_byte_size * dispatch->output_dims_range[2];
    auto output_stride_0  = output_byte_size * dispatch->output_dims_range[2];

    if constexpr (qdq_type == SpineQDQLinearImplDynamicQ) {
        if (dispatch->input_data_type == SpineDType::kFloat32 && dispatch->output_data_type == SpineDType::kInt8) {
            spe_dynamic_quantize<float, float, int8_t>(context, dispatch, input, { input_stride_0, input_byte_size },
                                                       dispatch->output_dims_range[1], dispatch->output_dims_range[2],
                                                       scale, zp);
        } else if (dispatch->input_data_type == SpineDType::kFloat32 &&
                   dispatch->output_data_type == SpineDType::kUInt8) {
            spe_dynamic_quantize<float, float, uint8_t>(context, dispatch, input, { input_stride_0, input_byte_size },
                                                        dispatch->output_dims_range[1], dispatch->output_dims_range[2],
                                                        scale, zp);
        } else if (dispatch->input_data_type == SpineDType::kFloat16 &&
                   dispatch->output_data_type == SpineDType::kInt8) {
            spe_dynamic_quantize<_spe_fp16_, float, int8_t>(
                context, dispatch, input, { input_stride_0, input_byte_size }, dispatch->output_dims_range[1],
                dispatch->output_dims_range[2], scale, zp);
        } else if (dispatch->input_data_type == SpineDType::kFloat16 &&
                   dispatch->output_data_type == SpineDType::kUInt8) {
            spe_dynamic_quantize<_spe_fp16_, float, uint8_t>(
                context, dispatch, input, { input_stride_0, input_byte_size }, dispatch->output_dims_range[1],
                dispatch->output_dims_range[2], scale, zp);
        } else {
            SPINE_THROW_EX("dynamic quantize input {0} output {1} not implemented.",
                           ::spacemit::core::SpineDTypeToString(dispatch->input_data_type),
                           ::spacemit::core::SpineDTypeToString(dispatch->output_data_type));
        }
        context->LocalBarrier();
    }

    schedule::ParallelScheduleForRange<3>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 3> & range_index_cur, void *) {
            const auto out_n_start = std::get<0>(range_index_cur[0]);
            const auto out_n_end   = std::get<1>(range_index_cur[0]);

            const auto out_c_start = std::get<0>(range_index_cur[1]);
            const auto out_c_end   = std::get<1>(range_index_cur[1]);

            const auto out_w_start = std::get<0>(range_index_cur[2]);
            const auto out_w_end   = std::get<1>(range_index_cur[2]);

            for (int64_t n = out_n_start; n < out_n_end; ++n) {
                int64_t input_offset = (n * dispatch->output_dims_range[1] * dispatch->output_dims_range[2] +
                                        out_c_start * dispatch->output_dims_range[2] + out_w_start) *
                                       input_byte_size;

                int64_t output_offset = (n * dispatch->output_dims_range[1] * dispatch->output_dims_range[2] +
                                         out_c_start * dispatch->output_dims_range[2] + out_w_start) *
                                        output_byte_size;

                for (int64_t c = out_c_start; c < out_c_end;
                     c++, input_offset += input_stride_0, output_offset += output_stride_0) {
                    dispatch->kernel_function(input, input_offset, { input_stride_0, input_byte_size }, scale,
                                              c * scale_byte_size, { scale_byte_size }, zp, c * zp_byte_size,
                                              { zp_byte_size }, output, output_offset,
                                              { output_stride_0, output_byte_size }, 1, out_w_end - out_w_start);
                }
            }
        },
        nullptr);
}
}  // namespace

template <size_t qdq_type>
void SpineQDQLinearImpl<qdq_type>::operator()(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor * input_tensors,
                                              int64_t                     input_tensor_size,
                                              SpineOperatorPackedTensor * output_tensors,
                                              int64_t                     output_tensor_size,
                                              void *                      prologue_args,
                                              void *                      epilogue_args) {
    if constexpr (qdq_type == SpineQDQLinearImplDynamicQ) {
        SpineQDQLinearCompute<SpineQDQLinearImplDynamicQ>(
            context, this, input_tensors[0].tensor->GetBufferRaw(), output_tensors[1].tensor->GetBufferRaw(),
            output_tensor_size > 2 ? output_tensors[2].tensor->GetBufferRaw() : nullptr,
            output_tensors[0].tensor->GetBufferRaw());
    } else {
        SpineQDQLinearCompute<qdq_type>(
            context, this, input_tensors[0].tensor->GetBufferRaw(), input_tensors[0].scale->GetBufferRaw(),
            input_tensors[0].zero_point ? input_tensors[0].zero_point->GetBufferRaw() : nullptr,
            output_tensors[0].tensor->GetBufferRaw());
    }
};

template <size_t qdq_type>
void SpineQDQLinearImpl<qdq_type>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl) {
    auto input_type  = operator_impl->GetInputTensor(0).tensor->tensor_info.data_type;
    auto output_type = operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type;

    if constexpr (qdq_type == SpineQDQLinearImplDynamicQ) {
        subgraph_executor.AllocateWorkspaceBuffer(sizeof(FloatMinMax) * FloatMinMaxSize);
    }

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if constexpr (qdq_type == SpineQDQLinearImplDynamicQ) {
        input_data_type  = input_type;
        output_data_type = output_type;
        scale_byte_size  = sizeof(float);

        if (input_type == SpineDType::kFloat32) {
            input_byte_size        = sizeof(float);
            reduce_minmax_function = mlir::speir::spekernel::get_spe_reduce_function(
                core_info_u64, typeid(float), typeid(float), mlir::speir::spekernel::spe_reduce_op::ReduceMinMax);
            if (output_type == SpineDType::kUInt8) {
                output_byte_size = sizeof(uint8_t);
                kernel_function =
                    mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(uint8_t));
            } else if (output_type == SpineDType::kInt8) {
                output_byte_size = sizeof(int8_t);
                kernel_function =
                    mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(int8_t));
            }
        } else if (input_type == SpineDType::kFloat16) {
            input_byte_size = sizeof(_spe_fp16_);
            reduce_minmax_function =
                mlir::speir::spekernel::get_spe_reduce_function(core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                mlir::speir::spekernel::spe_reduce_op::ReduceMinMax);
            if (output_type == SpineDType::kUInt8) {
                output_byte_size = sizeof(uint8_t);
                kernel_function  = mlir::speir::spekernel::get_spe_quantize_with_scale_type_function(
                    core_info_u64, typeid(_spe_fp16_), typeid(float), typeid(uint8_t));
            } else if (output_type == SpineDType::kInt8) {
                output_byte_size = sizeof(int8_t);
                kernel_function  = mlir::speir::spekernel::get_spe_quantize_with_scale_type_function(
                    core_info_u64, typeid(_spe_fp16_), typeid(float), typeid(int8_t));
            }
        }

        zp_byte_size = output_byte_size;
        SPINE_EXPECT(reduce_minmax_function != nullptr, "dynamic quantize reduce minmax input {0} not implemented.",
                     ::spacemit::core::SpineDTypeToString(input_type));
        SPINE_EXPECT(kernel_function != nullptr, "dynamic quantize input {0} output {1} not implemented.",
                     ::spacemit::core::SpineDTypeToString(input_type),
                     ::spacemit::core::SpineDTypeToString(output_type));
    } else if constexpr (qdq_type == SpineQDQLinearImplQ) {
        if (input_type == SpineDType::kFloat32) {
            input_byte_size  = sizeof(float);
            output_byte_size = sizeof(uint8_t);

            reduce_minmax_function = mlir::speir::spekernel::get_spe_reduce_function(
                core_info_u64, typeid(float), typeid(float), mlir::speir::spekernel::spe_reduce_op::ReduceMinMax);
            if (output_type == SpineDType::kUInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(uint8_t));
            } else if (output_type == SpineDType::kInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(int8_t));
            } else if (output_type == SpineDType::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(int32_t));
                output_byte_size = sizeof(uint32_t);
            }
        }

        scale_byte_size = input_byte_size;
        zp_byte_size    = output_byte_size;
    } else if constexpr (qdq_type == SpineQDQLinearImplDQ) {
        if (output_type == SpineDType::kFloat32) {
            input_byte_size  = sizeof(uint8_t);
            output_byte_size = sizeof(float);

            if (input_type == SpineDType::kUInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(uint8_t), typeid(float));
            } else if (input_type == SpineDType::kInt8) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(int8_t), typeid(float));
            } else if (input_type == SpineDType::kInt32) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(int32_t), typeid(float));
                input_byte_size = sizeof(uint32_t);
            }
        }

        scale_byte_size = output_byte_size;
        zp_byte_size    = input_byte_size;
    } else {
        throw std::invalid_argument("unsupport operator");
    }
}

template <size_t qdq_type>
void SpineQDQLinearImpl<qdq_type>::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl) {
    auto & input_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto * scale_tensor      = input_tensor_pkg.scale;
    auto & output_dims       = output_tensor_pkg.tensor->tensor_info.shape;

    int64_t axis = 0;
    if constexpr (qdq_type == SpineQDQLinearImplQ) {
        axis = static_cast<SpineQuantizeLinearOperator *>(operator_impl)->Axis();
    } else if constexpr (qdq_type == SpineQDQLinearImplDQ) {
        axis = static_cast<SpineDequantizeLinearOperator *>(operator_impl)->Axis();
    }

    int64_t scale_size = -1;
    if constexpr (qdq_type == SpineQDQLinearImplDynamicQ) {
        scale_size = 1;
    } else if (scale_tensor) {
        scale_size = ::spacemit::core::ShapeSize(scale_tensor->tensor_info.shape);
    }

    if (scale_size == 1) {
        output_dims_range[2] = ::spacemit::core::ShapeSize(output_dims);
        output_dims_range[1] = 1;
        output_dims_range[0] = 1;
    } else {
        output_dims_range[2] = ::spacemit::core::ShapeSize(output_dims.begin() + axis + 1, output_dims.end());
        output_dims_range[1] = output_dims[axis];
        output_dims_range[0] = ::spacemit::core::ShapeSize(output_dims.begin(), output_dims.begin() + axis);
    }
}

template <size_t qdq_type>
bool SpineQDQLinearImpl<qdq_type>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl) {
    return true;
}

template class SpineQDQLinearImpl<SpineQDQLinearImplQ>;
template class SpineQDQLinearImpl<SpineQDQLinearImplDQ>;
template class SpineQDQLinearImpl<SpineQDQLinearImplDynamicQ>;

}  // namespace spacemit::operators
