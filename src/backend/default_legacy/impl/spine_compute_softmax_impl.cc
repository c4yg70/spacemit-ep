// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_softmax_impl.h"

#include "backend/default_legacy/impl/spine_compute_qdqlinear_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_softmax.h"
#include "spine_kernel_ext/inc/spe_kernel_ext.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

template <bool is_quantized>
void SpineSoftmaxDispatch<is_quantized>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                  SpineOperator *                   operator_impl) {
    auto & in_tensor_pkg     = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto   input_type        = in_tensor_pkg.tensor->tensor_info.dtype;
    auto   output_type       = output_tensor_pkg.tensor->tensor_info.dtype;

    input_byte_size  = ::spacemit::core::DTypeBytes(input_type);
    output_byte_size = ::spacemit::core::DTypeBytes(output_type);
    temp_byte_size   = sizeof(float);
}

template <bool is_quantized>
void SpineSoftmaxDispatch<is_quantized>::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                    SpineOperator *                   operator_impl) {
    auto *     softmax_operator  = static_cast<SpineSoftmaxOperator *>(operator_impl);
    auto &     input_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto &     output_tensor_pkg = operator_impl->GetOutputTensor(0);
    auto *     internal_output   = subgraph_executor.GetMemory(operator_impl->GetNode()->Output(0));
    auto &     output_dims       = internal_output->tensor_info.shape;
    auto       output_type       = internal_output->tensor_info.dtype;
    auto       quant_output_type = output_tensor_pkg.tensor->tensor_info.dtype;
    auto       axis              = softmax_operator->Axis();
    // Keep this signed. `axis + output_dims.size()` promotes the whole
    // conditional to size_t, which turns a negative axis into a huge unsigned
    // value: the `format_axis >= 0` check below would then be dead code and
    // format_axis would index out of range at the two uses that follow.
    int64_t    format_axis       = axis < 0 ? axis + static_cast<int64_t>(output_dims.size()) : axis;
    auto       input_type        = input_tensor_pkg.tensor->tensor_info.dtype;
    const bool logarithmic       = operator_impl->GetNode()->OpType() == "LogSoftmax";

    if (logarithmic) {
        SPINE_EXPECT(!is_quantized && input_type == quant_output_type && input_type == output_type &&
                         (input_type == core::dtype::kFloat32 || input_type == core::dtype::kFloat16),
                     "LogSoftmax requires matching float32 or float16 input and output storage");
        SPINE_EXPECT(!output_dims.empty() && format_axis >= 0 && format_axis < output_dims.size(),
                     "LogSoftmax axis is outside the input rank");
    }

    kernel_function             = nullptr;
    quantized_kernel_function   = nullptr;
    dq_kernel_function          = nullptr;
    q_kernel_function           = nullptr;
    use_fused_quantized_kernel_ = false;
    cache_buffer_size           = 0;
    temp_buffer_size            = 0;
    temp_byte_size              = sizeof(float);

    format_output_dims[0] = ::spacemit::core::ShapeSize(output_dims.begin(), output_dims.begin() + format_axis);
    format_output_dims[1] = output_dims[format_axis];
    format_output_dims[2] = ::spacemit::core::ShapeSize(output_dims.begin() + format_axis + 1, output_dims.end());
    if (logarithmic && operator_impl->GetNode()->SinceVersion() < 13) {
        // ONNX versions before 13 flatten every dimension from axis onward.
        format_output_dims[1] *= format_output_dims[2];
        format_output_dims[2] = 1;
    }

    const auto       core_info_u64 = subgraph_executor.GetCoreInfoU64();
    SpineArchInfoDef core_arch_info{ .value = core_info_u64 };
    // Only LogSoftmax uses the extension ABI. Its pre-13 suffix has
    // already been flattened to a single contiguous reduction axis.
    rowwise_ = logarithmic ? (operator_impl->GetNode()->SinceVersion() < 13 ||
                              format_axis + 1 == static_cast<int64_t>(output_dims.size())) :
                             format_output_dims[2] == 1;
    if (logarithmic) {
        namespace ext       = mlir::speir::spekernel_ext;
        const auto elements = ext::SoftmaxWorkspaceElements(!rowwise_, format_output_dims[2], format_output_dims[1]);
        SPINE_EXPECT(elements <= (INT64_MAX - SPINE_CACHE_LINE + 1) / static_cast<int64_t>(sizeof(float)),
                     "LogSoftmax workspace size overflow");
        cache_buffer_size =
            ::spacemit::utils::ceil_align(elements * static_cast<int64_t>(sizeof(float)), int64_t{ SPINE_CACHE_LINE });
        const auto kernel =
            output_type == core::dtype::kFloat32 ?
                (rowwise_ ? ext::scalar::spe_log_softmax_cn<float> : ext::scalar::spe_log_softmax_nc<float>) :
                (rowwise_ ? ext::scalar::spe_log_softmax_cn<_spe_fp16_> : ext::scalar::spe_log_softmax_nc<_spe_fp16_>);
        kernel_function = [kernel, bytes = input_byte_size](void * input, int64_t in_offset, int64_t in_pitch,
                                                            void * output, int64_t out_offset, int64_t out_pitch,
                                                            int64_t c, int64_t n, void * workspace) {
            kernel(input, in_offset, { in_pitch, bytes }, output, out_offset, { out_pitch, bytes }, c, n, workspace);
        };
        return;
    }
    if (rowwise_) {
        // NC workspace contains C FP32 exp values followed by row-max slots.
        // The f16 NC kernel processes up to 8 rows per tile and keeps one FP32
        // row maximum for each row. Reserve 8 slots for every NC kernel so EP
        // does not depend on dtype-specific workspace requirements.
        constexpr int64_t kRowMaxWorkspaceSlots = 8;
        cache_buffer_size                       = ::spacemit::utils::ceil_align(
            int64_t{ (format_output_dims[1] + kRowMaxWorkspaceSlots) * sizeof(float) }, int64_t{ SPINE_CACHE_LINE });
        if (softmax_operator->IsStaticQuantized()) {
            if (precision_mode_ == 1 && (core_arch_info.fields.core_ext_info.fields.rvv & 0xFF) &&
                input_type == core::dtype::kInt8 && quant_output_type == core::dtype::kInt8) {
                quantized_kernel_function =
                    mlir::speir::spekernel::get_spe_softmax_nc_quantize_single_function(core_info_u64, typeid(int8_t));
                use_fused_quantized_kernel_ = quantized_kernel_function != nullptr;
            }
            if (!use_fused_quantized_kernel_) {
                temp_buffer_size = ::spacemit::utils::ceil_align(int64_t{ format_output_dims[1] * temp_byte_size },
                                                                 int64_t{ SPINE_CACHE_LINE });
                kernel_function  = mlir::speir::spekernel::get_spe_softmax_nc_function(core_info_u64, typeid(float));
            }
        } else {
            if (output_type == core::dtype::kFloat32) {
                kernel_function = mlir::speir::spekernel::get_spe_softmax_nc_function(core_info_u64, typeid(float));
            } else if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_softmax_nc_function(core_info_u64, typeid(_spe_fp16_));
            } else {
                throw std::invalid_argument("unsupport operator softmax");
            }
        }
    } else {
        cache_buffer_size = ::spacemit::utils::ceil_align(
            int64_t{ (format_output_dims[1] + 1) * format_output_dims[2] * sizeof(float) },
            int64_t{ SPINE_CACHE_LINE });
        if (softmax_operator->IsStaticQuantized()) {
            if (input_type == core::dtype::kInt8 && quant_output_type == core::dtype::kInt8) {
                quantized_kernel_function =
                    mlir::speir::spekernel::get_spe_softmax_cn_quantize_single_function(core_info_u64, typeid(int8_t));
                use_fused_quantized_kernel_ = quantized_kernel_function != nullptr;
            }
            if (!use_fused_quantized_kernel_) {
                temp_buffer_size = ::spacemit::utils::ceil_align(
                    int64_t{ format_output_dims[1] * format_output_dims[2] * temp_byte_size },
                    int64_t{ SPINE_CACHE_LINE });
                kernel_function = mlir::speir::spekernel::get_spe_softmax_cn_function(core_info_u64, typeid(float));
            }
        } else {
            if (output_type == core::dtype::kFloat32) {
                kernel_function = mlir::speir::spekernel::get_spe_softmax_cn_function(core_info_u64, typeid(float));
            } else if (output_type == core::dtype::kFloat16) {
                kernel_function =
                    mlir::speir::spekernel::get_spe_softmax_cn_function(core_info_u64, typeid(_spe_fp16_));
            } else {
                throw std::invalid_argument("unsupport operator softmax");
            }
        }
    }

    if constexpr (is_quantized) {
        SPINE_EXPECT(input_tensor_pkg.per_tensor && output_tensor_pkg.per_tensor,
                     "quantized softmax only supports per-tensor QDQ in the initial implementation");

        input_scale_fp32       = input_tensor_pkg.scale_value;
        output_scale_fp32      = output_tensor_pkg.scale_value;
        input_scale_byte_size  = sizeof(float);
        output_scale_byte_size = sizeof(float);
        input_zp_byte_size     = input_byte_size;
        output_zp_byte_size    = output_byte_size;

        if (input_tensor_pkg.tensor->tensor_info.dtype == core::dtype::kUInt8) {
            dq_kernel_function =
                mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(uint8_t), typeid(float));
        } else if (input_tensor_pkg.tensor->tensor_info.dtype == core::dtype::kInt8) {
            dq_kernel_function =
                mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(int8_t), typeid(float));
        } else {
            throw std::invalid_argument("unsupport quantized softmax input type");
        }

        if (output_tensor_pkg.tensor->tensor_info.dtype == core::dtype::kUInt8) {
            q_kernel_function =
                mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(uint8_t));
        } else if (output_tensor_pkg.tensor->tensor_info.dtype == core::dtype::kInt8) {
            q_kernel_function =
                mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(int8_t));
        } else {
            throw std::invalid_argument("unsupport quantized softmax output type");
        }
    }
}

template <bool is_quantized>
bool SpineSoftmaxDispatch<is_quantized>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                 SpineOperator *                   operator_impl) {
    return true;
}

template <bool is_quantized>
void SpineSoftmaxDispatch<is_quantized>::operator()(SpineComputeContext *       context,
                                                    SpineOperatorPackedTensor * input_tensors,
                                                    int64_t                     input_tensor_size,
                                                    SpineOperatorPackedTensor * output_tensors,
                                                    int64_t                     output_tensor_size,
                                                    void *                      prologue_args,
                                                    void *                      epilogue_args) {
    auto   ith        = context->tid;
    auto   nth        = context->tnum;
    void * tcm_buffer = context->GetTCMBuffer(ith);

    auto * input_ptr  = input_tensors[0].tensor->GetBufferRaw();
    auto * output_ptr = output_tensors[0].tensor->GetBufferRaw();

    int8_t * threaded_buffer      = nullptr;
    int8_t * softmax_cache_buffer = nullptr;
    void *   quantized_temp_ptr   = nullptr;
    int64_t  local_buffer_size    = cache_buffer_size;
    int64_t  tile_rows            = 1;
    int64_t  temp_buffer_total    = 0;
    int64_t  input_batch_stride   = format_output_dims[1] * format_output_dims[2] * input_byte_size;
    int64_t  output_batch_stride  = format_output_dims[1] * format_output_dims[2] * output_byte_size;
    int64_t  temp_batch_stride    = format_output_dims[1] * format_output_dims[2] * temp_byte_size;
    int64_t  kernel_input_stride  = rowwise_ ? input_batch_stride : format_output_dims[2] * input_byte_size;
    int64_t  kernel_output_stride = rowwise_ ? output_batch_stride : format_output_dims[2] * output_byte_size;
    int64_t  kernel_temp_stride   = rowwise_ ? temp_batch_stride : format_output_dims[2] * temp_byte_size;
    int64_t  batch_elem_count     = format_output_dims[1] * format_output_dims[2];
    int64_t  fused_nc_tile_rows   = 1;
    if constexpr (is_quantized) {
        const int64_t     rows_per_thread = ::spacemit::utils::ceil_divide<int64_t>(format_output_dims[0], nth);
        const int64_t     tcm_capacity    = context->GetSharedMemSize();
        constexpr int64_t kTileRowsCap    = 16;

        if (use_fused_quantized_kernel_ && rowwise_) {
            fused_nc_tile_rows = std::max<int64_t>(1, std::min(rows_per_thread, kTileRowsCap));
            if (tcm_capacity > 0 && cache_buffer_size > 0) {
                fused_nc_tile_rows =
                    std::max<int64_t>(1, std::min(fused_nc_tile_rows, tcm_capacity / cache_buffer_size));
            }
        } else if (!use_fused_quantized_kernel_) {
            if (temp_buffer_size > 0 && tcm_capacity > cache_buffer_size) {
                tile_rows = std::max<int64_t>(1, (tcm_capacity - cache_buffer_size) / temp_buffer_size);
            }
            tile_rows         = std::max<int64_t>(1, std::min({ tile_rows, rows_per_thread, kTileRowsCap }));
            temp_buffer_total = tile_rows * temp_buffer_size;
            local_buffer_size += temp_buffer_total;
        }
    }

    if (local_buffer_size <= context->GetSharedMemSize() && tcm_buffer) {
        threaded_buffer = reinterpret_cast<int8_t *>(tcm_buffer);
    } else {
        ::spacemit::core::SpineThreadedBufAlloc(local_buffer_size);
        threaded_buffer = reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());
    }

    if constexpr (is_quantized) {
        if (use_fused_quantized_kernel_) {
            softmax_cache_buffer = threaded_buffer;
        } else {
            quantized_temp_ptr   = reinterpret_cast<void *>(threaded_buffer);
            softmax_cache_buffer = threaded_buffer + temp_buffer_total;
        }
    } else {
        softmax_cache_buffer = threaded_buffer;
    }

    if constexpr (is_quantized) {
        if (use_fused_quantized_kernel_) {
            SPINE_EXPECT(output_tensors[0].scale_value != 0.0f, "quantized softmax output scale must be non-zero");
            const float   input_scale                 = input_tensors[0].scale_value;
            const int32_t input_zero_point            = input_tensors[0].zero_point_value;
            const float   softmax_kernel_output_scale = 1.0f / output_tensors[0].scale_value;
            const int32_t output_zero_point           = output_tensors[0].zero_point_value;
            const int64_t batch_step                  = rowwise_ ? fused_nc_tile_rows : 1;
            const int64_t thread_step                 = rowwise_ ? nth * fused_nc_tile_rows : nth;

            SPINE_EXPECT(quantized_kernel_function != nullptr, "quantized softmax fused kernel is not initialized");
            for (int64_t batch_i = ith * batch_step; batch_i < format_output_dims[0]; batch_i += thread_step) {
                const int64_t kernel_n            = rowwise_ ?
                                                        std::min<int64_t>(fused_nc_tile_rows, format_output_dims[0] - batch_i) :
                                                        format_output_dims[2];
                auto *        input_threaded_ptr  = (void *) ((intptr_t) input_ptr + batch_i * input_batch_stride);
                auto *        output_threaded_ptr = (void *) ((intptr_t) output_ptr + batch_i * output_batch_stride);

                quantized_kernel_function(input_threaded_ptr, 0, kernel_input_stride, output_threaded_ptr, 0,
                                          kernel_output_stride, kernel_n, format_output_dims[1], softmax_cache_buffer,
                                          input_scale, input_zero_point, softmax_kernel_output_scale, output_zero_point,
                                          precision_mode_);
            }
        } else {
            for (int64_t outer_i = ith * tile_rows; outer_i < format_output_dims[0]; outer_i += nth * tile_rows) {
                const int64_t cur_tile_rows      = std::min<int64_t>(tile_rows, format_output_dims[0] - outer_i);
                auto *        input_tile_ptr     = (void *) ((intptr_t) input_ptr + outer_i * input_batch_stride);
                auto *        output_tile_ptr    = (void *) ((intptr_t) output_ptr + outer_i * output_batch_stride);
                const int64_t tile_elem_count    = cur_tile_rows * batch_elem_count;
                const int64_t input_tile_stride  = cur_tile_rows * input_batch_stride;
                const int64_t output_tile_stride = cur_tile_rows * output_batch_stride;
                const int64_t temp_tile_stride   = cur_tile_rows * temp_batch_stride;

                dq_kernel_function(input_tile_ptr, 0, { input_tile_stride, input_byte_size },
                                   reinterpret_cast<void *>(&input_scale_fp32), 0, { input_scale_byte_size },
                                   input_tensors[0].zero_point ? input_tensors[0].zero_point->GetBufferRaw() : nullptr,
                                   0, { input_zp_byte_size }, quantized_temp_ptr, 0,
                                   { temp_tile_stride, temp_byte_size }, 1, tile_elem_count);

                for (int64_t tile_idx = 0; tile_idx < cur_tile_rows; ++tile_idx) {
                    auto * tile_ptr = reinterpret_cast<float *>(quantized_temp_ptr) + tile_idx * batch_elem_count;
                    kernel_function(tile_ptr, 0, kernel_temp_stride, tile_ptr, 0, kernel_temp_stride,
                                    format_output_dims[2], format_output_dims[1], softmax_cache_buffer);
                }

                q_kernel_function(quantized_temp_ptr, 0, { temp_tile_stride, temp_byte_size },
                                  reinterpret_cast<void *>(&output_scale_fp32), 0, { output_scale_byte_size },
                                  output_tensors[0].zero_point ? output_tensors[0].zero_point->GetBufferRaw() : nullptr,
                                  0, { output_zp_byte_size }, output_tile_ptr, 0,
                                  { output_tile_stride, output_byte_size }, 1, tile_elem_count);
            }
        }
    } else {
        if (rowwise_) {
            schedule::ParallelScheduleForRange<1>(
                ith, nth, { format_output_dims[0] },
                [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_cur, void *) {
                    const int64_t start = std::get<0>(range_index_cur[0]);
                    const int64_t end   = std::get<1>(range_index_cur[0]);
                    const int64_t cur_n = end - start;
                    if (cur_n > 0) {
                        auto * input_threaded_ptr  = (void *) ((intptr_t) input_ptr + start * input_batch_stride);
                        auto * output_threaded_ptr = (void *) ((intptr_t) output_ptr + start * output_batch_stride);
                        kernel_function(input_threaded_ptr, 0, kernel_input_stride, output_threaded_ptr, 0,
                                        kernel_output_stride, cur_n, format_output_dims[1], softmax_cache_buffer);
                    }
                },
                nullptr);
        } else {
            const int64_t total_rows = format_output_dims[0] * format_output_dims[2];
            const int64_t start      = total_rows * ith / nth;
            const int64_t end        = total_rows * (ith + 1) / nth;

            for (int64_t flat_i = start; flat_i < end;) {
                const int64_t outer_i = flat_i / format_output_dims[2];
                const int64_t inner_i = flat_i % format_output_dims[2];
                const int64_t cur_n   = std::min<int64_t>(end - flat_i, format_output_dims[2] - inner_i);
                auto *        input_threaded_ptr =
                    (void *) ((intptr_t) input_ptr + outer_i * input_batch_stride + inner_i * input_byte_size);
                auto * output_threaded_ptr =
                    (void *) ((intptr_t) output_ptr + outer_i * output_batch_stride + inner_i * output_byte_size);

                kernel_function(input_threaded_ptr, 0, kernel_input_stride, output_threaded_ptr, 0,
                                kernel_output_stride, cur_n, format_output_dims[1], softmax_cache_buffer);
                flat_i += cur_n;
            }
        }
    }
};

template class SpineSoftmaxDispatch<false>;
template class SpineSoftmaxDispatch<true>;

}  // namespace spacemit::operators
