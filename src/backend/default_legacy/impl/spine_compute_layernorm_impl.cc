// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_layernorm_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_layernorm.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

template <bool with_skip, bool is_nc_layout>
SPINE_FORCE_INLINE void SpineLayerNormComputeThreaded(SpineComputeContext *  context,
                                                      SpineComputeDispatch * dispatch_raw,
                                                      void *                 input,
                                                      void *                 input_skip,
                                                      void *                 gamma,
                                                      void *                 beta,
                                                      void *                 bias,
                                                      void *                 output,
                                                      void *                 skip_output,
                                                      void *                 mean_out,
                                                      void *                 mean_square_out,
                                                      float                  epsilon) {
    auto *     dispatch      = static_cast<SpineLayerNormImpl<with_skip> *>(dispatch_raw);
    auto       ith           = context->tid;
    auto       nth           = context->tnum;
    const auto reduce_size   = dispatch->output_dims_range[1];
    const auto batch_size    = dispatch->output_dims_range[0];
    const auto input_stride  = reduce_size * dispatch->input_byte_size;
    const auto output_stride = reduce_size * dispatch->output_byte_size;

    if constexpr (!with_skip && is_nc_layout) {
        const int64_t range_start         = batch_size * ith / nth;
        const int64_t range_end           = batch_size * (ith + 1) / nth;
        const int64_t range_size          = range_end - range_start;
        auto *        input_threaded_ptr  = (void *) ((intptr_t) input + range_start * input_stride);
        auto *        output_threaded_ptr = (void *) ((intptr_t) output + range_start * output_stride);
        auto *        mean_threaded_ptr   = mean_out ? reinterpret_cast<float *>(mean_out) + range_start : nullptr;
        auto * inv_threaded_ptr = mean_square_out ? reinterpret_cast<float *>(mean_square_out) + range_start : nullptr;
        dispatch->nc_kernel_function(input_threaded_ptr, 0, gamma, 0, beta, 0, output_threaded_ptr, 0, range_size,
                                     reduce_size, epsilon, mean_threaded_ptr, inv_threaded_ptr);
        return;
    }

    if (mean_out) {
        mean_out = (void *) ((intptr_t) mean_out + ith * sizeof(float));
    }
    if (mean_square_out) {
        mean_square_out = (void *) ((intptr_t) mean_square_out + ith * sizeof(float));
    }
    auto input_offset  = ith * input_stride;
    auto output_offset = ith * output_stride;
    for (int64_t bi = ith; bi < batch_size;
         bi += nth, input_offset += nth * input_stride, output_offset += nth * output_stride) {
        if constexpr (with_skip) {
            dispatch->skip_kernel_function(input, input_offset, input_skip, input_offset, gamma, 0, beta, 0, bias, 0,
                                           output, output_offset, skip_output, output_offset, reduce_size, epsilon,
                                           (float *) mean_out, (float *) mean_square_out);
        } else {
            dispatch->kernel_function(input, input_offset, gamma, 0, beta, 0, output, output_offset, reduce_size,
                                      epsilon, (float *) mean_out, (float *) mean_square_out);
        }

        if (mean_out) {
            mean_out = (void *) ((intptr_t) mean_out + nth * sizeof(float));
        }
        if (mean_square_out) {
            mean_square_out = (void *) ((intptr_t) mean_square_out + nth * sizeof(float));
        }
    }
}

}  // namespace

template <bool with_skip>
void SpineLayerNormImpl<with_skip>::operator()(SpineComputeContext *       context,
                                               SpineOperatorPackedTensor * input_tensors,
                                               int64_t                     input_tensor_size,
                                               SpineOperatorPackedTensor * output_tensors,
                                               int64_t                     output_tensor_size,
                                               void *                      prologue_args,
                                               void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    void * input           = input_tensors[0].tensor->GetBufferRaw();
    void * output          = output_tensors[0].tensor->GetBufferRaw();
    void * mean_out        = output_tensors[1].tensor ? output_tensors[1].tensor->GetBufferRaw() : nullptr;
    void * mean_square_out = output_tensors[2].tensor ? output_tensors[2].tensor->GetBufferRaw() : nullptr;

    if (is_quantized) {
        SPINE_EXPECT(!with_skip, "quantized LayerNormalization only supports with_skip=false");

        void * gamma = input_tensors[2].tensor->GetBufferRaw();
        void * beta  = input_tensors[3].tensor ? input_tensors[3].tensor->GetBufferRaw() : nullptr;

        const int64_t reduce_size       = output_dims_range[1];
        const int64_t batch_size        = output_dims_range[0];
        const int64_t input_stride      = reduce_size * input_byte_size;
        const int64_t output_stride     = reduce_size * output_byte_size;
        const int64_t internal_stride   = reduce_size * internal_byte_size;
        const int64_t local_buffer_size = temp_input_buffer_size + temp_output_buffer_size;

        int8_t * threaded_buffer = nullptr;
        if (local_buffer_size <= context->GetSharedMemSize() && context->GetTCMBuffer(ith)) {
            threaded_buffer = reinterpret_cast<int8_t *>(context->GetTCMBuffer(ith));
        } else {
            ::spacemit::core::SpineThreadedBufAlloc(local_buffer_size);
            threaded_buffer = reinterpret_cast<int8_t *>(::spacemit::core::SpineThreadedBufGet());
        }

        auto * dequantized_input = reinterpret_cast<float *>(threaded_buffer);
        auto * temp_output       = reinterpret_cast<float *>(threaded_buffer + temp_input_buffer_size);

        for (int64_t bi = ith; bi < batch_size; bi += nth) {
            const int64_t input_offset  = bi * input_stride;
            const int64_t output_offset = bi * output_stride;

            dq_kernel_function(
                input, input_offset, { input_stride, input_byte_size }, &input_scale, 0, { input_scale_byte_size },
                input_tensors[0].zero_point ? input_tensors[0].zero_point->GetBufferRaw() : nullptr, 0,
                { input_zp_byte_size }, dequantized_input, 0, { internal_stride, internal_byte_size }, 1, reduce_size);

            float * mean_ptr = mean_out ? reinterpret_cast<float *>(mean_out) + bi : nullptr;
            float * inv_ptr  = mean_square_out ? reinterpret_cast<float *>(mean_square_out) + bi : nullptr;
            kernel_function(dequantized_input, 0, gamma, 0, beta, 0, temp_output, 0, reduce_size, epsilon, mean_ptr,
                            inv_ptr);

            q_kernel_function(
                temp_output, 0, { internal_stride, internal_byte_size }, &output_scale, 0, { output_scale_byte_size },
                output_tensors[0].zero_point ? output_tensors[0].zero_point->GetBufferRaw() : nullptr, 0,
                { output_zp_byte_size }, output, output_offset, { output_stride, output_byte_size }, 1, reduce_size);
        }
        return;
    }

    if constexpr (with_skip) {
        void * inskip_out = output_tensors[3].tensor ? output_tensors[3].tensor->GetBufferRaw() : nullptr;
        void * skip_in    = input_tensors[1].tensor->GetBufferRaw();
        void * gamma      = input_tensors[2].tensor->GetBufferRaw();
        void * beta       = input_tensors[3].tensor ? input_tensors[3].tensor->GetBufferRaw() : nullptr;
        void * bias       = input_tensors[4].tensor ? input_tensors[4].tensor->GetBufferRaw() : nullptr;
        SpineLayerNormComputeThreaded<true, false>(context, this, input, skip_in, gamma, beta, bias, output, inskip_out,
                                                   mean_out, mean_square_out, epsilon);
    } else {
        void * gamma = input_tensors[2].tensor->GetBufferRaw();
        void * beta  = input_tensors[3].tensor ? input_tensors[3].tensor->GetBufferRaw() : nullptr;
        // Non-skip layernorm kernels do not consume bias. The parameter exists
        // only to share the threaded helper signature with skip-layernorm.
        if (format_output_dims[2] == 1) {
            SpineLayerNormComputeThreaded<false, true>(context, this, input, nullptr, gamma, beta, nullptr, output,
                                                       nullptr, mean_out, mean_square_out, epsilon);
        } else {
            SpineLayerNormComputeThreaded<false, false>(context, this, input, nullptr, gamma, beta, nullptr, output,
                                                        nullptr, mean_out, mean_square_out, epsilon);
        }
    }
}

template <bool with_skip>
void SpineLayerNormImpl<with_skip>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl_raw) {
    auto * operator_impl = static_cast<SpineLayerNormOperator<with_skip> *>(operator_impl_raw);
    auto   input_type    = operator_impl->GetInputTensor(0).tensor->tensor_info.data_type;
    auto   output_type   = operator_impl->GetOutputTensor(0).tensor->tensor_info.data_type;
    simplified_          = operator_impl->Simlified();
    epsilon              = operator_impl->Epsilon();
    is_quantized         = operator_impl->IsStaticQuantized();

    if (is_quantized) {
        auto * internal_input = subgraph_executor.GetMemory(operator_impl->GetNode()->Input(0));
        SPINE_EXPECT(internal_input, "internal LayerNormalization input is missing for QDQ fusion");
        auto internal_type = internal_input->tensor_info.data_type;
        SPINE_EXPECT(!with_skip && !simplified_ && internal_type == SpineDType::kFloat32,
                     "quantized LayerNormalization only supports non-skip float32 LayerNormalization");

        auto & input_tensor_pkg  = operator_impl->GetInputTensor(0);
        auto & gamma_tensor_pkg  = operator_impl->GetInputTensor(2);
        auto & beta_tensor_pkg   = operator_impl->GetInputTensor(3);
        auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

        SPINE_EXPECT(input_tensor_pkg.per_tensor && output_tensor_pkg.per_tensor,
                     "quantized LayerNormalization only supports per-tensor QDQ");
        SPINE_EXPECT(gamma_tensor_pkg.tensor && gamma_tensor_pkg.tensor->tensor_info.data_type == internal_type,
                     "LayerNormalization gamma type must match dequantized activation type");
        SPINE_EXPECT(!beta_tensor_pkg.tensor || beta_tensor_pkg.tensor->tensor_info.data_type == internal_type,
                     "LayerNormalization beta type must match dequantized activation type");

        input_byte_size        = ::spacemit::core::SpineDTypeToBytes(input_type);
        output_byte_size       = ::spacemit::core::SpineDTypeToBytes(output_type);
        internal_byte_size     = sizeof(float);
        input_scale            = input_tensor_pkg.scale_value;
        output_scale           = output_tensor_pkg.scale_value;
        input_scale_byte_size  = sizeof(float);
        output_scale_byte_size = sizeof(float);
        input_zp_byte_size     = input_byte_size;
        output_zp_byte_size    = output_byte_size;

        const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
        if (input_type == SpineDType::kUInt8) {
            dq_kernel_function =
                mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(uint8_t), typeid(float));
        } else if (input_type == SpineDType::kInt8) {
            dq_kernel_function =
                mlir::speir::spekernel::get_spe_dequantize_function(core_info_u64, typeid(int8_t), typeid(float));
        } else {
            throw std::invalid_argument("unsupport quantized LayerNormalization input type");
        }

        if (output_type == SpineDType::kUInt8) {
            q_kernel_function =
                mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(uint8_t));
        } else if (output_type == SpineDType::kInt8) {
            q_kernel_function =
                mlir::speir::spekernel::get_spe_quantize_function(core_info_u64, typeid(float), typeid(int8_t));
        } else {
            throw std::invalid_argument("unsupport quantized LayerNormalization output type");
        }

        kernel_function = mlir::speir::spekernel::get_spe_layernorm_function(core_info_u64, typeid(float), simplified_);
        return;
    }

    input_byte_size    = ::spacemit::core::SpineDTypeToBytes(input_type);
    output_byte_size   = input_byte_size;
    internal_byte_size = input_byte_size;

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (input_type == SpineDType::kFloat32) {
        if constexpr (with_skip) {
            skip_kernel_function =
                mlir::speir::spekernel::get_spe_skip_layernorm_function(core_info_u64, typeid(float), simplified_);
        } else {
            kernel_function =
                mlir::speir::spekernel::get_spe_layernorm_function(core_info_u64, typeid(float), simplified_);
            nc_kernel_function =
                mlir::speir::spekernel::get_spe_layernorm_nc_function(core_info_u64, typeid(float), simplified_);
        }
    } else if (input_type == SpineDType::kFloat16) {
        if constexpr (with_skip) {
            skip_kernel_function =
                mlir::speir::spekernel::get_spe_skip_layernorm_function(core_info_u64, typeid(_spe_fp16_), simplified_);
        } else {
            kernel_function =
                mlir::speir::spekernel::get_spe_layernorm_function(core_info_u64, typeid(_spe_fp16_), simplified_);
            nc_kernel_function =
                mlir::speir::spekernel::get_spe_layernorm_nc_function(core_info_u64, typeid(_spe_fp16_), simplified_);
        }
    } else {
        throw std::invalid_argument("unsupport operator");
    }
}

template <bool with_skip>
void SpineLayerNormImpl<with_skip>::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                               SpineOperator *                   operator_impl) {
    auto   axis        = static_cast<SpineLayerNormOperator<with_skip> *>(operator_impl)->Axis();
    auto & output_dims = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;
    if (axis < 0) {
        axis = output_dims.size() + axis;
    }

    axis_ = axis;
    SPINE_EXPECT(axis >= 0 && axis < static_cast<int64_t>(output_dims.size()), "LayerNorm axis out of bounds");
    output_dims_range[0]  = ::spacemit::core::ShapeSize(output_dims.begin(), output_dims.begin() + axis);
    output_dims_range[1]  = ::spacemit::core::ShapeSize(output_dims.begin() + axis, output_dims.end());
    format_output_dims[0] = output_dims_range[0];
    format_output_dims[1] = output_dims[axis];
    format_output_dims[2] = ::spacemit::core::ShapeSize(output_dims.begin() + axis + 1, output_dims.end());

    if (is_quantized) {
        temp_input_buffer_size  = output_dims_range[1] * internal_byte_size;
        temp_output_buffer_size = output_dims_range[1] * internal_byte_size;
    }
}

template <bool with_skip>
bool SpineLayerNormImpl<with_skip>::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl) {
    return true;
}

template class SpineLayerNormImpl<true>;
template class SpineLayerNormImpl<false>;

}  // namespace spacemit::operators
