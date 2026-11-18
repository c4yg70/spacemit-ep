// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_batchnorm_impl.h"

#include "backend/default_legacy/spine_batchnorm.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

// Template kernel function for BatchNormalization
// BatchNorm formula (inference mode):
// output = scale * (input - mean) / sqrt(var + epsilon) + bias
// Precomputed as: output = alpha * input + beta
// Where: alpha = scale / sqrt(var + epsilon)
//        beta = bias - scale * mean / sqrt(var + epsilon)
// NHWC layout: [N, H, W, C]
template <typename T>
void batchnorm_kernel(void *  input_ptr,
                      int64_t input_offset,
                      int64_t input_stride,
                      void *  output_ptr,
                      int64_t output_offset,
                      int64_t output_stride,
                      void *  alpha_ptr,
                      void *  beta_ptr,
                      int64_t spatial_start,
                      int64_t spatial_end,
                      int64_t channel_start,
                      int64_t channel_end) {
    int8_t * input_ptr_t  = reinterpret_cast<int8_t *>(input_ptr) + input_offset;
    int8_t * output_ptr_t = reinterpret_cast<int8_t *>(output_ptr) + output_offset;
    T *      alpha        = reinterpret_cast<T *>(alpha_ptr);
    T *      beta         = reinterpret_cast<T *>(beta_ptr);

#ifdef __riscv_vector
    if constexpr (std::is_same_v<T, float>) {
        // RVV optimized version for float32
        // Outer loop: channel (vectorized), Inner loop: spatial
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e32m4(channel_end - c);

            // Load alpha and beta once per channel group
            vfloat32m4_t v_alpha = __riscv_vle32_v_f32m4(alpha + c, vl);
            vfloat32m4_t v_beta  = __riscv_vle32_v_f32m4(beta + c, vl);

            // Process all spatial positions for this channel group
            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                float * input  = reinterpret_cast<float *>(input_ptr_local);
                float * output = reinterpret_cast<float *>(output_ptr_local);

                // Load input
                vfloat32m4_t v_input = __riscv_vle32_v_f32m4(input + c, vl);

                // Compute: alpha * input + beta
                vfloat32m4_t v_output = __riscv_vfmacc_vv_f32m4(v_beta, v_alpha, v_input, vl);

                // Store output
                __riscv_vse32_v_f32m4(output + c, v_output, vl);
            }
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        // RVV optimized version for float16
        // Outer loop: channel (vectorized), Inner loop: spatial
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e16m2(channel_end - c);

            // Load alpha and beta (fp16) once per channel group
            vfloat16m2_t v_alpha_fp16 = __riscv_vle16_v_f16m2(alpha + c, vl);
            vfloat16m2_t v_beta_fp16  = __riscv_vle16_v_f16m2(beta + c, vl);

            // Widen to fp32 for computation
            vfloat32m4_t v_alpha = __riscv_vfwcvt_f_f_v_f32m4(v_alpha_fp16, vl);
            vfloat32m4_t v_beta  = __riscv_vfwcvt_f_f_v_f32m4(v_beta_fp16, vl);

            // Process all spatial positions for this channel group
            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                _spe_fp16_ * input  = reinterpret_cast<_spe_fp16_ *>(input_ptr_local);
                _spe_fp16_ * output = reinterpret_cast<_spe_fp16_ *>(output_ptr_local);

                // Load input (fp16) and widen to fp32
                vfloat16m2_t v_input_fp16 = __riscv_vle16_v_f16m2(input + c, vl);
                vfloat32m4_t v_input      = __riscv_vfwcvt_f_f_v_f32m4(v_input_fp16, vl);

                // Compute: alpha * input + beta
                vfloat32m4_t v_output_fp32 = __riscv_vfmacc_vv_f32m4(v_beta, v_alpha, v_input, vl);

                // Narrow back to fp16
                vfloat16m2_t v_output = __riscv_vfncvt_f_f_w_f16m2(v_output_fp32, vl);

                // Store output
                __riscv_vse16_v_f16m2(output + c, v_output, vl);
            }
        }
    } else {
        // Fallback to scalar for unsupported types
        for (int64_t s = spatial_start; s < spatial_end;
             ++s, input_ptr_t += input_stride, output_ptr_t += output_stride) {
            T * input  = reinterpret_cast<T *>(input_ptr_t);
            T * output = reinterpret_cast<T *>(output_ptr_t);

            for (int64_t c = channel_start; c < channel_end; ++c) {
                float val       = static_cast<float>(input[c]);
                float alpha_val = static_cast<float>(alpha[c]);
                float beta_val  = static_cast<float>(beta[c]);

                output[c] = static_cast<T>(alpha_val * val + beta_val);
            }
        }
    }
#else
    // Scalar implementation
    for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_t += input_stride, output_ptr_t += output_stride) {
        T * input  = reinterpret_cast<T *>(input_ptr_t);
        T * output = reinterpret_cast<T *>(output_ptr_t);

        for (int64_t c = channel_start; c < channel_end; ++c) {
            float val       = static_cast<float>(input[c]);
            float alpha_val = static_cast<float>(alpha[c]);
            float beta_val  = static_cast<float>(beta[c]);

            output[c] = static_cast<T>(alpha_val * val + beta_val);
        }
    }
#endif
}

void SpineBatchNormImpl::operator()(SpineComputeContext *       context,
                                    SpineOperatorPackedTensor * input_tensors,
                                    int64_t                     input_tensor_size,
                                    SpineOperatorPackedTensor * output_tensors,
                                    int64_t                     output_tensor_size,
                                    void *                      prologue_args,
                                    void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_ptr  = input_tensors[0].tensor->GetBufferRaw();
    auto * scale_ptr  = input_tensors[1].tensor->GetBufferRaw();
    auto * bias_ptr   = input_tensors[2].tensor->GetBufferRaw();
    auto * mean_ptr   = input_tensors[3].tensor->GetBufferRaw();
    auto * var_ptr    = input_tensors[4].tensor->GetBufferRaw();
    auto * output_ptr = output_tensors[0].tensor->GetBufferRaw();

    auto * workspace = context->GetWorkspaceBuffer();
    auto * alpha_ws  = workspace;
    auto * beta_ws   = reinterpret_cast<int8_t *>(workspace) + channels_ * input_byte_size_;

    // Parallelize coefficient computation over channels
    // alpha = scale / sqrt(var + epsilon)
    // beta = bias - scale * mean / sqrt(var + epsilon)
    int64_t channel_per_thread = ::spacemit::utils::ceil_divide(channels_, nth);
    int64_t channel_start      = ith * channel_per_thread;
    int64_t channel_end        = std::min(channel_start + channel_per_thread, channels_);

    auto input_type = input_tensors[0].tensor->tensor_info.data_type;

    if (input_type == SpineDType::kFloat32) {
        float * scale = reinterpret_cast<float *>(scale_ptr);
        float * bias  = reinterpret_cast<float *>(bias_ptr);
        float * mean  = reinterpret_cast<float *>(mean_ptr);
        float * var   = reinterpret_cast<float *>(var_ptr);
        float * alpha = reinterpret_cast<float *>(alpha_ws);
        float * beta  = reinterpret_cast<float *>(beta_ws);

        for (int64_t c = channel_start; c < channel_end; ++c) {
            float inv_std = 1.0f / std::sqrt(var[c] + epsilon_);
            alpha[c]      = scale[c] * inv_std;
            beta[c]       = bias[c] - scale[c] * mean[c] * inv_std;
        }
    } else if (input_type == SpineDType::kFloat16) {
        _spe_fp16_ * scale = reinterpret_cast<_spe_fp16_ *>(scale_ptr);
        _spe_fp16_ * bias  = reinterpret_cast<_spe_fp16_ *>(bias_ptr);
        _spe_fp16_ * mean  = reinterpret_cast<_spe_fp16_ *>(mean_ptr);
        _spe_fp16_ * var   = reinterpret_cast<_spe_fp16_ *>(var_ptr);
        _spe_fp16_ * alpha = reinterpret_cast<_spe_fp16_ *>(alpha_ws);
        _spe_fp16_ * beta  = reinterpret_cast<_spe_fp16_ *>(beta_ws);

        for (int64_t c = channel_start; c < channel_end; ++c) {
            float scale_f = static_cast<float>(scale[c]);
            float bias_f  = static_cast<float>(bias[c]);
            float mean_f  = static_cast<float>(mean[c]);
            float var_f   = static_cast<float>(var[c]);
            float inv_std = 1.0f / std::sqrt(var_f + epsilon_);
            alpha[c]      = static_cast<_spe_fp16_>(scale_f * inv_std);
            beta[c]       = static_cast<_spe_fp16_>(bias_f - scale_f * mean_f * inv_std);
        }
    }

    context->LocalBarrier();

    // Parallelize over spatial dimension for better memory access pattern (NHWC layout)
    int64_t total_spatial        = batch_size_ * spatial_size_;
    int64_t spatial_per_thread   = ::spacemit::utils::ceil_divide(total_spatial, nth);
    int64_t spatial_start        = ith * spatial_per_thread;
    int64_t spatial_end          = std::min(spatial_start + spatial_per_thread, total_spatial);
    int64_t input_spatial_stride = channels_ * input_byte_size_;

    if (spatial_start < spatial_end) {
        batchnorm_kernel_(input_ptr, spatial_start * input_spatial_stride, input_spatial_stride, output_ptr,
                          spatial_start * input_spatial_stride, input_spatial_stride, alpha_ws, beta_ws, 0,
                          spatial_end - spatial_start, 0, channels_);
    }
}

void SpineBatchNormImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * op = static_cast<SpineBatchNormOperator *>(operator_impl);

    epsilon_ = op->GetEpsilon();

    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    input_byte_size_ = ::spacemit::core::SpineDTypeToBytes(input_type);

    // Set kernel function based on data type
    switch (input_type) {
        case SpineDType::kFloat32:
            batchnorm_kernel_ = batchnorm_kernel<float>;
            break;
        case SpineDType::kFloat16:
            batchnorm_kernel_ = batchnorm_kernel<_spe_fp16_>;
            break;
        default:
            SPINE_THROW_EX("Unsupported data type for BatchNormalization: ",
                           ::spacemit::core::SpineDTypeToString(input_type));
    }

    SPINE_EXPECT(batchnorm_kernel_, "Failed to set kernel function for BatchNormalization");
}

void SpineBatchNormImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                    SpineOperator *                   operator_impl) {
    auto & input_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto   input_rank  = input_shape.size();

    // For NHWC layout
    // Assuming input shape is [N, H, W, C] or [N, D1, D2, ..., Dn, C]
    batch_size_ = input_shape[0];
    channels_   = input_shape[input_rank - 1];

    // Calculate spatial size (product of all spatial dimensions)
    spatial_size_ = 1;
    for (size_t i = 1; i < input_rank - 1; ++i) {
        spatial_size_ *= input_shape[i];
    }

    // Workspace for precomputed alpha and beta coefficients
    // alpha = scale / sqrt(var + epsilon)
    // beta = bias - scale * mean / sqrt(var + epsilon)
    auto workspace_size = channels_ * 2 * input_byte_size_;
    subgraph_executor.AllocateWorkspaceBuffer(workspace_size);
}

bool SpineBatchNormImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    // Support float32 and float16
    return (input_type == SpineDType::kFloat32 || input_type == SpineDType::kFloat16);
}

}  // namespace spacemit::operators
