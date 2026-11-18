// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_instance_normalization_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_instance_normalization.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

// Template kernel function for InstanceNormalization - Reduce Phase
// Compute partial sum and sum_sq for assigned spatial range
// NHWC layout: [N, H, W, C]
template <typename T>
void instance_normalization_reduce_kernel(void *  input_ptr,
                                          int64_t input_offset,
                                          int64_t input_stride,
                                          void *  sum_ptr,
                                          void *  sum_sq_ptr,
                                          int64_t spatial_start,
                                          int64_t spatial_end,
                                          int64_t channel_start,
                                          int64_t channel_end) {
    int8_t * input_ptr_t = reinterpret_cast<int8_t *>(input_ptr) + input_offset;
    auto *   sum_ptrs    = reinterpret_cast<float *>(sum_ptr);
    auto *   sum_sq_ptrs = reinterpret_cast<float *>(sum_sq_ptr);

#ifdef __riscv_vector
    if constexpr (std::is_same_v<T, float>) {
        // RVV optimized version for float32
        // Outer loop: channel (vectorized), Inner loop: spatial
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e32m4(channel_end - c);

            // Initialize accumulators for this channel group
            vfloat32m4_t v_sum    = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t v_sum_sq = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            // Accumulate over spatial dimension
            int8_t * input_ptr_local = input_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_local += input_stride) {
                float * input = reinterpret_cast<float *>(input_ptr_local);

                // Load input values
                vfloat32m4_t v_input = __riscv_vle32_v_f32m4(input + c, vl);

                // Accumulate sum
                v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_input, vl);

                // Accumulate sum_sq: sum_sq += input * input
                v_sum_sq = __riscv_vfmacc_vv_f32m4(v_sum_sq, v_input, v_input, vl);
            }

            // Store final results for this channel group
            __riscv_vse32_v_f32m4(sum_ptrs + c, v_sum, vl);
            __riscv_vse32_v_f32m4(sum_sq_ptrs + c, v_sum_sq, vl);
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        // RVV optimized version for float16
        // Outer loop: channel (vectorized), Inner loop: spatial
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e16m2(channel_end - c);

            // Initialize accumulators for this channel group (fp32)
            vfloat32m4_t v_sum    = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t v_sum_sq = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            // Accumulate over spatial dimension
            int8_t * input_ptr_local = input_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_local += input_stride) {
                _Float16 * input = reinterpret_cast<_Float16 *>(input_ptr_local);

                // Load input values (fp16) and widen to fp32
                vfloat16m2_t v_input_fp16 = __riscv_vle16_v_f16m2(input + c, vl);
                vfloat32m4_t v_input      = __riscv_vfwcvt_f_f_v_f32m4(v_input_fp16, vl);

                // Accumulate sum
                v_sum = __riscv_vfadd_vv_f32m4(v_sum, v_input, vl);

                // Accumulate sum_sq: sum_sq += input * input
                v_sum_sq = __riscv_vfmacc_vv_f32m4(v_sum_sq, v_input, v_input, vl);
            }

            // Store final results for this channel group
            __riscv_vse32_v_f32m4(sum_ptrs + c, v_sum, vl);
            __riscv_vse32_v_f32m4(sum_sq_ptrs + c, v_sum_sq, vl);
        }
    } else {
        // Fallback to scalar for unsupported types
        // Initialize accumulators
        for (int64_t c = channel_start; c < channel_end; ++c) {
            sum_ptrs[c]    = 0.0f;
            sum_sq_ptrs[c] = 0.0f;
        }

        for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_t += input_stride) {
            T * input = reinterpret_cast<T *>(input_ptr_t);
            for (int64_t c = channel_start; c < channel_end; ++c) {
                float val = static_cast<float>(input[c]);
                sum_ptrs[c] += val;
                sum_sq_ptrs[c] += val * val;
            }
        }
    }
#else
    // Scalar implementation
    // Initialize accumulators
    for (int64_t c = channel_start; c < channel_end; ++c) {
        sum_ptrs[c]    = 0.0f;
        sum_sq_ptrs[c] = 0.0f;
    }

    for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_t += input_stride) {
        T * input = reinterpret_cast<T *>(input_ptr_t);
        for (int64_t c = channel_start; c < channel_end; ++c) {
            float val = static_cast<float>(input[c]);
            sum_ptrs[c] += val;
            sum_sq_ptrs[c] += val * val;
        }
    }
#endif
}

// Template kernel function for InstanceNormalization - Norm Phase
// Apply normalization with precomputed mean and inv_std
template <typename T>
void instance_normalization_norm_kernel(void *  input_ptr,
                                        int64_t input_offset,
                                        int64_t input_stride,
                                        void *  output_ptr,
                                        int64_t output_offset,
                                        int64_t output_stride,
                                        float * mean_ptr,
                                        float * inv_std_ptr,
                                        void *  scale_ptr,
                                        void *  bias_ptr,
                                        int64_t spatial_start,
                                        int64_t spatial_end,
                                        int64_t channel_start,
                                        int64_t channel_end) {
    int8_t * input_ptr_t  = reinterpret_cast<int8_t *>(input_ptr) + input_offset;
    int8_t * output_ptr_t = reinterpret_cast<int8_t *>(output_ptr) + output_offset;
    T *      scale        = reinterpret_cast<T *>(scale_ptr);
    T *      bias         = reinterpret_cast<T *>(bias_ptr);

#ifdef __riscv_vector
    if constexpr (std::is_same_v<T, float>) {
        // RVV optimized version for float32
        // Outer loop: channel (vectorized), Inner loop: spatial
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e32m4(channel_end - c);

            // Load mean, inv_std, scale, bias once per channel group
            vfloat32m4_t v_mean    = __riscv_vle32_v_f32m4(mean_ptr + c, vl);
            vfloat32m4_t v_inv_std = __riscv_vle32_v_f32m4(inv_std_ptr + c, vl);
            vfloat32m4_t v_scale   = __riscv_vle32_v_f32m4(scale + c, vl);
            vfloat32m4_t v_bias    = __riscv_vle32_v_f32m4(bias + c, vl);

            // Process all spatial positions for this channel group
            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                float * input  = reinterpret_cast<float *>(input_ptr_local);
                float * output = reinterpret_cast<float *>(output_ptr_local);

                // Load input
                vfloat32m4_t v_input = __riscv_vle32_v_f32m4(input + c, vl);

                // Compute: (input - mean) * inv_std
                vfloat32m4_t v_normalized = __riscv_vfsub_vv_f32m4(v_input, v_mean, vl);
                v_normalized              = __riscv_vfmul_vv_f32m4(v_normalized, v_inv_std, vl);

                // Compute: scale * normalized + bias
                vfloat32m4_t v_output = __riscv_vfmul_vv_f32m4(v_scale, v_normalized, vl);
                v_output              = __riscv_vfadd_vv_f32m4(v_output, v_bias, vl);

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

            // Load scale and bias (fp16) once per channel group
            vfloat16m2_t v_scale_fp16 = __riscv_vle16_v_f16m2(scale + c, vl);
            vfloat16m2_t v_bias_fp16  = __riscv_vle16_v_f16m2(bias + c, vl);

            // Widen to fp32
            vfloat32m4_t v_scale = __riscv_vfwcvt_f_f_v_f32m4(v_scale_fp16, vl);
            vfloat32m4_t v_bias  = __riscv_vfwcvt_f_f_v_f32m4(v_bias_fp16, vl);

            // Load mean and inv_std (fp32) once per channel group
            vfloat32m4_t v_mean    = __riscv_vle32_v_f32m4(mean_ptr + c, vl);
            vfloat32m4_t v_inv_std = __riscv_vle32_v_f32m4(inv_std_ptr + c, vl);

            // Process all spatial positions for this channel group
            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                _Float16 * input  = reinterpret_cast<_Float16 *>(input_ptr_local);
                _Float16 * output = reinterpret_cast<_Float16 *>(output_ptr_local);

                // Load input (fp16) and widen to fp32
                vfloat16m2_t v_input_fp16 = __riscv_vle16_v_f16m2(input + c, vl);
                vfloat32m4_t v_input      = __riscv_vfwcvt_f_f_v_f32m4(v_input_fp16, vl);

                // Compute: (input - mean) * inv_std
                vfloat32m4_t v_normalized = __riscv_vfsub_vv_f32m4(v_input, v_mean, vl);
                v_normalized              = __riscv_vfmul_vv_f32m4(v_normalized, v_inv_std, vl);

                // Compute: scale * normalized + bias
                vfloat32m4_t v_output_fp32 = __riscv_vfmul_vv_f32m4(v_scale, v_normalized, vl);
                v_output_fp32              = __riscv_vfadd_vv_f32m4(v_output_fp32, v_bias, vl);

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
                float mean      = mean_ptr[c];
                float inv_std   = inv_std_ptr[c];
                float val       = static_cast<float>(input[c]);
                float scale_val = static_cast<float>(scale[c]);
                float bias_val  = static_cast<float>(bias[c]);

                float normalized = (val - mean) * inv_std;
                output[c]        = static_cast<T>(scale_val * normalized + bias_val);
            }
        }
    }
#else
    // Scalar implementation
    for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_t += input_stride, output_ptr_t += output_stride) {
        T * input  = reinterpret_cast<T *>(input_ptr_t);
        T * output = reinterpret_cast<T *>(output_ptr_t);

        for (int64_t c = channel_start; c < channel_end; ++c) {
            float mean      = mean_ptr[c];
            float inv_std   = inv_std_ptr[c];
            float val       = static_cast<float>(input[c]);
            float scale_val = static_cast<float>(scale[c]);
            float bias_val  = static_cast<float>(bias[c]);

            float normalized = (val - mean) * inv_std;
            output[c]        = static_cast<T>(scale_val * normalized + bias_val);
        }
    }
#endif
}

void SpineInstanceNormalizationImpl::operator()(SpineComputeContext *       context,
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
    auto * output_ptr = output_tensors[0].tensor->GetBufferRaw();

    auto * workspace = static_cast<float *>(context->GetWorkspaceBuffer());
    auto * sum_ws    = workspace;
    auto * sum_sq_ws = workspace + nth * channels_;

    // Parallelize over spatial dimension for better memory access pattern (NHWC layout)
    int64_t spatial_per_thread   = ::spacemit::utils::ceil_divide(spatial_size_, nth);
    int64_t spatial_start        = ith * spatial_per_thread;
    int64_t spatial_end          = std::min(spatial_start + spatial_per_thread, spatial_size_);
    int64_t input_spatial_stride = channels_ * input_byte_size_;

    for (int64_t n = 0; n < batch_size_; ++n) {
        // Phase 1: Parallel reduction - each thread computes partial statistics
        if (spatial_start < spatial_end) {
            reduce_kernel_(input_ptr,
                           n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                           input_spatial_stride, sum_ws + ith * channels_, sum_sq_ws + ith * channels_, 0,
                           spatial_end - spatial_start, 0, channels_);
        } else {
            // Initialize to zero even if no work
            for (int64_t c = 0; c < channels_; ++c) {
                sum_ws[ith * channels_ + c]    = 0.0f;
                sum_sq_ws[ith * channels_ + c] = 0.0f;
            }
        }

        context->LocalBarrier();

        // Phase 2: Reduce across threads and compute final statistics
        // Parallelize over channels
        if (ith == 0) {
            float inv_spatial_size = 1.0f / static_cast<float>(spatial_size_);

            for (int64_t c = 0; c < channels_; ++c) {
                float sum    = 0.0f;
                float sum_sq = 0.0f;

                // Reduce across threads
                for (int64_t t = 0; t < nth; ++t) {
                    sum += sum_ws[t * channels_ + c];
                    sum_sq += sum_sq_ws[t * channels_ + c];
                }

                // Compute mean and inv_std
                float mean     = sum * inv_spatial_size;
                float variance = sum_sq * inv_spatial_size - mean * mean;
                float inv_std  = 1.0f / std::sqrt(variance + epsilon_);

                // Store final statistics (reuse workspace)
                sum_ws[c]    = mean;
                sum_sq_ws[c] = inv_std;
            }
        }

        context->LocalBarrier();

        // Phase 3: Apply normalization - parallelize over spatial dimension
        if (spatial_start < spatial_end) {
            norm_kernel_(input_ptr,
                         n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                         input_spatial_stride, output_ptr,
                         n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                         input_spatial_stride, sum_ws, sum_sq_ws, scale_ptr, bias_ptr, 0, spatial_end - spatial_start,
                         0, channels_);
        }

        context->LocalBarrier();
    }
}

void SpineInstanceNormalizationImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              SpineOperator *                   operator_impl) {
    auto * op = static_cast<SpineInstanceNormalizationOperator *>(operator_impl);

    epsilon_ = op->GetEpsilon();

    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    input_byte_size_ = ::spacemit::core::SpineDTypeToBytes(input_type);

    // Set kernel functions based on data type
    switch (input_type) {
        case SpineDType::kFloat32:
            reduce_kernel_ = instance_normalization_reduce_kernel<float>;
            norm_kernel_   = instance_normalization_norm_kernel<float>;
            break;
        case SpineDType::kFloat16:
            reduce_kernel_ = instance_normalization_reduce_kernel<_spe_fp16_>;
            norm_kernel_   = instance_normalization_norm_kernel<_spe_fp16_>;
            break;
        default:
            SPINE_THROW_EX("Unsupported data type for InstanceNormalization: ",
                           ::spacemit::core::SpineDTypeToString(input_type));
    }

    SPINE_EXPECT(reduce_kernel_, "Failed to set reduce kernel function for InstanceNormalization");
    SPINE_EXPECT(norm_kernel_, "Failed to set norm kernel function for InstanceNormalization");
}

void SpineInstanceNormalizationImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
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

    auto thread_num     = subgraph_executor.GetThreadNum();
    auto workspace_size = thread_num * channels_ * 2 * sizeof(float);
    subgraph_executor.AllocateWorkspaceBuffer(workspace_size);
}

bool SpineInstanceNormalizationImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl) {
    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    // Support float32 and float16
    return (input_type == SpineDType::kFloat32 || input_type == SpineDType::kFloat16);
}

}  // namespace spacemit::operators
