// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_group_normalization_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_group_normalization.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

// ============================================================================
// Reduce Kernel: compute partial sum and sum_sq per channel
// Two-step approach: Step 1 does per-channel reduce (same as InstanceNorm),
// then operator() merges per-channel stats into per-group stats.
// ============================================================================

template <typename T>
void group_normalization_reduce_kernel(void *  input_ptr,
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
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e32m4(channel_end - c);

            vfloat32m4_t v_sum    = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t v_sum_sq = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            int8_t * input_ptr_local = input_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_local += input_stride) {
                float * input = reinterpret_cast<float *>(input_ptr_local);

                vfloat32m4_t v_input = __riscv_vle32_v_f32m4(input + c, vl);
                v_sum                = __riscv_vfadd_vv_f32m4(v_sum, v_input, vl);
                v_sum_sq             = __riscv_vfmacc_vv_f32m4(v_sum_sq, v_input, v_input, vl);
            }

            __riscv_vse32_v_f32m4(sum_ptrs + c, v_sum, vl);
            __riscv_vse32_v_f32m4(sum_sq_ptrs + c, v_sum_sq, vl);
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e16m2(channel_end - c);

            vfloat32m4_t v_sum    = __riscv_vfmv_v_f_f32m4(0.0f, vl);
            vfloat32m4_t v_sum_sq = __riscv_vfmv_v_f_f32m4(0.0f, vl);

            int8_t * input_ptr_local = input_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end; ++s, input_ptr_local += input_stride) {
                _Float16 * input = reinterpret_cast<_Float16 *>(input_ptr_local);

                vfloat16m2_t v_input_fp16 = __riscv_vle16_v_f16m2(input + c, vl);
                vfloat32m4_t v_input      = __riscv_vfwcvt_f_f_v_f32m4(v_input_fp16, vl);

                v_sum    = __riscv_vfadd_vv_f32m4(v_sum, v_input, vl);
                v_sum_sq = __riscv_vfmacc_vv_f32m4(v_sum_sq, v_input, v_input, vl);
            }

            __riscv_vse32_v_f32m4(sum_ptrs + c, v_sum, vl);
            __riscv_vse32_v_f32m4(sum_sq_ptrs + c, v_sum_sq, vl);
        }
    } else {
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

// ============================================================================
// Norm Kernel: apply normalization with per-channel mean/inv_std, scale, bias
// mean_ptr and inv_std_ptr are expanded to per-channel in operator()
// ============================================================================

template <typename T>
void group_normalization_norm_kernel(void *  input_ptr,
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
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e32m4(channel_end - c);

            vfloat32m4_t v_mean    = __riscv_vle32_v_f32m4(mean_ptr + c, vl);
            vfloat32m4_t v_inv_std = __riscv_vle32_v_f32m4(inv_std_ptr + c, vl);
            vfloat32m4_t v_scale   = __riscv_vle32_v_f32m4(scale + c, vl);
            vfloat32m4_t v_bias    = __riscv_vle32_v_f32m4(bias + c, vl);

            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                float * input  = reinterpret_cast<float *>(input_ptr_local);
                float * output = reinterpret_cast<float *>(output_ptr_local);

                vfloat32m4_t v_input      = __riscv_vle32_v_f32m4(input + c, vl);
                vfloat32m4_t v_normalized = __riscv_vfsub_vv_f32m4(v_input, v_mean, vl);
                v_normalized              = __riscv_vfmul_vv_f32m4(v_normalized, v_inv_std, vl);

                vfloat32m4_t v_output = __riscv_vfmul_vv_f32m4(v_scale, v_normalized, vl);
                v_output              = __riscv_vfadd_vv_f32m4(v_output, v_bias, vl);

                __riscv_vse32_v_f32m4(output + c, v_output, vl);
            }
        }
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        size_t vl;
        for (int64_t c = channel_start; c < channel_end; c += vl) {
            vl = __riscv_vsetvl_e16m2(channel_end - c);

            vfloat16m2_t v_scale_fp16 = __riscv_vle16_v_f16m2(scale + c, vl);
            vfloat16m2_t v_bias_fp16  = __riscv_vle16_v_f16m2(bias + c, vl);

            vfloat32m4_t v_scale   = __riscv_vfwcvt_f_f_v_f32m4(v_scale_fp16, vl);
            vfloat32m4_t v_bias    = __riscv_vfwcvt_f_f_v_f32m4(v_bias_fp16, vl);
            vfloat32m4_t v_mean    = __riscv_vle32_v_f32m4(mean_ptr + c, vl);
            vfloat32m4_t v_inv_std = __riscv_vle32_v_f32m4(inv_std_ptr + c, vl);

            int8_t * input_ptr_local  = input_ptr_t;
            int8_t * output_ptr_local = output_ptr_t;
            for (int64_t s = spatial_start; s < spatial_end;
                 ++s, input_ptr_local += input_stride, output_ptr_local += output_stride) {
                _Float16 * input  = reinterpret_cast<_Float16 *>(input_ptr_local);
                _Float16 * output = reinterpret_cast<_Float16 *>(output_ptr_local);

                vfloat16m2_t v_input_fp16 = __riscv_vle16_v_f16m2(input + c, vl);
                vfloat32m4_t v_input      = __riscv_vfwcvt_f_f_v_f32m4(v_input_fp16, vl);

                vfloat32m4_t v_normalized = __riscv_vfsub_vv_f32m4(v_input, v_mean, vl);
                v_normalized              = __riscv_vfmul_vv_f32m4(v_normalized, v_inv_std, vl);

                vfloat32m4_t v_output_fp32 = __riscv_vfmul_vv_f32m4(v_scale, v_normalized, vl);
                v_output_fp32              = __riscv_vfadd_vv_f32m4(v_output_fp32, v_bias, vl);

                vfloat16m2_t v_output = __riscv_vfncvt_f_f_w_f16m2(v_output_fp32, vl);

                __riscv_vse16_v_f16m2(output + c, v_output, vl);
            }
        }
    } else {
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

// ============================================================================
// operator() — Three-phase parallel execution with two-step reduce
//
// Phase 1: Per-channel reduce (same pattern as InstanceNorm)
//          Each thread computes partial sum/sum_sq for all channels
// Phase 2: Group-level merge + expand (thread 0)
//          - Merge per-channel partial sums across threads into per-group stats
//          - Compute per-group mean and inv_std
//          - Expand per-group mean/inv_std to per-channel for Phase 3
//          - Expand per-group scale/bias to per-channel if opset 18
// Phase 3: Per-channel normalization (same pattern as InstanceNorm)
// ============================================================================

void SpineGroupNormalizationImpl::operator()(SpineComputeContext *       context,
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

    // Workspace layout:
    //   [0, nth * channels_)                     : per-thread per-channel sum
    //   [nth * channels_, 2 * nth * channels_)   : per-thread per-channel sum_sq
    //   [2 * nth * channels_, 2 * nth * channels_ + channels_) : per-channel mean (expanded from per-group)
    //   [2 * nth * channels_ + channels_, 2 * nth * channels_ + 2 * channels_) : per-channel inv_std (expanded)
    //   [2 * nth * channels_ + 2 * channels_, ... ) : expanded scale/bias for opset 18 (if needed)
    auto * workspace  = static_cast<float *>(context->GetWorkspaceBuffer());
    auto * sum_ws     = workspace;
    auto * sum_sq_ws  = workspace + nth * channels_;
    auto * mean_ws    = workspace + 2 * nth * channels_;
    auto * inv_std_ws = mean_ws + channels_;

    // Parallelize over spatial dimension
    int64_t spatial_per_thread   = ::spacemit::utils::ceil_divide(spatial_size_, nth);
    int64_t spatial_start        = ith * spatial_per_thread;
    int64_t spatial_end          = std::min(spatial_start + spatial_per_thread, spatial_size_);
    int64_t input_spatial_stride = channels_ * input_byte_size_;

    // For opset 18 per-group scale/bias: expand to per-channel in workspace
    // Expanded scale/bias stored as raw bytes after mean/inv_std region
    void * effective_scale_ptr = scale_ptr;
    void * effective_bias_ptr  = bias_ptr;

    int8_t * expand_region = reinterpret_cast<int8_t *>(inv_std_ws + channels_);
    if (!scale_per_channel_) {
        // Expand per-group scale/bias to per-channel (done once by thread 0 before first batch)
        if (ith == 0) {
            for (int64_t g = 0; g < num_groups_; ++g) {
                for (int64_t ci = 0; ci < channels_per_group_; ++ci) {
                    int64_t c = g * channels_per_group_ + ci;
                    // Copy byte-by-byte for type-agnostic expansion
                    std::memcpy(expand_region + c * input_byte_size_,
                                reinterpret_cast<int8_t *>(scale_ptr) + g * input_byte_size_, input_byte_size_);
                    std::memcpy(expand_region + (channels_ + c) * input_byte_size_,
                                reinterpret_cast<int8_t *>(bias_ptr) + g * input_byte_size_, input_byte_size_);
                }
            }
        }
        effective_scale_ptr = expand_region;
        effective_bias_ptr  = expand_region + channels_ * input_byte_size_;

        context->LocalBarrier();
    }

    for (int64_t n = 0; n < batch_size_; ++n) {
        // Phase 1: Per-channel parallel reduction
        if (spatial_start < spatial_end) {
            reduce_kernel_(input_ptr,
                           n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                           input_spatial_stride, sum_ws + ith * channels_, sum_sq_ws + ith * channels_, 0,
                           spatial_end - spatial_start, 0, channels_);
        } else {
            for (int64_t c = 0; c < channels_; ++c) {
                sum_ws[ith * channels_ + c]    = 0.0f;
                sum_sq_ws[ith * channels_ + c] = 0.0f;
            }
        }

        context->LocalBarrier();

        // Phase 2: Group-level merge + compute statistics + expand to per-channel
        if (ith == 0) {
            float inv_group_size = 1.0f / static_cast<float>(spatial_size_ * channels_per_group_);

            for (int64_t g = 0; g < num_groups_; ++g) {
                int64_t ch_start = g * channels_per_group_;
                int64_t ch_end   = ch_start + channels_per_group_;

                // Merge per-channel partial sums across all threads into per-group
                float group_sum    = 0.0f;
                float group_sum_sq = 0.0f;

                for (int64_t t = 0; t < nth; ++t) {
                    for (int64_t c = ch_start; c < ch_end; ++c) {
                        group_sum += sum_ws[t * channels_ + c];
                        group_sum_sq += sum_sq_ws[t * channels_ + c];
                    }
                }

                // Compute per-group mean and inv_std
                float mean     = group_sum * inv_group_size;
                float variance = group_sum_sq * inv_group_size - mean * mean;
                float inv_std  = 1.0f / std::sqrt(variance + epsilon_);

                // Expand per-group statistics to per-channel
                for (int64_t c = ch_start; c < ch_end; ++c) {
                    mean_ws[c]    = mean;
                    inv_std_ws[c] = inv_std;
                }
            }
        }

        context->LocalBarrier();

        // Phase 3: Apply per-channel normalization
        if (spatial_start < spatial_end) {
            norm_kernel_(input_ptr,
                         n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                         input_spatial_stride, output_ptr,
                         n * spatial_size_ * channels_ * input_byte_size_ + spatial_start * input_spatial_stride,
                         input_spatial_stride, mean_ws, inv_std_ws, effective_scale_ptr, effective_bias_ptr, 0,
                         spatial_end - spatial_start, 0, channels_);
        }

        context->LocalBarrier();
    }
}

void SpineGroupNormalizationImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                           SpineOperator *                   operator_impl) {
    auto * op = static_cast<SpineGroupNormalizationOperator *>(operator_impl);

    epsilon_    = op->GetEpsilon();
    num_groups_ = op->GetNumGroups();

    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    input_byte_size_ = ::spacemit::core::SpineDTypeToBytes(input_type);

    // Determine whether scale/bias is per-channel or per-group
    auto &  scale_shape = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;
    auto &  input_shape = input_tensor.tensor->tensor_info.shape;
    auto    input_rank  = input_shape.size();
    int64_t in_channel  = input_shape[input_rank - 1];
    scale_per_channel_  = (scale_shape[0] == in_channel);

    // Set kernel functions based on data type
    switch (input_type) {
        case SpineDType::kFloat32:
            reduce_kernel_ = group_normalization_reduce_kernel<float>;
            norm_kernel_   = group_normalization_norm_kernel<float>;
            break;
        case SpineDType::kFloat16:
            reduce_kernel_ = group_normalization_reduce_kernel<_spe_fp16_>;
            norm_kernel_   = group_normalization_norm_kernel<_spe_fp16_>;
            break;
        default:
            SPINE_THROW_EX("Unsupported data type for GroupNormalization: ",
                           ::spacemit::core::SpineDTypeToString(input_type));
    }

    SPINE_EXPECT(reduce_kernel_, "Failed to set reduce kernel function for GroupNormalization");
    SPINE_EXPECT(norm_kernel_, "Failed to set norm kernel function for GroupNormalization");
}

void SpineGroupNormalizationImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                             SpineOperator *                   operator_impl) {
    auto & input_shape = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto   input_rank  = input_shape.size();

    // For NHWC layout
    batch_size_ = input_shape[0];
    channels_   = input_shape[input_rank - 1];

    channels_per_group_ = channels_ / num_groups_;

    // Calculate spatial size (product of all spatial dimensions)
    spatial_size_ = 1;
    for (size_t i = 1; i < input_rank - 1; ++i) {
        spatial_size_ *= input_shape[i];
    }

    auto thread_num = subgraph_executor.GetThreadNum();

    // Workspace layout (all in float units):
    //   [nth * C] sum  +  [nth * C] sum_sq  +  [C] mean  +  [C] inv_std
    // For opset 18 per-group scale/bias, we also need space to expand to per-channel:
    //   [C * input_byte_size_] expanded_scale  +  [C * input_byte_size_] expanded_bias
    size_t base_size   = (thread_num * channels_ * 2 + channels_ * 2) * sizeof(float);
    size_t expand_size = 0;
    if (!scale_per_channel_) {
        // Extra space for expanded per-channel scale and bias (raw bytes)
        expand_size = channels_ * input_byte_size_ * 2;
    }
    subgraph_executor.AllocateWorkspaceBuffer(base_size + expand_size);
}

bool SpineGroupNormalizationImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl) {
    auto & input_tensor = operator_impl->GetInputTensor(0);
    auto   input_type   = input_tensor.tensor->tensor_info.data_type;

    // Support float32 and float16
    return (input_type == SpineDType::kFloat32 || input_type == SpineDType::kFloat16);
}

}  // namespace spacemit::operators
