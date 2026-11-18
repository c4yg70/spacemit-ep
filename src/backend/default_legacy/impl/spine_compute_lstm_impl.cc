// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_lstm_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_lstm.h"
#include "backend/default_legacy/spine_operator_schedule.h"
#include "core/cpu_utils.h"
#include "spe_kernel_data_types.h"

#ifdef __riscv_v_intrinsic
#include <riscv_vector.h>
#endif

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

SPINE_FORCE_INLINE float Sigmoid(float x) {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

// ONNX LSTM stores W as [4*hidden, input]. GEMM wants [input, 4*hidden].
// Always pack to float32 so GemmNN and the gates stay in fp32.
template <typename T> void PackOnnxToGemm(const T * src, float * dst, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            dst[r * cols + c] = static_cast<float>(src[c * rows + r]);
        }
    }
}

bool IsLstmFloat(SpineDType t) {
    return t == SpineDType::kFloat32 || t == SpineDType::kFloat16;
}

void CopyToF32(const void * src, float * dst, int64_t n, SpineDType t) {
    if (t == SpineDType::kFloat32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    SPINE_EXPECT(t == SpineDType::kFloat16, "LSTM CopyToF32 expects f16 or f32");
    const auto * in = reinterpret_cast<const _spe_fp16_ *>(src);
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = static_cast<float>(in[i]);
    }
}

void CopyFromF32(const float * src, void * dst, int64_t n, SpineDType t) {
    if (t == SpineDType::kFloat32) {
        std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    SPINE_EXPECT(t == SpineDType::kFloat16, "LSTM CopyFromF32 expects f16 or f32");
    auto * out = reinterpret_cast<_spe_fp16_ *>(dst);
    for (int64_t i = 0; i < n; ++i) {
        out[i] = _spe_fp16_(src[i]);
    }
}

void GemmNN(const float * a,
            const float * b,
            float *       c,
            int64_t       m,
            int64_t       n,
            int64_t       k,
            int64_t       lda,
            int64_t       ldb,
            int64_t       ldc,
            int64_t       m0,
            int64_t       m1,
            int64_t       n0,
            int64_t       n1) {
    UNUSED_PARAMETER(m);
    UNUSED_PARAMETER(n);
    for (int64_t i = m0; i < m1; ++i) {
        int64_t j = n0;
#ifdef __riscv_v_intrinsic
        for (; j < n1;) {
            const size_t  vl  = __riscv_vsetvl_e32m8(static_cast<size_t>(n1 - j));
            vfloat32m8_t  acc = __riscv_vfmv_v_f_f32m8(0.0f, vl);
            const float * a_i = a + i * lda;
            for (int64_t p = 0; p < k; ++p) {
                const vfloat32m8_t b_vec = __riscv_vle32_v_f32m8(b + p * ldb + j, vl);
                acc                      = __riscv_vfmacc_vf_f32m8(acc, a_i[p], b_vec, vl);
            }
            __riscv_vse32_v_f32m8(c + i * ldc + j, acc, vl);
            j += static_cast<int64_t>(vl);
        }
#else
        for (; j < n1; ++j) {
            float acc = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                acc += a[i * lda + p] * b[p * ldb + j];
            }
            c[i * ldc + j] = acc;
        }
#endif
    }
}

int64_t AlignBytes(int64_t bytes) {
    return ::spacemit::utils::ceil_align(bytes, static_cast<int64_t>(SPINE_CACHE_LINE));
}

}  // namespace

bool SpineLstmImpl::Support(SpineDefaultLegacyGraphExecutor &, SpineOperator * operator_impl) {
    auto * x = operator_impl->GetInputTensor(0).tensor;
    auto * w = operator_impl->GetInputTensor(1).tensor;
    auto * r = operator_impl->GetInputTensor(2).tensor;
    auto * y = operator_impl->GetOutputTensor(0).tensor;
    if (x == nullptr || w == nullptr || r == nullptr || y == nullptr) {
        return false;
    }
    const auto io_type = x->tensor_info.data_type;
    if (!IsLstmFloat(io_type) || y->tensor_info.data_type != io_type) {
        return false;
    }
    if (w->tensor_info.data_type != io_type || r->tensor_info.data_type != io_type) {
        return false;
    }
    auto same_or_absent = [&](int index) {
        if (operator_impl->InputTensorCount() <= static_cast<size_t>(index)) {
            return true;
        }
        auto * tensor = operator_impl->GetInputTensor(index).tensor;
        return tensor == nullptr || tensor->tensor_info.data_type == io_type;
    };
    return same_or_absent(3) && same_or_absent(5) && same_or_absent(6);
}

void SpineLstmImpl::PackOnnxWeights(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                    SpineOperator *                   operator_impl) {
    auto * w = operator_impl->GetInputTensor(1).tensor;
    auto * r = operator_impl->GetInputTensor(2).tensor;
    SPINE_EXPECT(IsLstmFloat(w->tensor_info.data_type), "LSTM W must be float32 or float16");
    SPINE_EXPECT(r->tensor_info.data_type == w->tensor_info.data_type, "LSTM R dtype must match W");

    const int64_t w_bytes = AlignBytes(input_size_ * gate_size_ * static_cast<int64_t>(sizeof(float)));
    const int64_t r_bytes = AlignBytes(hidden_size_ * gate_size_ * static_cast<int64_t>(sizeof(float)));
    w_f32_                = reinterpret_cast<float *>(subgraph_executor.AllocateData(static_cast<size_t>(w_bytes)));
    r_f32_                = reinterpret_cast<float *>(subgraph_executor.AllocateData(static_cast<size_t>(r_bytes)));

    // Drop the direction axis. Both tensors are unidirectional [1, 4*hidden, K].
    if (w->tensor_info.data_type == SpineDType::kFloat16) {
        PackOnnxToGemm(w->GetBuffer<_spe_fp16_>(), w_f32_, input_size_, gate_size_);
        PackOnnxToGemm(r->GetBuffer<_spe_fp16_>(), r_f32_, hidden_size_, gate_size_);
    } else {
        PackOnnxToGemm(w->GetBuffer<float>(), w_f32_, input_size_, gate_size_);
        PackOnnxToGemm(r->GetBuffer<float>(), r_f32_, hidden_size_, gate_size_);
    }

    packed_input_size_  = input_size_;
    packed_hidden_size_ = hidden_size_;
}

void SpineLstmImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * lstm  = static_cast<SpineLstmOperator *>(operator_impl);
    seq_length_  = lstm->SeqLength();
    batch_size_  = lstm->BatchSize();
    input_size_  = lstm->InputSize();
    hidden_size_ = lstm->HiddenSize();
    gate_size_   = hidden_size_ * 4;
    PackOnnxWeights(subgraph_executor, operator_impl);
    ReDispatch(subgraph_executor, operator_impl);
}

void SpineLstmImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * lstm  = static_cast<SpineLstmOperator *>(operator_impl);
    seq_length_  = lstm->SeqLength();
    batch_size_  = lstm->BatchSize();
    input_size_  = lstm->InputSize();
    hidden_size_ = lstm->HiddenSize();
    gate_size_   = hidden_size_ * 4;

    // W/R are constant, so packed sizes normally never change. Repack if a
    // dynamic X dim forced a new input/hidden size so GemmNN cannot read past
    // the previous w_f32_/r_f32_ allocation.
    if (w_f32_ == nullptr || r_f32_ == nullptr || packed_input_size_ != input_size_ ||
        packed_hidden_size_ != hidden_size_) {
        PackOnnxWeights(subgraph_executor, operator_impl);
    }

    const int64_t xw_bytes = AlignBytes(seq_length_ * batch_size_ * gate_size_ * static_cast<int64_t>(sizeof(float)));
    const int64_t h_bytes  = AlignBytes(batch_size_ * hidden_size_ * static_cast<int64_t>(sizeof(float)));
    const int64_t hr_bytes = AlignBytes(batch_size_ * gate_size_ * static_cast<int64_t>(sizeof(float)));
    const int64_t x_bytes  = AlignBytes(seq_length_ * batch_size_ * input_size_ * static_cast<int64_t>(sizeof(float)));
    const int64_t b_bytes  = AlignBytes(8 * hidden_size_ * static_cast<int64_t>(sizeof(float)));

    auto * x_tensor = operator_impl->GetInputTensor(0).tensor;
    io_is_f16_      = x_tensor != nullptr && x_tensor->tensor_info.data_type == SpineDType::kFloat16;

    xw_offset_            = 0;
    h_offset_             = xw_offset_ + xw_bytes;
    c_offset_             = h_offset_ + h_bytes;
    hr_offset_            = c_offset_ + h_bytes;
    int64_t workspace_end = hr_offset_ + hr_bytes;
    if (io_is_f16_) {
        x_f32_offset_    = workspace_end;
        bias_f32_offset_ = x_f32_offset_ + x_bytes;
        workspace_end    = bias_f32_offset_ + b_bytes;
    }
    subgraph_executor.AllocateWorkspaceBuffer(static_cast<size_t>(workspace_end));
}

void SpineLstmImpl::operator()(SpineComputeContext *       context,
                               SpineOperatorPackedTensor * input_tensors,
                               int64_t                     input_tensor_size,
                               SpineOperatorPackedTensor * output_tensors,
                               int64_t                     output_tensor_size,
                               void *                      prologue_args,
                               void *                      epilogue_args) {
    UNUSED_PARAMETER(input_tensor_size);
    UNUSED_PARAMETER(prologue_args);
    UNUSED_PARAMETER(epilogue_args);

    if (seq_length_ <= 0 || batch_size_ <= 0 || hidden_size_ <= 0) {
        return;
    }

    auto *        workspace = reinterpret_cast<uint8_t *>(context->GetWorkspaceBuffer());
    float *       xw        = reinterpret_cast<float *>(workspace + xw_offset_);
    float *       h         = reinterpret_cast<float *>(workspace + h_offset_);
    float *       c         = reinterpret_cast<float *>(workspace + c_offset_);
    float *       hr        = reinterpret_cast<float *>(workspace + hr_offset_);
    const auto    io_type   = input_tensors[0].tensor->tensor_info.data_type;
    const float * x         = io_type == SpineDType::kFloat32 ? input_tensors[0].tensor->GetBuffer<float>() : nullptr;
    const float * bias      = nullptr;
    const void *  init_h    = nullptr;
    const void *  init_c    = nullptr;
    if (input_tensor_size > 3 && input_tensors[3].tensor != nullptr && io_type == SpineDType::kFloat32) {
        bias = input_tensors[3].tensor->GetBuffer<float>();
    }
    if (input_tensor_size > 5 && input_tensors[5].tensor != nullptr) {
        init_h = input_tensors[5].tensor->GetBufferRaw();
    }
    if (input_tensor_size > 6 && input_tensors[6].tensor != nullptr) {
        init_c = input_tensors[6].tensor->GetBufferRaw();
    }

    const int64_t ith = context->tid;
    const int64_t nth = context->tnum;
    const int64_t m   = seq_length_ * batch_size_;

    if (io_type == SpineDType::kFloat16) {
        float * x_f32    = reinterpret_cast<float *>(workspace + x_f32_offset_);
        float * bias_f32 = reinterpret_cast<float *>(workspace + bias_f32_offset_);
        if (ith == 0) {
            CopyToF32(input_tensors[0].tensor->GetBufferRaw(), x_f32, m * input_size_, io_type);
            if (input_tensor_size > 3 && input_tensors[3].tensor != nullptr) {
                CopyToF32(input_tensors[3].tensor->GetBufferRaw(), bias_f32, 8 * hidden_size_, io_type);
            }
        }
        context->LocalBarrier();
        x = x_f32;
        if (input_tensor_size > 3 && input_tensors[3].tensor != nullptr) {
            bias = bias_f32;
        }
    }

    auto run_range = [&](int64_t total, const std::function<void(int64_t, int64_t)> & fn) {
        const auto local_nth = nth > total ? total : nth;
        if (local_nth <= 0 || ith >= local_nth) {
            return;
        }
        schedule::ParallelScheduleForRange<1>(
            ith, local_nth, { total },
            [&](std::array<std::tuple<int64_t, int64_t>, 1> & range, void *) {
                fn(std::get<0>(range[0]), std::get<1>(range[0]));
            },
            nullptr);
    };

    // Split the large N (4*hidden) dimension. Recurrent H@R is GEMV (M=batch=1);
    // splitting M would leave 7 of 8 threads idle.
    run_range(gate_size_, [&](int64_t n0, int64_t n1) {
        GemmNN(x, w_f32_, xw, m, gate_size_, input_size_, input_size_, gate_size_, gate_size_, 0, m, n0, n1);
    });
    context->LocalBarrier();

    const int64_t hc_elems = batch_size_ * hidden_size_;
    run_range(hc_elems, [&](int64_t begin, int64_t end) {
        if (init_h != nullptr) {
            const auto * src =
                static_cast<const uint8_t *>(init_h) + begin * ::spacemit::core::SpineDTypeToBytes(io_type);
            CopyToF32(src, h + begin, end - begin, io_type);
        } else {
            std::memset(h + begin, 0, static_cast<size_t>(end - begin) * sizeof(float));
        }
        if (init_c != nullptr) {
            const auto * src =
                static_cast<const uint8_t *>(init_c) + begin * ::spacemit::core::SpineDTypeToBytes(io_type);
            CopyToF32(src, c + begin, end - begin, io_type);
        } else {
            std::memset(c + begin, 0, static_cast<size_t>(end - begin) * sizeof(float));
        }
    });
    context->LocalBarrier();

    const float * wb = bias;
    const float * rb = bias != nullptr ? bias + gate_size_ : nullptr;

    for (int64_t t = 0; t < seq_length_; ++t) {
        run_range(gate_size_, [&](int64_t n0, int64_t n1) {
            GemmNN(h, r_f32_, hr, batch_size_, gate_size_, hidden_size_, hidden_size_, gate_size_, gate_size_, 0,
                   batch_size_, n0, n1);
        });
        context->LocalBarrier();

        run_range(hc_elems, [&](int64_t begin, int64_t end) {
            for (int64_t idx = begin; idx < end; ++idx) {
                const int64_t b    = idx / hidden_size_;
                const int64_t j    = idx % hidden_size_;
                const float * xw_t = xw + (t * batch_size_ + b) * gate_size_;
                const float * hr_b = hr + b * gate_size_;

                auto gate = [&](int64_t offset) {
                    float v = xw_t[offset + j] + hr_b[offset + j];
                    if (wb != nullptr) {
                        v += wb[offset + j];
                    }
                    if (rb != nullptr) {
                        v += rb[offset + j];
                    }
                    return v;
                };

                const float i_t       = Sigmoid(gate(0));
                const float o_t       = Sigmoid(gate(hidden_size_));
                const float f_t       = Sigmoid(gate(hidden_size_ * 2));
                const float g_t       = std::tanh(gate(hidden_size_ * 3));
                const float c_t       = f_t * c[idx] + i_t * g_t;
                const float h_t       = o_t * std::tanh(c_t);
                c[idx]                = c_t;
                h[idx]                = h_t;
                const int64_t y_index = (t * batch_size_ + b) * hidden_size_ + j;
                if (io_type == SpineDType::kFloat16) {
                    output_tensors[0].tensor->GetBuffer<_spe_fp16_>()[y_index] = _spe_fp16_(h_t);
                } else {
                    output_tensors[0].tensor->GetBuffer<float>()[y_index] = h_t;
                }
            }
        });
        context->LocalBarrier();
    }

    if (output_tensor_size > 1 && output_tensors[1].tensor != nullptr && ith == 0) {
        CopyFromF32(h, output_tensors[1].tensor->GetBufferRaw(), hc_elems, io_type);
    }
    if (output_tensor_size > 2 && output_tensors[2].tensor != nullptr && ith == 0) {
        CopyFromF32(c, output_tensors[2].tensor->GetBufferRaw(), hc_elems, io_type);
    }
}

}  // namespace spacemit::operators
