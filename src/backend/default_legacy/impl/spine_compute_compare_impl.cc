// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_compare_impl.h"

#include "backend/default_legacy/spine_compare.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

namespace {

void ComputeStrides(const SpineDims & x_real_dims,
                    const SpineDims & y_real_dims,
                    const SpineDims & output_dims,
                    SpineDims &       x_strides,
                    SpineDims &       y_strides,
                    SpineDims &       output_strides) {
    const size_t out_rank = output_dims.size();

    auto mark_broadcast_dims = [&](const SpineDims & real_dims, const SpineDims & output_dims,
                                   std::vector<bool> & is_broadcast) {
        is_broadcast.assign(output_dims.size(), false);
        int real_idx = static_cast<int>(real_dims.size()) - 1;

        for (int out_idx = static_cast<int>(output_dims.size()) - 1; out_idx >= 0; --out_idx) {
            if (real_idx >= 0) {
                if (real_dims[real_idx] == 1 && output_dims[out_idx] != 1) {
                    is_broadcast[out_idx] = true;
                } else if (real_dims[real_idx] == output_dims[out_idx]) {
                    is_broadcast[out_idx] = false;
                } else {
                    is_broadcast[out_idx] = true;
                }
                --real_idx;
            } else {
                is_broadcast[out_idx] = true;
            }
        }
    };

    std::vector<bool> is_x_broadcast(out_rank);
    std::vector<bool> is_y_broadcast(out_rank);

    mark_broadcast_dims(x_real_dims, output_dims, is_x_broadcast);
    mark_broadcast_dims(y_real_dims, output_dims, is_y_broadcast);

    auto compute_effective_dims = [&](const SpineDims & real_dims, const SpineDims & output_dims,
                                      const std::vector<bool> & is_broadcast, SpineDims & effective_dims) {
        effective_dims.assign(output_dims.size(), 1);
        int real_idx = static_cast<int>(real_dims.size()) - 1;

        for (int out_idx = static_cast<int>(output_dims.size()) - 1; out_idx >= 0; --out_idx) {
            if (real_idx >= 0) {
                if (!is_broadcast[out_idx]) {
                    effective_dims[out_idx] = real_dims[real_idx];
                }
                --real_idx;
            }
        }
    };

    SpineDims x_effective_dims, y_effective_dims;
    compute_effective_dims(x_real_dims, output_dims, is_x_broadcast, x_effective_dims);
    compute_effective_dims(y_real_dims, output_dims, is_y_broadcast, y_effective_dims);

    x_strides.resize(out_rank);
    y_strides.resize(out_rank);
    output_strides.resize(out_rank);

    for (size_t i = 0; i < out_rank; ++i) {
        x_strides[i] = is_x_broadcast[i] ?
                           0 :
                           ::spacemit::core::ShapeSize(x_effective_dims.begin() + i + 1, x_effective_dims.end());

        y_strides[i] = is_y_broadcast[i] ?
                           0 :
                           ::spacemit::core::ShapeSize(y_effective_dims.begin() + i + 1, y_effective_dims.end());

        output_strides[i] = ::spacemit::core::ShapeSize(output_dims.begin() + i + 1, output_dims.end());
    }
}

struct CmpEQ {
    template <typename T> bool operator()(const T & a, const T & b) const { return a == b; }
};

struct CmpGT {
    template <typename T> bool operator()(const T & a, const T & b) const { return a > b; }
};

struct CmpGE {
    template <typename T> bool operator()(const T & a, const T & b) const { return a >= b; }
};

struct CmpLT {
    template <typename T> bool operator()(const T & a, const T & b) const { return a < b; }
};

struct CmpLE {
    template <typename T> bool operator()(const T & a, const T & b) const { return a <= b; }
};

template <typename T, typename Cmp>
void ComputeCompareKernel(void *  x,
                          size_t  x_offset,
                          void *  y,
                          size_t  y_offset,
                          void *  output,
                          size_t  output_offset,
                          int64_t block_size) {
    const auto * xa     = reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(x) + x_offset);
    const auto * ya     = reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(y) + y_offset);
    auto *       outptr = reinterpret_cast<uint8_t *>(output) + output_offset;

    Cmp cmp;
    for (int64_t i = 0; i < block_size; ++i) {
        outptr[i] = cmp(xa[i], ya[i]) ? 1 : 0;
    }
}

template <typename T>
static inline void BindCompareKernel(SpineCompareImpl::Kind kind, SpineCompareImpl::kernel_function_def & fn) {
    switch (kind) {
        case SpineCompareImpl::Kind::EQ:
            fn = ComputeCompareKernel<T, CmpEQ>;
            break;
        case SpineCompareImpl::Kind::GT:
            fn = ComputeCompareKernel<T, CmpGT>;
            break;
        case SpineCompareImpl::Kind::GE:
            fn = ComputeCompareKernel<T, CmpGE>;
            break;
        case SpineCompareImpl::Kind::LT:
            fn = ComputeCompareKernel<T, CmpLT>;
            break;
        case SpineCompareImpl::Kind::LE:
            fn = ComputeCompareKernel<T, CmpLE>;
            break;
        default:
            fn = ComputeCompareKernel<T, CmpEQ>;
            break;
    }
}

void ScheduleBroadcast(SpineComputeContext *  context,
                       SpineComputeDispatch * dispatch_raw,
                       void *                 x,
                       void *                 y,
                       void *                 output) {
    auto * dispatch = static_cast<SpineCompareImpl *>(dispatch_raw);

    auto ith = context->tid;
    auto nth = context->tnum;

    const int64_t total =
        ::spacemit::core::ShapeSize(dispatch->output_dims[0].cbegin(), dispatch->output_dims[0].cend());

    std::array<int64_t, 1> parallel_loop_range{ total };

    nth = (total < 128) ? 1 : nth;
    if (ith >= nth) {
        return;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);

            auto broadcast_offset_bytes = [&](int64_t l, const SpineDims & strides_elem, int64_t elem_size) -> int64_t {
                int64_t offset = 0;
                for (size_t j = 0; j < dispatch->output_dims[0].size(); ++j) {
                    const int64_t idx = (l / dispatch->output_strides[0][j]) % dispatch->output_dims[0][j];
                    offset += idx * static_cast<int64_t>(strides_elem[j]) * elem_size;
                }
                return offset;
            };

            int64_t block_start = start;

            int64_t x_block_off = broadcast_offset_bytes(block_start, dispatch->input_strides[0], dispatch->type_size);
            int64_t y_block_off = broadcast_offset_bytes(block_start, dispatch->input_strides[1], dispatch->type_size);
            int64_t out_block_off = broadcast_offset_bytes(block_start, dispatch->output_strides[0], /*bool*/ 1);

            int64_t x_prev_off = x_block_off;
            int64_t y_prev_off = y_block_off;

            for (int64_t i = start + 1; i < end; ++i) {
                const int64_t x_off = broadcast_offset_bytes(i, dispatch->input_strides[0], dispatch->type_size);
                const int64_t y_off = broadcast_offset_bytes(i, dispatch->input_strides[1], dispatch->type_size);

                const bool x_contig = (x_off == x_prev_off + dispatch->type_size);
                const bool y_contig = (y_off == y_prev_off + dispatch->type_size);

                if (x_contig && y_contig) {
                    x_prev_off = x_off;
                    y_prev_off = y_off;
                    continue;
                }

                const int64_t block_size = i - block_start;
                dispatch->kernel_function(x, static_cast<size_t>(x_block_off), y, static_cast<size_t>(y_block_off),
                                          output, static_cast<size_t>(out_block_off), block_size);

                block_start   = i;
                x_block_off   = x_off;
                y_block_off   = y_off;
                out_block_off = broadcast_offset_bytes(block_start, dispatch->output_strides[0], 1);

                x_prev_off = x_off;
                y_prev_off = y_off;
            }

            const int64_t last_block_size = end - block_start;
            if (last_block_size > 0) {
                dispatch->kernel_function(x, static_cast<size_t>(x_block_off), y, static_cast<size_t>(y_block_off),
                                          output, static_cast<size_t>(out_block_off), last_block_size);
            }
        },
        nullptr);
}

}  // namespace

static SpineCompareImpl::Kind OpTypeToKind(const std::string & op) {
    if (op == "Equal") {
        return SpineCompareImpl::Kind::EQ;
    }
    if (op == "Greater") {
        return SpineCompareImpl::Kind::GT;
    }
    if (op == "GreaterOrEqual") {
        return SpineCompareImpl::Kind::GE;
    }
    if (op == "Less") {
        return SpineCompareImpl::Kind::LT;
    }
    if (op == "LessOrEqual") {
        return SpineCompareImpl::Kind::LE;
    }
    SPINE_THROW_EX("Compare op type not supported: " + op);
}

void SpineCompareImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    input_dims.resize(2);
    output_dims.resize(1);
    input_strides.resize(2);
    output_strides.resize(1);

    auto * x_memory = operator_impl->GetInputTensor(0).tensor;
    auto * y_memory = operator_impl->GetInputTensor(1).tensor;

    auto x_type = x_memory->tensor_info.dtype;
    auto y_type = y_memory->tensor_info.dtype;

    if (x_type != y_type) {
        throw std::invalid_argument("compare operator: type of x is inconsistent with the type y");
    }

    input_data_type = x_type;
    type_size       = ::spacemit::core::DTypeBytes(x_type);
    kind            = OpTypeToKind(operator_impl->GetNode()->OpType());

    schedule_function = ScheduleBroadcast;
}

void SpineCompareImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * equal_operator = static_cast<SpineCompareOperator *>(operator_impl);

    auto & x_expand_dims = equal_operator->XExpandDims();
    auto & y_expand_dims = equal_operator->YExpandDims();
    auto & out_dims      = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    auto & x_real_dims = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & y_real_dims = operator_impl->GetInputTensor(1).tensor->tensor_info.shape;

    input_dims[0]  = x_expand_dims;
    input_dims[1]  = y_expand_dims;
    output_dims[0] = out_dims;

    input_strides[0].resize(out_dims.size());
    input_strides[1].resize(out_dims.size());
    output_strides[0].resize(out_dims.size());

    ComputeStrides(x_real_dims, y_real_dims, out_dims, input_strides[0], input_strides[1], output_strides[0]);

    const auto dt = operator_impl->GetInputTensor(0).tensor->tensor_info.dtype;

    switch (core::DTypeKey(dt)) {
        case core::DTypeKey(core::dtype::kUInt8):
            BindCompareKernel<uint8_t>(kind, kernel_function);
            break;
        case core::DTypeKey(core::dtype::kInt8):
            BindCompareKernel<int8_t>(kind, kernel_function);
            break;
        case core::DTypeKey(core::dtype::kInt32):
            BindCompareKernel<int32_t>(kind, kernel_function);
            break;
        case core::DTypeKey(core::dtype::kInt64):
            BindCompareKernel<int64_t>(kind, kernel_function);
            break;
        case core::DTypeKey(core::dtype::kFloat32):
            BindCompareKernel<float>(kind, kernel_function);
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            BindCompareKernel<_spe_fp16_>(kind, kernel_function);
            break;
        default:
            SPINE_THROW_EX("Datatype must be f32 f16 u8 s8 s32 s64.");
    }
}

bool SpineCompareImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineCompareImpl::operator()(SpineComputeContext *       context,
                                  SpineOperatorPackedTensor * input_tensors,
                                  int64_t                     input_tensor_size,
                                  SpineOperatorPackedTensor * output_tensors,
                                  int64_t                     output_tensor_size,
                                  void *                      prologue_args,
                                  void *                      epilogue_args) {
    if (input_tensor_size != 2) {
        SPINE_THROW_EX("SpineCompareImpl expects 2 input tensors (x, y).");
    }
    if (output_tensor_size != 1) {
        SPINE_THROW_EX("SpineCompareImpl expects 1 output tensor.");
    }
    if (!schedule_function || !kernel_function) {
        SPINE_THROW_EX("SpineCompareImpl is not dispatched correctly: schedule_function/kernel_function is null.");
    }

    void * x   = input_tensors[0].tensor->GetBufferRaw();
    void * y   = input_tensors[1].tensor->GetBufferRaw();
    void * out = output_tensors[0].tensor->GetBufferRaw();

    schedule_function(context, this, x, y, out);
}

}  // namespace spacemit::operators
