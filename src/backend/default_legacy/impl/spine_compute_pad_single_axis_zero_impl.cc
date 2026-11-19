// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
// TODO: AI
#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_pad_single_axis_zero_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_pad.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

namespace {

bool SafeAddNonNegativeInt64(int64_t lhs, int64_t rhs, int64_t & result) {
    if (lhs < 0 || rhs < 0 || lhs > std::numeric_limits<int64_t>::max() - rhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool SafeMulNonNegativeInt64(int64_t lhs, int64_t rhs, int64_t & result) {
    if (lhs < 0 || rhs < 0) {
        return false;
    }
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(lhs, rhs, &result);
#else
    if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
#endif
}

bool TryPrepareSingleAxisZeroPad(const SpineDims &            input_shape,
                                 const SpineDims &            output_shape,
                                 const std::vector<int64_t> & pads,
                                 SpinePadMode                 mode,
                                 float                        value,
                                 int64_t                      type_size,
                                 int64_t &                    fast_outer,
                                 int64_t &                    fast_pad_before_bytes,
                                 int64_t &                    fast_input_stride_bytes,
                                 int64_t &                    fast_pad_after_bytes,
                                 int64_t &                    fast_output_stride_bytes) {
    if (mode != SpinePadMode::Constant || value != 0.0f || input_shape.empty() || type_size <= 0 ||
        output_shape.size() != input_shape.size() || pads.size() != input_shape.size() * 2) {
        return false;
    }

    const int64_t rank     = static_cast<int64_t>(input_shape.size());
    int64_t       pad_axis = -1;
    for (int64_t axis = 0; axis < rank; ++axis) {
        const int64_t pad_before = pads[axis];
        const int64_t pad_after  = pads[axis + rank];
        if (pad_before < 0 || pad_after < 0) {
            return false;
        }
        int64_t pad_total   = 0;
        int64_t padded_axis = 0;
        if (!SafeAddNonNegativeInt64(pad_before, pad_after, pad_total) ||
            !SafeAddNonNegativeInt64(input_shape[axis], pad_total, padded_axis) || output_shape[axis] != padded_axis) {
            return false;
        }
        if (pad_before != 0 || pad_after != 0) {
            if (pad_axis >= 0) {
                return false;
            }
            pad_axis = axis;
        }
    }

    if (pad_axis < 0) {
        return false;
    }

    int64_t outer = 1;
    for (int64_t axis = 0; axis < pad_axis; ++axis) {
        if (!SafeMulNonNegativeInt64(outer, input_shape[axis], outer)) {
            return false;
        }
    }

    if (outer <= 0) {
        return false;
    }

    int64_t inner_elems = 1;
    for (int64_t axis = pad_axis + 1; axis < rank; ++axis) {
        if (!SafeMulNonNegativeInt64(inner_elems, input_shape[axis], inner_elems)) {
            return false;
        }
    }

    const int64_t input_axis  = input_shape[pad_axis];
    const int64_t output_axis = output_shape[pad_axis];
    const int64_t pad_before  = pads[pad_axis];
    const int64_t pad_after   = pads[pad_axis + rank];
    if (input_axis <= 0 || output_axis <= 0 || inner_elems <= 0) {
        return false;
    }

    int64_t outer_input_bytes  = 0;
    int64_t outer_output_bytes = 0;
    int64_t inner_bytes        = 0;
    if (!SafeMulNonNegativeInt64(inner_elems, type_size, inner_bytes) ||
        !SafeMulNonNegativeInt64(pad_before, inner_bytes, fast_pad_before_bytes) ||
        !SafeMulNonNegativeInt64(input_axis, inner_bytes, fast_input_stride_bytes) ||
        !SafeMulNonNegativeInt64(pad_after, inner_bytes, fast_pad_after_bytes) ||
        !SafeMulNonNegativeInt64(output_axis, inner_bytes, fast_output_stride_bytes) ||
        !SafeMulNonNegativeInt64(outer, fast_input_stride_bytes, outer_input_bytes) ||
        !SafeMulNonNegativeInt64(outer, fast_output_stride_bytes, outer_output_bytes)) {
        return false;
    }

    (void) outer_input_bytes;
    (void) outer_output_bytes;

    fast_outer = outer;
    return true;
}

bool IsSupportedPadType(DLDataType data_type) {
    switch (core::DTypeKey(data_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
            return true;
        default:
            return false;
    }
}

}  // namespace

void SpinePadSingleAxisZeroImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                          SpineOperator *                   operator_impl) {
    (void) subgraph_executor;
    auto *        pad_operator  = static_cast<SpinePadOperator *>(operator_impl);
    auto *        input_tensor  = operator_impl->GetInputTensor(0).tensor;
    auto *        output_tensor = operator_impl->GetOutputTensor(0).tensor;
    const int64_t type_size     = ::spacemit::core::DTypeBytes(input_tensor->tensor_info.dtype);

    SPINE_EXPECT(TryPrepareSingleAxisZeroPad(input_tensor->tensor_info.shape, output_tensor->tensor_info.shape,
                                             pad_operator->Pads(), pad_operator->Mode(), pad_operator->Value(),
                                             type_size, fast_outer, fast_pad_before_bytes, fast_input_stride_bytes,
                                             fast_pad_after_bytes, fast_output_stride_bytes),
                 "Pad single-axis zero fast path supports static single-axis zero padding only. node={}",
                 operator_impl->GetNode()->Name());
}

void SpinePadSingleAxisZeroImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl) {
    Dispatch(subgraph_executor, operator_impl);
}

bool SpinePadSingleAxisZeroImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineOperator *                   operator_impl) {
    (void) subgraph_executor;
    auto * pad_operator  = static_cast<SpinePadOperator *>(operator_impl);
    auto * input_tensor  = operator_impl->GetInputTensor(0).tensor;
    auto * output_tensor = operator_impl->GetOutputTensor(0).tensor;
    if (input_tensor == nullptr || output_tensor == nullptr) {
        return false;
    }

    if (operator_impl->GetNode()->Input(0).IsDynamic() || operator_impl->GetNode()->Output(0).IsDynamic()) {
        return false;
    }

    if (!IsSupportedPadType(input_tensor->tensor_info.dtype)) {
        return false;
    }

    const auto type_size                  = ::spacemit::core::DTypeBytes(input_tensor->tensor_info.dtype);
    int64_t    unused_outer               = 0;
    int64_t    unused_pad_before_bytes    = 0;
    int64_t    unused_input_stride_bytes  = 0;
    int64_t    unused_pad_after_bytes     = 0;
    int64_t    unused_output_stride_bytes = 0;

    return TryPrepareSingleAxisZeroPad(input_tensor->tensor_info.shape, output_tensor->tensor_info.shape,
                                       pad_operator->Pads(), pad_operator->Mode(), pad_operator->Value(), type_size,
                                       unused_outer, unused_pad_before_bytes, unused_input_stride_bytes,
                                       unused_pad_after_bytes, unused_output_stride_bytes);
}

void SpinePadSingleAxisZeroImpl::operator()(SpineComputeContext *       context,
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

    const int64_t effective_nth = (fast_outer < 128) ? 1 : nth;
    if (ith >= effective_nth) {
        return;
    }

    auto * input_base  = reinterpret_cast<const uint8_t *>(input_tensors[0].tensor->GetBufferRaw());
    auto * output_base = reinterpret_cast<uint8_t *>(output_tensors[0].tensor->GetBufferRaw());

    std::array<int64_t, 1> fast_parallel_loop_range{ fast_outer };
    schedule::ParallelScheduleForRange<1>(
        ith, effective_nth, fast_parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);
            for (int64_t outer = start; outer < end; ++outer) {
                auto *       dst = output_base + outer * fast_output_stride_bytes;
                const auto * src = input_base + outer * fast_input_stride_bytes;
                if (fast_pad_before_bytes > 0) {
                    std::memset(dst, 0, fast_pad_before_bytes);
                    dst += fast_pad_before_bytes;
                }
                std::memcpy(dst, src, fast_input_stride_bytes);
                dst += fast_input_stride_bytes;
                if (fast_pad_after_bytes > 0) {
                    std::memset(dst, 0, fast_pad_after_bytes);
                }
            }
        },
        nullptr);
}

}  // namespace spacemit::operators
