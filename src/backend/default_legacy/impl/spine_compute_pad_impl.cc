// Copyright (c) 2025 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "utils/utils.h"

#include "backend/default_legacy/impl/spine_compute_pad_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_pad.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;

namespace {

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

int64_t ComputeElementCount(const SpineDims & shape) {
    int64_t count = 1;
    for (auto dim : shape) {
        if (dim < 0) {
            return 0;
        }
        if (dim == 0) {
            return 0;
        }
        if (!SafeMulNonNegativeInt64(count, dim, count)) {
            return 0;
        }
    }
    return count;
}

std::vector<int64_t> ComputeStrides(const SpineDims & shape) {
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t axis = static_cast<int64_t>(shape.size()) - 2; axis >= 0; --axis) {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    return strides;
}

void UnravelIndex(int64_t index, const SpineDims & shape, std::vector<int64_t> & coords) {
    for (int64_t axis = static_cast<int64_t>(shape.size()) - 1; axis >= 0; --axis) {
        coords[axis] = index % shape[axis];
        index /= shape[axis];
    }
}

int64_t ReflectCoordinate(int64_t coord, int64_t dim) {
    if (dim <= 1) {
        return 0;
    }

    const int64_t period = 2 * (dim - 1);
    coord %= period;
    if (coord < 0) {
        coord += period;
    }
    if (coord >= dim) {
        coord = period - coord;
    }
    return coord;
}

bool MapToInputCoordinate(int64_t      output_coord,
                          int64_t      pad_before,
                          int64_t      input_dim,
                          SpinePadMode mode,
                          int64_t &    input_coord) {
    input_coord = output_coord - pad_before;

    switch (mode) {
        case SpinePadMode::Constant:
            return input_coord >= 0 && input_coord < input_dim;
        case SpinePadMode::Edge:
            if (input_dim <= 0) {
                return false;
            }
            input_coord = std::clamp<int64_t>(input_coord, 0, input_dim - 1);
            return true;
        case SpinePadMode::Reflect:
            if (input_dim <= 1) {
                return input_coord >= 0 && input_coord < input_dim;
            }
            input_coord = ReflectCoordinate(input_coord, input_dim);
            return true;
    }

    return false;
}

template <typename T> T CastPadValue(float value) {
    return static_cast<T>(value);
}

template <> _spe_fp16_ CastPadValue<_spe_fp16_>(float value) {
    return (_spe_fp16_) value;
}

template <typename T>
void RunPadKernel(void *                       input_raw,
                  void *                       output_raw,
                  const SpineDims &            input_shape,
                  const SpineDims &            output_shape,
                  const std::vector<int64_t> & pads,
                  int64_t                      start,
                  int64_t                      end,
                  float                        value,
                  SpinePadMode                 mode) {
    auto *       input          = static_cast<T *>(input_raw);
    auto *       output         = static_cast<T *>(output_raw);
    const T      constant_value = CastPadValue<T>(value);
    const size_t rank           = input_shape.size();

    if (input == nullptr || output == nullptr || output_shape.size() != rank || pads.size() != rank * 2) {
        return;
    }

    const int64_t output_size = ComputeElementCount(output_shape);
    if (output_size <= 0) {
        return;
    }

    const auto           input_strides = ComputeStrides(input_shape);
    std::vector<int64_t> output_coords(rank, 0);
    std::vector<int64_t> input_coords(rank, 0);

    start = std::max<int64_t>(start, 0);
    end   = std::min<int64_t>(end, output_size);
    if (start >= end) {
        return;
    }

    for (int64_t output_offset = start; output_offset < end; ++output_offset) {
        UnravelIndex(output_offset, output_shape, output_coords);

        bool mapped = true;
        for (size_t axis = 0; axis < rank; ++axis) {
            if (!MapToInputCoordinate(output_coords[axis], pads[axis], input_shape[axis], mode, input_coords[axis])) {
                mapped = false;
                break;
            }
        }

        if (!mapped) {
            output[output_offset] = constant_value;
            continue;
        }

        int64_t input_offset = 0;
        for (size_t axis = 0; axis < rank; ++axis) {
            input_offset += input_coords[axis] * input_strides[axis];
        }

        output[output_offset] = input[input_offset];
    }
}

}  // namespace

void SpinePadImpl::operator()(SpineComputeContext *       context,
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

    auto * input_ptr    = input_tensors[0].tensor->GetBufferRaw();
    auto * output_ptr   = output_tensors[0].tensor->GetBufferRaw();
    auto & input_shape  = input_tensors[0].tensor->tensor_info.shape;
    auto & output_shape = output_tensors[0].tensor->tensor_info.shape;
    auto   total        = output_numel >= 0 ? output_numel : ComputeElementCount(output_shape);

    auto ith = context->tid;
    auto nth = context->tnum;

    std::array<int64_t, 1> parallel_loop_range{ total };

    const int64_t effective_nth = (total < 128) ? 1 : nth;
    if (ith >= effective_nth) {
        return;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, effective_nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);
            kernel_function(input_ptr, output_ptr, input_shape, output_shape, pads, start, end, value, mode);
        },
        nullptr);
}

void SpinePadImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    (void) subgraph_executor;
    auto * pad_operator = static_cast<SpinePadOperator *>(operator_impl);
    pads                = pad_operator->Pads();
    value               = pad_operator->Value();
    mode                = pad_operator->Mode();
    auto input_type     = operator_impl->GetInputTensor(0).tensor->tensor_info.dtype;

    switch (core::DTypeKey(input_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            kernel_function = &RunPadKernel<float>;
            break;
        case core::DTypeKey(core::dtype::kFloat16):
            kernel_function = &RunPadKernel<_spe_fp16_>;
            break;
        case core::DTypeKey(core::dtype::kInt32):
            kernel_function = &RunPadKernel<int32_t>;
            break;
        case core::DTypeKey(core::dtype::kInt8):
            kernel_function = &RunPadKernel<int8_t>;
            break;
        case core::DTypeKey(core::dtype::kUInt8):
            kernel_function = &RunPadKernel<uint8_t>;
            break;
        default:
            kernel_function = nullptr;
            break;
    }

    SPINE_EXPECT(kernel_function, "can not find kernel function for cast, in: {}",
                 ::spacemit::core::DTypeName(input_type));
}

void SpinePadImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    (void) subgraph_executor;
    auto & input_shape  = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & output_shape = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    SPINE_EXPECT(output_shape.size() == input_shape.size(),
                 "Pad output rank mismatch. node={}, input_rank={}, output_rank={}", operator_impl->GetNode()->Name(),
                 input_shape.size(), output_shape.size());

    output_numel = ComputeElementCount(output_shape);
}

bool SpinePadImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    (void) subgraph_executor;
    auto *       pad_operator = static_cast<SpinePadOperator *>(operator_impl);
    auto *       input_tensor = operator_impl->GetInputTensor(0).tensor;
    const auto & input_shape  = input_tensor->tensor_info.shape;
    const auto & op_pads      = pad_operator->Pads();
    auto         pad_mode     = pad_operator->Mode();

    if (op_pads.size() != input_shape.size() * 2) {
        return false;
    }

    if (pad_mode == SpinePadMode::Reflect) {
        for (size_t axis = 0; axis < input_shape.size(); ++axis) {
            const auto input_dim = input_shape[axis];
            const auto pad_begin = std::max<int64_t>(op_pads[axis], 0);
            const auto pad_end   = std::max<int64_t>(op_pads[axis + input_shape.size()], 0);

            if ((pad_begin > 0 || pad_end > 0) && input_dim <= 1) {
                return false;
            }

            if (pad_begin >= input_dim || pad_end >= input_dim) {
                return false;
            }
        }
    }

    if (pad_mode == SpinePadMode::Edge) {
        for (auto dim : input_shape) {
            if (dim <= 0) {
                return false;
            }
        }
    }

    switch (core::DTypeKey(input_tensor->tensor_info.dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
            break;
        default:
            return false;
    }

    return true;
}

}  // namespace spacemit::operators
