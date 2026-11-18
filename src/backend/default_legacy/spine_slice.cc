// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
// This file will not be included in the final build
#include "utils/utils.h"

#include "backend/default_legacy/spine_slice.h"

#include "backend/default_legacy/impl/spine_compute_slice_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorData;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

namespace {

static std::vector<int64_t> ReadIntTensorToI64(OnnxTensorData * t) {
    if (!t) {
        return {};
    }
    const auto &         shape = t->tensor_info.shape;
    const int64_t        n     = ::spacemit::core::ShapeSize(shape);
    std::vector<int64_t> v(n);

    const auto dt = t->tensor_info.data_type;
    if (dt == SpineDType::kInt64) {
        const auto * p = reinterpret_cast<const int64_t *>(t->GetBufferRaw());
        for (int64_t i = 0; i < n; ++i) {
            v[i] = p[i];
        }
        return v;
    }
    if (dt == SpineDType::kInt32) {
        const auto * p = reinterpret_cast<const int32_t *>(t->GetBufferRaw());
        for (int64_t i = 0; i < n; ++i) {
            v[i] = static_cast<int64_t>(p[i]);
        }
        return v;
    }
    SPINE_THROW_EX("Slice: starts/ends/axes/steps must be s64 or s32");
}

static inline int64_t ComputeSliceLen(int64_t dim, int64_t start, int64_t end, int64_t step) {
    if (step == 0) {
        return 0;
    }

    if (step > 0) {
        if (end <= start) {
            return 0;
        }
        return ::spacemit::utils::ceil_divide<int64_t>(end - start, step);
    } else {
        if (end >= start) {
            return 0;
        }
        const int64_t s = -step;
        return ::spacemit::utils::ceil_divide<int64_t>(start - end, -step);
    }
}

static inline void NormalizeSliceAxis(int64_t dim, int64_t & start, int64_t & end, int64_t step) {
    if (dim < 0) {
        dim = 0;
    }
    if (step == 0) {
        return;
    }

    if (step > 0) {
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }

        start = std::min<int64_t>(std::max<int64_t>(start, 0), dim);
        end   = std::min<int64_t>(std::max<int64_t>(end, 0), dim);
    } else {
        if (start < 0) {
            start += dim;
        }
        if (end < 0) {
            end += dim;
        }

        if (start >= dim) {
            start = dim - 1;
        }
        if (start < -1) {
            start = -1;
        }

        if (end >= dim) {
            end = dim - 1;
        }
        if (end < -1) {
            end = -1;
        }
    }
}

}  // namespace

void SpineSliceOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const int64_t input_count = GetNode()->InputCount();
    if (input_count < 3 || input_count > 5) {
        SPINE_THROW_EX("Slice: input count must be 3..5");
    }

    input_tensors_.resize(input_count);
    output_tensors_.resize(1);

    for (int64_t i = 0; i < input_count; ++i) {
        input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(i));
    }

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineSliceOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    const int64_t input_count = GetNode()->InputCount();

    auto * data_mem   = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * starts_mem = subgraph_executor.GetMemory(GetNode()->Input(1));
    auto * ends_mem   = subgraph_executor.GetMemory(GetNode()->Input(2));

    OnnxTensorData * axes_mem  = nullptr;
    OnnxTensorData * steps_mem = nullptr;
    if (input_count >= 4) {
        axes_mem = subgraph_executor.GetMemory(GetNode()->Input(3));
    }
    if (input_count >= 5) {
        steps_mem = subgraph_executor.GetMemory(GetNode()->Input(4));
    }

    const auto    data_type  = data_mem->tensor_info.data_type;
    const auto &  data_shape = data_mem->tensor_info.shape;
    const int64_t rank       = static_cast<int64_t>(data_shape.size());

    std::vector<int64_t> starts = ReadIntTensorToI64(starts_mem);
    std::vector<int64_t> ends   = ReadIntTensorToI64(ends_mem);
    std::vector<int64_t> axes   = axes_mem ? ReadIntTensorToI64(axes_mem) : std::vector<int64_t>{};
    std::vector<int64_t> steps  = steps_mem ? ReadIntTensorToI64(steps_mem) : std::vector<int64_t>{};

    if (!slice_params_cached_) {
        cached_starts_       = starts;
        cached_ends_         = ends;
        cached_axes_         = axes;
        cached_steps_        = steps;
        slice_params_cached_ = true;
    } else {
        if (starts != cached_starts_) {
            SPINE_THROW_EX("Slice: starts cannot change across ReCompile, {0} .vs {1}", fmt::join(starts, ","),
                           fmt::join(cached_starts_, ","));
        }
        if (ends != cached_ends_) {
            SPINE_THROW_EX("Slice: ends cannot change across ReCompile, {0} .vs {1}", fmt::join(ends, ","),
                           fmt::join(cached_ends_, ","));
        }
        if (axes != cached_axes_) {
            SPINE_THROW_EX("Slice: axes cannot change across ReCompile, {0} .vs {1}", fmt::join(axes, ","),
                           fmt::join(cached_axes_, ","));
        }
        if (steps != cached_steps_) {
            SPINE_THROW_EX("Slice: steps cannot change across ReCompile, {0} .vs {1}", fmt::join(steps, ","),
                           fmt::join(cached_steps_, ","));
        }
    }

    if (starts.size() != ends.size()) {
        SPINE_THROW_EX("Slice: starts and ends must have same length");
    }
    const size_t k = starts.size();
    if (!axes.empty() && axes.size() != k) {
        SPINE_THROW_EX("Slice: axes length mismatch");
    }
    if (!steps.empty() && steps.size() != k) {
        SPINE_THROW_EX("Slice: steps length mismatch");
    }

    starts_full_.assign(rank, 0);
    steps_full_.assign(rank, 1);
    output_dims_ = data_shape;

    for (size_t i = 0; i < k; ++i) {
        int64_t axis = axes.empty() ? static_cast<int64_t>(i) : axes[i];
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            SPINE_THROW_EX("Slice: invalid axis");
        }

        const int64_t dim  = data_shape[axis];
        int64_t       step = steps.empty() ? 1 : steps[i];
        if (step == 0) {
            SPINE_THROW_EX("Slice: step must not be 0");
        }

        int64_t start = starts[i];
        int64_t end   = ends[i];
        NormalizeSliceAxis(dim, start, end, step);

        const int64_t out_len = ComputeSliceLen(dim, start, end, step);
        starts_full_[axis]    = start;
        steps_full_[axis]     = step;
        output_dims_[axis]    = static_cast<int64_t>(out_len);
    }

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(data_type, output_dims_), nullptr);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
}

void SpineSliceOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineSliceImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
    }
}

ADD_SPINE_OPERATOR_IMPL(Slice, SpineSliceOperator)

}  // namespace spacemit::operators
