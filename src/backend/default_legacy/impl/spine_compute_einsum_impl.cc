// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_einsum_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_einsum.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {

template <typename T>
void OuterProduct(const T * lhs, const T * rhs, T * out, int64_t i0, int64_t i1, int64_t rhs_len) {
    for (int64_t i = i0; i < i1; ++i) {
        const T av  = lhs[i];
        T *     row = out + i * rhs_len;
        for (int64_t j = 0; j < rhs_len; ++j) {
            row[j] = static_cast<T>(static_cast<float>(av) * static_cast<float>(rhs[j]));
        }
    }
}

}  // namespace

void SpineEinsumImpl::Dispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {}

void SpineEinsumImpl::ReDispatch(SpineDefaultLegacyGraphExecutor &, SpineOperator * operator_impl) {
    auto * out = operator_impl->GetOutputTensor(0).tensor;
    SPINE_EXPECT(out->tensor_info.shape.size() == 2, "Einsum outer product output must be rank-2");

    lhs_len = out->tensor_info.shape[0];
    rhs_len = out->tensor_info.shape[1];

    const auto dt = out->tensor_info.data_type;
    if (dt == SpineDType::kFloat32) {
        kernel_function = [this](void * a, void * b, void * o, int64_t i0, int64_t i1) {
            OuterProduct(reinterpret_cast<const float *>(a), reinterpret_cast<const float *>(b),
                         reinterpret_cast<float *>(o), i0, i1, rhs_len);
        };
    } else if (dt == SpineDType::kFloat16) {
        kernel_function = [this](void * a, void * b, void * o, int64_t i0, int64_t i1) {
            OuterProduct(reinterpret_cast<const _spe_fp16_ *>(a), reinterpret_cast<const _spe_fp16_ *>(b),
                         reinterpret_cast<_spe_fp16_ *>(o), i0, i1, rhs_len);
        };
    } else {
        SPINE_THROW_EX("Einsum outer product does not support dtype {0}", ::spacemit::core::SpineDTypeToString(dt));
    }
}

bool SpineEinsumImpl::Support(SpineDefaultLegacyGraphExecutor &, SpineOperator *) {
    return true;
}

void SpineEinsumImpl::operator()(SpineComputeContext *       context,
                                 SpineOperatorPackedTensor * input_tensors,
                                 int64_t                     input_tensor_size,
                                 SpineOperatorPackedTensor * output_tensors,
                                 int64_t                     output_tensor_size,
                                 void *                      prologue_args,
                                 void *                      epilogue_args) {
    void * lhs = input_tensors[0].tensor->GetBufferRaw();
    void * rhs = input_tensors[1].tensor->GetBufferRaw();
    void * out = output_tensors[0].tensor->GetBufferRaw();

    const int64_t total = lhs_len;
    if (total <= 0 || rhs_len <= 0) {
        return;
    }

    auto ith = context->tid;
    auto nth = context->tnum;
    nth      = (nth > total) ? total : nth;
    if (ith >= nth) {
        return;
    }

    schedule::ParallelScheduleForRange<1>(
        ith, nth, { total },
        [&](std::array<std::tuple<int64_t, int64_t>, 1> & range_index_curr, void *) {
            const int64_t start = std::get<0>(range_index_curr[0]);
            const int64_t end   = std::get<1>(range_index_curr[0]);
            kernel_function(lhs, rhs, out, start, end);
        },
        nullptr);
}

}  // namespace spacemit::operators
