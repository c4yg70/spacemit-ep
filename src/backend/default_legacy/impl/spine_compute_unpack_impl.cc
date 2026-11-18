// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_unpack_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

void SpineUnpackImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & input_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    mb                     = input_tensor_pkg.tensor->packed_tensor_info.shape[2];
    nb                     = input_tensor_pkg.tensor->packed_tensor_info.shape[3];
    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(input_tensor_pkg.tensor->tensor_info.data_type);

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

    unpack_function = mlir::speir::spekernel::get_spe_unpack_function(core_info_u64, input_output_byte_size,
                                                                      input_output_byte_size, mb, nb, false, false);

    SPINE_EXPECT(unpack_function != nullptr, "can not find unpack function");
}

void SpineUnpackImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto & input_tensor_pkg  = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    m = ::spacemit::core::ShapeSize(output_tensor_pkg.tensor->tensor_info.shape.begin(),
                                    output_tensor_pkg.tensor->tensor_info.shape.end() - 1);
    n = output_tensor_pkg.tensor->tensor_info.shape.back();

    if (input_tensor_pkg.tensor == output_tensor_pkg.tensor) {
        mc = output_tensor_pkg.tensor->packed_tensor_info.shape[0];
        nc = output_tensor_pkg.tensor->packed_tensor_info.shape[1];
    } else {
        mc = ::spacemit::utils::ceil_divide(m, mb);
        nc = ::spacemit::utils::ceil_divide(n, nb);
    }

    input_stride[1] = mb * nb * input_output_byte_size;
    input_stride[0] = input_stride[1] * nc;

    output_stride[1] = input_output_byte_size;
    output_stride[0] = output_stride[1] * n;
}

bool SpineUnpackImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineUnpackImpl::operator()(SpineComputeContext *       context,
                                 SpineOperatorPackedTensor * input_tensors,
                                 int64_t                     input_tensor_size,
                                 SpineOperatorPackedTensor * output_tensors,
                                 int64_t                     output_tensor_size,
                                 void *                      prologue_args,
                                 void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto input_tensor  = input_tensors[0].tensor;
    auto output_tensor = output_tensors[0].tensor;

    auto * input_ptr =
        input_tensor == output_tensor ? input_tensor->GetPackedBuffer<int8_t>() : input_tensor->GetBuffer<int8_t>();
    auto * ouput_ptr = output_tensor->GetBuffer<int8_t>();

    std::array<int64_t, 4> input_size  = { 1, nc, mb, nb };
    std::array<int64_t, 2> output_size = { mb, n };

    auto mc_per_thread = ::spacemit::utils::ceil_divide(mc, nth);

    for (int64_t mci = ith * mc_per_thread; mci < mc; mci += mc_per_thread * nth) {
        output_size[0] = std::min(mc_per_thread * mb, m - mci * mb);
        input_size[0]  = std::min(mc_per_thread, mc - mci);

        auto input_ptr_offset  = mci * input_stride[0];
        auto output_ptr_offset = mci * mb * output_stride[0];
        unpack_function(input_ptr, input_ptr_offset, input_stride, ouput_ptr, output_ptr_offset, output_stride,
                        input_size, output_size);
    }
}
}  // namespace spacemit::operators
