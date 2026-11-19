// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/impl/spine_compute_reduce_pool_impl.h"

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_pool.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

void SpineReducePoolDispatch::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       SpineOperator *                   operator_impl_raw) {
    SpineCommonPoolDispatch::Dispatch(subgraph_executor, operator_impl_raw);

    auto * pool_operator     = static_cast<SpinePoolOperatorBase *>(operator_impl_raw);
    auto & output_tensor_pkg = operator_impl_raw->GetOutputTensor(0);

    auto output_type = output_tensor_pkg.tensor->tensor_info.dtype;

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (pool_operator->PoolAlgorithm() == SpinePoolAlgorithm::SpinePoolMaxEnum) {
        switch (core::DTypeKey(output_type)) {
            case core::DTypeKey(core::dtype::kInt8):
                kernel_function = mlir::speir::spekernel::get_spe_reduce_max_cn_function(
                    core_info_u64, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_NONE);
                break;
            case core::DTypeKey(core::dtype::kFloat16):
                kernel_function = mlir::speir::spekernel::get_spe_reduce_max_cn_function(
                    core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_NONE);
                break;
            case core::DTypeKey(core::dtype::kFloat32):
                kernel_function = mlir::speir::spekernel::get_spe_reduce_max_cn_function(
                    core_info_u64, typeid(float), typeid(float), EPILOGUE_TYPE_NONE);
                break;
            default:
                break;
        }
    } else if (pool_operator->PoolAlgorithm() == SpinePoolAlgorithm::SpinePoolAvgEnum) {
        if (pool_operator->IsStaticQuantized()) {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kInt8):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_avg_cn_quantize_single_function(
                        core_info_u64, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        } else {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kFloat16):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_avg_cn_function(
                        core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                case core::DTypeKey(core::dtype::kFloat32):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_avg_cn_function(
                        core_info_u64, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        }
    } else if (pool_operator->PoolAlgorithm() == SpinePoolAlgorithm::SpinePoolSumEnum) {
        if (pool_operator->IsStaticQuantized()) {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kInt8):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_sum_cn_quantize_single_function(
                        core_info_u64, typeid(int8_t), typeid(int8_t), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        } else {
            switch (core::DTypeKey(output_type)) {
                case core::DTypeKey(core::dtype::kFloat16):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_sum_cn_function(
                        core_info_u64, typeid(_spe_fp16_), typeid(_spe_fp16_), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                case core::DTypeKey(core::dtype::kFloat32):
                    kernel_function = mlir::speir::spekernel::get_spe_reduce_sum_cn_function(
                        core_info_u64, typeid(float), typeid(float), EPILOGUE_TYPE_MINMAXCLIP);
                    break;
                default:
                    break;
            }
        }
    }

    SPINE_EXPECT(kernel_function != nullptr, "reduce pool operator {0} with dtype {1} not implemented.",
                 pool_operator->GetNode()->OpType(), ::spacemit::core::DTypeName(output_type))
}

void SpineReducePoolDispatch::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineOperator *                   operator_impl_raw) {
    auto * pool_operator    = static_cast<SpinePoolOperatorBase *>(operator_impl_raw);
    auto & input_tensor_pkg = operator_impl_raw->GetInputTensor(0);
    auto * epilogue_params  = reinterpret_cast<mlir::speir::spekernel::spe_epilogue_params_t<float> *>(
        operator_impl_raw->GetKernelEpilogue());
    auto & input_shape = pool_operator->GetFakeInputShape();

    fake_input_shape_  = pool_operator->GetFakeInputShape();
    fake_output_shape_ = pool_operator->GetFakeOutputShape();

    if (pool_operator->IsStaticQuantized()) {
        int64_t channels = 1;
        for (size_t i = 1; i < input_shape.size() - 1; ++i) {
            channels *= input_shape[i];
        }

        if (epilogue_params && epilogue_params->parameters.MMT4D.cols_sum) {
            epilogue_params->parameters.MMT4D.cols_sum[0] = -channels * input_tensor_pkg.zero_point_value;
        }
    }
}

void SpineReducePoolDispatch::operator()(SpineComputeContext *       context,
                                         SpineOperatorPackedTensor * input_tensors,
                                         int64_t                     input_tensor_size,
                                         SpineOperatorPackedTensor * output_tensors,
                                         int64_t                     output_tensor_size,
                                         void *                      prologue,
                                         void *                      epilogue) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_raw  = input_tensors[0].tensor->GetBufferRaw();
    auto * output_raw = output_tensors[0].tensor->GetBufferRaw();

    std::array<int64_t, 2> parallel_loop_range;

    parallel_loop_range[0] = fake_output_shape_.size() == 1 ? 1 : fake_output_shape_[0];
    parallel_loop_range[1] = fake_output_shape_[fake_output_shape_.size() - 1];

    // format dims are B, C, N
    int64_t rows            = fake_input_shape_[fake_input_shape_.size() - 1];
    int64_t input_b_stride  = a_byte_size;
    int64_t output_b_stride = c_byte_size * rows;
    int64_t input_c_stride  = a_byte_size * rows;
    int64_t output_c_stride = c_byte_size * rows;
    int64_t channels        = 1;

    for (int64_t i = 1; i < fake_input_shape_.size(); i++) {
        input_b_stride *= fake_input_shape_[i];
    }

    for (int64_t i = 1; i < fake_input_shape_.size() - 1; i++) {
        channels *= fake_input_shape_[i];
    }

    schedule::ParallelScheduleForRange<2>(
        ith, nth, parallel_loop_range,
        [&](std::array<std::tuple<int64_t, int64_t>, 2> & range_index_cur, void *) {
            auto b_start = std::get<0>(range_index_cur[0]);
            auto b_end   = std::get<1>(range_index_cur[0]);
            auto n_start = std::get<0>(range_index_cur[1]);
            auto n_end   = std::get<1>(range_index_cur[1]);

            int8_t * input  = reinterpret_cast<int8_t *>(input_raw) + n_start * a_byte_size;
            int8_t * output = reinterpret_cast<int8_t *>(output_raw) + n_start * c_byte_size;

            // cn ABI shared by all reduce kernels (max/avg/sum, float and s8-quantized):
            // (c=reduce=channels, n=#outputs), contiguous output stride in out_stride[0].
            for (int64_t b = b_start; b < b_end; b++) {
                kernel_function(input, b * input_b_stride, { input_c_stride, a_byte_size }, output, b * output_b_stride,
                                { c_byte_size, output_c_stride }, channels, n_end - n_start, n_start, epilogue);
            }
        },
        epilogue);
}

}  // namespace spacemit::operators
