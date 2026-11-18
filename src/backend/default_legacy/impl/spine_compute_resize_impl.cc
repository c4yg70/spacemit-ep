// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_resize_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_resize.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

namespace {}  // namespace

void SpineResizeImpl::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * resize_operator   = static_cast<SpineResizeOperator *>(operator_impl);
    auto & in_tensor_pkg     = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    auto * output_memory = output_tensor_pkg.tensor;
    auto   output_type   = output_memory->tensor_info.data_type;
    auto & output_dims   = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    input_output_byte_size = ::spacemit::core::SpineDTypeToBytes(output_type);

    image_rank = output_dims.size() - 2;

    auto resize_mode     = resize_operator->GetMode();
    auto coordinate_mode = resize_operator->GetCoordinateTransformationMode();

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();

    auto kernel_coordinate_mode = mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC;
    switch (coordinate_mode) {
        case ResizeCoordinateTransformationMode::HALF_PIXEL:
            kernel_coordinate_mode = mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_HALF_PIXEL;
            break;
        case ResizeCoordinateTransformationMode::ASYMMETRIC:
            kernel_coordinate_mode = mlir::speir::spekernel::spe_resize_op_coordinate_mode::COORDINATE_MODE_ASYMMETRIC;
            break;
        default:
            SPINE_THROW_EX("coordinate_mode {0} not support.", (int) coordinate_mode);
    }

    if (resize_mode == ResizeMode::NN) {
        if (output_type == SpineDType::kFloat32) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_nearest_nc_function(
                core_info_u64, typeid(float), kernel_coordinate_mode, image_rank);
        } else if (output_type == SpineDType::kInt8) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_nearest_nc_function(
                core_info_u64, typeid(int8_t), kernel_coordinate_mode, image_rank);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_nearest_nc_function(
                core_info_u64, typeid(_spe_fp16_), kernel_coordinate_mode, image_rank);
        }
    } else if (resize_mode == ResizeMode::LINEAR) {
        if (output_type == SpineDType::kFloat32) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_linear_nc_function(
                core_info_u64, typeid(float), kernel_coordinate_mode, image_rank);
        } else if (output_type == SpineDType::kFloat16) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_linear_nc_function(
                core_info_u64, typeid(_spe_fp16_), kernel_coordinate_mode, image_rank);
        } else if (output_type == SpineDType::kInt8) {
            kernel_function = mlir::speir::spekernel::get_spe_resize_linear_nc_function(
                core_info_u64, typeid(int8_t), kernel_coordinate_mode, image_rank);
        }
    }

    SPINE_EXPECT(kernel_function, "can not find kernel function for resize");
}

void SpineResizeImpl::ReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    auto * resize_operator = static_cast<SpineResizeOperator *>(operator_impl);
    auto & input_dims      = operator_impl->GetInputTensor(0).tensor->tensor_info.shape;
    auto & output_dims     = operator_impl->GetOutputTensor(0).tensor->tensor_info.shape;

    std::copy(input_dims.begin() + 1, input_dims.begin() + 1 + image_rank, input_image_shape.begin());
    std::copy(output_dims.begin() + 1, output_dims.begin() + 1 + image_rank, output_image_shape.begin());

    for (size_t i = 0; i < image_rank; ++i) {
        scale_image[i] = (float) output_image_shape[i] / (float) input_image_shape[i];
    }
}

bool SpineResizeImpl::Support(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineOperator * operator_impl) {
    return true;
}

void SpineResizeImpl::operator()(SpineComputeContext *       context,
                                 SpineOperatorPackedTensor * input_tensors,
                                 int64_t                     input_tensor_size,
                                 SpineOperatorPackedTensor * output_tensors,
                                 int64_t                     output_tensor_size,
                                 void *                      prologue_args,
                                 void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto & input_tensor_pkg  = input_tensors[0];
    auto & output_tensor_pkg = output_tensors[0];

    auto & output_shape = output_tensor_pkg.tensor->tensor_info.shape;
    auto & input_shape  = input_tensor_pkg.tensor->tensor_info.shape;

    auto * input_ptr  = input_tensor_pkg.tensor->GetBufferRaw();
    auto * output_ptr = output_tensor_pkg.tensor->GetBufferRaw();

    int64_t scale_head = std::ceil(scale_image[0]);

    auto batch_size = output_shape[0];
    auto channels   = output_shape[output_shape.size() - 1];

    auto numel            = batch_size * output_image_shape[0];
    auto image_stride     = channels * input_output_byte_size;
    auto input_image_size = std::accumulate(input_image_shape.begin(), input_image_shape.begin() + image_rank, 1,
                                            std::multiplies<int64_t>());
    auto output_kernel_image_size =
        image_rank > 1 ? std::accumulate(output_image_shape.begin() + 1, output_image_shape.begin() + image_rank, 1,
                                         std::multiplies<int64_t>()) :
                         1;
    auto output_image_size = std::accumulate(output_image_shape.begin(), output_image_shape.begin() + image_rank, 1,
                                             std::multiplies<int64_t>());

    for (int64_t i = ith * scale_head; i < numel; i += nth * scale_head) {
        auto batch_start   = i / output_image_shape[0];
        auto image_start   = i % output_image_shape[0];
        auto output_offset = image_rank > 1 ? i * output_kernel_image_size * image_stride :
                                              batch_start * output_image_size * image_stride;
        auto input_offset  = batch_start * input_image_size * image_stride;

        kernel_function(input_ptr, input_offset, image_stride, output_ptr, output_offset, image_stride, window_index,
                        channels, input_image_shape.data(), output_image_shape.data(),
                        image_start * output_kernel_image_size, scale_head * output_kernel_image_size);
    }
}
}  // namespace spacemit::operators
