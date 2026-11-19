// Copyright (c) 2023 SpacemiT. All rights reserved.
// Licensed under the MIT License
#include "backend/default_legacy/impl/spine_compute_unary_impl.h"

#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_unary.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

namespace {
template <mlir::speir::spekernel::spe_unary_op unary_function_cls>
mlir::speir::spekernel::spe_unary_function_def GetUnaryFuncImpl(uint64_t      arch_id,
                                                                std::string & unary_op_type,
                                                                DLDataType    output_type) {
    switch (core::DTypeKey(output_type)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return mlir::speir::spekernel::get_spe_unary_function(arch_id, typeid(float), typeid(float),
                                                                  unary_function_cls);

        case core::DTypeKey(core::dtype::kFloat16):
            return mlir::speir::spekernel::get_spe_unary_function(arch_id, typeid(_spe_fp16_), typeid(_spe_fp16_),
                                                                  unary_function_cls);
        default:
            throw std::invalid_argument("unsupport output data type " + ::spacemit::core::DTypeName(output_type) +
                                        " for " + unary_op_type);
    }
}

template <mlir::speir::spekernel::spe_unary_op unary_function_cls>
mlir::speir::spekernel::spe_unary_quantize_function_def GetQuantizeUnaryFuncImpl(uint64_t      arch_id,
                                                                                 std::string & unary_op_type,
                                                                                 DLDataType    output_type) {
    switch (core::DTypeKey(output_type)) {
        case core::DTypeKey(core::dtype::kUInt8):
            return mlir::speir::spekernel::get_spe_unary_quantize_function(arch_id, typeid(uint8_t), typeid(uint8_t),
                                                                           unary_function_cls);
        case core::DTypeKey(core::dtype::kInt8):
            return mlir::speir::spekernel::get_spe_unary_quantize_function(arch_id, typeid(int8_t), typeid(int8_t),
                                                                           unary_function_cls);
        default:
            throw std::invalid_argument("unsupport output data type " + ::spacemit::core::DTypeName(output_type) +
                                        " for " + unary_op_type);
    }
}
}  // namespace

template <bool is_quantized>
void SpineUnaryImpl<is_quantized>::operator()(SpineComputeContext *       context,
                                              SpineOperatorPackedTensor * input_tensors,
                                              int64_t                     input_tensor_size,
                                              SpineOperatorPackedTensor * output_tensors,
                                              int64_t                     output_tensor_size,
                                              void *                      prologue_args,
                                              void *                      epilogue_args) {
    auto ith = context->tid;
    auto nth = context->tnum;

    auto * input_ptr  = input_tensors[0].tensor->GetBufferRaw();
    auto * output_ptr = output_tensors[0].tensor->GetBufferRaw();

    auto numel = output_tensors[0].tensor->tensor_info.ElementCount();

    if (output_tensors[0].tensor->IsPackedLayout()) {
        input_ptr  = input_tensors[0].tensor->GetPackedBufferRaw();
        output_ptr = output_tensors[0].tensor->GetPackedBufferRaw();
        numel      = output_tensors[0].tensor->packed_tensor_info.ElementCount();
    }

    auto numel_per_thread = ::spacemit::utils::ceil_divide(numel, nth);
    for (int64_t i = ith * numel_per_thread; i < numel; i += nth * numel_per_thread) {
        auto cur_numel = std::min(numel_per_thread, numel - i);
        if constexpr (is_quantized) {
            quantize_kernel_function(input_ptr, i * input_output_byte_size, input_output_byte_size, output_ptr,
                                     i * input_output_byte_size, input_output_byte_size, cur_numel, &(unary_config),
                                     input_tensors[0].scale_value, input_tensors[0].zero_point_value,
                                     output_tensors[0].scale_value, output_tensors[0].zero_point_value);
        } else {
            kernel_function(input_ptr, i * input_output_byte_size, input_output_byte_size, output_ptr,
                            i * input_output_byte_size, input_output_byte_size, cur_numel, &(unary_config));
        }
    }
};

template <bool is_quantized>
void SpineUnaryImpl<is_quantized>::Dispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                            SpineOperator *                   operator_impl) {
    auto * unary_operator    = static_cast<SpineUnaryOperator *>(operator_impl);
    auto   unary_op_type     = operator_impl->GetNode()->OpType();
    auto & in_tensor_pkg     = operator_impl->GetInputTensor(0);
    auto & output_tensor_pkg = operator_impl->GetOutputTensor(0);

    auto output_type       = output_tensor_pkg.tensor->tensor_info.dtype;
    input_output_byte_size = ::spacemit::core::DTypeBytes(output_type);

    if constexpr (is_quantized) {
        input_scale       = in_tensor_pkg.scale_value;
        input_zero_point  = in_tensor_pkg.zero_point_value;
        output_scale      = output_tensor_pkg.scale_value;
        output_zero_point = output_tensor_pkg.zero_point_value;
    }

    const auto core_info_u64 = subgraph_executor.GetCoreInfoU64();
    if (unary_op_type == "Relu") {
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Relu>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function =
                GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Relu>(core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "LeakyRelu") {
        unary_config.parameters.LeakyRelu.alpha = unary_operator->Alpha();
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::LeakyRelu>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::LeakyRelu>(
                core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Tanh") {
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Tanh>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function =
                GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Tanh>(core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Sigmoid") {
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Sigmoid>(
                core_info_u64, unary_op_type, output_type);
            unary_config.precision_mode = 1;
        } else {
            kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Sigmoid>(
                core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Clip") {
        unary_config.parameters.Clip.minimum = unary_operator->Min();
        unary_config.parameters.Clip.maximum = unary_operator->Max();
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Clip>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function =
                GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Clip>(core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "HardSigmoid") {
        unary_config.parameters.HardSigmoid.alpha = unary_operator->Alpha();
        unary_config.parameters.HardSigmoid.beta  = unary_operator->Beta();

        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::HardSigmoid>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::HardSigmoid>(
                core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Swish") {
        unary_config.parameters.Swish.alpha = unary_operator->Alpha();

        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Swish>(
                core_info_u64, unary_op_type, output_type);
            unary_config.precision_mode = 1;
        } else {
            kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Swish>(core_info_u64,
                                                                                            unary_op_type, output_type);
        }
    } else if (unary_op_type == "HardSwish") {
        unary_config.parameters.HardSigmoid.alpha = unary_operator->Alpha();
        unary_config.parameters.HardSigmoid.beta  = unary_operator->Beta();
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::HardSwish>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::HardSwish>(
                core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Elu") {
        unary_config.parameters.Elu.alpha = unary_operator->Alpha();
        if constexpr (is_quantized) {
            quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Elu>(
                core_info_u64, unary_op_type, output_type);
        } else {
            kernel_function =
                GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Elu>(core_info_u64, unary_op_type, output_type);
        }
    } else if (unary_op_type == "Selu") {
        unary_config.parameters.Selu.alpha = unary_operator->Alpha();
        unary_config.parameters.Selu.gamma = unary_operator->Beta();
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Selu>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Gelu") {
        if (unary_operator->Approximate() == "tanh") {
            if constexpr (is_quantized) {
                quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::GeluTanh>(
                    core_info_u64, unary_op_type, output_type);
                unary_config.precision_mode = 1;
            } else {
                kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::GeluTanh>(
                    core_info_u64, unary_op_type, output_type);
            }
        } else {
            if constexpr (is_quantized) {
                quantize_kernel_function = GetQuantizeUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::GeluErf>(
                    core_info_u64, unary_op_type, output_type);
                unary_config.precision_mode = 1;
            } else {
                unary_config.precision_mode = 1;
                kernel_function             = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::GeluErf>(
                    core_info_u64, unary_op_type, output_type);
            }
        }
    } else if (unary_op_type == "Celu") {
        unary_config.parameters.Celu.alpha = unary_operator->Alpha();
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Celu>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Sqrt") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Sqrt>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "RSqrt") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::RSqrt>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Erf") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Erf>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Abs") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Abs>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Neg") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Neg>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Log") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Log>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Reciprocal") {
        kernel_function = GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Reciprocal>(
            core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Softplus") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Softplus>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Softsign") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Softsign>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Sin") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Sin>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Cos") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Cos>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Tan") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Tan>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Sinh") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Sinh>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Cosh") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Cosh>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Tanh") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Tanh>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Floor") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Floor>(core_info_u64, unary_op_type, output_type);
    } else if (unary_op_type == "Ceil") {
        kernel_function =
            GetUnaryFuncImpl<mlir::speir::spekernel::spe_unary_op::Ceil>(core_info_u64, unary_op_type, output_type);
    }

    if (!is_quantized && kernel_function == nullptr) {
        SPINE_THROW_EX("unary operator {0} with dtype {1} not implemented.", unary_op_type,
                       ::spacemit::core::DTypeName(output_type));
    }

    if (is_quantized && quantize_kernel_function == nullptr) {
        SPINE_THROW_EX("quantized unary operator {0} with dtype {1} not implemented.", unary_op_type,
                       ::spacemit::core::DTypeName(output_type));
    }
}

template <bool is_quantized>
void SpineUnaryImpl<is_quantized>::ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                   SpineOperator *                   operator_impl_raw) {
    auto & input_tensor_pkg   = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg  = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape       = output_tensor_pkg.tensor->tensor_info.shape;
    auto   rank               = output_shape.size();
    auto   output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + rank - 1);

    auto packed_output_tensor_info =
        OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.dtype,
                       { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                         ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                         PACKED_LAYOUT_M, PACKED_LAYOUT_N });

    if (input_tensor_pkg.tensor->IsPackedLayout()) {
        input_tensor_pkg.use_packed_layout = true;
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
    }
}

template <bool is_quantized>
void SpineUnaryImpl<is_quantized>::ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                       SpineOperator *                   operator_impl_raw) {
    auto & input_tensor_pkg   = operator_impl_raw->GetInputTensor(0);
    auto & output_tensor_pkg  = operator_impl_raw->GetOutputTensor(0);
    auto & output_shape       = output_tensor_pkg.tensor->tensor_info.shape;
    auto   rank               = output_shape.size();
    auto   output_reduce_size = ::spacemit::core::ShapeSize(output_shape.begin(), output_shape.begin() + rank - 1);

    auto packed_output_tensor_info =
        OnnxTensorInfo(output_tensor_pkg.tensor->tensor_info.dtype,
                       { ::spacemit::utils::ceil_divide(output_reduce_size, PACKED_LAYOUT_M),
                         ::spacemit::utils::ceil_divide(output_shape[output_shape.size() - 1], PACKED_LAYOUT_N),
                         PACKED_LAYOUT_M, PACKED_LAYOUT_N });

    if (output_tensor_pkg.tensor->IsPackedLayout()) {
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
    } else if (input_tensor_pkg.tensor->IsPackedLayout()) {
        output_tensor_pkg.tensor->SetPackedLayout(packed_output_tensor_info);
        operator_impl_raw->AppendPostUnpackOperator(subgraph_executor);
    }
}

template class SpineUnaryImpl<false>;
template class SpineUnaryImpl<true>;

}  // namespace spacemit::operators
