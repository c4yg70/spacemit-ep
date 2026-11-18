// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_operator.h"
#include "utils/node_helper.h"

#include "backend/default_legacy/spine_cast.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_qlinear.h"
#include "backend/default_legacy/spine_unpack.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::operators::OnnxTensorData;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

SpineDims SpineOperator::GetKernelShape(SpineNode * node) {
    auto      attr = node->Attributes().find("kernel_shape");
    SpineDims kernel_shape;
    if (attr != node->Attributes().end()) {
        kernel_shape.reserve(attr->second.ints_size());
        for (int i = 0; i < attr->second.ints_size(); ++i) {
            kernel_shape.push_back(attr->second.ints(i));
        }
        return kernel_shape;
    }
    if (node->InputCount() > 1) {
        // Infer the Kernel shape from the input weights
        auto weight_dims = node->Input(1).Dim();
        if (weight_dims.size() < 2) {
            throw std::invalid_argument("Kernel shape not found");
        }
        kernel_shape = SpineDims(weight_dims.begin() + 2, weight_dims.end());
        return kernel_shape;
    } else {
        throw std::invalid_argument("Kernel shape not found");
    }
}

SpineDims SpineOperator::GetAttributes(SpineNode *              node,
                                       const std::string &      attr_name,
                                       std::optional<SpineDims> default_value) {
    auto      attr = node->Attributes().find(attr_name);
    SpineDims attr_ints;
    if (attr != node->Attributes().end()) {
        attr_ints.reserve(attr->second.ints_size());
        for (int i = 0; i < attr->second.ints_size(); ++i) {
            attr_ints.push_back(attr->second.ints(i));
        }
    } else if (default_value.has_value()) {
        return default_value.value();
    } else {
        throw std::invalid_argument("Attribute " + attr_name + " not found");
    }
    return attr_ints;
}

int64_t SpineOperator::GetAttributes(SpineNode *            node,
                                     const std::string &    attr_name,
                                     std::optional<int64_t> default_value) {
    auto attr = node->Attributes().find(attr_name);
    if (attr != node->Attributes().end()) {
        return attr->second.i();
    } else if (default_value.has_value()) {
        return default_value.value();
    } else {
        throw std::invalid_argument("Attribute " + attr_name + " not found");
    }
}

float SpineOperator::GetAttributes(SpineNode *          node,
                                   const std::string &  attr_name,
                                   std::optional<float> default_value) {
    auto attr = node->Attributes().find(attr_name);
    if (attr != node->Attributes().end()) {
        return attr->second.f();
    } else if (default_value.has_value()) {
        return default_value.value();
    } else {
        throw std::invalid_argument("Attribute " + attr_name + " not found");
    }
}

std::string SpineOperator::GetAttributes(SpineNode *                node,
                                         const std::string &        attr_name,
                                         std::optional<std::string> default_value) {
    auto attr = node->Attributes().find(attr_name);
    if (attr != node->Attributes().end()) {
        return attr->second.s();
    } else if (default_value.has_value()) {
        return default_value.value();
    } else {
        throw std::invalid_argument("Attribute " + attr_name + " not found");
    }
}

SpineDims SpineOperator::GetStrides(SpineNode * node, ConvPoolShape shape) {
    SpineDims default_strides(shape, 1);
    return GetAttributes(node, "strides", default_strides);
}

SpineDims SpineOperator::GetPads(SpineNode * node, ConvPoolShape shape) {
    SpineDims default_pads(shape * 2, 0);
    return GetAttributes(node, "pads", default_pads);
}

SpineDims SpineOperator::GetDilations(SpineNode * node, ConvPoolShape shape) {
    SpineDims default_dilations(shape, 1);
    return GetAttributes(node, "dilations", default_dilations);
}

SpineDims SpineOperator::GetAxes(SpineNode * node, SpineDims default_axes) {
    return GetAttributes(node, "axes", default_axes);
}

::spacemit::utils::AutoPadType SpineOperator::GetAutoPad(SpineNode * node) {
    std::string auto_pad;
    auto        attr = node->Attributes().find("auto_pad");
    if (attr != node->Attributes().end() &&
        attr->second.type() == ::ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_STRING) {
        auto_pad = attr->second.s();
    }
    return ((auto_pad != "") ? ::spacemit::utils::StringToAutoPadType(auto_pad) :
                               ::spacemit::utils::AutoPadType::NOTSET);
}

int64_t SpineOperator::GetGroup(SpineNode * node) {
    auto attr = node->Attributes().find("group");
    if (attr != node->Attributes().end()) {
        return attr->second.i();
    }
    return 1;
}

int64_t SpineOperator::GetAxis(SpineNode * node, int64_t default_axis) {
    auto attr = node->Attributes().find("axis");
    if (attr != node->Attributes().end()) {
        return attr->second.i();
    }
    return default_axis;
}

void SpineOperator::GetClipMinMax(SpineNode * node, std::optional<std::pair<float, float>> & clip_min_max) {
    auto activation_attr = node->Attributes().find("activation");
    if (activation_attr != node->Attributes().end() && activation_attr->second.s() == "Clip") {
        std::vector<float> activation_params;

        auto attr = node->Attributes().find("activation_params");
        if (attr != node->Attributes().end()) {
            auto & attr_param = attr->second;
            activation_params.reserve(static_cast<size_t>(attr_param.floats_size()));
            for (int j = 0; j < attr_param.floats_size(); j++) {
                activation_params.push_back(attr_param.floats(j));
            }
        }

        if (activation_params.size() == 2) {
            clip_min_max = { activation_params[0], activation_params[1] };
        }
    }
}

void SpineOperator::GetLeakyReluAlpha(SpineNode * node, std::optional<float> & leakyrelu_alpha) {
    auto activation_attr = node->Attributes().find("activation");
    if (activation_attr != node->Attributes().end() && activation_attr->second.s() == "LeakyRelu") {
        auto attr = node->Attributes().find("activation_params");
        if (attr != node->Attributes().end()) {
            auto & attr_param = attr->second;
            if (attr_param.floats_size() == 1) {
                leakyrelu_alpha = attr_param.floats(0);
            }
        }
    }
}

void SpineOperator::GetPreMinMax(SpineNode * node, std::optional<std::pair<float, float>> & pre_min_max) {
    std::vector<float> pre_minmax_params;

    auto attr = node->Attributes().find("pre_minmax_params");
    if (attr != node->Attributes().end()) {
        auto & attr_param = attr->second;
        pre_minmax_params.reserve(static_cast<size_t>(attr_param.floats_size()));
        for (int j = 0; j < attr_param.floats_size(); j++) {
            pre_minmax_params.push_back(attr_param.floats(j));
        }
    }

    if (pre_minmax_params.size() == 2) {
        pre_min_max = { pre_minmax_params[0], pre_minmax_params[1] };
    }
}

bool SpineOperator::CheckIsDeqLinear(SpineNodeArg & node_arg) {
    return node_arg.Exists() && node_arg.GetNode() != nullptr && node_arg.GetNode()->OpType() == "DequantizeLinear";
}

bool SpineOperator::CheckIsQLinear(SpineNodeArg & node_arg) {
    return node_arg.Exists() && node_arg.GetNode() != nullptr && node_arg.GetNode()->OpType() == "QuantizeLinear";
}

void SpineOperator::GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineNode *                       node,
                                         float &                           scale,
                                         int32_t &                         zero_point) {
    auto quantize_scale_memory = subgraph_executor.GetMemory(node->Input(1));
    if (quantize_scale_memory->GetBufferRaw() == nullptr) {
        throw std::invalid_argument("Quantize scale memory is null");
    }
    scale = quantize_scale_memory->GetBuffer<float>()[0];
    if (node->InputCount() == 3) {
        auto quantized_zero_point_memory = subgraph_executor.GetMemory(node->Input(2));
        if (quantized_zero_point_memory->GetBufferRaw() == nullptr) {
            throw std::invalid_argument("Quantize zero point memory is null");
        }
        if (quantized_zero_point_memory->tensor_info.data_type == SpineDType::kInt8) {
            zero_point = quantized_zero_point_memory->GetBuffer<int8_t>()[0];
        } else if (quantized_zero_point_memory->tensor_info.data_type == SpineDType::kUInt8) {
            zero_point = quantized_zero_point_memory->GetBuffer<uint8_t>()[0];
        } else if (quantized_zero_point_memory->tensor_info.data_type == SpineDType::kInt32) {
            zero_point = quantized_zero_point_memory->GetBuffer<int32_t>()[0];
        } else {
            throw std::invalid_argument("Unsupported zero point type");
        }
    }
}

void SpineOperator::GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                         SpineNode *                       node,
                                         SpineOperatorPackedTensor *       packed_tensor) {
    packed_tensor->scale = subgraph_executor.GetMemory(node->Input(1));
    if (node->InputCount() == 3) {
        packed_tensor->zero_point = subgraph_executor.GetMemory(node->Input(2));
    }
}

SpineOperator::SpineOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode & node) : node_(&node) {
    constexpr size_t           kDefaultNodeIndex = std::numeric_limits<size_t>::max();
    std::unordered_set<size_t> output_consumers_set;
    auto &                     output_tensors = node_->Outputs();
    for (auto o_var : output_tensors) {
        // Optional outputs the model omits are stored as null pointers.
        if (o_var == nullptr) {
            continue;
        }
        auto output_consumers = o_var->GetConsumers();
        for (auto & o_consumer : output_consumers) {
            auto * o_node = o_consumer.GetNode();
            if (o_node != nullptr) {
                size_t node_index = o_node->Index();
                if (output_consumers_set.count(node_index) == 0) {
                    output_consumers_set.insert(node_index);
                }
            }
        }

        if (subgraph_executor.IsOutput(*o_var)) {
            output_consumers_set.insert(kDefaultNodeIndex);
        }
    }

    for (auto node_index : output_consumers_set) {
        append_use();
    }
}

void SpineOperator::Predict(SpineComputeContext * context) {
    if (output_tensors_[0].tensor->tensor_info.numel == 0) {
        return;
    }
    auto * dispatch = GetComputeDispatch();
    (*dispatch)(context, input_tensors_.data(), input_tensors_.size(), output_tensors_.data(), output_tensors_.size(),
                GetKernelPrologue(), GetKernelEpilogue());
}

void SpineOperator::KernelReDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (output_tensors_[0].tensor->tensor_info.numel == 0) {
        return;
    }
    auto * dispatch = GetComputeDispatch();
    dispatch->ReDispatch(subgraph_executor, this);
}

void SpineOperator::ReCompileLayout(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (use_count() <= 0 || IsFoldConstant() || is_overlap()) {
        return;
    }
    if (output_tensors_[0].tensor->tensor_info.numel == 0) {
        return;
    }

    auto * dispatch = GetComputeDispatch();
    if (dispatch->SpecialLayout(subgraph_executor, this)) {
        dispatch->ReCompileLayout(subgraph_executor, this);
    }

    for (auto & input_tensor : input_tensors_) {
        if (input_tensor.tensor) {
            if (!input_tensor.tensor->IsConstant()) {
                if (input_tensor.use_packed_layout && input_tensor.tensor->IsPackedLayout()) {
                    input_tensor.tensor->AppendPackedBufferUse();

                } else {
                    input_tensor.tensor->AppendBufferUse();
                }
            }
        }
    }
}

void SpineOperator::ReCompileLayoutPost(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    if (use_count() <= 0 || IsFoldConstant() || is_overlap()) {
        return;
    }
    if (output_tensors_[0].tensor->tensor_info.numel == 0) {
        return;
    }

    auto output_count = OutputTensorCount();
    for (int64_t j = 0; j < output_count; j++) {
        auto & output_tensor_pkg = GetOutputTensor(j);
        if (output_tensor_pkg.tensor) {
            // Dominated tensor aliases another owner buffer. Its unpack decision should be made by the dominator owner.
            if (output_tensor_pkg.tensor->IsDominated()) {
                continue;
            }
            if (output_tensor_pkg.tensor->IsPackedLayout()) {
                auto buffer_use_count        = output_tensor_pkg.tensor->GetBufferUseCount();
                auto packed_buffer_use_count = output_tensor_pkg.tensor->GetPackedBufferUseCount();

                if (packed_buffer_use_count == 0) {
                    output_tensor_pkg.tensor->SetPackedLayout(false);
                    output_tensor_pkg.tensor->packed_tensor_info.Clear();
                } else if (buffer_use_count > 0) {
                    AppendPostUnpackOperator(subgraph_executor);
                }
            }
        }
    }

    auto * dispatch = GetComputeDispatch();
    dispatch->ReCompileLayoutPost(subgraph_executor, this);
}

void SpineOperator::AppendPostUnpackOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    post_predict_operators_.push_back(
        std::unique_ptr<SpineOperator>(new SpineUnpackOperator(subgraph_executor, *node_)));
    auto * unpack_op = post_predict_operators_.back().get();
    unpack_op->KernelDispatch(subgraph_executor);
    unpack_op->KernelReDispatch(subgraph_executor);
}

bool SpineOperator::CheckQDQCommon(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                   int64_t                           input_count_ref,
                                   int64_t                           output_count_ref) {
    return CheckQuantModeCommon(subgraph_executor, input_count_ref, output_count_ref) == QuantMode::QDQRequant;
}

QuantMode SpineOperator::CheckQuantModeCommon(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                              int64_t                           input_count_ref,
                                              int64_t                           output_count_ref,
                                              bool                              enable_dq_only) {
    QuantMode quant_mode = QuantMode::Normal;

    auto input_count  = node_->InputCount();
    auto output_count = node_->OutputCount();

    if (input_count_ref > 0) {
        input_count = input_count_ref;
    } else if (input_tensors_.size() != input_count) {
        return quant_mode;
    }

    if (output_count_ref > 0) {
        output_count = output_count_ref;
    } else if (output_tensors_.size() != output_count) {
        return quant_mode;
    }

    bool check_dq = true;
    for (size_t i = 0; i < input_count; ++i) {
        auto & tensor_desc = node_->Input(i);
        auto & producer    = tensor_desc.GetProducer();
        check_dq           = check_dq && CheckIsDeqLinear(producer);
    }

    bool check_q = true;
    for (size_t i = 0; i < output_count; ++i) {
        auto & tensor_desc       = node_->Output(i);
        auto & consumers         = tensor_desc.GetConsumers();
        bool   single_q_consumer = consumers.size() == 1 && CheckIsQLinear(consumers[0]);
        check_q                  = check_q && single_q_consumer;
    }

    if (enable_dq_only && check_dq) {
        quant_mode = QuantMode::DQOnly;
    }
    if (check_q && check_dq) {
        quant_mode = QuantMode::QDQRequant;
    }

    if (quant_mode != QuantMode::Normal) {
        for (size_t i = 0; i < input_count; ++i) {
            auto & tensor_desc   = node_->Input(i);
            auto & producer      = tensor_desc.GetProducer();
            auto * producer_node = producer.GetNode();
            auto   producer_node_handle =
                reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*producer_node));
            producer_node_handle->delete_use();
            input_tensors_[i].tensor = subgraph_executor.GetMemory(producer_node->Input(0));
            input_tensors_[i].GetScaleAndZeroPoint(subgraph_executor, producer_node);
        }
    }

    if (quant_mode == QuantMode::QDQRequant) {
        for (size_t i = 0; i < output_count; ++i) {
            auto & tensor_desc   = node_->Output(i);
            auto & consumers     = tensor_desc.GetConsumers();
            auto * consumer_node = consumers[0].GetNode();
            auto   consumer_node_handle =
                reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*consumer_node));

            if (consumer_node_handle == nullptr) {
                post_operators_.push_back(
                    std::unique_ptr<SpineOperator>(new SpineQuantizeLinearOperator(subgraph_executor, *consumer_node)));
                subgraph_executor.SetOperator(*consumer_node, post_operators_.back().get());
                consumer_node_handle = post_operators_.back().get();
            }
            consumer_node_handle->set_overlap();
            auto quantized_output_memory = subgraph_executor.GetMemory(consumer_node->Output(0));
            output_tensors_[i].tensor->SetDominator(quantized_output_memory);
            output_tensors_[i].tensor = quantized_output_memory;
            output_tensors_[i].GetScaleAndZeroPoint(subgraph_executor, consumer_node);
        }
    }

    return quant_mode;
}

bool SpineOperator::CheckRoundTripCast(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                       int64_t                           input_count_ref,
                                       int64_t                           output_count_ref) {
    int64_t checked_input_count  = node_->InputCount();
    int64_t checked_output_count = node_->OutputCount();

    if (input_count_ref > 0) {
        checked_input_count = input_count_ref;
    } else if (static_cast<int64_t>(input_tensors_.size()) != checked_input_count) {
        return false;
    }

    if (output_count_ref > 0) {
        checked_output_count = output_count_ref;
    } else if (static_cast<int64_t>(output_tensors_.size()) != checked_output_count) {
        return false;
    }

    auto is_cast_node = [](SpineNode * node) -> bool {
        return node != nullptr && node->OpType() == "Cast";
    };

    SpineDType low_precision_dtype  = SpineDType::kUndefined;
    SpineDType high_precision_dtype = SpineDType::kUndefined;

    std::vector<SpineNode *> input_cast_producer_nodes(checked_input_count, nullptr);
    std::vector<SpineNode *> output_cast_consumer_nodes(checked_output_count, nullptr);

    for (int64_t input_index = 0; input_index < checked_input_count; ++input_index) {
        auto & input_desc    = node_->Input(input_index);
        auto & producer_link = input_desc.GetProducer();
        auto * cast_node     = producer_link.GetNode();

        if (!is_cast_node(cast_node)) {
            return false;
        }

        auto * cast_src_memory = subgraph_executor.GetMemory(cast_node->Input(0));
        auto * cast_dst_memory = subgraph_executor.GetMemory(cast_node->Output(0));
        auto * op_input_memory = subgraph_executor.GetMemory(node_->Input(input_index));

        if (cast_src_memory == nullptr || cast_dst_memory == nullptr || op_input_memory == nullptr) {
            return false;
        }

        const SpineDType cast_src_dtype = cast_src_memory->tensor_info.data_type;
        const SpineDType cast_dst_dtype = cast_dst_memory->tensor_info.data_type;

        if (low_precision_dtype == SpineDType::kUndefined) {
            low_precision_dtype  = cast_src_dtype;
            high_precision_dtype = cast_dst_dtype;
        } else {
            if (cast_src_dtype != low_precision_dtype || cast_dst_dtype != high_precision_dtype) {
                return false;
            }
        }

        if (op_input_memory->tensor_info.data_type != high_precision_dtype) {
            return false;
        }

        input_cast_producer_nodes[input_index] = cast_node;
    }

    if (low_precision_dtype == SpineDType::kUndefined || high_precision_dtype == SpineDType::kUndefined ||
        low_precision_dtype == high_precision_dtype) {
        return false;
    }
    if (!(low_precision_dtype == SpineDType::kFloat16 && high_precision_dtype == SpineDType::kFloat32)) {
        return false;
    }

    for (int64_t output_index = 0; output_index < checked_output_count; ++output_index) {
        auto & output_desc    = node_->Output(output_index);
        auto & consumer_links = output_desc.GetConsumers();

        if (consumer_links.size() != 1) {
            return false;
        }

        auto * cast_node = consumer_links[0].GetNode();
        if (!is_cast_node(cast_node)) {
            return false;
        }

        auto * op_output_memory = subgraph_executor.GetMemory(node_->Output(output_index));
        auto * cast_in_memory   = subgraph_executor.GetMemory(cast_node->Input(0));

        if (op_output_memory == nullptr || cast_in_memory == nullptr) {
            return false;
        }

        if (op_output_memory->tensor_info.data_type != high_precision_dtype) {
            return false;
        }
        if (cast_in_memory->tensor_info.data_type != high_precision_dtype) {
            return false;
        }

        auto * cast_operator_handle = reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*cast_node));
        if (cast_operator_handle == nullptr) {
            post_operators_.push_back(
                std::unique_ptr<SpineOperator>(new SpineCastOperator(subgraph_executor, *cast_node)));
            subgraph_executor.SetOperator(*cast_node, post_operators_.back().get());
            cast_operator_handle = post_operators_.back().get();
        }

        auto * cast_out_memory = subgraph_executor.GetMemory(cast_node->Output(0));
        if (cast_out_memory == nullptr) {
            return false;
        }

        if (cast_out_memory->tensor_info.data_type != low_precision_dtype) {
            return false;
        }

        output_cast_consumer_nodes[output_index] = cast_node;
    }

    std::vector<OnnxTensorData *> original_op_input_memories(checked_input_count);
    std::vector<OnnxTensorData *> original_op_output_memories(checked_output_count);

    std::vector<OnnxTensorData *> rewired_low_input_memories(checked_input_count);
    std::vector<OnnxTensorData *> rewired_low_output_memories(checked_output_count);

    for (int64_t input_index = 0; input_index < checked_input_count; ++input_index) {
        original_op_input_memories[input_index] = input_tensors_[input_index].tensor;

        rewired_low_input_memories[input_index] =
            subgraph_executor.GetMemory(input_cast_producer_nodes[input_index]->Input(0));

        if (rewired_low_input_memories[input_index] == nullptr) {
            return false;
        }
    }

    for (int64_t output_index = 0; output_index < checked_output_count; ++output_index) {
        original_op_output_memories[output_index] = output_tensors_[output_index].tensor;

        rewired_low_output_memories[output_index] =
            subgraph_executor.GetMemory(output_cast_consumer_nodes[output_index]->Output(0));

        if (rewired_low_output_memories[output_index] == nullptr) {
            return false;
        }
    }

    for (int64_t input_index = 0; input_index < checked_input_count; ++input_index) {
        input_tensors_[input_index].tensor = rewired_low_input_memories[input_index];
    }
    for (int64_t output_index = 0; output_index < checked_output_count; ++output_index) {
        output_tensors_[output_index].tensor = rewired_low_output_memories[output_index];
    }

    KernelDispatch(subgraph_executor);

    if (GetComputeDispatch() == nullptr) {
        for (int64_t input_index = 0; input_index < checked_input_count; ++input_index) {
            input_tensors_[input_index].tensor = original_op_input_memories[input_index];
        }
        for (int64_t output_index = 0; output_index < checked_output_count; ++output_index) {
            output_tensors_[output_index].tensor = original_op_output_memories[output_index];
        }
        return false;
    }

    for (int64_t input_index = 0; input_index < checked_input_count; ++input_index) {
        auto * input_cast_node = input_cast_producer_nodes[input_index];
        auto * input_cast_operator_handle =
            reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*input_cast_node));
        if (input_cast_operator_handle != nullptr) {
            input_cast_operator_handle->delete_use();
        }
    }

    for (int64_t output_index = 0; output_index < checked_output_count; ++output_index) {
        auto * output_cast_node = output_cast_consumer_nodes[output_index];

        auto * output_cast_operator_handle =
            reinterpret_cast<SpineOperator *>(subgraph_executor.GetOperator(*output_cast_node));
        output_cast_operator_handle->set_overlap();

        auto * low_precision_output_memory = rewired_low_output_memories[output_index];
        original_op_output_memories[output_index]->SetDominator(low_precision_output_memory);
        output_tensors_[output_index].tensor = low_precision_output_memory;
    }

    return true;
}

bool SpineOperator::TryOverlap(size_t input_index, size_t output_index) {
    if (input_index >= node_->InputCount() || output_index >= node_->OutputCount()) {
        return false;
    }
    if (input_index >= input_tensors_.size() || output_index >= output_tensors_.size()) {
        return false;
    }

    auto * input_tensor_memory  = input_tensors_[input_index].tensor;
    auto * output_tensor_memory = output_tensors_[output_index].tensor;
    if (input_tensor_memory == nullptr || output_tensor_memory == nullptr) {
        return false;
    }

    auto * input_desc = input_tensor_memory->GetGraphTensor();
    if (input_desc == nullptr || !input_desc->GetProducer().Exists() || input_desc->IsGraphOutput()) {
        return false;
    }

    auto * output_desc = output_tensor_memory->GetGraphTensor();
    if (output_desc == nullptr || output_desc->IsGraphOutput()) {
        return false;
    }

    output_tensor_memory->SetDominator(input_tensor_memory);
    set_overlap();

    return true;
}

}  // namespace spacemit::operators
