// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/plugin/spacemit_plugin_bridge.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_tensor.h"
#include "framework/spine_graph.h"
#include "spacemit_ep_plugin.h"

namespace spacemit {
namespace plugin {
using ::spacemit::core::SpineDType;

// ============================================================================
// Backend output validation
// ============================================================================

static void ValidateOutputDType(SpineDType dtype) {
    switch (dtype) {
        case SpineDType::kFloat32:
        case SpineDType::kFloat16:
        case SpineDType::kInt16:
        case SpineDType::kInt32:
        case SpineDType::kInt8:
        case SpineDType::kUInt8:
        case SpineDType::kInt64:
        case SpineDType::kFloat64:
            return;
        default:
            throw std::invalid_argument("plugin output dtype is not supported by the backend");
    }
}

// ============================================================================
// SpinePluginTensor
// ============================================================================

SpineDType SpinePluginTensor::GetDataType() const {
    auto * packed = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(internal_ptr_);
    if (!packed || !packed->tensor) {
        return SpineDType::kUndefined;
    }
    return packed->tensor->tensor_info.data_type;
}

const ::spacemit::core::SpineDims & SpinePluginTensor::GetShape() const {
    static ::spacemit::core::SpineDims empty;
    auto * packed = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(internal_ptr_);
    if (!packed || !packed->tensor) {
        return empty;
    }
    return packed->tensor->tensor_info.shape;
}

const void * SpinePluginTensor::GetData() const {
    auto * packed = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(internal_ptr_);
    if (!packed || !packed->tensor) {
        return nullptr;
    }
    return packed->tensor->GetBufferRaw();
}

void * SpinePluginTensor::GetMutableData() {
    auto * packed = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(internal_ptr_);
    if (!packed || !packed->tensor) {
        return nullptr;
    }
    return packed->tensor->GetBufferRaw();
}

size_t SpinePluginTensor::GetElementCount() const {
    const auto & shape = GetShape();
    size_t       count = 1;
    for (auto dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return count;
}

size_t SpinePluginTensor::GetByteSize() const {
    auto * packed = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(internal_ptr_);
    if (!packed || !packed->tensor) {
        return 0;
    }
    return packed->tensor->tensor_info.GetMemSize();
}

// ============================================================================
// SpinePluginNode
// ============================================================================

static ::spacemit::framework::SpineNode * GetSpineNode(void * internal_ptr) {
    if (!internal_ptr) {
        return nullptr;
    }
    return static_cast<::spacemit::framework::SpineNode *>(internal_ptr);
}

const std::string & SpinePluginNode::GetOpType() const {
    auto * node = GetSpineNode(internal_ptr_);
    return node->OpType();
}

const std::string & SpinePluginNode::GetDomain() const {
    auto * node = GetSpineNode(internal_ptr_);
    return node->OpDomain();
}

const std::string & SpinePluginNode::GetName() const {
    auto * node = GetSpineNode(internal_ptr_);
    return node->Name();
}

size_t SpinePluginNode::GetInputCount() const {
    auto * node = GetSpineNode(internal_ptr_);
    return node->InputCount();
}

size_t SpinePluginNode::GetOutputCount() const {
    auto * node = GetSpineNode(internal_ptr_);
    return node->OutputCount();
}

SpineDType SpinePluginNode::GetInputType(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->InputCount()) {
        return SpineDType::kUndefined;
    }

    auto & tensor = node->Input(static_cast<int>(index));
    if (!tensor.Exists()) {
        return SpineDType::kUndefined;
    }

    try {
        return tensor.Type();
    } catch (...) {
        return SpineDType::kUndefined;
    }
}

SpineDType SpinePluginNode::GetOutputType(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->OutputCount()) {
        return SpineDType::kUndefined;
    }

    const auto * tensor = node->OutputPtr(static_cast<int>(index));
    if (!tensor || !tensor->Exists()) {
        return SpineDType::kUndefined;
    }

    try {
        return tensor->Type();
    } catch (...) {
        return SpineDType::kUndefined;
    }
}

::spacemit::core::SpineDims SpinePluginNode::GetInputShape(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->InputCount()) {
        return {};
    }

    auto & tensor = node->Input(static_cast<int>(index));
    if (!tensor.Exists()) {
        return {};
    }

    auto dims = tensor.Dim();
    return ::spacemit::core::SpineDims(dims.begin(), dims.end());
}

::spacemit::core::SpineDims SpinePluginNode::GetOutputShape(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->OutputCount()) {
        return {};
    }

    const auto * tensor = node->OutputPtr(static_cast<int>(index));
    if (!tensor || !tensor->Exists()) {
        return {};
    }

    auto dims = tensor->Dim();
    return ::spacemit::core::SpineDims(dims.begin(), dims.end());
}

float SpinePluginNode::GetAttributeFloat(const std::string & name, float default_value) const {
    auto * node = GetSpineNode(internal_ptr_);
    return ::spacemit::operators::SpineOperator::GetAttributes(node, name, std::optional<float>(default_value));
}

int64_t SpinePluginNode::GetAttributeInt(const std::string & name, int64_t default_value) const {
    auto * node = GetSpineNode(internal_ptr_);
    return ::spacemit::operators::SpineOperator::GetAttributes(node, name, std::optional<int64_t>(default_value));
}

std::string SpinePluginNode::GetAttributeString(const std::string & name, const std::string & default_value) const {
    auto * node = GetSpineNode(internal_ptr_);
    return ::spacemit::operators::SpineOperator::GetAttributes(node, name, std::optional<std::string>(default_value));
}

std::vector<int64_t> SpinePluginNode::GetAttributeInts(const std::string & name) const {
    auto * node = GetSpineNode(internal_ptr_);
    auto   dims =
        ::spacemit::operators::SpineOperator::GetAttributes(node, name, std::optional<::spacemit::core::SpineDims>());
    return std::vector<int64_t>(dims.begin(), dims.end());
}

std::vector<float> SpinePluginNode::GetAttributeFloats(const std::string & name) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node) {
        return {};
    }

    auto & attrs = node->Attributes();
    auto   it    = attrs.find(name);
    if (it == attrs.end()) {
        return {};
    }

    const auto & attr = it->second;
    if (attr.type() != ONNX_NAMESPACE::AttributeProto_AttributeType::AttributeProto_AttributeType_FLOATS) {
        return {};
    }

    return std::vector<float>(attr.floats().begin(), attr.floats().end());
}

// ============================================================================
// SpinePluginGraphViewer
// ============================================================================

size_t SpinePluginGraphViewer::GetNodeCount() const {
    auto * viewer = static_cast<::spacemit::framework::SpineGraph *>(internal_ptr_);
    if (!viewer) {
        return 0;
    }
    return viewer->GetSpineNodes().size();
}

const SpinePluginNode * SpinePluginGraphViewer::GetNode(size_t index) const {
    // NOT IMPLEMENTED: SpineGraph node iteration requires SpineGraph API.
    // Plugins must use operator attributes for node queries.
    (void) index;
    std::cerr << "SpinePluginGraphViewer::GetNode() is not implemented. "
                 "Plugins must use operator attributes for node queries.";
    return nullptr;
}

// ============================================================================
// SpinePluginContext
// ============================================================================

static PluginOperatorBridge * GetBridge(void * internal_ptr) {
    if (!internal_ptr) {
        return nullptr;
    }
    return static_cast<PluginOperatorBridge *>(internal_ptr);
}

const SpinePluginNode & SpinePluginContext::GetNode() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetPluginNode();
}

const SpinePluginTensor & SpinePluginContext::GetInputTensor(size_t index) const {
    auto * bridge = GetBridge(internal_ptr_);
    if (index >= bridge->GetInputTensorCount()) {
        throw std::runtime_error("Input tensor index out of range: " + std::to_string(index));
    }
    // FIXME: add const overload to PluginOperatorBridge::GetInputTensorWrapper
    auto & bridge_nonconst = const_cast<PluginOperatorBridge &>(*bridge);
    return bridge_nonconst.GetInputTensorWrapper(index);
}

SpinePluginTensor & SpinePluginContext::GetOutputTensor(size_t index) {
    auto * bridge = GetBridge(internal_ptr_);
    if (index >= bridge->GetOutputTensorCount()) {
        throw std::runtime_error("Output tensor index out of range: " + std::to_string(index));
    }
    return bridge->GetOutputTensorWrapper(index);
}

void SpinePluginContext::SetOutputTensorInfo(size_t                              index,
                                             SpineDType                          dtype,
                                             const ::spacemit::core::SpineDims & shape) {
    auto * bridge = GetBridge(internal_ptr_);
    if (index >= bridge->GetOutputTensorCount()) {
        throw std::runtime_error("Output tensor index out of range: " + std::to_string(index));
    }

    // DispatchOnly plugins MUST NOT call SetOutputTensorInfo.
    // They do no shape inference — output memory is set up by the native EP operator.
    if (bridge->GetKind() == PluginOperatorKind::DispatchOnly) {
        throw std::logic_error(
            "SetOutputTensorInfo is not allowed in AddDispatch plugins. "
            "Dispatch-only plugins must not shape-infer.");
    }

    // Shared vocabulary does not expand the backend's supported output types.
    ValidateOutputDType(dtype);
    ::spacemit::operators::OnnxTensorInfo tensor_info(dtype, shape);

    // 调用 executor.SetMemory 分配输出内存
    // （镜像 SpineUnaryOperator::ReCompile 调用 subgraph_executor.SetMemory）
    auto * executor    = bridge->GetCurrentExecutor();
    auto & output_desc = bridge->GetNode()->Output(static_cast<int>(index));
    executor->SetMemory(output_desc, tensor_info, nullptr);

    // 获取已分配的输出内存并绑定到包装器
    auto & wrapper = bridge->GetOutputTensorWrapper(index);
    auto * packed  = static_cast<::spacemit::operators::SpineOperatorPackedTensor *>(wrapper.internal_ptr_);
    packed->tensor = executor->GetMemory(output_desc);
}

size_t SpinePluginContext::GetInputCount() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetInputTensorCount();
}

size_t SpinePluginContext::GetOutputCount() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetOutputTensorCount();
}

ptrdiff_t SpinePluginContext::GetThreadIndex() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetCurrentTid();
}

ptrdiff_t SpinePluginContext::GetThreadCount() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetCurrentTnum();
}

ptrdiff_t SpinePluginContext::GetThreadOffset() const {
    auto * bridge = GetBridge(internal_ptr_);
    return bridge->GetCurrentTidOffset();
}

void SpinePluginContext::SetCustomDispatch(SpineCustomDispatch * dispatch) {
    if (dispatch == nullptr) {
        throw std::invalid_argument("SpinePluginContext::SetCustomDispatch: dispatch must not be nullptr");
    }
    auto * bridge = GetBridge(internal_ptr_);
    // Run plugin dispatch setup immediately, then take ownership.
    dispatch->Dispatch(*this);
    bridge->custom_dispatch_.reset(dispatch);
}

}  // namespace plugin
}  // namespace spacemit
