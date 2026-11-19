// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "backend/default_legacy/plugin/spacemit_plugin_bridge.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"
#include "backend/default_legacy/spine_operator.h"
#include "backend/default_legacy/spine_tensor.h"
#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"
#include "spacemit_ep_plugin.h"

namespace spacemit {
namespace plugin {

// ============================================================================
// Backend output validation
// ============================================================================

static void ValidateOutputDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
        case core::DTypeKey(core::dtype::kFloat16):
        case core::DTypeKey(core::dtype::kInt16):
        case core::DTypeKey(core::dtype::kInt32):
        case core::DTypeKey(core::dtype::kInt8):
        case core::DTypeKey(core::dtype::kUInt8):
        case core::DTypeKey(core::dtype::kInt64):
        case core::DTypeKey(core::dtype::kFloat64):
            return;
        default:
            throw std::invalid_argument("plugin output dtype is not supported by the backend");
    }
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

DLDataType SpinePluginNode::GetInputType(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->InputCount()) {
        return core::dtype::kUndefined;
    }

    auto & tensor = node->Input(static_cast<int>(index));
    if (!tensor.Exists()) {
        return core::dtype::kUndefined;
    }

    try {
        return tensor.Type();
    } catch (...) {
        return core::dtype::kUndefined;
    }
}

DLDataType SpinePluginNode::GetOutputType(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->OutputCount()) {
        return core::dtype::kUndefined;
    }

    const auto * tensor = node->OutputPtr(static_cast<int>(index));
    if (!tensor || !tensor->Exists()) {
        return core::dtype::kUndefined;
    }

    try {
        return tensor->Type();
    } catch (...) {
        return core::dtype::kUndefined;
    }
}

std::vector<int64_t> SpinePluginNode::GetInputShape(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->InputCount()) {
        return {};
    }

    auto & tensor = node->Input(static_cast<int>(index));
    if (!tensor.Exists()) {
        return {};
    }

    auto dims = tensor.Dim();
    return { dims.begin(), dims.end() };
}

std::vector<int64_t> SpinePluginNode::GetOutputShape(size_t index) const {
    auto * node = GetSpineNode(internal_ptr_);
    if (!node || index >= node->OutputCount()) {
        return {};
    }

    const auto * tensor = node->OutputPtr(static_cast<int>(index));
    if (!tensor || !tensor->Exists()) {
        return {};
    }

    auto dims = tensor->Dim();
    return { dims.begin(), dims.end() };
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

static const PluginCallContext & GetCall(void * ptr) {
    if (!ptr) {
        throw std::logic_error("Plugin context is not bound");
    }
    return *static_cast<const PluginCallContext *>(ptr);
}

static SpineTensorDesc Describe(operators::OnnxTensorData * tensor) {
    if (!tensor) {
        return {};
    }
    const auto & info  = tensor->tensor_info;
    const auto * named = tensor->GetGraphTensor();
    return { named ? named->Name().c_str() : nullptr, static_cast<size_t>(info.GetMemSize()), 1,
             core::MakeTensor(tensor->GetBufferRaw(), info.dtype, info.shape.size(), info.shape.data()) };
}

const SpinePluginNode & SpinePluginContext::GetNode() const {
    return GetCall(internal_ptr_).bridge.GetPluginNode();
}

SpineTensorDesc SpinePluginContext::GetInputTensor(size_t index) const {
    const auto & call = GetCall(internal_ptr_);
    if (index >= call.bridge.InputTensorCount()) {
        throw std::runtime_error("Input tensor index out of range: " + std::to_string(index));
    }
    const auto & packed =
        call.inputs && index < call.input_count ? call.inputs[index] : call.bridge.GetInputTensor(index);
    return Describe(packed.tensor);
}

SpineTensorDesc SpinePluginContext::GetOutputTensor(size_t index) {
    const auto & call = GetCall(internal_ptr_);
    if (index >= call.bridge.OutputTensorCount()) {
        throw std::runtime_error("Output tensor index out of range: " + std::to_string(index));
    }
    const auto & packed =
        call.outputs && index < call.output_count ? call.outputs[index] : call.bridge.GetOutputTensor(index);
    return Describe(packed.tensor);
}

void SpinePluginContext::SetOutputTensorInfo(size_t index, DLDataType dtype, const std::vector<int64_t> & shape) {
    auto & bridge = GetCall(internal_ptr_).bridge;
    if (index >= bridge.OutputTensorCount()) {
        throw std::runtime_error("Output tensor index out of range: " + std::to_string(index));
    }

    // DispatchOnly plugins MUST NOT call SetOutputTensorInfo.
    // They do no shape inference — output memory is set up by the native EP operator.
    if (bridge.GetKind() == PluginOperatorKind::DispatchOnly) {
        throw std::logic_error(
            "SetOutputTensorInfo is not allowed in AddDispatch plugins. "
            "Dispatch-only plugins must not shape-infer.");
    }

    // Shared vocabulary does not expand the backend's supported output types.
    ValidateOutputDType(dtype);
    ::spacemit::operators::OnnxTensorInfo tensor_info(dtype, shape);

    // 调用 executor.SetMemory 分配输出内存
    // （镜像 SpineUnaryOperator::ReCompile 调用 subgraph_executor.SetMemory）
    auto * executor    = bridge.GetCurrentExecutor();
    auto & output_desc = bridge.GetNode()->Output(static_cast<int>(index));
    executor->SetMemory(output_desc, tensor_info, nullptr);

    bridge.GetOutputTensor(index).tensor = executor->GetMemory(output_desc);
}

size_t SpinePluginContext::GetInputCount() const {
    auto & bridge = GetCall(internal_ptr_).bridge;
    return bridge.InputTensorCount();
}

size_t SpinePluginContext::GetOutputCount() const {
    auto & bridge = GetCall(internal_ptr_).bridge;
    return bridge.OutputTensorCount();
}

ptrdiff_t SpinePluginContext::GetThreadIndex() const {
    const auto * thread = GetCall(internal_ptr_).thread;
    return thread ? thread->tid : 0;
}

ptrdiff_t SpinePluginContext::GetThreadCount() const {
    const auto * thread = GetCall(internal_ptr_).thread;
    return thread ? thread->tnum : 1;
}

ptrdiff_t SpinePluginContext::GetThreadOffset() const {
    const auto * thread = GetCall(internal_ptr_).thread;
    return thread ? thread->tid_offset : 0;
}

void SpinePluginContext::SetCustomDispatch(SpineCustomDispatch * dispatch) {
    if (dispatch == nullptr) {
        throw std::invalid_argument("SpinePluginContext::SetCustomDispatch: dispatch must not be nullptr");
    }
    auto & bridge = GetCall(internal_ptr_).bridge;
    // Run plugin dispatch setup immediately, then take ownership.
    dispatch->Dispatch(*this);
    bridge.custom_dispatch_.reset(dispatch);
}

}  // namespace plugin
}  // namespace spacemit
