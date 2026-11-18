// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_dynamic_qlinear.h"

#include "backend/default_legacy/impl/spine_compute_qdqlinear_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

struct SpineComputeContext;
class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDType;

void SpineDynamicQLinearOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto node_type = GetNode()->OpType();

    auto & input_desc = GetNode()->Input(0);

    input_tensors_.resize(1);
    output_tensors_.resize(3);

    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);
    is_fold_constant_        = input_desc.IsConstant();
    is_static_const_         = is_fold_constant_;

    dtype_ = GetAttributes(GetNode(), "dtype", std::optional<int64_t>(ONNX_NAMESPACE::TensorProto_DataType_UINT8));

    ReCompile(subgraph_executor);

    output_tensors_[0].tensor = subgraph_executor.GetMemory(GetNode()->Output(0));
    output_tensors_[1].tensor = subgraph_executor.GetMemory(GetNode()->Output(1));
    output_tensors_[2].tensor = subgraph_executor.GetMemory(GetNode()->Output(2));
}

void SpineDynamicQLinearOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto output_dims = input_tensors_[0].tensor->tensor_info.shape;
    auto output_type = ::spacemit::core::SpineDType::kUInt8;
    if (dtype_ == ONNX_NAMESPACE::TensorProto_DataType_INT8) {
        output_type = ::spacemit::core::SpineDType::kInt8;
    }
    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(output_type, output_dims), nullptr);
    subgraph_executor.SetMemory(GetNode()->Output(1), OnnxTensorInfo(::spacemit::core::SpineDType::kFloat32, { 1 }),
                                nullptr);
    subgraph_executor.SetMemory(GetNode()->Output(2), OnnxTensorInfo(output_type, { 1 }), nullptr);
}

void SpineDynamicQLinearOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineQDQLinearImpl<SpineQDQLinearImplDynamicQ>(subgraph_executor);
    SetComputeDispatch(dispatch);
    dispatch->Dispatch(subgraph_executor, this);
}

void SpineDynamicQLinearOperator::DoFoldConstant(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    for (size_t i = 0; i < OutputTensorCount(); ++i) {
        auto * output_tensor = GetOutputTensor(i).tensor;
        SPINE_EXPECT(output_tensor != nullptr, "node {0} output {1} must not be null", this->GetNode()->Name(), i);
        if (output_tensor->IsDominated()) {
            SPINE_THROW_EX("node {0} output {1} must be non-dominated for fold constant", this->GetNode()->Name(), i);
        }
        subgraph_executor.AllocateOnnxTensorData(*output_tensor);
    }

    SpineComputeContext ctx;
    ctx.tid  = 0;
    ctx.tnum = 1;
    ctx.SetWorkspaceBuffer(subgraph_executor.GetWorkspaceBuffer());
    Predict(&ctx);

    for (size_t i = 0; i < OutputTensorCount(); ++i) {
        auto * output_tensor = GetOutputTensor(i).tensor;
        SPINE_EXPECT(output_tensor != nullptr, "node {0} output {1} must not be null", this->GetNode()->Name(), i);
        output_tensor->SetConstant();
    }
}

ADD_SPINE_OPERATOR_IMPL(DynamicQuantizeLinear, SpineDynamicQLinearOperator)

}  // namespace spacemit::operators
