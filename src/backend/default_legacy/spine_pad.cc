// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_pad.h"

#include "backend/default_legacy/impl/spine_compute_pad_impl.h"
#include "backend/default_legacy/impl/spine_compute_pad_single_axis_zero_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::operators::OnnxTensorData;
using ::spacemit::operators::OnnxTensorInfo;

using ::spacemit::core::SpineDims;

namespace {

SpinePadMode ParsePadMode(const std::string & mode_str) {
    if (mode_str == "constant") {
        return SpinePadMode::Constant;
    }
    if (mode_str == "reflect") {
        return SpinePadMode::Reflect;
    }
    if (mode_str == "edge") {
        return SpinePadMode::Edge;
    }

    SPINE_THROW_EX("Unsupported Pad mode: {}", mode_str);
}

std::vector<int64_t> ReadPadValues(OnnxTensorData * pads_memory) {
    const auto & pads_shape = pads_memory->tensor_info.shape;
    int64_t      pads_count = 1;
    for (auto dim : pads_shape) {
        pads_count *= dim;
    }

    if (pads_memory->tensor_info.dtype == core::dtype::kInt64) {
        auto * pads_ptr = pads_memory->GetBuffer<int64_t>();
        return std::vector<int64_t>(pads_ptr, pads_ptr + pads_count);
    }

    if (pads_memory->tensor_info.dtype == core::dtype::kInt32) {
        auto *               pads_ptr = pads_memory->GetBuffer<int32_t>();
        std::vector<int64_t> pads(pads_count);
        for (int64_t i = 0; i < pads_count; ++i) {
            pads[i] = pads_ptr[i];
        }
        return pads;
    }

    SPINE_THROW_EX("Unsupported Pad pads dtype: {}", core::DTypeName(pads_memory->tensor_info.dtype));
}

float ReadPadConstantValue(OnnxTensorData * value_memory) {
    if (value_memory == nullptr || value_memory->GetBufferRaw() == nullptr) {
        return 0.0f;
    }

    switch (core::DTypeKey(value_memory->tensor_info.dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return value_memory->GetData<float>();
        case core::DTypeKey(core::dtype::kFloat16):
            return static_cast<float>(value_memory->GetData<_spe_fp16_>());
        case core::DTypeKey(core::dtype::kInt32):
            return static_cast<float>(value_memory->GetData<int32_t>());
        case core::DTypeKey(core::dtype::kInt8):
            return static_cast<float>(value_memory->GetData<int8_t>());
        case core::DTypeKey(core::dtype::kUInt8):
            return static_cast<float>(value_memory->GetData<uint8_t>());
        default:
            SPINE_THROW_EX("Unsupported Pad constant value dtype: {}",
                           core::DTypeName(value_memory->tensor_info.dtype));
    }
}

}  // namespace

SpineDims InferPadOutputShape(const SpineDims &            input_shape,
                              const std::vector<int64_t> & pads,
                              const std::string &          node_name) {
    SpineDims output_shape = input_shape;

    SPINE_EXPECT(!pads.empty(), "Pad pads is empty. node={}", node_name);
    SPINE_EXPECT(pads.size() == input_shape.size() * 2, "Pad pads size mismatch. node={}, input_rank={}, pads_size={}",
                 node_name, input_shape.size(), pads.size());

    for (size_t i = 0; i < input_shape.size(); ++i) {
        output_shape[i] += pads[i] + pads[i + input_shape.size()];
        SPINE_EXPECT(output_shape[i] >= 0,
                     "Pad output dim is negative. node={}, axis={}, input_dim={}, pad_begin={}, pad_end={}", node_name,
                     i, input_shape[i], pads[i], pads[i + input_shape.size()]);
    }

    return output_shape;
}

void SpinePadOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    input_tensors_.resize(1);
    output_tensors_.resize(1);
    auto & input_desc        = GetNode()->Input(0);
    auto & output_desc       = GetNode()->Output(0);
    input_tensors_[0].tensor = subgraph_executor.GetMemory(input_desc);

    mode_ = ParsePadMode(GetAttributes(GetNode(), "mode", std::string("constant")));

    SPINE_EXPECT(GetNode()->InputCount() > 1 && GetNode()->Input(1).Exists(), "Pad pads input is required");
    auto * pads_memory = subgraph_executor.GetMemory(GetNode()->Input(1));
    SPINE_EXPECT(pads_memory != nullptr, "Pad pads memory is null");
    pads_ = ReadPadValues(pads_memory);

    if (GetNode()->InputCount() > 2 && GetNode()->Input(2).Exists()) {
        value_ = ReadPadConstantValue(subgraph_executor.GetMemory(GetNode()->Input(2)));
    }

    ReCompile(subgraph_executor);
    output_tensors_[0].tensor = subgraph_executor.GetMemory(output_desc);
}

void SpinePadOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto input_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto output_shape = InferPadOutputShape(input_memory->tensor_info.shape, pads_, GetNode()->Name());

    subgraph_executor.SetMemory(GetNode()->Output(0), OnnxTensorInfo(input_memory->tensor_info.dtype, output_shape),
                                nullptr);
}

void SpinePadOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    {
        auto * dispatch = new SpinePadSingleAxisZeroImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
            return;
        }

        delete dispatch;
    }

    {
        auto * dispatch = new SpinePadImpl(subgraph_executor);
        if (dispatch->Support(subgraph_executor, this)) {
            dispatch->Dispatch(subgraph_executor, this);
            SetComputeDispatch(dispatch);
        } else {
            delete dispatch;
        }
    }
}

ADD_SPINE_OPERATOR_IMPL(Pad, SpinePadOperator)

}  // namespace spacemit::operators
