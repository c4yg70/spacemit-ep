// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/default_legacy/spine_lstm.h"
#include "backend/default_legacy/spine_default_legacy_capability.h"

#include "backend/default_legacy/impl/spine_compute_lstm_impl.h"
#include "backend/default_legacy/spine_default_legacy_graph_executor.h"

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::operators::OnnxTensorInfo;
using ::spacemit::operators::SpineOperatorPackedTensor;

using ::spacemit::core::SpineDType;

using namespace detail;

void SpineLstmOperator::Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    SPINE_EXPECT(GetNode()->InputCount() >= 3, "LSTM expects X, W, R");
    SPINE_EXPECT(GetNode()->OutputCount() >= 1, "LSTM expects Y");

    hidden_size_ = GetAttributes(GetNode(), "hidden_size", std::optional<int64_t>(0));
    SPINE_EXPECT(hidden_size_ > 0, "LSTM hidden_size must be positive");

    const auto direction = GetAttributes(GetNode(), "direction", std::optional<std::string>("forward"));
    SPINE_EXPECT(direction == "forward", "LSTM only supports direction=forward");
    SPINE_EXPECT(GetAttributes(GetNode(), "input_forget", std::optional<int64_t>(0)) == 0,
                 "LSTM input_forget=1 is not supported");
    SPINE_EXPECT(GetAttributes(GetNode(), "layout", std::optional<int64_t>(0)) == 0, "LSTM layout=1 is not supported");

    input_tensors_.assign(GetNode()->InputCount(), SpineOperatorPackedTensor{});
    output_tensors_.assign(GetNode()->OutputCount(), SpineOperatorPackedTensor{});

    for (size_t i = 0; i < GetNode()->InputCount(); ++i) {
        if (GetNode()->Input(static_cast<int>(i)).Exists()) {
            input_tensors_[i].tensor = subgraph_executor.GetMemory(GetNode()->Input(static_cast<int>(i)));
        }
    }

    ReCompile(subgraph_executor);

    for (size_t i = 0; i < GetNode()->OutputCount(); ++i) {
        if (i < GetNode()->Outputs().size() && GetNode()->Outputs()[i] != nullptr &&
            GetNode()->Outputs()[i]->Exists()) {
            output_tensors_[i].tensor = subgraph_executor.GetMemory(*GetNode()->Outputs()[i]);
        }
    }
}

void SpineLstmOperator::ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * x_memory = subgraph_executor.GetMemory(GetNode()->Input(0));
    auto * w_memory = subgraph_executor.GetMemory(GetNode()->Input(1));
    auto * r_memory = subgraph_executor.GetMemory(GetNode()->Input(2));
    SPINE_EXPECT(x_memory != nullptr && w_memory != nullptr && r_memory != nullptr, "LSTM X/W/R memory is null");
    const auto io_type = x_memory->tensor_info.data_type;
    SPINE_EXPECT(IsLstmFloat(io_type), "LSTM X must be float32 or float16");
    SPINE_EXPECT(w_memory->tensor_info.data_type == io_type, "LSTM W dtype must match X");
    SPINE_EXPECT(r_memory->tensor_info.data_type == io_type, "LSTM R dtype must match X");
    SPINE_EXPECT(x_memory->tensor_info.shape.size() == 3, "LSTM X must be [seq, batch, input]");
    SPINE_EXPECT(w_memory->tensor_info.shape.size() == 3, "LSTM W must be [dir, 4*hidden, input]");
    SPINE_EXPECT(w_memory->tensor_info.shape[0] == 1, "LSTM only supports unidirectional W");
    SPINE_EXPECT(r_memory->tensor_info.shape.size() == 3, "LSTM R must be [dir, 4*hidden, hidden]");
    SPINE_EXPECT(r_memory->tensor_info.shape[0] == 1, "LSTM only supports unidirectional R");

    seq_length_ = x_memory->tensor_info.shape[0];
    batch_size_ = x_memory->tensor_info.shape[1];
    input_size_ = x_memory->tensor_info.shape[2];
    SPINE_EXPECT(w_memory->tensor_info.shape[1] == hidden_size_ * 4, "LSTM W gate dim must be 4*hidden");
    SPINE_EXPECT(w_memory->tensor_info.shape[2] == input_size_, "LSTM input_size mismatch");
    SPINE_EXPECT(r_memory->tensor_info.shape[1] == hidden_size_ * 4, "LSTM R gate dim must be 4*hidden");
    SPINE_EXPECT(r_memory->tensor_info.shape[2] == hidden_size_, "LSTM R hidden dim mismatch");

    subgraph_executor.SetMemory(GetNode()->Output(0),
                                OnnxTensorInfo(io_type, { seq_length_, 1, batch_size_, hidden_size_ }), nullptr);

    if (GetNode()->OutputCount() > 1 && GetNode()->Outputs()[1] != nullptr && GetNode()->Outputs()[1]->Exists()) {
        subgraph_executor.SetMemory(*GetNode()->Outputs()[1], OnnxTensorInfo(io_type, { 1, batch_size_, hidden_size_ }),
                                    nullptr);
    }
    if (GetNode()->OutputCount() > 2 && GetNode()->Outputs()[2] != nullptr && GetNode()->Outputs()[2]->Exists()) {
        subgraph_executor.SetMemory(*GetNode()->Outputs()[2], OnnxTensorInfo(io_type, { 1, batch_size_, hidden_size_ }),
                                    nullptr);
    }
}

void SpineLstmOperator::KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) {
    auto * dispatch = new SpineLstmImpl(subgraph_executor);
    if (dispatch->Support(subgraph_executor, this)) {
        SetComputeDispatch(dispatch);
        dispatch->Dispatch(subgraph_executor, this);
    } else {
        delete dispatch;
        SPINE_THROW_EX("LSTM kernel is not supported for this node");
    }
}

ADD_SPINE_OPERATOR_IMPL(LSTM, SpineLstmOperator)

}  // namespace spacemit::operators
