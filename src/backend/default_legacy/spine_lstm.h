// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/spine_operator.h"

namespace spacemit::framework {
class SpineGraph;
}  // namespace spacemit::framework

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;
using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;

// Forward ONNX LSTM (float32 or float16) and com.microsoft.DynamicQuantizeLSTM,
// without peepholes, sequence_lens, or input_forget. DynamicQuantizeLSTM is
// rewritten to DequantizeLinear + Transpose + LSTM before this operator runs.
bool IsLstmSupported(const SpineNode * node, const SpineGraph & graph_viewer);
bool IsDynamicQuantizeLstmSupported(const SpineNode * node, const SpineGraph & graph_viewer);

class SpineLstmOperator : public SpineOperator {
  public:
    SPINE_OPERATOR_CLS_DECL explicit SpineLstmOperator(SpineDefaultLegacyGraphExecutor & subgraph_executor,
                                                       SpineNode &                       node) :
        SpineOperator(subgraph_executor, node) {
        Compile(subgraph_executor);
    }

    void Compile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void ReCompile(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;
    void KernelDispatch(SpineDefaultLegacyGraphExecutor & subgraph_executor) override;

    int64_t HiddenSize() const { return hidden_size_; }

    int64_t InputSize() const { return input_size_; }

    int64_t SeqLength() const { return seq_length_; }

    int64_t BatchSize() const { return batch_size_; }

  private:
    int64_t hidden_size_{ 0 };
    int64_t input_size_{ 0 };
    int64_t seq_length_{ 0 };
    int64_t batch_size_{ 0 };
};

}  // namespace spacemit::operators
