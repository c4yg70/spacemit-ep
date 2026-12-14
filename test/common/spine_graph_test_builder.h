// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Reusable in-memory SpineGraph builder for unit tests.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "framework/spine_graph.h"
#include "spacemit_ep_core.h"

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

/// Builder that constructs an in-memory SpineGraph without a GraphViewer.
/// Uses existing public graph APIs: AddTensor, AddNode, AddGraphInputs,
/// AddGraphOutputs, AddGraphInitializers, SetProducer, AddConsumer.
class SpineGraphTestBuilder {
  public:
    explicit SpineGraphTestBuilder(std::string graph_name);
    explicit SpineGraphTestBuilder(const ONNX_NAMESPACE::ModelProto & model);

    const ::spacemit::framework::SpineGraph & Graph() const { return *graph_; }

    /// Add a graph input tensor and register it in the graph input list.
    ::spacemit::framework::SpineTensor & AddInput(std::string name, SpineDims dims, DLDataType dtype);
    ::spacemit::framework::SpineTensor & AddInput(std::string name, ONNX_NAMESPACE::TypeProto type);

    /// Add a constant initializer tensor and register it in the initializer list.
    ::spacemit::framework::SpineTensor & AddInitializer(std::string name, SpineDims dims, DLDataType dtype);

    /// Add a graph output tensor and mark it as graph output.
    ::spacemit::framework::SpineTensor & AddOutput(std::string name, SpineDims dims, DLDataType dtype);
    ::spacemit::framework::SpineTensor & AddOutput(std::string name, ONNX_NAMESPACE::TypeProto type);

    /// Add an intermediate tensor (not graph input/output/initializer).
    ::spacemit::framework::SpineTensor & AddTensor(std::string name, SpineDims dims, DLDataType dtype);

    /// Add a node with the given name, op type, input tensor names, and output
    /// tensor names. The builder resolves tensor names to SpineTensor* and wires
    /// producer/consumer relationships.
    ::spacemit::framework::SpineNode & AddNode(std::string              name,
                                               std::string              op_type,
                                               std::vector<std::string> inputs,
                                               std::vector<std::string> outputs);

    /// Mark an existing tensor as a graph output.
    void MarkOutput(std::string tensor_name);

    /// Finalize and return the built graph. After this call the builder is empty.
    std::unique_ptr<::spacemit::framework::SpineGraph> Build();

  private:
    ::spacemit::framework::SpineTensor & AddOrCreateTensor(const std::string & name);

    std::unique_ptr<::spacemit::framework::SpineGraph> graph_;
};

}  // namespace spacemit
}  // namespace onnxruntime
