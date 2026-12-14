// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spine_graph_test_builder.h"

#include <stdexcept>
#include <unordered_set>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDims;

SpineGraphTestBuilder::SpineGraphTestBuilder(std::string graph_name) {
    graph_ = std::make_unique<::spacemit::framework::SpineGraph>();
    graph_->SetName(graph_name);
}

SpineGraphTestBuilder::SpineGraphTestBuilder(const ONNX_NAMESPACE::ModelProto & model) :
    SpineGraphTestBuilder(model.graph().name()) {
    graph_->Source().ir_version = model.ir_version();
    for (const auto & opset : model.opset_import()) {
        graph_->Source().operator_sets[opset.domain()] = opset.version();
    }
    const auto & graph  = model.graph();
    auto         ensure = [&](const std::string & name) -> ::spacemit::framework::SpineTensor * {
        if (name.empty()) {
            return nullptr;
        }
        if (!graph_->GetSpineTensor(name)) {
            graph_->AddTensor(std::make_unique<::spacemit::framework::SpineTensor>(name));
        }
        return graph_->GetSpineTensor(name);
    };
    for (const auto * values : { &graph.input(), &graph.value_info(), &graph.output() }) {
        for (const auto & value : *values) {
            ensure(value.name())->SetDeclaredType(value.type());
        }
    }
    std::unordered_set<std::string> graph_inputs;
    for (const auto & input : graph.input()) {
        graph_inputs.insert(input.name());
        graph_->AddGraphInputs(ensure(input.name()));
    }
    for (const auto & initializer : graph.initializer()) {
        auto *                    tensor = ensure(initializer.name());
        ONNX_NAMESPACE::TypeProto type;
        type.mutable_tensor_type()->set_elem_type(initializer.data_type());
        auto * shape = type.mutable_tensor_type()->mutable_shape();
        for (const auto dim : initializer.dims()) {
            shape->add_dim()->set_dim_value(dim);
        }
        const bool constant = model.ir_version() < 4 || !graph_inputs.count(initializer.name());
        if (constant) {
            tensor->SetDeclaredType(std::move(type));
        }
        graph_->AddInitializerData(std::make_shared<const ONNX_NAMESPACE::TensorProto>(initializer), constant);
        if (!graph_inputs.count(initializer.name())) {
            graph_->AddGraphInputs(tensor);
        }
    }
    for (const auto & output : graph.output()) {
        graph_->AddGraphOutputs(ensure(output.name()));
    }
    for (const auto & source : graph.node()) {
        for (const auto & name : source.input()) {
            ensure(name);
        }
        for (const auto & name : source.output()) {
            ensure(name);
        }
        auto & node        = AddNode(source.name(), source.op_type(), { source.input().begin(), source.input().end() },
                                     { source.output().begin(), source.output().end() });
        node.OpDomain()    = source.domain();
        const auto version = graph_->Source().operator_sets.at(source.domain());
        // Fixtures specify the operator version through their domain import.
        node.SetSinceVersion(static_cast<int>(version));
        for (const auto & attr : source.attribute()) {
            node.Attributes()[attr.name()] = attr;
        }
        if (node.OpType() == "QuantizeLinear" || node.OpType() == "DynamicQuantizeLinear" ||
            node.OpType() == "DynamicQuantizeMatMul") {
            graph_->Source().has_activation_quant = true;
        }
    }
    graph_->TopoSort();
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddOrCreateTensor(const std::string & name) {
    if (auto * existing = graph_->GetSpineTensor(name)) {
        return *existing;
    }
    auto   tensor = std::make_unique<::spacemit::framework::SpineTensor>(name);
    auto & ref    = *tensor;
    graph_->AddTensor(std::move(tensor));
    return ref;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddInput(std::string name, ONNX_NAMESPACE::TypeProto type) {
    auto & tensor = AddOrCreateTensor(name);
    tensor.SetDeclaredType(std::move(type));
    graph_->AddGraphInputs(&tensor);
    return tensor;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddInput(std::string name,
                                                                     SpineDims   dims,
                                                                     DLDataType  dtype) {
    auto & tensor = AddTensor(name, std::move(dims), dtype);
    graph_->AddGraphInputs(graph_->GetSpineTensor(name));
    return tensor;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddInitializer(std::string name,
                                                                           SpineDims   dims,
                                                                           DLDataType  dtype) {
    auto & tensor = AddTensor(name, std::move(dims), dtype);
    tensor.SetConstant();
    graph_->AddGraphInitializers(graph_->GetSpineTensor(name));
    return tensor;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddOutput(std::string               name,
                                                                      ONNX_NAMESPACE::TypeProto type) {
    auto & tensor = AddOrCreateTensor(name);
    tensor.SetDeclaredType(std::move(type));
    graph_->AddGraphOutputs(&tensor);
    return tensor;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddOutput(std::string name,
                                                                      SpineDims   dims,
                                                                      DLDataType  dtype) {
    auto & tensor = AddTensor(name, std::move(dims), dtype);
    graph_->AddGraphOutputs(graph_->GetSpineTensor(name));
    return tensor;
}

::spacemit::framework::SpineTensor & SpineGraphTestBuilder::AddTensor(std::string name,
                                                                      SpineDims   dims,
                                                                      DLDataType  dtype) {
    auto & tensor = AddOrCreateTensor(name);
    tensor.SetDim(std::move(dims));
    tensor.SetType(dtype);
    return tensor;
}

::spacemit::framework::SpineNode & SpineGraphTestBuilder::AddNode(std::string              name,
                                                                  std::string              op_type,
                                                                  std::vector<std::string> inputs,
                                                                  std::vector<std::string> outputs) {
    // Validate that all input tensor names exist before mutating the graph.
    for (const auto & input_name : inputs) {
        if (input_name.empty()) {
            continue;
        }
        if (!graph_->GetSpineTensor(input_name)) {
            throw std::invalid_argument("AddNode: input tensor '" + input_name + "' does not exist in graph '" +
                                        graph_->Name() + "'");
        }
    }
    for (const auto & output_name : outputs) {
        if (output_name.empty()) {
            continue;
        }
        if (!graph_->GetSpineTensor(output_name)) {
            throw std::invalid_argument("AddNode: output tensor '" + output_name + "' does not exist in graph '" +
                                        graph_->Name() + "'");
        }
    }

    auto node        = std::make_unique<::spacemit::framework::SpineNode>();
    node->Name()     = name;
    node->OpType()   = op_type;
    node->OpDomain() = "";

    // Wire inputs.
    std::vector<::spacemit::framework::SpineTensor *> input_tensors;
    input_tensors.reserve(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].empty()) {
            input_tensors.push_back(nullptr);
            continue;
        }
        auto * tensor = graph_->GetSpineTensor(inputs[i]);
        input_tensors.push_back(tensor);
    }

    // Wire outputs and set producer.
    std::vector<::spacemit::framework::SpineTensor *> output_tensors;
    output_tensors.reserve(outputs.size());
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].empty()) {
            output_tensors.push_back(nullptr);
            continue;
        }
        auto * tensor = graph_->GetSpineTensor(outputs[i]);
        output_tensors.push_back(tensor);
    }

    // AddNode assigns the index.
    graph_->AddNode(std::move(node));

    // Get the just-added node.
    auto                               nodes      = graph_->GetSpineNodes();
    ::spacemit::framework::SpineNode * spine_node = nodes.back();
    spine_node->Inputs()                          = input_tensors;
    spine_node->Outputs()                         = output_tensors;

    // Set producer for each output tensor.
    for (size_t i = 0; i < output_tensors.size(); ++i) {
        if (output_tensors[i]) {
            output_tensors[i]->SetProducer(::spacemit::framework::SpineNodeArg(spine_node, i, true));
        }
    }

    // Add consumer for each input tensor.
    for (size_t i = 0; i < input_tensors.size(); ++i) {
        if (input_tensors[i]) {
            input_tensors[i]->AddConsumer(::spacemit::framework::SpineNodeArg(spine_node, i, false));
        }
    }

    return *spine_node;
}

void SpineGraphTestBuilder::MarkOutput(std::string tensor_name) {
    auto * tensor = graph_->GetSpineTensor(tensor_name);
    if (!tensor) {
        throw std::invalid_argument("MarkOutput: tensor '" + tensor_name + "' does not exist");
    }
    // Check if already an output.
    auto outputs = graph_->GetGraphOutputs();
    for (auto * out : outputs) {
        if (out == tensor) {
            return;
        }
    }
    graph_->AddGraphOutputs(tensor);
}

std::unique_ptr<::spacemit::framework::SpineGraph> SpineGraphTestBuilder::Build() {
    // Validate topology by running TopoSort.
    graph_->TopoSort();
    return std::move(graph_);
}

}  // namespace spacemit
}  // namespace onnxruntime
