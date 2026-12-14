// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "framework/spine_graph_executor.h"

#include "spacemit_ep_core.h"

namespace spacemit::framework {
namespace {
// Legacy DLTensor callers may pass a byte buffer for a logical BOOL port.
// The reverse direction would silently reinterpret numeric UINT8 data.
bool MatchesPortDType(DLDataType logical, DLDataType carrier) {
    return logical == carrier || (logical == core::dtype::kBool && carrier == core::dtype::kUInt8);
}

// The caller has validated shape and byte size through SpineTensorInfo.
bool HasCompactStrides(const DLTensor & tensor, int64_t numel) {
    if (!tensor.strides || numel == 0) {
        return true;
    }
    int64_t stride = 1;
    for (int32_t axis = tensor.ndim; axis-- > 0;) {
        if (tensor.shape[axis] > 1 && tensor.strides[axis] != stride) {
            return false;
        }
        stride *= tensor.shape[axis];
    }
    return true;
}
}  // namespace

SpineGraphExecutor::SpineGraphExecutor(std::unique_ptr<SpineGraph> graph, const SpineExecutorOptions & options) :
    subgraph_(std::move(graph)),
    options_(options) {
    SPINE_EXPECT(subgraph_, "executor requires a graph");
    SPINE_EXPECT(options_.num_threads > 0 && options_.backend_handle.valid(), "invalid executor runtime options");
    SPINE_EXPECT((options_.allocate == nullptr) == (options_.release == nullptr), "allocator callbacks must be paired");
    std::vector<std::string> names;
    for (auto * tensor : subgraph_->GetGraphInputs()) {
        names.push_back(tensor ? tensor->Name() : std::string{});
    }
    SetOrderedInputs(std::move(names));
    names.clear();
    for (auto * tensor : subgraph_->GetGraphOutputs()) {
        names.push_back(tensor ? tensor->Name() : std::string{});
    }
    SetOrderedOutputs(std::move(names));
}

SpineGraphExecutor::~SpineGraphExecutor() = default;

void SpineGraphExecutor::SetOrderedInputs(std::vector<std::string> names) {
    ordered_inputs_ = std::move(names);
    runtime_input_bindings_.clear();
    for (size_t index = 0; index < ordered_inputs_.size(); ++index) {
        const auto & name = ordered_inputs_[index];
        if (name.empty() || !subgraph_->GetSpineTensor(name)) {
            continue;
        }
        const auto * init = subgraph_->GetInitializer(name);
        auto         it   = graph_inputs_.find(name);
        if (it == graph_inputs_.end()) {
            auto tensor = std::make_unique<SpineGraphIOTensor>();
            if (init) {
                tensor->Reset(init->GetTensorInfo(), const_cast<char *>(init->RawData().data()));
            }
            it = graph_inputs_.emplace(name, std::move(tensor)).first;
        }
        // Immutable payloads are already bound; only runtime/default inputs
        // participate in per-inference metadata and address updates.
        if (!init || !init->is_constant) {
            runtime_input_bindings_.push_back({ index, it->second.get() });
        }
    }
}

void SpineGraphExecutor::SetOrderedOutputs(std::vector<std::string> names) {
    ordered_outputs_ = std::move(names);
    for (const auto & name : ordered_outputs_) {
        if (!graph_outputs_.count(name)) {
            graph_outputs_.emplace(name, std::make_unique<SpineGraphIOTensor>());
        }
    }
}

bool SpineGraphExecutor::IsInitializerTensor(const std::string & name) const {
    const auto * init = subgraph_->GetInitializer(name);
    return init && init->is_constant;
}

void SpineGraphExecutor::BindInputs(const std::vector<const DLTensor *> & inputs) {
    SPINE_EXPECT(inputs.size() == ordered_inputs_.size(), "graph input slot count mismatch");
    for (const auto & binding : runtime_input_bindings_) {
        const auto   i           = binding.index;
        const auto & name        = ordered_inputs_[i];
        auto &       destination = *binding.tensor;
        if (!inputs[i]) {
            if (const auto * init = subgraph_->GetInitializer(name)) {
                destination.Reset(init->GetTensorInfo(), const_cast<char *>(init->RawData().data()));
            } else {
                destination.Clear();
            }
            continue;
        }
        const auto & source = *inputs[i];
        SPINE_EXPECT(core::IsHostTensor(source) && source.ndim >= 0 && (source.ndim == 0 || source.shape),
                     "invalid input descriptor {}", name);
        core::SpineDims shape;
        if (source.ndim) {
            shape.assign(source.shape, source.shape + source.ndim);
        }
        const auto type = subgraph_->GetSpineTensor(name)->Type();
        SPINE_EXPECT(MatchesPortDType(type, source.dtype), "input dtype mismatch for {}", name);
        SpineTensorInfo info(type, std::move(shape));
        const auto      count = info.ElementCount();
        SPINE_EXPECT(count >= 0, "unresolved graph input {}", name);
        SPINE_EXPECT(HasCompactStrides(source, count), "noncompact graph input {}", name);
        SPINE_EXPECT(count == 0 || source.data, "input {} has no storage", name);
        destination.Reset(std::move(info), source.data);
    }
}

void SpineGraphExecutor::BindOutputs(const std::vector<const DLTensor *> & outputs) {
    SPINE_EXPECT(outputs.size() == ordered_outputs_.size(), "graph output slot count mismatch");
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto & tensor = Output(ordered_outputs_[i]);
        SPINE_EXPECT(tensor.IsPresent() && outputs[i], "graph output {} is not inferred or bound", ordered_outputs_[i]);
        const auto & view = *outputs[i];
        const auto & info = tensor.Info();
        SPINE_EXPECT(
            core::IsHostTensor(view) && MatchesPortDType(info.dtype, view.dtype) && view.ndim == tensor.View().ndim,
            "output dtype/rank mismatch");
        for (int64_t axis = 0; axis < view.ndim; ++axis) {
            SPINE_EXPECT(view.shape && view.shape[axis] == info.shape[axis], "output shape mismatch");
        }
        const auto count = info.ElementCount();
        SPINE_EXPECT(HasCompactStrides(view, count), "noncompact graph output");
        SPINE_EXPECT(count == 0 || view.data, "output has no storage");
        tensor.SetBufferRaw(view.data, static_cast<size_t>(info.GetMemSize()));
    }
}

SpineGraphIOTensor & SpineGraphExecutor::Input(const std::string & name) const {
    const auto it = graph_inputs_.find(name);
    SPINE_EXPECT(it != graph_inputs_.end(), "unknown graph input {}", name);
    return *it->second;
}

SpineGraphIOTensor & SpineGraphExecutor::Output(const std::string & name) const {
    const auto it = graph_outputs_.find(name);
    SPINE_EXPECT(it != graph_outputs_.end(), "unknown graph output {}", name);
    return *it->second;
}

const DLTensor & SpineGraphExecutor::GetOutputInfo(size_t index) const {
    auto & output = Output(ordered_outputs_.at(index));
    SPINE_EXPECT(output.IsPresent(), "output shape has not been inferred");
    return output.View();
}

const SpineTensorInfo & SpineGraphExecutor::GetOutputInfo(const std::string & name) const {
    auto & output = Output(name);
    SPINE_EXPECT(output.IsPresent(), "output shape has not been inferred");
    return output.Info();
}

SpineGraphIOTensor * SpineGraphExecutor::GetOutput(const std::string & name) const {
    return &Output(name);
}

std::vector<int64_t> SpineGraphExecutor::InputSignature() const {
    std::vector<int64_t> key;
    for (const auto & binding : runtime_input_bindings_) {
        const auto & input = *binding.tensor;
        key.push_back(input.IsPresent());
        if (!input.IsPresent()) {
            continue;
        }
        const auto & info = input.Info();
        key.push_back(core::DTypeKey(info.dtype));
        key.push_back(info.shape.size());
        key.insert(key.end(), info.shape.begin(), info.shape.end());
    }
    return key;
}

void SpineGraphExecutor::MaybeDumpSubgraph() const {
    if (!options_.enable_graph_dump) {
        return;
    }
    const auto directory = options_.dump_tensors_prefix.empty() ? std::filesystem::path(".") :
                                                                  std::filesystem::path(options_.dump_tensors_prefix);
    std::filesystem::create_directories(directory);
    subgraph_->DumpGraph((directory / (utils::SanitizeFileName(GetGraphName()) + ".onnx")).string(), true);
}
}  // namespace spacemit::framework
