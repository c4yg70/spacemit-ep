// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "core/env.h"

#include "test_ops.h"

#include <stdexcept>

namespace onnxruntime {
namespace spacemit {

using ::spacemit::core::SpineDType;

namespace test {

namespace {
void * test_allocate_helper_func(void * allocator, size_t size) {
    auto * alloc = static_cast<TestAllocator *>(allocator);
    return alloc->Alloc(size);
}

void test_release_helper_func(void * allocator, void * p) {
    auto * alloc = static_cast<TestAllocator *>(allocator);
    alloc->Free(p);
}

void CheckPredictStatus(const absl::Status & status) {
    if (!status.ok()) {
        throw std::runtime_error("Predict failed: " + std::string(status.message()));
    }
}
}  // namespace

SpineOptester::SpineOptester(int num_threads) : num_threads_(num_threads) {
    spine_graph_ = std::make_unique<::spacemit::framework::SpineGraph>(::spacemit::framework::SpineGraph());
    spine_graph_->SetName("test_subgraph");
    allocator_ = std::make_shared<TestCpuAllocator>();
}

SpineOptester::~SpineOptester() {
    if (spine_profile_) {
        try {
            spine_profile_->EndProfiling();
        } catch (...) {
            // TODO : add logging
        }
    }
}

void SpineOptester::CreateExecutor() {
    auto dump_subgraphs = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
                              ::spacemit::core::SPACEMIT_EP_DUMP_SUBGRAPHS, 0) > 0;

    {
        // optimize and export
        if (dump_subgraphs) {
            ONNX_NAMESPACE::ModelProto model_proto;
            model_proto.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
            spine_graph_->ToProto(*model_proto.mutable_graph());
            std::fstream dump(spine_graph_->Name() + ".onnx", std::ios::out | std::ios::trunc | std::ios::binary);
            model_proto.SerializeToOstream(&dump);
        }
    }

    spine_graph_executor_ = std::make_unique<::spacemit::framework::SpineONNXGraphExecutor>(*spine_graph_);
    spine_graph_executor_->SetAllocator(test_allocate_helper_func, test_release_helper_func, allocator_.get());

    spine_graph_executor_->SetThreadNum(num_threads_);

    std::vector<std::string> onnx_input_names(spine_graph_->GetGraphInputs().size());
    std::vector<std::string> onnx_output_names(spine_graph_->GetGraphOutputs().size());
    for (int i = 0; i < onnx_input_names.size(); i++) {
        onnx_input_names[i] = spine_graph_->GetGraphInputs()[i]->Name();
    }
    for (int i = 0; i < onnx_output_names.size(); i++) {
        onnx_output_names[i] = spine_graph_->GetGraphOutputs()[i]->Name();
    }
    spine_graph_executor_->SetOrderedInputs(std::move(onnx_input_names));
    spine_graph_executor_->SetOrderedOutputs(std::move(onnx_output_names));
}

void SpineOptester::EnableProfiling(std::string profile_file_prefix) {
    auto debug_profile_prefix_from_env = ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
        ::spacemit::core::SPACEMIT_EP_DEBUG_PROFILE, "");

    if (!debug_profile_prefix_from_env.empty()) {
        debug_profile_prefix_ = debug_profile_prefix_from_env + "_" + profile_file_prefix;
        enable_profiling_     = true;
    }
}

void SpineOptester::PrepareForRun(
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data) {
    ::spacemit::framework::SpineGraphExecutor::CompileOptions compile_options;
    compile_options.disable_float16_epilogue = GetDisableFp16Epilogue();
    compile_options.enable_blocklayout       = false;
    compile_options.backend_handle           = spert::default_backend();
    auto core_arch_id = SpineCoreArchID(spert::backend_info(compile_options.backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(compile_options.core_arch_info, core_arch_id);

    spine_graph_executor_->SetCompileOptions(compile_options);

    if (enable_profiling_ && spine_profile_ == nullptr) {
        auto profile_file_name = fmt::format("{0}_{1}.json", debug_profile_prefix_,
                                             absl::FormatTime("%Y%m%d_%H%M%S", absl::Now(), absl::LocalTimeZone()));
        spine_profile_         = std::make_unique<::spacemit::core::SpineProfile>(profile_file_name, num_threads_);
        spine_profile_->StartProfiling();
        spine_graph_executor_->SetProfileHandle(spine_profile_.get());
    }

    spine_graph_executor_->Compile(input_data);
}

void SpineOptester::PrepareOutputData(
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data,
    std::vector<uint64_t *> *                                                               magic_number_ptr) {
    constexpr size_t remaining_buffer_size = 16 * 1024;
    const size_t     subgraph_num_outputs  = spine_graph_executor_->GetOrderedOutputs().size();

    output_data.reserve(subgraph_num_outputs);
    output_data.clear();
    if (magic_number_ptr != nullptr) {
        magic_number_ptr->resize(subgraph_num_outputs);
    }

    for (size_t i = 0; i < subgraph_num_outputs; i++) {
        auto & output_name        = spine_graph_executor_->GetOrderedOutputs()[i];
        auto   output_tensor_info = spine_graph_executor_->GetOutputInfo(output_name);
        auto * output_tensor_data = spine_graph_executor_->GetOutput(output_name);
        auto   output_shape       = output_tensor_info.shape;
        size_t shape_numel =
            std::accumulate(output_shape.begin(), output_shape.end(), int64_t{ 1 }, std::multiplies<int64_t>());
        size_t buffer_size = shape_numel * ::spacemit::core::SpineDTypeToBytes(output_tensor_info.data_type);
        if (output_tensor_data->GetBufferRaw() == nullptr || buffer_size > output_tensor_data->GetBufferRawSize()) {
            auto   output_alloc = TestAllocator::MakeUniquePtr<int8_t>(allocator_, buffer_size + remaining_buffer_size);
            void * output_buffer = output_alloc.get();
            if (i >= output_alloc_data_.size()) {
                output_alloc_data_.push_back(std::move(output_alloc));
            } else {
                output_alloc_data_[i].reset(output_alloc.release());
            }

            output_tensor_data->SetBufferRaw(output_buffer, buffer_size);
        }
        output_data.emplace(output_name,
                            ::spacemit::framework::OnnxTensorData(
                                ::spacemit::framework::OnnxTensorInfo(output_tensor_info.data_type, output_shape),
                                output_tensor_data->GetBufferRaw()));
        if (magic_number_ptr != nullptr) {
            auto * output_buffer    = reinterpret_cast<uint8_t *>(output_tensor_data->GetBufferRaw());
            (*magic_number_ptr)[i]  = reinterpret_cast<uint64_t *>(output_buffer + buffer_size);
            *(*magic_number_ptr)[i] = ::spacemit::core::SPINE_MEMORY_CHECK_MAGIC_NUMBER;
        }
    }
}

void SpineOptester::Execute(
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data,  //
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data) {
    PrepareForRun(input_data);

    spine_profile_start_points_ = spine_profile_ ? spine_profile_->StartPoint(0) : ::spacemit::core::GetTimeNow();

    std::vector<uint64_t *> magic_number_ptr;
    PrepareOutputData(output_data, &magic_number_ptr);
    const size_t subgraph_num_outputs = magic_number_ptr.size();

    auto sts = spine_graph_executor_->Predict();
    CheckPredictStatus(sts);

#ifndef SPINE_BENCHMARK_TEST
    for (size_t i = 0; i < subgraph_num_outputs; i++) {
        if (*magic_number_ptr[i] != ::spacemit::core::SPINE_MEMORY_CHECK_MAGIC_NUMBER) {
            ADD_FAILURE() << "magic number : " << *magic_number_ptr[i] << ", memory out of boundary";
        }
    }
#endif

    if (spine_profile_) {
        spine_profile_->EndPoint(::spacemit::core::SpineEventCategory::SESSION_EVENT, "model_session",
                                 spine_profile_start_points_, {}, 0);
    }
}

void SpineOptester::PrepareForPredict(
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data,
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & output_data) {
    PrepareForRun(input_data);
    PrepareOutputData(output_data, nullptr);
    predict_only_prepared_ = true;
}

void SpineOptester::RunPredictOnly(
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> & input_data) {
    std::unique_lock<std::mutex> lock(spine_graph_executor_->GetMutex());

    if (!predict_only_prepared_) {
        throw std::runtime_error("RunPredictOnly called before PrepareForPredict");
    }
    auto start_point = spine_profile_ ? spine_profile_->StartPoint(0) : ::spacemit::core::GetTimeNow();
    auto sts         = spine_graph_executor_->Predict();
    CheckPredictStatus(sts);
    if (spine_profile_) {
        spine_profile_->EndPoint(::spacemit::core::SpineEventCategory::SESSION_EVENT, "model_session", start_point, {},
                                 0);
    }
}

::spacemit::framework::SpineTensor * SpineOptester::MakeTensor(std::string tensor_name, bool is_input, bool is_output) {
    auto new_tensor = std::make_unique<::spacemit::framework::SpineTensor>(tensor_name);
    spine_tensors_.push_back(new_tensor.get());
    if (is_input) {
        spine_graph_->AddGraphInputs(new_tensor.get());
    } else if (is_output) {
        spine_graph_->AddGraphOutputs(new_tensor.get());
    }
    spine_graph_->AddTensor(std::move(new_tensor));
    return spine_tensors_.back();
}

::spacemit::framework::SpineNode * SpineOptester::MakeNode(
    std::string                                       op_type,
    std::string                                       op_name,        //
    std::vector<::spacemit::framework::SpineTensor *> input_tensors,  //
    size_t                                            output_count) {
    auto new_node        = std::make_unique<::spacemit::framework::SpineNode>();
    new_node->OpType()   = op_type;
    new_node->Name()     = op_name;
    new_node->OpDomain() = "";
    new_node->SetSinceVersion(15);

    std::vector<::spacemit::framework::SpineTensor *> inputs;
    std::vector<::spacemit::framework::SpineTensor *> outputs;

    int64_t input_idx = 0;
    for (auto input_tensor : input_tensors) {
        if (input_tensor != nullptr) {
            input_tensor->AddConsumer(::spacemit::framework::SpineNodeArg(new_node.get(), input_idx, false));
        }
        inputs.push_back(input_tensor);
        input_idx += 1;
    }

    for (int i = 0; i < output_count; i++) {
        auto output = std::make_unique<::spacemit::framework::SpineTensor>(op_name + "_output_" + std::to_string(i));
        output->SetProducer(::spacemit::framework::SpineNodeArg(new_node.get(), i, false));
        outputs.push_back(output.get());
        spine_graph_->AddTensor(std::move(output));
    }

    new_node->Inputs()  = inputs;
    new_node->Outputs() = outputs;

    spine_nodes_.push_back(new_node.get());
    spine_graph_->AddNode(std::move(new_node));

    return spine_nodes_.back();
}

}  // namespace test

}  // namespace spacemit
}  // namespace onnxruntime
