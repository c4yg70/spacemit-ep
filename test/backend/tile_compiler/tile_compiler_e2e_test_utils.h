// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/default_legacy_backend.h"
#include "backend/spine_graph_backend_partitioner.h"
#include "backend/tile_compiler_backend.h"
#include "core/env.h"
#include "executor/spine_onnx_graph_executor.h"
#include "spert.hpp"
#include "spine_kernel_artifacts.h"
#include "spine_model_test_builder.h"
#include "tile_compiler_qdq_reference.h"
#include "tile_compiler_test_env.h"
#include <onnxruntime_cxx_api.h>

namespace onnxruntime::spacemit::test_helpers {

using ModelBuilder                          = std::unique_ptr<::spacemit::framework::SpineGraph> (*)(ModelPrecision);
using InitializerData                       = std::unordered_map<std::string, std::vector<uint8_t>>;
inline constexpr int kE2EThreadCounts[]     = { 1, 2, 4, 8 };
// Sentinel for "leave the tile compiler's compile fan-out at its EP default"
// (0 = auto = max(1, hardware_concurrency() / 4)).
inline constexpr int kDefaultCompileThreads = -1;

// Select the tested arithmetic model from the same backend metadata as the
// runner's public kernel dispatch. Never choose an oracle by observed outputs.
inline PublicMulRounding SelectedPublicMulRounding() {
    const auto       backend = spert::default_backend();
    const auto       arch    = SpineCoreArchID(spert::backend_info(backend).core_arch_id);
    SpineArchInfoDef info{ .value = 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(info, arch);
    const int  i8       = static_cast<int>(::cinn::backends::SpeKernelDType::kInt8);
    const auto selected = ::cinn::backends::SelectSpeBinaryQuantizeNs(
        info.value, i8, i8, i8, ::cinn::backends::SpeKernelBinaryOpId("pd_op.multiply"), false);
    if (selected.scope != ::cinn::backends::SpeKernelScope::kSpeKernel) {
        throw std::invalid_argument("EfficientNet reference requires the public Mul artifact");
    }
    switch (selected.arch) {
        case ::cinn::backends::SpeKernelArch::kScalar:
            return PublicMulRounding::kScalarRne;
        case ::cinn::backends::SpeKernelArch::kRvv:
            return PublicMulRounding::kRvvRnu;
        default:
            throw std::invalid_argument("EfficientNet reference has no model for selected public Mul artifact");
    }
}

// Dense HP dispatch is independent of the public binary Mul rounding mode.
inline DenseHpArithmetic SelectedDenseHpArithmetic() {
    const auto       backend = spert::default_backend();
    const auto       arch    = SpineCoreArchID(spert::backend_info(backend).core_arch_id);
    SpineArchInfoDef info{ .value = 0 };
    SpineCoreInfo::GetSpineCoreArchInfo(info, arch);
    const int  i8       = static_cast<int>(::cinn::backends::SpeKernelDType::kInt8);
    const auto selected = ::cinn::backends::SelectSpeMmt4dQuantizeNs(info.value, i8, i8, i8, 32, 32, 16,
                                                                     EPILOGUE_TYPE_HP_ADD_BIAS_MINMAXCLIP_REQUANT);
    if (selected.arch == ::cinn::backends::SpeKernelArch::kIme2) {
        return DenseHpArithmetic::kHalfCompute;
    }
    if (selected.arch != ::cinn::backends::SpeKernelArch::kScalar) {
        throw std::invalid_argument("EfficientNet reference has no model for selected dense HP artifact");
    }
#if defined(__riscv) && defined(__riscv_zfh)
    return DenseHpArithmetic::kHalfCompute;
#else
    return DenseHpArithmetic::kFloatCompute;
#endif
}

inline std::vector<uint8_t> PatternBuffer(size_t                       count,
                                          ::spacemit::core::SpineDType dtype,
                                          float                        minimum = -0.7f,
                                          float                        maximum = -0.2f,
                                          size_t                       phase   = 0) {
    if (dtype != ::spacemit::core::SpineDType::kFloat32 && dtype != ::spacemit::core::SpineDType::kFloat16) {
        throw std::invalid_argument("Integer fixture data requires typed initializer payloads");
    }
    std::vector<uint8_t> bytes(count * ::spacemit::core::SpineDTypeToBytes(dtype));
    for (size_t i = 0; i < count; ++i) {
        const float value = minimum + (maximum - minimum) * static_cast<float>((i + phase) % 17) / 16.f;
        if (dtype == ::spacemit::core::SpineDType::kFloat16) {
            const uint16_t half = Ort::Float16_t(value).val;
            std::memcpy(bytes.data() + i * sizeof(half), &half, sizeof(half));
        } else {
            std::memcpy(bytes.data() + i * sizeof(value), &value, sizeof(value));
        }
    }
    return bytes;
}

inline std::vector<float> BufferToFloat(const std::vector<uint8_t> & bytes, ::spacemit::core::SpineDType dtype) {
    if (dtype != ::spacemit::core::SpineDType::kFloat32 && dtype != ::spacemit::core::SpineDType::kFloat16 &&
        dtype != ::spacemit::core::SpineDType::kInt8) {
        throw std::invalid_argument("Unsupported model boundary type");
    }
    std::vector<float> values(bytes.size() / ::spacemit::core::SpineDTypeToBytes(dtype));
    for (size_t i = 0; i < values.size(); ++i) {
        if (dtype == ::spacemit::core::SpineDType::kInt8) {
            // Preserve signed codes for exact comparisons; this is not DQ.
            int8_t code;
            std::memcpy(&code, bytes.data() + i, sizeof(code));
            values[i] = static_cast<float>(code);
        } else if (dtype == ::spacemit::core::SpineDType::kFloat16) {
            uint16_t half;
            std::memcpy(&half, bytes.data() + i * sizeof(half), sizeof(half));
            values[i] = Ort::Float16_t::FromBits(half).ToFloat();
        } else {
            std::memcpy(&values[i], bytes.data() + i * sizeof(float), sizeof(float));
        }
    }
    return values;
}

// Source topology belongs to spine_model_test_builder; this class only owns
// deterministic execution bytes. The executor must die before these buffers.
class E2EModelData {
  public:
    E2EModelData(::spacemit::framework::SpineGraph & graph,
                 ModelPrecision                      precision,
                 const InitializerData &             overrides       = {},
                 const InitializerData &             input_overrides = {}) :
        storage(std::make_shared<::spacemit::framework::SpineGraphExecutor::InitializerStorage>()) {
        if (precision == ModelPrecision::kQdqInt8) {
            initializers = BuildQdqModelInitializerData(graph);
        }
        for (auto * tensor : graph.GetGraphInputs()) {
            auto &     bytes    = input_bytes_[tensor->Name()];
            const auto supplied = input_overrides.find(tensor->Name());
            // Integer runtime inputs need explicit typed bytes. Do not route
            // them through the floating-point pattern generator.
            bytes               = supplied == input_overrides.end() ?
                                      PatternBuffer(::spacemit::core::ShapeSize(tensor->Dim()), tensor->Type()) :
                                      supplied->second;
            const ::spacemit::framework::OnnxTensorInfo info(tensor->Type(), tensor->Dim());
            if (static_cast<size_t>(info.GetMemSize()) != bytes.size()) {
                throw std::invalid_argument("Fixture input byte count mismatch");
            }
            inputs.emplace(tensor->Name(), ::spacemit::framework::OnnxTensorData(info, bytes.data()));
        }
        for (auto * tensor : graph.GetGraphInitializers()) {
            const auto override_data = overrides.find(tensor->Name());
            if (override_data != overrides.end()) {
                initializers[tensor->Name()] = override_data->second;
            } else if (precision != ModelPrecision::kQdqInt8) {
                if (tensor->Type() == ::spacemit::core::SpineDType::kInt8) {
                    auto & bytes = initializers[tensor->Name()];
                    bytes.resize(::spacemit::core::ShapeSize(tensor->Dim()));
                    for (size_t i = 0; i < bytes.size(); ++i) {
                        bytes[i] = static_cast<uint8_t>(static_cast<int>(i % 13) - 6);
                    }
                } else {
                    // Mixed-sign, bounded weights keep Conv/Relu paths observable
                    // without a second fixture of the same graph structure.
                    float minimum = -0.125f, maximum = 0.125f;
                    if (tensor->Name() == "clip_min") {
                        minimum = maximum = 0.f;
                    }
                    if (tensor->Name() == "clip_max") {
                        minimum = maximum = 6.f;
                    }
                    initializers[tensor->Name()] =
                        PatternBuffer(::spacemit::core::ShapeSize(tensor->Dim()), tensor->Type(), minimum, maximum, 7);
                }
            }
            auto & bytes = initializers.at(tensor->Name());
            auto   value = std::make_shared<::spacemit::framework::OnnxTensorData>(
                ::spacemit::framework::OnnxTensorInfo(tensor->Type(), tensor->Dim()), bytes.data());
            if (static_cast<size_t>(value->tensor_info.GetMemSize()) != bytes.size()) {
                throw std::invalid_argument("Fixture initializer byte count mismatch");
            }
            value->SetConstant();
            storage->tensors[tensor->Name()] = std::move(value);
        }
    }

    InitializerData                                                                       initializers;
    ::spacemit::framework::SpineGraphExecutor::InitializerStorageHandle                   storage;
    ::spacemit::utils::spine_hash_map<std::string, ::spacemit::framework::OnnxTensorData> inputs;

  private:
    InitializerData input_bytes_;
};

inline void DumpModel(::spacemit::framework::SpineGraph & graph,
                      const InitializerData &             data,
                      const std::string &                 path) {
    ONNX_NAMESPACE::ModelProto model;
    model.set_ir_version(ONNX_NAMESPACE::Version::IR_VERSION);
    model.add_opset_import()->set_version(13);
    graph.ToProto(*model.mutable_graph());
    for (auto * tensor : graph.GetGraphInitializers()) {
        auto * initializer = model.mutable_graph()->add_initializer();
        initializer->set_name(tensor->Name());
        initializer->set_data_type(
            tensor->Type() == ::spacemit::core::SpineDType::kInt8    ? ONNX_NAMESPACE::TensorProto_DataType_INT8 :
            tensor->Type() == ::spacemit::core::SpineDType::kInt64   ? ONNX_NAMESPACE::TensorProto_DataType_INT64 :
            tensor->Type() == ::spacemit::core::SpineDType::kFloat16 ? ONNX_NAMESPACE::TensorProto_DataType_FLOAT16 :
                                                                       ONNX_NAMESPACE::TensorProto_DataType_FLOAT);
        for (auto dim : tensor->Dim()) {
            initializer->add_dims(dim);
        }
        const auto & bytes = data.at(tensor->Name());
        initializer->set_raw_data(bytes.data(), bytes.size());
    }
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    std::ofstream stream(path, std::ios::binary);
    if (!model.SerializeToOstream(&stream) || !stream) {
        throw std::runtime_error("Cannot export model: " + path);
    }
}

// Owns the artifact stem of one test case and routes it to the dump sinks the
// caller actually asked for, so a plain run writes nothing:
//
//   Path()      -- model snapshot and per-tensor group dumps; empty unless
//                  TILE_COMPILER_TEST_DUMP_TENSORS is on.
//   IrPrefix()  -- PIR / lowered IR / EmitC dumps; empty unless
//                  TILE_COMPILER_TEST_DUMP_IR is on.
//
// SPACEMIT_EP_DUMP_PREFIX is the tile compiler's IR dump stem, so it is only
// set for the IR switch; the tensor path travels to the executor by argument.
class ScopedDumpPrefix {
  public:
    explicit ScopedDumpPrefix(const std::string & name) {
        const bool dump_ir      = TileCompilerTestDumpIr();
        const bool dump_tensors = TileCompilerTestDumpTensors();
        if (!dump_ir && !dump_tensors) {
            return;
        }
        if (const char * previous = std::getenv(::spacemit::core::SPACEMIT_EP_DUMP_PREFIX)) {
            previous_ = previous;
        }
        path_ = ::spacemit::utils::ResolveSpacemitEpDumpPath((std::filesystem::path(".dump") / name).string(), name);
        if (dump_ir) {
            if (::setenv(::spacemit::core::SPACEMIT_EP_DUMP_PREFIX, path_.c_str(), 1) != 0) {
                throw std::runtime_error("Cannot configure model dump prefix");
            }
            prefix_set_ = true;
        }
    }

    ~ScopedDumpPrefix() {
        if (!prefix_set_) {
            return;
        }
        if (previous_) {
            ::setenv(::spacemit::core::SPACEMIT_EP_DUMP_PREFIX, previous_->c_str(), 1);
        } else {
            ::unsetenv(::spacemit::core::SPACEMIT_EP_DUMP_PREFIX);
        }
    }

    std::string Path() const { return TileCompilerTestDumpTensors() ? path_ : std::string(); }

    std::string IrPrefix() const { return TileCompilerTestDumpIr() ? path_ : std::string(); }

  private:
    std::optional<std::string> previous_;
    std::string                path_;
    bool                       prefix_set_ = false;
};

class E2EModelRunner {
  public:
    E2EModelRunner(ModelBuilder        builder,
                   ModelPrecision      precision,
                   bool                use_tile,
                   int                 threads,
                   const std::string & dump_prefix     = "",
                   int                 compile_threads = kDefaultCompileThreads) :
        E2EModelRunner(builder(precision), precision, use_tile, threads, dump_prefix, {}, {}, compile_threads) {}

    E2EModelRunner(std::unique_ptr<::spacemit::framework::SpineGraph> graph,
                   ModelPrecision                                     precision,
                   bool                                               use_tile,
                   int                                                threads,
                   const std::string &                                dump_prefix           = "",
                   const InitializerData &                            initializer_overrides = {},
                   const InitializerData &                            input_overrides       = {},
                   int                                                compile_threads       = kDefaultCompileThreads) :
        graph_(std::move(graph)) {
        if (!graph_) {
            throw std::invalid_argument("Model builder returned no graph");
        }
        if (::setenv(kSpertStackBytesEnv, kTileCompilerTestStackBytes, 0) != 0) {
            throw std::runtime_error("Cannot configure compiler coroutine stack");
        }
        data_ = std::make_unique<E2EModelData>(*graph_, precision, initializer_overrides, input_overrides);
        if (use_tile && threads == 1 && !dump_prefix.empty()) {
            DumpModel(*graph_, data_->initializers, dump_prefix + ".onnx");
        }
        const std::vector<::spacemit::backend::SpineImplBackend *> backends =
            use_tile ? std::vector<::spacemit::backend::SpineImplBackend *>{ &tile_backend_, &default_backend_ } :
                       std::vector<::spacemit::backend::SpineImplBackend *>{ &default_backend_ };
        ::spacemit::backend::SpineGraphBackendPartitioner(backends).Apply(*graph_);
        executor_ = std::make_unique<::spacemit::framework::SpineONNXGraphExecutor>(*graph_, data_->storage);
        executor_->SetAllocator(Allocate, Free, nullptr);
        executor_->SetThreadNum(threads);
        executor_->SetOrderedInputs(Names(graph_->GetGraphInputs()));
        executor_->SetOrderedOutputs(Names(graph_->GetGraphOutputs()));
        ::spacemit::framework::SpineGraphExecutor::CompileOptions options;
        options.backend_handle = spert::default_backend();
        const auto arch        = SpineCoreArchID(spert::backend_info(options.backend_handle).core_arch_id);
        SpineCoreInfo::GetSpineCoreArchInfo(options.core_arch_info, arch);
        if (compile_threads >= 0) {
            options.tile_compiler_compile_threads = static_cast<uint32_t>(compile_threads);
        }
        if (!dump_prefix.empty()) {
            executor_->SetDumpTensorsPrefix(dump_prefix + "_threads_" + std::to_string(threads));
            options.enable_group_dump = true;
        }
        executor_->SetCompileOptions(options);
        executor_->Compile(data_->inputs);
        const auto outputs = graph_->GetGraphOutputs();
        if (outputs.empty()) {
            throw std::invalid_argument("Typical models require at least one output");
        }
        for (const auto * tensor : outputs) {
            auto * output = executor_->GetOutput(tensor->Name());
            if (!output) {
                throw std::runtime_error("Compiled model has no output");
            }
            output_dtypes_.push_back(output->tensor_info.data_type);
        }
        RebindOutputBuffers(0);
    }

    void Predict() {
        if (!executor_->Predict().ok()) {
            throw std::runtime_error("Model Predict failed");
        }
    }

    // Allocate while old outputs are still alive so every Predict can receive
    // distinct poisoned caller buffers, independently of persistent init data.
    void RebindOutputBuffers(uint8_t poison) {
        std::vector<std::vector<uint8_t>> fresh;
        for (const auto * tensor : graph_->GetGraphOutputs()) {
            auto * output = executor_->GetOutput(tensor->Name());
            fresh.emplace_back(output->tensor_info.GetMemSize(), poison);
            output->SetBufferRaw(fresh.back().data(), fresh.back().size());
        }
        output_ = std::move(fresh);
    }

    // Caller owns bytes through Predict. Keep shape/dtype fixed while changing
    // the actual allocation so a cached first-run input pointer cannot pass.
    void RebindInputBuffer(const std::string & name, std::vector<uint8_t> & bytes) {
        if (bytes.size() != static_cast<size_t>(data_->inputs.at(name).tensor_info.GetMemSize())) {
            throw std::invalid_argument("Rebound input byte count mismatch");
        }
        executor_->SetInputBuffer(name, bytes.data());
    }

    // Caller owns the allocation through Predict and reads its logical slice
    // directly; OutputBytes/OutputFloats continue to expose runner-owned data.
    void RebindOutputBuffer(size_t index, void * buffer, size_t logical_bytes) {
        auto * output = executor_->GetOutput(graph_->GetGraphOutputs().at(index)->Name());
        if (!buffer || logical_bytes != static_cast<size_t>(output->tensor_info.GetMemSize())) {
            throw std::invalid_argument("Rebound output byte count mismatch");
        }
        output->SetBufferRaw(buffer, logical_bytes);
    }

    size_t OutputCount() const { return output_.size(); }

    const std::vector<uint8_t> & OutputBytes(size_t index = 0) const { return output_.at(index); }

    std::vector<float> OutputFloats(size_t index = 0) const {
        return BufferToFloat(output_.at(index), output_dtypes_.at(index));
    }

    ::spacemit::core::SpineDType OutputDtype(size_t index = 0) const { return output_dtypes_.at(index); }

    bool HasOnlyCinnRegions(size_t expected_count) const {
        const auto nodes = graph_->GetSpineNodes();
        return expected_count > 0 && nodes.size() == expected_count &&
               std::all_of(nodes.begin(), nodes.end(), [](const auto * node) { return node->OpType() == "CINN"; });
    }

    bool IsSingleCinnRegion() const { return HasOnlyCinnRegions(1); }

  private:
    static void * Allocate(void *, size_t size) {
        constexpr size_t alignment = 64;
        void *           result    = nullptr;
        return ::posix_memalign(&result, alignment, size) == 0 ? result : nullptr;
    }

    static void Free(void *, void * buffer) { std::free(buffer); }

    static std::vector<std::string> Names(const std::vector<::spacemit::framework::SpineTensor *> & tensors) {
        std::vector<std::string> names;
        for (auto * tensor : tensors) {
            names.push_back(tensor->Name());
        }
        return names;
    }

    std::unique_ptr<::spacemit::framework::SpineGraph>             graph_;
    ::spacemit::backend::DefaultImplBackend                        default_backend_;
    ::spacemit::backend::TileCompilerBackend                       tile_backend_;
    std::unique_ptr<E2EModelData>                                  data_;
    std::vector<std::vector<uint8_t>>                              output_;
    std::vector<::spacemit::core::SpineDType>                      output_dtypes_;
    std::unique_ptr<::spacemit::framework::SpineONNXGraphExecutor> executor_;
};

}  // namespace onnxruntime::spacemit::test_helpers
