// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "onnx_tensor.h"
#include "onnxruntime_ep_spacemit_env.h"
#include "session.h"
#include <mutex>

namespace spacemit::testing {
namespace {
class OnnxSession final : public Session {
  public:
    explicit OnnxSession(const Options & options) {
        // One process-wide environment must outlive every ORT session.
        static Ort::Env     env(ORT_LOGGING_LEVEL_WARNING, "epc_tools");
        Ort::SessionOptions settings;
        settings.SetIntraOpNumThreads(options.intra_threads);
        settings.SetInterOpNumThreads(1);
        if (options.spacemit) {
            static std::once_flag registration;
            std::call_once(registration, [&] { ::spacemit::RegisterSpacemiTEpLibrary(env); });
            ::spacemit::AppendSpacemiTEpToSessionOptions(env, settings, options.attrs);
        }
        session_ = Ort::Session(env, options.onnx_model.c_str(), settings);
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session_.GetInputCount(); ++i) {
            input_names_.emplace_back(session_.GetInputNameAllocated(i, allocator).get());
            auto type_info = session_.GetInputTypeInfo(i);
            auto info      = type_info.GetTensorTypeAndShapeInfo();
            types_.push_back(info.GetElementType());
            shapes_.push_back(info.GetShape());
        }
        for (size_t i = 0; i < session_.GetOutputCount(); ++i) {
            output_names_.emplace_back(session_.GetOutputNameAllocated(i, allocator).get());
        }
        for (const auto & name : input_names_) {
            in_names_.push_back(name.c_str());
        }
        for (const auto & name : output_names_) {
            out_names_.push_back(name.c_str());
        }
    }

    std::vector<Tensor> Run(const std::vector<Tensor> & inputs) override {
        Require(inputs.size() == input_names_.size(), "ONNX input count mismatch");
        std::vector<Ort::Value> values;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto & tensor = inputs[i];
            Require(tensor.dtype == OnnxDtype(types_[i]) && tensor.shape.size() == shapes_[i].size(),
                    "ONNX input dtype/rank mismatch at input_" + std::to_string(i));
            for (size_t j = 0; j < tensor.shape.size(); ++j) {
                Require(shapes_[i][j] < 0 || shapes_[i][j] == tensor.shape[j], "ONNX input shape mismatch");
            }
            values.push_back(MakeOnnxTensor(tensor));
        }
        auto values_out = session_.Run(Ort::RunOptions{ nullptr }, in_names_.data(), values.data(), values.size(),
                                       out_names_.data(), out_names_.size());
        std::vector<Tensor> outputs;
        for (const auto & value : values_out) {
            outputs.push_back(CopyOnnxTensor(value));
        }
        return outputs;
    }

  private:
    Ort::Session                           session_{ nullptr };
    std::vector<std::string>               input_names_, output_names_;
    std::vector<const char *>              in_names_, out_names_;
    std::vector<ONNXTensorElementDataType> types_;
    std::vector<std::vector<int64_t>>      shapes_;
};
}  // namespace

std::unique_ptr<Session> CreateOnnxSession(const Options & options) {
    return std::make_unique<OnnxSession>(options);
}
}  // namespace spacemit::testing
