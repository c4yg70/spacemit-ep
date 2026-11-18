// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "session.h"
#include "spacemit_epc.h"

namespace spacemit::testing {
namespace {
class EpcSession final : public Session {
  public:
    explicit EpcSession(const Options & options) {
        SpacemitEpcSession * raw = nullptr;
        Check(SpacemitEpcCreate(options.epc_model.c_str(), nullptr, nullptr, &raw, error_, sizeof(error_)));
        session_.reset(raw);
        size_t   inputs = 0, outputs = 0;
        uint32_t grid = 0;
        Check(SpacemitEpcGetInfo(session_.get(), &inputs, &outputs, &grid, error_, sizeof(error_)));
        for (size_t i = 0; i < inputs; ++i) {
            inputs_.push_back(Info(false, i));
        }
        for (size_t i = 0; i < outputs; ++i) {
            outputs_.push_back(Info(true, i));
        }
    }

    std::vector<Tensor> Run(const std::vector<Tensor> & inputs) override {
        Require(inputs.size() == inputs_.size(), "EPC input count mismatch");
        std::vector<SpacemitEpcBuffer> in, out;
        for (size_t i = 0; i < inputs.size(); ++i) {
            Require(inputs[i].dtype == inputs_[i].dtype && inputs[i].shape == inputs_[i].shape,
                    "EPC input dtype/shape mismatch at input_" + std::to_string(i));
            in.push_back({ const_cast<uint8_t *>(inputs[i].data.data()), inputs[i].data.size() });
        }
        auto outputs = outputs_;
        for (auto & tensor : outputs) {
            tensor.data.resize(ElementCount(tensor.shape) * ElementSize(tensor.dtype));
            out.push_back({ tensor.data.data(), tensor.data.size() });
        }
        Check(SpacemitEpcRun(session_.get(), in.data(), in.size(), out.data(), out.size(), error_, sizeof(error_)));
        return outputs;
    }

  private:
    void Check(int status) { Require(status == 0, std::string("EPC: ") + error_); }

    Tensor Info(bool output, size_t index) {
        SpacemitEpcTensorInfo info{};
        Check(SpacemitEpcGetTensorInfo(session_.get(), output, index, &info, error_, sizeof(error_)));
        static const char * const types[] = { "", "f16", "f32", "i8", "u8", "i16", "i32", "i64", "f64" };
        Require(info.dtype > 0 && info.dtype < sizeof(types) / sizeof(types[0]), "Unsupported EPC dtype");
        Tensor tensor{ types[info.dtype], std::vector<int64_t>(info.shape, info.shape + info.rank), {} };
        Require(ElementCount(tensor.shape) <= SIZE_MAX / ElementSize(tensor.dtype) &&
                    ElementCount(tensor.shape) * ElementSize(tensor.dtype) == info.bytes,
                "Invalid EPC tensor bytes");
        return tensor;
    }

    std::unique_ptr<SpacemitEpcSession, decltype(&SpacemitEpcDestroy)> session_{ nullptr, SpacemitEpcDestroy };
    std::vector<Tensor>                                                inputs_, outputs_;
    char                                                               error_[4096]{};
};
}  // namespace

std::unique_ptr<Session> CreateEpcSession(const Options & options) {
    return std::make_unique<EpcSession>(options);
}
}  // namespace spacemit::testing
