// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "session.h"
#include "spacemit_epc.h"

#include <cstring>
#include <new>

namespace spacemit::testing {
namespace {
const char * NpyDType(DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat16):
            return "f16";
        case core::DTypeKey(core::dtype::kFloat32):
            return "f32";
        case core::DTypeKey(core::dtype::kFloat64):
            return "f64";
        case core::DTypeKey(core::dtype::kInt8):
            return "i8";
        case core::DTypeKey(core::dtype::kUInt8):
            return "u8";
        case core::DTypeKey(core::dtype::kInt16):
            return "i16";
        case core::DTypeKey(core::dtype::kInt32):
            return "i32";
        case core::DTypeKey(core::dtype::kInt64):
            return "i64";
        default:
            throw std::runtime_error("Unsupported EPC dtype " + core::DTypeName(dtype));
    }
}

struct AlignedDelete {
    void operator()(void * data) const noexcept {
        ::operator delete(data, std::align_val_t(core::kSpineMemoryAlignment));
    }
};

struct Port {
    Tensor                               metadata;
    DLTensor                             view;
    std::unique_ptr<void, AlignedDelete> storage;
};

class EpcSession final : public Session {
  public:
    explicit EpcSession(const Options & options) {
        Require(SpacemitEpcAbiVersion() == SPACEMIT_EPC_ABI_VERSION, "Unsupported EPC runtime ABI");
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
        std::vector<DLTensor> in, out;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto & port  = inputs_[i];
            const auto   bytes = ElementCount(port.metadata.shape) * ElementSize(port.metadata.dtype);
            Require(inputs[i].dtype == port.metadata.dtype && inputs[i].shape == port.metadata.shape &&
                        inputs[i].data.size() == bytes,
                    "EPC input metadata or size mismatch at input_" + std::to_string(i));
            std::memcpy(port.view.data, inputs[i].data.data(), bytes);
            in.push_back(port.view);
        }
        for (const auto & port : outputs_) {
            out.push_back(port.view);
        }
        Check(SpacemitEpcRun(session_.get(), in.data(), in.size(), out.data(), out.size(), error_, sizeof(error_)));
        std::vector<Tensor> outputs;
        for (const auto & port : outputs_) {
            const auto   bytes  = ElementCount(port.metadata.shape) * ElementSize(port.metadata.dtype);
            auto         tensor = port.metadata;
            const auto * data   = static_cast<const uint8_t *>(port.view.data);
            tensor.data.assign(data, data + bytes);
            outputs.push_back(std::move(tensor));
        }
        return outputs;
    }

  private:
    void Check(int status) { Require(status == 0, std::string("EPC: ") + error_); }

    Port Info(bool output, size_t index) {
        SpineTensorDesc info{};
        Check(SpacemitEpcGetTensorInfo(session_.get(), output, index, &info, error_, sizeof(error_)));
        Require(info.Rank() > 0 && info.Shape(), "Invalid EPC tensor shape");
        Tensor tensor{
            NpyDType(info.DataType()), { info.Shape(), info.Shape() + info.Rank() },
             {}
        };
        Require(ElementCount(tensor.shape) <= SIZE_MAX / ElementSize(tensor.dtype) &&
                    ElementCount(tensor.shape) * ElementSize(tensor.dtype) == info.bytes,
                "Invalid EPC tensor bytes");
        Require(info.alignment == core::kSpineMemoryAlignment, "Unsupported EPC tensor alignment");
        std::unique_ptr<void, AlignedDelete> storage(::operator new(info.bytes, std::align_val_t(info.alignment)));
        info.mem.data = storage.get();
        return { std::move(tensor), info.mem, std::move(storage) };
    }

    std::unique_ptr<SpacemitEpcSession, decltype(&SpacemitEpcDestroy)> session_{ nullptr, SpacemitEpcDestroy };
    std::vector<Port>                                                  inputs_, outputs_;
    char                                                               error_[4096]{};
};
}  // namespace

std::unique_ptr<Session> CreateEpcSession(const Options & options) {
    return std::make_unique<EpcSession>(options);
}
}  // namespace spacemit::testing
