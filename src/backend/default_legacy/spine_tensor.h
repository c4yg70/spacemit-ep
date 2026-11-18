// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "backend/default_legacy/impl/spine_kernel_def.h"
#include "framework/spine_graph.h"
#include "framework/spine_tensor_info.h"
#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::operators {
class SpineDefaultLegacyGraphExecutor;
}  // namespace spacemit::operators

namespace spacemit::operators {

class SpineDefaultLegacyGraphExecutor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineTensor;

using OnnxTensorInfo = ::spacemit::framework::SpineTensorInfo;

struct OnnxTensorBufferHolder {
    OnnxTensorBufferHolder(void * buffer_in = nullptr, size_t buffer_size_in = 0) :
        buffer(buffer_in),
        buffer_size(buffer_size_in) {};

    OnnxTensorBufferHolder(const OnnxTensorBufferHolder & other) :
        buffer(other.buffer),
        buffer_size(other.buffer_size),
        buffer_use_count(other.buffer_use_count) {};

    OnnxTensorBufferHolder & operator=(const OnnxTensorBufferHolder & other) {
        if (this != &other) {
            buffer           = other.buffer;
            buffer_size      = other.buffer_size;
            buffer_use_count = other.buffer_use_count;
        }
        return *this;
    }

    void * buffer{ nullptr };
    size_t buffer_size{ 0 };
    size_t buffer_use_count{ 0 };
};

struct OnnxTensorData {
    explicit OnnxTensorData() : dominator_(this) {};

    explicit OnnxTensorData(const OnnxTensorInfo & tensor_info,
                            void *                 buffer    = nullptr,
                            SpineTensor *          tensor_in = nullptr) :
        tensor_info(tensor_info),
        dominator_(this),
        tensor_(tensor_in) {
        if (buffer) {
            buffer_holder = std::make_shared<OnnxTensorBufferHolder>(buffer, tensor_info.GetMemSize());
        }
    };

    OnnxTensorData(const OnnxTensorData & other) :
        tensor_info(other.tensor_info),
        packed_tensor_info(other.packed_tensor_info),
        is_constant_(other.is_constant_),
        is_output_(other.is_output_),
        is_packed_layout_(other.is_packed_layout_),
        is_scalar_(other.is_scalar_),
        tensor_(other.tensor_) {
        if (other.dominator_ != &other) {
            dominator_ = other.dominator_;
        } else {
            dominator_ = this;
        }

        if (other.buffer_holder) {
            buffer_holder = other.buffer_holder;
        }

        if (other.packed_buffer_holder) {
            packed_buffer_holder = other.packed_buffer_holder;
        }
    }

    OnnxTensorData & operator=(const OnnxTensorData & other) {
        if (this != &other) {
            tensor_info        = other.tensor_info;
            packed_tensor_info = other.packed_tensor_info;
            is_constant_       = other.is_constant_;
            is_output_         = other.is_output_;
            is_packed_layout_  = other.is_packed_layout_;
            is_scalar_         = other.is_scalar_;
            tensor_            = other.tensor_;

            if (other.dominator_ != &other) {
                dominator_ = other.dominator_;
            } else {
                dominator_ = this;
            }

            if (other.buffer_holder) {
                buffer_holder = other.buffer_holder;
            }

            if (other.packed_buffer_holder) {
                packed_buffer_holder = other.packed_buffer_holder;
            }
        }
        return *this;
    }

    bool IsConstant() const { return is_constant_; }

    void SetConstant(bool is_constant_in = true) { is_constant_ = is_constant_in; }

    bool IsOutput() const { return is_output_; }

    void SetOutput(bool is_output_in = true) { is_output_ = is_output_in; }

    void SetPackedLayout(bool is_packed_layout_in = true) {
        is_packed_layout_ = is_packed_layout_in;
        if (IsDominated()) {
            dominator_->SetPackedLayout(is_packed_layout_in);
        }
    }

    void SetPackedLayout(const OnnxTensorInfo & tensor_info) {
        packed_tensor_info = tensor_info;
        is_packed_layout_  = true;
        if (IsDominated()) {
            dominator_->SetPackedLayout(tensor_info);
        }
    }

    bool IsPackedLayout() const { return is_packed_layout_; }

    void AppendBufferUse() {
        if (dominator_ != this) {
            return dominator_->AppendBufferUse();
        }

        if (!buffer_holder) {
            buffer_holder = std::make_shared<OnnxTensorBufferHolder>();
        }

        buffer_holder->buffer_use_count++;
    }

    size_t GetBufferUseCount() const {
        if (dominator_ != this) {
            return dominator_->GetBufferUseCount();
        }
        return buffer_holder ? buffer_holder->buffer_use_count : 0;
    }

    void AppendPackedBufferUse() {
        if (dominator_ != this) {
            return dominator_->AppendPackedBufferUse();
        }
        if (!packed_buffer_holder) {
            packed_buffer_holder = std::make_shared<OnnxTensorBufferHolder>();
        }

        packed_buffer_holder->buffer_use_count++;
    }

    size_t GetPackedBufferUseCount() const {
        if (dominator_ != this) {
            return dominator_->GetPackedBufferUseCount();
        }
        return packed_buffer_holder ? packed_buffer_holder->buffer_use_count : 0;
    }

    void SetBufferRaw(void * buffer_raw, size_t buffer_size_in) {
        if (dominator_ != this) {
            return dominator_->SetBufferRaw(buffer_raw, buffer_size_in);
        }

        if (!buffer_holder) {
            buffer_holder = std::make_shared<OnnxTensorBufferHolder>(buffer_raw, buffer_size_in);
        } else {
            buffer_holder->buffer      = buffer_raw;
            buffer_holder->buffer_size = buffer_size_in;
        }
    }

    void SetBufferOffset(int64_t offset) { buffer_offset_ = offset; }

    int64_t GetBufferOffset() const { return buffer_offset_; }

    void * GetBufferRaw() {
        if (dominator_ != this) {
            auto * buffer = reinterpret_cast<uint8_t *>(dominator_->GetBufferRaw());
            return buffer + buffer_offset_;
        }
        return buffer_holder ? buffer_holder->buffer : nullptr;
    }

    template <typename T> T * GetBuffer() { return reinterpret_cast<T *>(GetBufferRaw()); }

    template <typename T> T GetData() {
        if (tensor_info.data_type == SpineDType::kFloat32) {
            return static_cast<T>(GetBuffer<float>()[0]);
        } else if (tensor_info.data_type == SpineDType::kInt32) {
            return static_cast<T>(GetBuffer<int32_t>()[0]);
        } else if (tensor_info.data_type == SpineDType::kInt8) {
            return static_cast<T>(GetBuffer<int8_t>()[0]);
        } else if (tensor_info.data_type == SpineDType::kUInt8) {
            return static_cast<T>(GetBuffer<uint8_t>()[0]);
        } else if (tensor_info.data_type == SpineDType::kInt64) {
            return static_cast<T>(GetBuffer<int64_t>()[0]);
        } else if (tensor_info.data_type == SpineDType::kFloat16) {
            return static_cast<T>(GetBuffer<_spe_fp16_>()[0]);
        } else {
            throw std::invalid_argument("Unsupported data type " + std::to_string(int(tensor_info.data_type)));
        }
    }

    size_t GetBufferRawSize() {
        if (dominator_ != this) {
            return dominator_->GetBufferRawSize();
        }
        return buffer_holder ? buffer_holder->buffer_size : 0;
    }

    void SetPackedBufferRaw(void * buffer_raw, size_t buffer_size_in = 0) {
        if (dominator_ != this) {
            return dominator_->SetPackedBufferRaw(buffer_raw);
        }

        if (!packed_buffer_holder) {
            packed_buffer_holder = std::make_shared<OnnxTensorBufferHolder>(buffer_raw, buffer_size_in);
        } else {
            packed_buffer_holder->buffer      = buffer_raw;
            packed_buffer_holder->buffer_size = buffer_size_in;
        }
    }

    void * GetPackedBufferRaw() {
        if (dominator_ != this) {
            return dominator_->GetPackedBufferRaw();
        }
        return packed_buffer_holder ? packed_buffer_holder->buffer : nullptr;
    }

    template <typename T> T * GetPackedBuffer() { return reinterpret_cast<T *>(GetPackedBufferRaw()); }

    size_t GetPackedBufferRawSize() {
        if (!IsPackedLayout()) {
            return 0;
        }
        if (dominator_ != this) {
            return dominator_->GetPackedBufferRawSize();
        }
        return packed_buffer_holder ? packed_buffer_holder->buffer_size : 0;
    }

    void SetDominator(OnnxTensorData * dominator_in) { dominator_ = dominator_in; }

    OnnxTensorData * GetDominator() const { return dominator_; }

    bool IsDominated() { return dominator_ != this; }

    void SetGraphTensor(SpineTensor * tensor_in) { tensor_ = tensor_in; }

    SpineTensor * GetGraphTensor() const { return tensor_; }

    bool IsScalar() const { return is_scalar_; }

    void SetScalar(bool is_scalar_in = true) { is_scalar_ = is_scalar_in; }

    OnnxTensorInfo                          tensor_info;
    std::shared_ptr<OnnxTensorBufferHolder> buffer_holder{ nullptr };

    OnnxTensorInfo                          packed_tensor_info;
    std::shared_ptr<OnnxTensorBufferHolder> packed_buffer_holder{ nullptr };

    bool is_constant_{ false };
    bool is_output_{ false };
    bool is_packed_layout_{ false };

    bool is_scalar_{ false };

    OnnxTensorData * dominator_{ nullptr };
    int64_t          buffer_offset_{ 0 };
    SpineTensor *    tensor_{ nullptr };
};

struct SpineOperatorPackedTensor {
    SpineOperatorPackedTensor() = default;

    SpineOperatorPackedTensor(OnnxTensorData * tensor_cur,
                              OnnxTensorData * scale_cur,
                              OnnxTensorData * zero_point_cur) :
        tensor(tensor_cur),
        scale(scale_cur),
        zero_point(zero_point_cur) {}

    void SaveToBin(std::string dirname, std::string filename);
    void SaveToTxt(std::string dirname, std::string filename);
    void SaveToNpy(std::string dirname, std::string filename, std::string packed_tensor_name);

    OnnxTensorData * tensor;
    OnnxTensorData * scale;
    OnnxTensorData * zero_point;

    float   scale_value{ 1.0f };
    int32_t zero_point_value{ 0 };

    int32_t scale_size{ 0 };
    int32_t zero_point_size{ 0 };
    bool    per_tensor{ false };

    bool use_packed_layout{ false };

    void GetScaleAndZeroPoint(SpineDefaultLegacyGraphExecutor & subgraph_executor, SpineNode * node);
};

}  // namespace spacemit::operators
