// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <gsl/span>

#include "framework/constant_buffer.h"
#include "paddle/common/ddim.h"
#include "paddle/phi_meta/common/float16.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/value.h"

namespace pir {


// Block arguments keep graph order, while lookups use SSA identity. A missing
// payload (metadata-only analysis) differs from a present zero-byte tensor.
struct TensorDataContext {
    using Bytes = std::vector<uint8_t>;
    using ByteView = ::spacemit::framework::ByteView;
    using ConstantBuffer = ::spacemit::framework::ConstantBuffer;
    using ConstantWriter = ::spacemit::framework::ConstantWriter;
    using OwnedSlice = ::spacemit::framework::OwnedSlice;
    using Payloads = std::unordered_map<Value, Bytes>;

    const std::vector<Value> & Initializers() const { return order_; }
    const std::string & SourceName(Value value) const { return entries_.at(value).name; }
    bool IsInitializer(Value value) const { return entries_.count(value) != 0; }

    // Assigns deterministic per-compilation stagger slots for large constants
    // created during folding so adopted and executor-allocated tensors do not
    // collide on the same cache-set band.
    ConstantWriter CreateConstantWriter(size_t size) {
        if (size >= ::spacemit::framework::kLargeConstantStaggerThreshold) {
            return ConstantWriter(size, large_stagger_slot_++);
        }
        return ConstantWriter(size);
    }

    size_t LargeStaggerSlotsUsed() const { return large_stagger_slot_; }

    void RemoveInitializer(Value value) {
        entries_.erase(value);
        order_.erase(std::remove(order_.begin(), order_.end(), value), order_.end());
    }

    void DeclareInitializer(Value value, std::string name = {}) {
        if (!value || !entries_.try_emplace(value, Entry{std::move(name), {}, {}}).second)
            throw std::invalid_argument("Duplicate or missing initializer argument");
        order_.push_back(value);
    }

    Value RegisterBuffer(Block & block, DenseTensorType type, ConstantBuffer buffer, std::string name = {}) {
        if (!ValidSize(type, ::spacemit::framework::ConstantBytes(buffer).size()))
            throw std::invalid_argument("Invalid initializer shape, dtype or byte count: " + name);
        auto value = block.AddArg(type);
        DeclareInitializer(value, std::move(name));
        entries_.at(value).buffer = std::move(buffer);
        return value;
    }

    Value RegisterConstant(Block & block, DenseTensorType type, Bytes bytes, std::string name = {}) {
        return RegisterBuffer(block, type, OwnBytes(std::move(bytes)), std::move(name));
    }

    // Replace as a unit: readers cannot mutate bytes behind a cached proof.
    void ReplaceConstant(Value value, Bytes bytes) {
        if (!value || !ValidSize(value.type().dyn_cast<DenseTensorType>(), bytes.size()))
            throw std::invalid_argument("Invalid replacement constant");
        auto & entry = entries_.at(value);
        entry.buffer = OwnBytes(std::move(bytes));
        entry.statistics.clear();
    }

    void ReleasePayload(Value value) {
        auto & entry = entries_.at(value);
        entry.buffer.reset();
        entry.statistics.clear();
    }

    void ReleasePayloads() {
        for (auto value : order_) ReleasePayload(value);
    }

    const ConstantBuffer * LookupBuffer(Value value) const {
        const auto it = entries_.find(value);
        return it == entries_.end() || !it->second.buffer ? nullptr : &*it->second.buffer;
    }

    std::optional<ByteView> Find(Value value) const {
        if (const auto * buffer = LookupBuffer(value)) return ::spacemit::framework::ConstantBytes(*buffer);
        return std::nullopt;
    }

    // Test for a readable tensor without materializing a numerical conversion.
    bool HasNonemptyPayload(Value value) const {
        const auto bytes = Find(value);
        return value && bytes && !bytes->empty() &&
               ValidSize(value.type().dyn_cast<DenseTensorType>(), bytes->size());
    }

    gsl::span<const int8_t> Int8Data(Value value) const {
        if (!value || !IsInitializer(value)) return {};
        const auto type = value.type().dyn_cast<DenseTensorType>();
        const auto bytes = Find(value);
        if (!type || !type.dtype().isa<Int8Type>() || !bytes || bytes->empty() || !ValidSize(type, bytes->size()))
            return {};
        return {reinterpret_cast<const int8_t *>(bytes->data()), bytes->size()};
    }

    struct ChannelStatistics {
        int64_t sum = 0;
        int64_t l1 = 0;
    };
    using Int8Statistics = std::shared_ptr<const std::vector<ChannelStatistics>>;

    // Replacement and release invalidate all reductions of this SSA value.
    Int8Statistics FindInt8Statistics(Value value, size_t axis) const {
        const auto it = entries_.find(value);
        if (it == entries_.end()) return {};
        for (const auto & entry : it->second.statistics) {
            if (entry.axis == axis && entry.type == value.type()) return entry.stats;
        }
        return {};
    }

    Int8Statistics ReduceInt8(Value value, size_t axis) const {
        if (auto saved = FindInt8Statistics(value, axis)) return saved;
        const auto codes = Int8Data(value);
        if (codes.empty()) throw std::invalid_argument("Expected nonempty signed INT8 weights");
        const auto type = value.type().cast<DenseTensorType>();
        const auto rank = static_cast<size_t>(type.dims().size());
        if (axis >= rank) throw std::invalid_argument("Invalid INT8 channel axis");
        const size_t channels = type.dims()[axis];
        if (codes.size() / channels > std::numeric_limits<int64_t>::max() / 128)
            throw std::overflow_error("INT8 weight reduction exceeds int64");
        // ValidSize has already checked the product and every extent is positive.
        size_t inner = 1;
        for (size_t i = axis + 1; i < rank; ++i) inner *= type.dims()[i];
        auto stats = std::make_shared<std::vector<ChannelStatistics>>(channels);
        const auto * p = codes.data();
        for (size_t outer = 0; outer < codes.size(); outer += channels * inner) {
            for (auto & channel : *stats) {
                for (size_t i = 0; i < inner; ++i) {
                    const int code = *p++;
                    channel.sum += code;
                    channel.l1 += code < 0 ? -code : code;
                }
            }
        }
        if (auto it = entries_.find(value); it != entries_.end())
            it->second.statistics.push_back({axis, type, stats});
        return stats;
    }

    void ClearInt8Statistics() {
        for (auto & entry : entries_) entry.second.statistics.clear();
    }

    bool HasRuntimeData(Value value) const { return runtime_data.count(value) != 0; }

    class RuntimeDataScope {
      public:
        explicit RuntimeDataScope(TensorDataContext * ctx) :
            ctx_(ctx),
            saved_(ctx ? std::move(ctx->runtime_data) : std::unordered_map<::pir::Value, std::vector<uint8_t>>{}) {
            if (ctx_) {
                ctx_->runtime_data.clear();
            }
        }
        RuntimeDataScope(const RuntimeDataScope &)             = delete;
        RuntimeDataScope & operator=(const RuntimeDataScope &) = delete;
        RuntimeDataScope(RuntimeDataScope && other) noexcept :
            ctx_(other.ctx_),
            saved_(std::move(other.saved_)) {
            other.ctx_ = nullptr;
        }
        ~RuntimeDataScope() {
            if (ctx_) {
                ctx_->runtime_data = std::move(saved_);
            }
        }

        void BindBytes(::pir::Value value, const void * ptr, size_t nbytes) {
            if (!ctx_ || !value) {
                return;
            }
            if (nbytes > 0 && ptr == nullptr) {
                throw std::invalid_argument("TensorDataContext::RuntimeDataScope null payload with non-zero length");
            }
            std::vector<uint8_t> bytes(nbytes);
            if (nbytes > 0) {
                std::memcpy(bytes.data(), ptr, nbytes);
            }
            ctx_->runtime_data[value] = std::move(bytes);
        }

        void BindInt64(::pir::Value value, const std::vector<int64_t> & values) {
            if (!ctx_ || !value) {
                return;
            }
            const auto tensor = value.type().dyn_cast<::pir::DenseTensorType>();
            if (!tensor) {
                throw std::invalid_argument("TensorDataContext::RuntimeDataScope requires a DenseTensorType value");
            }
            const auto dtype = tensor.dtype();
            if (dtype.isa<::pir::Int64Type>()) {
                BindBytes(value, values.data(), values.size() * sizeof(int64_t));
                return;
            }
            if (dtype.isa<::pir::Int32Type>()) {
                std::vector<int32_t> small(values.size());
                for (size_t i = 0; i < values.size(); ++i) {
                    if (values[i] < std::numeric_limits<int32_t>::min() ||
                        values[i] > std::numeric_limits<int32_t>::max()) {
                        throw std::out_of_range("TensorDataContext::RuntimeDataScope int32 value out of range");
                    }
                    small[i] = static_cast<int32_t>(values[i]);
                }
                BindBytes(value, small.data(), small.size() * sizeof(int32_t));
                return;
            }
            throw std::invalid_argument("TensorDataContext::RuntimeDataScope::BindInt64 requires INT32 or INT64 value");
        }

        bool ReadInt64(Value value, std::vector<int64_t> * out, size_t limit) const {
            return ctx_ && ctx_->DecodeInt64(value, out, limit, true);
        }

      private:
        TensorDataContext *                                    ctx_{ nullptr };
        std::unordered_map<::pir::Value, std::vector<uint8_t>> saved_;
    };

    RuntimeDataScope ScopeRuntimeData() { return RuntimeDataScope(this); }

    // Explicit decoding keeps shape and index arithmetic out of floating point.
    bool ReadInt64(Value value, std::vector<int64_t> * out,
                   size_t limit = std::numeric_limits<size_t>::max()) const {
        return DecodeInt64(value, out, limit, false);
    }

  private:
    bool DecodeInt64(Value value, std::vector<int64_t> * out, size_t limit, bool include_runtime) const {
        if (!value || !out) return false;
        const auto type = value.type().dyn_cast<DenseTensorType>();
        if (!type || (!type.dtype().isa<Int64Type>() && !type.dtype().isa<Int32Type>())) return false;
        std::optional<ByteView> bytes;
        if (include_runtime) {
            const auto it = runtime_data.find(value);
            if (it != runtime_data.end()) bytes = ViewOf(it->second);
        }
        const bool bound = bytes.has_value();
        if (!bytes && IsInitializer(value)) bytes = Find(value);
        if (!bytes || !ValidSize(type, bytes->size(), bound)) return false;
        const bool wide = type.dtype().isa<Int64Type>();
        const size_t width = wide ? sizeof(int64_t) : sizeof(int32_t);
        const size_t count = bytes->size() / width;
        if (count > limit) return false;
        out->resize(count);
        for (size_t i = 0; i < count; ++i) {
            const auto * ptr = bytes->data() + i * width;
            (*out)[i] = wide ? Load<int64_t>(ptr) : Load<int32_t>(ptr);
        }
        return true;
    }

  public:
    // For numerical conversions only. Exact integer consumers must use
    // ReadInt64 or Find. An empty tensor is a successful read.
    std::optional<std::vector<double>> ReadAsDouble(Value value) const {
        const auto bytes = Find(value);
        if (!value || !bytes) return std::nullopt;
        const auto type = value.type().dyn_cast<DenseTensorType>();
        if (!ValidSize(type, bytes->size())) return std::nullopt;
        auto dtype = type.dtype();
        const size_t width = Width(dtype);
        std::vector<double> result(bytes->size() / width);
        for (size_t i = 0; i < result.size(); ++i) {
            const auto * p = bytes->data() + i * width;
            if (dtype.isa<Float32Type>()) result[i] = Load<float>(p);
            else if (dtype.isa<Float64Type>()) result[i] = Load<double>(p);
            else if (dtype.isa<Float16Type>()) result[i] = static_cast<float>(Load<phi::dtype::float16>(p));
            else if (dtype.isa<BoolType>()) result[i] = *p != 0;
            else if (dtype.isa<Int8Type>()) result[i] = Load<int8_t>(p);
            else if (dtype.isa<UInt8Type>()) result[i] = *p;
            else if (dtype.isa<Int16Type>()) result[i] = Load<int16_t>(p);
            else if (dtype.isa<UInt16Type>()) result[i] = Load<uint16_t>(p);
            else if (dtype.isa<Int32Type>()) result[i] = Load<int32_t>(p);
            else if (dtype.isa<UInt32Type>()) result[i] = Load<uint32_t>(p);
            else if (dtype.isa<Int64Type>()) result[i] = static_cast<double>(Load<int64_t>(p));
            else if (dtype.isa<UInt64Type>()) result[i] = static_cast<double>(Load<uint64_t>(p));
            else return std::nullopt;
        }
        return result;
    }

    std::vector<double> Read(Value value) const {
        return ReadAsDouble(value).value_or(std::vector<double>{});
    }

    Value RegisterF32(Block * block, const std::vector<int64_t> & dims,
                      const std::vector<float> & values) {
        return RegisterFloats<Float32Type>(block, dims, values);
    }
    Value RegisterF16(Block * block, const std::vector<int64_t> & dims,
                      const std::vector<phi::dtype::float16> & values) {
        return RegisterFloats<Float16Type>(block, dims, values);
    }

  private:
    struct WeightReduction {
        size_t axis;
        Type type;
        Int8Statistics stats;
    };
    struct Entry {
        std::string name;
        std::optional<ConstantBuffer> buffer;
        mutable std::vector<WeightReduction> statistics;
    };
    static OwnedSlice OwnBytes(Bytes bytes) {
        const auto storage = std::make_shared<const Bytes>(std::move(bytes));
        return OwnedSlice(std::shared_ptr<const uint8_t>(storage, storage->data()), storage->size(), 0, storage->size());
    }
    static ByteView ViewOf(const Bytes & bytes) {
        return bytes.empty() ? ByteView{} : ByteView(bytes.data(), bytes.size());
    }
    std::unordered_map<Value, Entry> entries_;
    Payloads runtime_data;
    std::vector<Value> order_;
    size_t large_stagger_slot_{ 0 };

    template <typename T> static T Load(const uint8_t * ptr) {
        T value;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    static size_t Width(Type dtype) {
        if (dtype.isa<BoolType>() || dtype.isa<Int8Type>() || dtype.isa<UInt8Type>()) return 1;
        if (dtype.isa<Float16Type>() || dtype.isa<Int16Type>() || dtype.isa<UInt16Type>()) return 2;
        if (dtype.isa<Float32Type>() || dtype.isa<Int32Type>() || dtype.isa<UInt32Type>()) return 4;
        if (dtype.isa<Float64Type>() || dtype.isa<Int64Type>() || dtype.isa<UInt64Type>()) return 8;
        return 0;
    }

    static bool ValidSize(DenseTensorType type, size_t bytes, bool allow_dynamic = false) {
        if (!type || type.dims().size() < 0) return false;
        const size_t width = Width(type.dtype());
        if (!width || bytes % width) return false;
        bool dynamic = false, empty = false;
        for (int i = 0; i < type.dims().size(); ++i) {
            dynamic |= type.dims()[i] < 0;
            empty |= type.dims()[i] == 0;
        }
        if (dynamic && !allow_dynamic) return false;
        if (empty) return bytes == 0;
        if (dynamic) return true;
        size_t size = width;
        for (int i = 0; i < type.dims().size(); ++i) {
            const auto d = static_cast<size_t>(type.dims()[i]);
            if (size > std::numeric_limits<size_t>::max() / d) return false;
            size *= d;
        }
        return size == bytes;
    }

    template <typename FloatType, typename T>
    Value RegisterFloats(Block * block, const std::vector<int64_t> & dims,
                         const std::vector<T> & values) {
        if (!block) throw std::invalid_argument("Missing initializer bindings");
        const size_t size = values.size() * sizeof(T);
        auto bytes = CreateConstantWriter(size);
        if (size) std::memcpy(bytes.data(), values.data(), size);
        auto * ctx = IrContext::Instance();
        const auto type = DenseTensorType::get(ctx, FloatType::get(ctx), ::common::make_ddim(dims));
        return RegisterBuffer(*block, type, std::move(bytes).Finish());
    }
};
}  // namespace pir
