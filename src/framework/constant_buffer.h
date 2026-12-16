// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "core/core.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>

namespace spacemit::framework {
using ByteView = std::basic_string_view<uint8_t>;

// The aliasing pointer owns the actual allocation, not its graph or SSA
// descriptor. Keep its full extent for overlap checks even for a subview.
class OwnedSlice {
  public:
    OwnedSlice(std::shared_ptr<const uint8_t> block, size_t capacity, size_t offset, size_t bytes) :
        block_(std::move(block)),
        capacity_(capacity),
        offset_(offset),
        size_(bytes) {
        if ((capacity && !block_) || offset > capacity || bytes > capacity - offset) {
            throw std::invalid_argument("Invalid constant slice");
        }
    }

    ByteView View() const { return size_ ? ByteView(block_.get() + offset_, size_) : ByteView{}; }

    const uint8_t * Base() const { return block_.get(); }

    size_t Capacity() const { return capacity_; }

    // A graph-backed view may share its owner with unrelated payloads.
    // Forward can take over a complete, independently allocated result.
    bool IsStandalone() const { return standalone_; }

  private:
    friend class ConstantWriter;
    bool                           standalone_{ false };
    std::shared_ptr<const uint8_t> block_;
    size_t                         capacity_, offset_, size_;
};

// ByteView is a compile-scoped borrow. Only OwnedSlice may enter a forward slot.
using ConstantBuffer = std::variant<ByteView, OwnedSlice>;

inline ByteView ConstantBytes(const ConstantBuffer & buffer) {
    if (const auto * owned = std::get_if<OwnedSlice>(&buffer)) {
        return owned->View();
    }
    return std::get<ByteView>(buffer);
}

// An unpublished result has a single writer. Only sealing it hands storage
// to the immutable constant table. Empty tensors have a valid empty slice.
class ConstantWriter {
  public:
    explicit ConstantWriter(size_t size) : size_(size) {
        if (size > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            throw std::overflow_error("Constant exceeds addressable size");
        }
        if (size) {
            data_.reset(static_cast<uint8_t *>(spert::Alloc(size)));
            if (!data_) {
                throw std::bad_alloc();
            }
        }
    }

    uint8_t * data() { return data_.get(); }

    OwnedSlice Finish() && {
        OwnedSlice result(std::shared_ptr<const uint8_t>(std::move(data_)), size_, 0, size_);
        result.standalone_ = true;
        return result;
    }

  private:
    struct Release {
        void operator()(uint8_t * ptr) const noexcept { spert::Free(ptr); }
    };

    size_t                            size_;
    std::unique_ptr<uint8_t, Release> data_;
};
}  // namespace spacemit::framework
