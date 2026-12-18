// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "core/core.h"

#include <gsl/span>

#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <variant>

namespace spacemit::framework {
using ByteView = gsl::span<const uint8_t>;

// Large mimalloc blocks (> 128 KiB, MI_MEDIUM_OBJ_SIZE_MAX) are served from
// 64 KiB-aligned slices, and runtime buffers (TCM, workspace, ORT tensors)
// commonly start at 0 mod 4096 / 65536. Placing large constants (>= 512 KiB)
// on odd 256 B multiples ((2 * slot + 1) * 256) within a 16 KiB period
// preserves 256 B cache-line and RVV vector alignment while breaking both
// 4 KiB page-aliasing (never 0 mod 4096) and 8K/16K/32K/64K L1D/L2 cache-set
// aliasing across 32 distinct bands with at most 16 KiB reserve per block.
inline constexpr size_t kLargeConstantStaggerThreshold = 512 * 1024;
inline constexpr size_t kConstantStaggerUnit           = 256;
inline constexpr size_t kConstantStaggerSlots          = 32;
inline constexpr size_t kConstantStaggerPeriod         = 2 * kConstantStaggerSlots * kConstantStaggerUnit;

static_assert(kConstantStaggerUnit % SPINE_CACHE_LINE == 0, "Constant stagger unit must preserve cache-line alignment");

inline constexpr size_t ConstantStaggerTargetMod(size_t index) {
    return (2 * (index % kConstantStaggerSlots) + 1) * kConstantStaggerUnit;
}

inline constexpr size_t ConstantStaggerPadding(uintptr_t address_or_offset, size_t target_mod) {
    return static_cast<size_t>((target_mod + kConstantStaggerPeriod - (address_or_offset % kConstantStaggerPeriod)) %
                               kConstantStaggerPeriod);
}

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
    explicit ConstantWriter(size_t size) : ConstantWriter(size, false, 0) {}

    ConstantWriter(size_t size, size_t stagger_slot) : ConstantWriter(size, true, stagger_slot) {}

    uint8_t * data() { return data_ ? data_.get() + offset_ : nullptr; }

    OwnedSlice Finish() && {
        OwnedSlice result(std::shared_ptr<const uint8_t>(std::move(data_)), capacity_, offset_, size_);
        result.standalone_ = true;
        return result;
    }

  private:
    ConstantWriter(size_t size, bool stagger, size_t stagger_slot) : size_(size) {
        const size_t reserve = (stagger && size >= kLargeConstantStaggerThreshold) ? kConstantStaggerPeriod : 0;
        if (size > static_cast<size_t>(std::numeric_limits<int64_t>::max()) - reserve) {
            throw std::overflow_error("Constant exceeds addressable size");
        }
        if (size) {
            capacity_ = size + reserve;
            data_.reset(static_cast<uint8_t *>(spert::Alloc(capacity_)));
            if (!data_) {
                throw std::bad_alloc();
            }
            if (reserve) {
                const size_t target_mod = ConstantStaggerTargetMod(stagger_slot);
                offset_                 = ConstantStaggerPadding(reinterpret_cast<uintptr_t>(data_.get()), target_mod);
            }
        }
    }

    struct Release {
        void operator()(uint8_t * ptr) const noexcept { spert::Free(ptr); }
    };

    size_t                            size_{ 0 };
    size_t                            capacity_{ 0 };
    size_t                            offset_{ 0 };
    std::unique_ptr<uint8_t, Release> data_;
};
}  // namespace spacemit::framework
