// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Minimal CPU-only Place for the compiler frontend (phi_meta). The full
// upstream Place (GPU/XPU/Custom/registered devices) is not needed: the ~90
// supported ops are lowered to the spacemit EP runtime, not executed on those
// devices.

#pragma once

#include <cstdint>

namespace phi {

enum class AllocationType : int8_t {
    UNDEFINED = 0,
    CPU       = 1,
};

const char * AllocationTypeStr(AllocationType type);

/// CPU place — where reference (constant-folding) tensors live.
class CPUPlace {
  public:
    CPUPlace() = default;
};

/// A device-agnostic place handle; only CPU is meaningful here.
class Place {
  public:
    Place() = default;

    explicit Place(AllocationType type) : alloc_type_(type) {}

    Place(const CPUPlace &) : alloc_type_(AllocationType::CPU) {}

    AllocationType GetType() const { return alloc_type_; }

    bool operator==(const Place & rhs) const { return alloc_type_ == rhs.alloc_type_; }

    bool operator!=(const Place & rhs) const { return alloc_type_ != rhs.alloc_type_; }

    bool operator<(const Place & rhs) const {
        return static_cast<int8_t>(alloc_type_) < static_cast<int8_t>(rhs.alloc_type_);
    }

  private:
    AllocationType alloc_type_{ AllocationType::CPU };
};

}  // namespace phi
