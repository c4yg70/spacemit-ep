// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/memory.h"
#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::operator_impl {
// Allocation intervals are half-open. Reads at item i remain live through
// i+1, so an ordinary output cannot overwrite a last-use input at the same item.
class RuntimeMemoryPlan {
  public:
    struct Allocation {
        DLTensor * view;
        size_t     bytes;
        size_t     begin;
        size_t     end;
    };

    // A placement belongs to an ordered list of allocation sizes and lifetimes.
    // It never borrows descriptors or physical storage from the active plan.
    class Placement {
        friend class RuntimeMemoryPlan;

        struct Slot {
            size_t arena, offset;
            size_t bytes, begin, end;
        };

        std::vector<Slot>   slots_;
        std::vector<size_t> block_bytes_;
        size_t              bytes_{ 0 };
    };

    static Placement Build(const std::vector<Allocation> & allocations);
    void             Apply(const std::vector<Allocation> & allocations, const Placement & placement);
    void             Plan(const std::vector<Allocation> & allocations);

    size_t Bytes() const { return bytes_; }

    const std::vector<size_t> & BlockBytes() const { return used_bytes_; }

    // Borrowed graph ports must be disjoint from every retained owned block,
    // including alignment padding and capacity retained after a smaller plan.
    bool Overlaps(const void * base, size_t bytes) const;

  private:
    struct Block {
        std::unique_ptr<void, decltype(&core::SpineMemoryFree)> storage{ nullptr, &core::SpineMemoryFree };
        size_t                                                  capacity{ 0 };
    };

    std::vector<Block>  blocks_;
    std::vector<size_t> used_bytes_;
    size_t              bytes_{ 0 };
};
}  // namespace spacemit::operator_impl
