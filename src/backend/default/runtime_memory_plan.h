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
        core::SpineMemref * view;
        size_t              bytes;
        size_t              begin;
        size_t              end;
    };

    void Plan(const std::vector<Allocation> & allocations);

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
