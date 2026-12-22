// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/core.h"
#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::operator_impl {

struct RuntimeMemoryBuildOptions {
    bool extended_heuristics{ true };
};

// Half-open lifetimes [begin, end) use forward execution epochs (stages when
// workers > 1, sequential op indices when workers == 1) or preparation steps.
// A last-use input stays live until every write in the same epoch finishes.
class RuntimeMemoryPlan {
  public:
    struct Allocator {
        static void * DefaultAlloc(size_t bytes) { return spert::Alloc(bytes); }

        void * (*alloc)(size_t) { &DefaultAlloc };
        void (*free)(void *){ &spert::Free };
    };

    enum class GrowthPolicy {
        kExact,
        kGeometric,
    };

    RuntimeMemoryPlan() : RuntimeMemoryPlan(Allocator{}) {}

    explicit RuntimeMemoryPlan(Allocator allocator) : allocator_(allocator), storage_(nullptr, allocator_.free) {}

    ~RuntimeMemoryPlan()                                     = default;
    RuntimeMemoryPlan(const RuntimeMemoryPlan &)             = delete;
    RuntimeMemoryPlan & operator=(const RuntimeMemoryPlan &) = delete;
    RuntimeMemoryPlan(RuntimeMemoryPlan && other) noexcept;
    RuntimeMemoryPlan & operator=(RuntimeMemoryPlan && other) noexcept;

    struct Lifetime {
        size_t begin{ 0 };
        size_t end{ 0 };
    };

    struct Allocation {
        DLTensor * view;
        size_t     bytes;
        size_t     begin;
        size_t     end;
    };

    // Shape-invariant compressed lifetime topology built once per executor replica.
    class Topology {
        friend class RuntimeMemoryPlan;

        struct Slot {
            size_t   raw_begin{ 0 };
            size_t   raw_end{ 0 };
            uint32_t c_begin{ 0 };
            uint32_t c_end{ 0 };
        };

        struct Partition {
            uint32_t c_begin{ 0 };
            uint32_t c_end{ 0 };
            uint32_t slot_begin{ 0 };
            uint32_t slot_end{ 0 };
        };

        uint64_t               id_{ 0 };
        size_t                 owner_count_{ 0 };
        std::vector<Slot>      slots_;
        std::vector<Partition> partitions_;
        std::vector<uint32_t>  partition_slots_;

      public:
        size_t SlotCount() const { return slots_.size(); }

        size_t OwnerCount() const { return owner_count_; }

        size_t WorkspaceCount() const { return slots_.size() - owner_count_; }
    };

    // Relative offsets within one contiguous arena. Never borrows descriptors
    // or physical storage from the active RuntimeMemoryPlan.
    class Placement {
        friend class RuntimeMemoryPlan;

        struct Slot {
            size_t offset{ 0 };
            size_t bytes{ 0 };
            size_t begin{ 0 };
            size_t end{ 0 };
        };

        uint64_t          topology_id_{ 0 };
        size_t            owner_count_{ 0 };
        std::vector<Slot> slots_;
        size_t            bytes_{ 0 };

      public:
        size_t Bytes() const { return bytes_; }

        size_t SlotCount() const { return slots_.size(); }

        size_t OwnerCount() const { return owner_count_; }

        size_t Offset(size_t index) const { return slots_.at(index).offset; }

        size_t SlotBytes(size_t index) const { return slots_.at(index).bytes; }
    };

    // Reusable topology path (executor hot path).
    static Topology  Analyze(const std::vector<Lifetime> & owners, const std::vector<Lifetime> & workspaces = {});
    static Placement BuildFromTopology(const Topology &            topology,
                                       const std::vector<size_t> & sizes,
                                       RuntimeMemoryBuildOptions   options = {});
    void             ApplyFromTopology(const Topology &                topology,
                                       const std::vector<DLTensor *> & owner_views,
                                       const std::vector<size_t> &     sizes,
                                       const Placement &               placement,
                                       GrowthPolicy                    policy = GrowthPolicy::kExact);

    // One-shot allocation path (constant preparation and standalone callers).
    static Placement Build(const std::vector<Allocation> & allocations, RuntimeMemoryBuildOptions options = {});
    void             Apply(const std::vector<Allocation> & allocations,
                           const Placement &               placement,
                           GrowthPolicy                    policy = GrowthPolicy::kExact);
    void             Plan(const std::vector<Allocation> & allocations,
                          RuntimeMemoryBuildOptions       options = {},
                          GrowthPolicy                    policy  = GrowthPolicy::kExact);

    void * Data() const { return storage_.get(); }

    size_t Bytes() const { return bytes_; }

    size_t Capacity() const { return capacity_; }

    // Borrowed graph ports must be disjoint from the entire retained arena,
    // including alignment padding and high-water tail retained after a smaller plan.
    bool Overlaps(const void * base, size_t bytes) const;

  private:
    void EnsureCapacity(size_t required_bytes, GrowthPolicy policy);

    Allocator                               allocator_;
    std::unique_ptr<void, void (*)(void *)> storage_{ nullptr, &spert::Free };
    size_t                                  capacity_{ 0 };
    size_t                                  bytes_{ 0 };
};

}  // namespace spacemit::operator_impl
