// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// The per-run-context allocator behind the ABI's four allocation hooks.
//
// The generated unit allocates through two families that the shared header
// describes as separate contracts, and this class keeps them in two separate
// ledgers rather than merging them into one table:
//
//   * managed (alloc_with_id_fn): id-keyed, generation-reusing. Same id + same
//     size + same type hands back the same block; a different size or type
//     replaces it and releases the old one. The pointer tables and the
//     intermediate arena come through here.
//   * plain (alloc_fn / free_fn): no id, no reuse, never zeroed. A whole
//     operator allocates its own context through this pair from its Prepare
//     entry point. The plain ABI makes the *owner* responsible for releasing
//     the block, and the EP-side counterpart discharges that with a tracked
//     allocation table; here the ledger below is that mechanism, with teardown
//     as the backstop.
//
// Every entry point is noexcept and reports failure as a null return, because
// that is the ABI's signature and a throw would escape into generated code.
// Neither ledger is allowed to throw out of the hooks either: a failed bookkeeping
// insertion releases the block it was about to record.

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace spacemit::epc {

class SpineRunAllocator {
  public:
    SpineRunAllocator() = default;
    ~SpineRunAllocator();

    SpineRunAllocator(const SpineRunAllocator &)             = delete;
    SpineRunAllocator & operator=(const SpineRunAllocator &) = delete;

    // Managed family. Throws only for a caller-visible programming error
    // (a negative id or a non-positive size); allocation failure is a null
    // return, which is what generated code checks.
    void * AllocateManaged(int64_t id, int64_t size, int64_t type);
    void   ReleaseAllManaged();

    // Plain family. AllocatePlain returns nullptr on failure; ReleasePlain is a
    // no-op for a null pointer and for a pointer this allocator does not own.
    void * AllocatePlain(int64_t size, int64_t type);
    void   ReleasePlain(void * buffer, int64_t type);
    void   ReleaseAllPlain();

    size_t ManagedBytes() const;
    size_t PlainBytes() const;
    size_t ManagedBlockCount() const;
    size_t PlainBlockCount() const;

  private:
    struct ManagedBlock {
        void *  data{ nullptr };
        int64_t size{ 0 };
        int64_t type{ 0 };
    };

    struct PlainBlock {
        void *  data{ nullptr };
        int64_t type{ 0 };
    };

    // All four hooks and the teardown path run on the host thread today, but the
    // ABI does not promise that, and the cost of the lock is nothing next to an
    // allocation.
    mutable std::mutex                        mutex_;
    std::unordered_map<int64_t, ManagedBlock> managed_;
    std::vector<PlainBlock>                   plain_;
    size_t                                    managed_bytes_{ 0 };
    size_t                                    plain_bytes_{ 0 };
};

}  // namespace spacemit::epc
