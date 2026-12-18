// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/core.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace spacemit::backend {
// Resource ownership shared by compiled backends, independent of executors and
// generated-code callback handles. Destroy only after all launches have drained.
class SpineCompiledMemory {
  public:
    ~SpineCompiledMemory();
    void * AllocateData(size_t size, spert::MemType type = spert::MemType::Default);
    void   ReleaseData(void * buffer, spert::MemType type = spert::MemType::Default);
    // ID lookups belong to serialized executor setup/shape updates. They must
    // not overlap ID binding changes or launches using the replaced buffers.
    void * AllocateDataWithId(int64_t id, int64_t size, int64_t type);

  private:
    struct Buffer {
        void *         data;
        int64_t        size;
        spert::MemType type;
    };

    std::mutex                                 mutex_;
    std::unordered_map<int64_t, Buffer>        buffers_;
    std::unordered_map<void *, spert::MemType> allocations_;
};
}  // namespace spacemit::backend
