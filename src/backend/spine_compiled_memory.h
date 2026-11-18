// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "core/memory.h"
#include "framework/spine_executor_options.h"

namespace spacemit::backend {
// Resource ownership shared by compiled backends, independent of executors and
// generated-code callback handles. Destroy only after all launches have drained.
class SpineCompiledMemory {
  public:
    explicit SpineCompiledMemory(const framework::SpineExecutorOptions & options) : options_(options) {}

    ~SpineCompiledMemory();
    void * AllocateData(size_t size, core::SpineMemoryType type = core::SpineMemoryType::Default);
    void   ReleaseData(void * buffer, core::SpineMemoryType type = core::SpineMemoryType::Default);
    // ID lookups belong to serialized executor setup/shape updates. They must
    // not overlap ID binding changes or launches using the replaced buffers.
    void * AllocateDataWithId(int64_t id, int64_t size, int64_t type);

  private:
    struct Buffer {
        void *                data;
        int64_t               size;
        core::SpineMemoryType type;
    };

    framework::SpineExecutorOptions                   options_;
    std::mutex                                        mutex_;
    std::unordered_map<int64_t, Buffer>               buffers_;
    std::unordered_map<void *, core::SpineMemoryType> allocations_;
};
}  // namespace spacemit::backend
