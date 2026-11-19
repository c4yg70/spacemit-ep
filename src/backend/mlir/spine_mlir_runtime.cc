// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/mlir/spine_mlir_runtime.h"
#include "spert_abi.h"

namespace spacemit::backend {
MlirMemref::MlirMemref(const framework::SpineGraphIOTensor & tensor) {
    SPINE_EXPECT(tensor.IsPresent(), "MLIR runtime tensor is absent");
    const auto & info  = tensor.Info();
    const auto & shape = info.shape;
    SPINE_EXPECT(info.ElementCount() == 0 || tensor.GetBufferRaw(), "MLIR runtime tensor has no storage");
    strides.resize(shape.size(), 1);
    for (size_t i = shape.size(); i > 1; --i) {
        strides[i - 2] = strides[i - 1] * shape[i - 1];
    }
    sizes        = shape;
    view.ptr     = tensor.GetBufferRaw();
    view.offset  = 0;
    view.sizes   = sizes.data();
    view.strides = strides.data();
    view.N       = static_cast<int64_t>(shape.size());
}
}  // namespace spacemit::backend

extern "C" __attribute__((visibility("default"))) void * spine_alloc_with_id(int64_t handle,
                                                                             int64_t id,
                                                                             size_t  size,
                                                                             int64_t type) noexcept {
    if (!handle) {
        return nullptr;
    }
    try {
        auto * resources = reinterpret_cast<spacemit::backend::SpineMlirRuntimeResources *>(handle);
        if (size > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
            return nullptr;
        }
        return resources->memory.AllocateDataWithId(id, static_cast<int64_t>(size), type);
    } catch (...) {
        return nullptr;
    }
}

// Generated modules cache allocation IDs. Their buffers remain valid until the
// module is unloaded and the backend destroys its runtime resources.
extern "C" __attribute__((visibility("default"))) void spine_free_with_id(int64_t, int64_t, void *, int64_t) noexcept {}

extern "C" __attribute__((visibility("default"))) void * spine_malloc(uint64_t size) noexcept {
    if (!size) {
        return nullptr;
    }
    try {
        auto * data = spacemit::core::SpineMemoryAlloc(size);
        if (data) {
            std::memset(data, 0, size);
        }
        return data;
    } catch (...) {
        return nullptr;
    }
}

extern "C" __attribute__((visibility("default"))) void spine_free(void * data) noexcept {
    spacemit::core::SpineMemoryFree(data);
}
