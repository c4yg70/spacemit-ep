// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_ep_core.h"
#include "utils/utils.h"

namespace spacemit::framework {
struct SpineTensorInfo {
    SpineTensorInfo() = default;

    SpineTensorInfo(core::SpineDType dtype, core::SpineDims dims) : data_type(dtype), shape(std::move(dims)) {
        numel = 1;
        for (auto dim : shape) {
            SPINE_EXPECT(dim >= 0 && (dim == 0 || numel <= INT64_MAX / dim), "invalid tensor extent {}", dim);
            numel *= dim;
        }
    }

    int64_t GetMemSize() const {
        const auto width = core::SpineDTypeToBytes(data_type);
        SPINE_EXPECT(numel >= 0 && numel <= INT64_MAX / width, "tensor byte size overflows");
        return numel * width;
    }

    void Clear() {
        data_type = core::SpineDType::kUndefined;
        shape.clear();
        numel = 0;
    }

    core::SpineDType data_type{ core::SpineDType::kFloat32 };
    core::SpineDims  shape;
    int64_t          numel{ 0 };
};
}  // namespace spacemit::framework
