// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "framework/spine_graph_io.h"

namespace spacemit::framework {
void SpineGraphTensor::Reset(const SpineTensorInfo & info, void * data) {
    tensor_info = info;
    strides_.resize(info.shape.size());
    int64_t stride = core::SpineDTypeToBytes(info.data_type);
    for (size_t i = info.shape.size(); i-- > 0;) {
        strides_[i] = stride;
        SPINE_EXPECT(info.shape[i] >= 0 && (info.shape[i] == 0 || stride <= INT64_MAX / info.shape[i]),
                     "tensor stride overflows");
        stride *= info.shape[i];
    }
    view_ = { data, tensor_info.shape.data(), strides_.data(), static_cast<int64_t>(info.shape.size()), info.data_type,
              0 };
    capacity_ = static_cast<size_t>(info.GetMemSize());
    present   = true;
}

void SpineGraphTensor::SetBufferRaw(void * data, size_t capacity) {
    SPINE_EXPECT(capacity >= static_cast<size_t>(tensor_info.GetMemSize()), "tensor storage is undersized");
    view_.base = data;
    capacity_  = capacity;
}
}  // namespace spacemit::framework
