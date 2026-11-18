// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/phi_meta/core/dense_tensor.h"

#include "core/memory.h"

namespace phi {

void * DenseTensor::mutable_data(size_t size) {
    if (data_ == nullptr) {
        data_ = ::spacemit::core::SpineMemoryAlloc(size);
    }
    return data_;
}

void DenseTensor::Reset() {
    if (data_ != nullptr) {
        ::spacemit::core::SpineMemoryFree(data_);
        data_ = nullptr;
    }
}

}  // namespace phi
