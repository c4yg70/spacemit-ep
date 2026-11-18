// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Dense tensor carrying CPU data (allocated from the spacemit EP memory pool),
// used for reference execution (constant folding).

#pragma once

#include <cstddef>

#include "paddle/phi_meta/core/tensor_meta.h"

namespace phi {

class DenseTensor {
  public:
    DenseTensor() = default;

    explicit DenseTensor(const TensorMeta & meta) : meta_(meta) {}

    const TensorMeta & meta() const { return meta_; }
    const common::DDim & dims() const { return meta_.dims; }
    DataType            dtype() const { return meta_.dtype; }
    int64_t             numel() const { return meta_.numel(); }

    void Resize(const common::DDim & dims) { meta_.dims = dims; }

    template <typename T>
    T * data() {
        return static_cast<T *>(data_);
    }
    template <typename T>
    const T * data() const {
        return static_cast<const T *>(data_);
    }

    /// Allocate `size` bytes from the spacemit EP memory pool.
    void * mutable_data(size_t size);

    void Reset();

  private:
    TensorMeta meta_;
    void *     data_ = nullptr;
};

}  // namespace phi
