// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "framework/spine_tensor_info.h"

namespace spacemit::framework {
// Owns descriptor metadata, borrows payload. Instances are never moved after
// their consumers retain pointers; binding refreshes the same memref object.
class SpineGraphTensor {
  public:
    SpineGraphTensor() = default;

    SpineGraphTensor(const SpineTensorInfo & info, void * data = nullptr) { Reset(info, data); }

    SpineGraphTensor(const SpineGraphTensor &)             = delete;
    SpineGraphTensor & operator=(const SpineGraphTensor &) = delete;
    void               Reset(const SpineTensorInfo & info, void * data = nullptr);
    void               SetBufferRaw(void * data, size_t capacity);

    void * GetBufferRaw() const { return view_.base; }

    size_t GetBufferRawSize() const { return capacity_; }

    bool IsScalar() const { return tensor_info.shape.empty(); }

    core::SpineMemref & View() { return view_; }

    const core::SpineMemref & View() const { return view_; }

    SpineTensorInfo tensor_info;
    bool            present{ false };

  private:
    core::SpineDims   strides_;
    core::SpineMemref view_{};
    size_t            capacity_{ 0 };
};
}  // namespace spacemit::framework
