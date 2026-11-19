// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Independent implementation of the LLVM interface subset named below.
// Not derived from LLVM source code. LLVM itself is Apache-2.0 WITH
// LLVM-exception; see THIRD-PARTY-NOTICES.md.

// Minimal llvm::ArrayRef replacement for the CINN host (no-LLVM) build.
//
// CINN uses llvm::ArrayRef purely as a light non-owning view over a contiguous
// range of elements (constructed from a pointer+length or an initializer list).
// This stub provides exactly the surface CINN depends on.
#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace llvm {

template <typename T>
class ArrayRef {
 public:
  using value_type = T;

  ArrayRef() : data_(nullptr), length_(0) {}
  ArrayRef(const T* data, size_t length) : data_(data), length_(length) {}
  ArrayRef(std::initializer_list<T> il)
      : data_(il.begin()), length_(il.size()) {}
  ArrayRef(const std::vector<T>& vec)
      : data_(vec.data()), length_(vec.size()) {}
  // llvm::ArrayRef also supports constructing from a single element.
  ArrayRef(const T& one_elt) : data_(&one_elt), length_(1) {}

  const T* data() const { return data_; }
  size_t size() const { return length_; }
  bool empty() const { return length_ == 0; }

  const T* begin() const { return data_; }
  const T* end() const { return data_ + length_; }

  const T& operator[](size_t i) const { return data_[i]; }
  const T& front() const { return data_[0]; }
  const T& back() const { return data_[length_ - 1]; }

 private:
  const T* data_;
  size_t length_;
};

}  // namespace llvm
