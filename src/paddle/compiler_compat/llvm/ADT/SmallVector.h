// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Independent implementation of the LLVM interface subset named below.
// Not derived from LLVM source code. LLVM itself is Apache-2.0 WITH
// LLVM-exception; see THIRD-PARTY-NOTICES.md.

// Minimal llvm::SmallVector / llvm::SmallVectorImpl replacement for the CINN
// host (no-LLVM) build.
//
// CINN uses SmallVector<T, N> as a resizable container and SmallVectorImpl<T>
// as its type-erased base (referenced by const& in APIs). std::vector provides
// the full API surface CINN relies on; the small-buffer optimization is not
// required for correctness.
#pragma once

#include <vector>

namespace llvm {

template <typename T>
class SmallVectorImpl : public std::vector<T> {
 public:
  using std::vector<T>::vector;

  // llvm::SmallVector::append(range) — delegate to std::vector::insert.
  template <typename InputIt>
  void append(InputIt first, InputIt last) {
    this->insert(this->end(), first, last);
  }
};

template <typename T, unsigned N = 0>
class SmallVector : public SmallVectorImpl<T> {
 public:
  using SmallVectorImpl<T>::SmallVectorImpl;
};

}  // namespace llvm
