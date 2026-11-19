// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Independent implementation of the LLVM interface subset named below.
// Not derived from LLVM source code. LLVM itself is Apache-2.0 WITH
// LLVM-exception; see THIRD-PARTY-NOTICES.md.

// Minimal llvm::isa / cast / dyn_cast replacement for the CINN host (no-LLVM)
// build.
//
// CINN only uses these on raw pointers against classes that expose
// `static bool classof(const Base*)`, e.g. `llvm::dyn_cast<ir::intrinsics::X>
// (const ir::IntrinsicOp*)`. This provides the raw-pointer LLVM RTTI surface.
#pragma once

#include <cassert>

namespace llvm {

template <typename To, typename From>
bool isa(const From* Val) {
  return To::classof(Val);
}

template <typename To, typename From>
To* cast(From* Val) {
  assert(isa<To>(Val) && "cast<Ty>() argument of incompatible type!");
  return static_cast<To*>(Val);
}

template <typename To, typename From>
const To* cast(const From* Val) {
  assert(isa<To>(Val) && "cast<Ty>() argument of incompatible type!");
  return static_cast<const To*>(Val);
}

template <typename To, typename From>
To* dyn_cast(From* Val) {
  return isa<To>(Val) ? static_cast<To*>(Val) : nullptr;
}

template <typename To, typename From>
const To* dyn_cast(const From* Val) {
  return isa<To>(Val) ? static_cast<const To*>(Val) : nullptr;
}

template <typename To, typename From>
To* cast_or_null(From* Val) {
  return Val ? cast<To>(Val) : nullptr;
}

template <typename To, typename From>
const To* cast_or_null(const From* Val) {
  return Val ? cast<To>(Val) : nullptr;
}

template <typename To, typename From>
To* dyn_cast_or_null(From* Val) {
  return Val ? dyn_cast<To>(Val) : nullptr;
}

template <typename To, typename From>
const To* dyn_cast_or_null(const From* Val) {
  return Val ? dyn_cast<To>(Val) : nullptr;
}

}  // namespace llvm
