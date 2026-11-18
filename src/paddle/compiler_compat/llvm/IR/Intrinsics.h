// Minimal llvm::Intrinsic::ID replacement for the CINN host (no-LLVM) build.
//
// CINN uses llvm::Intrinsic::ID as an enum type, and the CPU intrinsic lowering
// rules reference a small set of concrete ids. This stub carries those ids.
#pragma once

namespace llvm {

class Intrinsic {
 public:
  enum ID : unsigned {
    not_intrinsic = 0,
    exp,
    exp2,
    sqrt,
    log,
    log2,
    log10,
    floor,
    ceil,
    round,
    trunc,
    cos,
    sin,
    fabs,
    fmuladd,
  };
};

}  // namespace llvm
