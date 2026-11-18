// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// On-demand kernel-ABI declarations for the generated EmitC translation unit.
//
// The generated source calls the spe kernels by direct template invocation, so
// it only needs each kernel's *declaration* in scope — the explicit
// instantiations live in libspacemit_spekernel.so. CodeGenCSpine therefore does
// not #include the aggregate kernel headers (spe_kernel_cxx.h /
// spe_kernel_ext.h); instead it collects the kernels this region actually
// dispatches to and asks SpeKernelEmitCDecls() for exactly those declarations,
// placed in the namespace the selector resolved them to.
//
// The per-kernel declaration text MUST stay in sync with the kernel ABI:
//   thirdparty/spine-kernel/inc/spe_kernel_func_types.h (OP_DECL_* macros)
//   thirdparty/spine-kernel/inc/spe_kernel_cxx.h        (per-namespace OP_DECL_*)
//   thirdparty/spine-kernel/src/spe_kernel_def.h        (spe_kernel_block_*)
//   src/spine_kernel_ext/inc/spe_kernel_ext.h           (ext kernel templates)
//   src/paddle/cinn/backends/kernel_abi.cc              (the kEntries registry)
// A signature drift here breaks the JIT link step, so every registry change
// must cross-check this file.

#pragma once

#include <string>
#include <vector>

#include "spine_kernel_ext/inc/spine_kernel_artifacts.h"

namespace cinn {
namespace backends {

/// One kernel the generated source references, resolved to the dispatch
/// namespace (scope + arch) its declaration must live in.
struct SpeKernelEmitCUse {
    SpeKernelNs ns;
    std::string func_name;
};

/// Emit the inlined kernel-ABI declarations for exactly the kernels in `uses`
/// (deduplicated and grouped by namespace), plus the small ABI types those
/// declarations reference (spe_kernel_block_* and spe_resize2d_nearest_mode).
std::string SpeKernelEmitCDecls(const std::vector<SpeKernelEmitCUse> & uses);

}  // namespace backends
}  // namespace cinn
