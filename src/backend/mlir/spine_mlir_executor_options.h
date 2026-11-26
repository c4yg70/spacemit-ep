// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <string>

namespace spacemit::epc {
class SpineEpcSink;
}

namespace spacemit::backend {
struct SpineMlirExecutorOptions {
    epc::SpineEpcSink * epc_sink{ nullptr };
    std::string         epc_target_core_arch;
    std::string         ccpkg_dir;
    // Device C++ compiler for assembling and linking target code; empty means
    // the SPACEMIT_EPC_DEVICE_CXX environment variable, then the default.
    std::string         device_cxx;
    // Target ISA override (-march) for the link step; empty keeps the
    // backend's own ISA selection (rv64gcv).
    std::string         device_march;
};
}  // namespace spacemit::backend
