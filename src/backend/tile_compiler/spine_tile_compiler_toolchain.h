// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "utils/utils.h"

namespace spacemit::backend {
struct SpineEmitCCompileOptions;

struct SpineEmitCToolchain {
    std::string compiler;
    std::string march;
    std::string machine;
    std::string include;
    std::string core_lib;
    std::string kernel_caps;
    uint32_t    capabilities{ 0 };
};

struct SpineEmitCToolchains {
    SpineEmitCToolchain host;
    SpineEmitCToolchain device;
    bool                cross{ false };
};

std::string          SpineEmitCHostMachine();
SpineEmitCToolchains ResolveSpineEmitCToolchains(const SpineEmitCCompileOptions & options);
// Executes argv directly, without a shell; returns stdout and throws on failure.
std::string          RunSpineCompiler(const SpineEmitCToolchain & toolchain, const std::vector<std::string> & args);
void                 VerifySpineElfMachine(const std::filesystem::path & path, const std::string & machine);
}  // namespace spacemit::backend
