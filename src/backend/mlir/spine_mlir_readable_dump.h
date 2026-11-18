// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

namespace spacemit::backend {

// Simplify a text-only MLIR dump after compiler tools have consumed it. The
// in-memory module and bytecode remain unchanged for compilation/diagnostics.
bool SimplifyReadableMlirDump(const std::string & path, std::string & error);

}  // namespace spacemit::backend
