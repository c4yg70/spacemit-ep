// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

namespace pir { class Program; }

namespace cinn::tile_compiler {
// Update inferred shapes and concrete Conv padding without changing SSA identity.
void RunPassesInferShape(::pir::Program * program);
}  // namespace cinn::tile_compiler
