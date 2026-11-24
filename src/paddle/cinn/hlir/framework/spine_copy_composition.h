// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "paddle/cinn/hlir/framework/spine_bufferization.h"

namespace cinn::hlir::framework {

// Compose copy-written and copy-read rectangles (including mixed kernel+copy
// disjoint boxes and split-axis reshape views) into implemented tile-copy
// consumer/producer edges. Unsupported kernel inputs/outputs and external
// bindings retain materialization.
void RunSpineCopyComposition(SpineBufferizationResult & result);

}  // namespace cinn::hlir::framework
