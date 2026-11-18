// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// A standalone plugin may use this name for another runtime. The public SDK
// must not reopen it or require internal bridge declarations inside it.
namespace unrelated_runtime {}
namespace onnxruntime = unrelated_runtime;

#include "spacemit_ep_plugin.h"
