// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "utils/utils.h"

namespace spacemit::plugin {
void RegisterDefaultLegacyPluginOperators();
void UnregisterDefaultLegacyPluginOperators(const std::string & plugin_name);
}  // namespace spacemit::plugin
