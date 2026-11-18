// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <cstddef>
#include <cstdint>
#include <vector>

// Deliberately reproduce ABI 1 without including the current plugin header.
extern "C" uint32_t SpacemitPluginGetAbiVersion() {
    return 1;
}

#ifdef LEGACY_PLUGIN_REFERENCES_DTYPE
namespace spacemit::plugin {
enum class DataType : int32_t;

class SpinePluginContext {
  public:
    void SetOutputTensorInfo(size_t, DataType, const std::vector<int64_t> &);
};
}  // namespace spacemit::plugin

// RTLD_NOW must fail safely before the version getter can be called.
extern "C" void LegacyOutputType(spacemit::plugin::SpinePluginContext * ctx) {
    ctx->SetOutputTensorInfo(0, static_cast<spacemit::plugin::DataType>(1), { 1 });
}
#endif
