// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>

#include "spacemit_ep_core.h"

namespace spacemit::framework {
class PluginRegistry;
}

namespace spacemit {
namespace plugin {

// Source-only plugin registration framework. Execution contexts and graph
// views are opaque. The EP neither binds these callbacks nor exports an SDK.
class SpinePluginNode;
class SpinePluginGraphViewer;
class SpinePluginContext;

/// Return the byte size for a given DLDataType.
/// Unknown types return 0; callers should handle that case.
inline size_t DataTypeByteSize(DLDataType dt) noexcept {
    return ::spacemit::core::DTypeByteSize(dt);
}

enum class PluginOperatorKind { FullOperator, DispatchOnly };

class SpineCustomOperator {
  public:
    virtual ~SpineCustomOperator()                 = default;
    virtual void Compile(SpinePluginContext & ctx) = 0;

    virtual void ReCompile(SpinePluginContext & ctx) {}

    virtual void KernelDispatch(SpinePluginContext & ctx) = 0;

    virtual void Predict(SpinePluginContext & ctx) {}

    virtual std::pair<bool, int64_t> CheckCapability(const SpinePluginNode &        node,
                                                     const SpinePluginGraphViewer & graph_viewer) const {
        return { true, 100 };
    }
};

class PluginRegistrar {
  public:
    PluginRegistrar() = default;
    ~PluginRegistrar();
    PluginRegistrar(const PluginRegistrar &)             = delete;
    PluginRegistrar & operator=(const PluginRegistrar &) = delete;

    template <typename OpClass> PluginRegistrar & Add(const std::string & op_type, const std::string & domain = "") {
        return AddOperator<OpClass>(op_type, domain);
    }

    template <typename OpClass>
    PluginRegistrar & AddOperator(const std::string & op_type, const std::string & domain = "") {
        return Register<OpClass>(op_type, domain, PluginOperatorKind::FullOperator);
    }

    template <typename OpClass>
    PluginRegistrar & AddDispatch(const std::string & op_type, const std::string & domain = "") {
        return Register<OpClass>(op_type, domain, PluginOperatorKind::DispatchOnly);
    }

    size_t Count() const noexcept;

  private:
    template <typename OpClass>
    PluginRegistrar & Register(const std::string & op_type, const std::string & domain, PluginOperatorKind kind) {
        AddImpl(
            op_type, domain, kind, []() -> std::unique_ptr<SpineCustomOperator> { return std::make_unique<OpClass>(); },
            [](const SpinePluginNode & node, const SpinePluginGraphViewer & viewer) {
                return OpClass{}.CheckCapability(node, viewer);
            });
        return *this;
    }

    using FactoryFn = std::function<std::unique_ptr<SpineCustomOperator>()>;
    using CheckerFn = std::function<std::pair<bool, int64_t>(const SpinePluginNode &, const SpinePluginGraphViewer &)>;
    void AddImpl(const std::string & op_type,
                 const std::string & domain,
                 PluginOperatorKind  kind,
                 FactoryFn           factory,
                 CheckerFn           checker);

    void * internal_ptr_ = nullptr;

    void _SetContext(void * ctx) { internal_ptr_ = ctx; }
    friend class ::spacemit::framework::PluginRegistry;
};

// ============================================================================
// Declarative batch registration macros
// ============================================================================

#define SPACEMIT_PLUGIN_REGISTER_OP(registrar, domain, OpClass, op_type) \
    do {                                                                 \
        (registrar).Add<OpClass>(op_type, domain);                       \
    } while (0)

// ============================================================================
// Plugin metadata and version declaration
// ============================================================================

#define SPACEMIT_PLUGIN_ABI_VERSION 3u

struct PluginMetadata {
    const char * name;
    const char * version;
    const char * min_ep_version;
    const char * description;
    const char * author;
};

/// SPACEMIT_PLUGIN_DECLARE_VERSION(name, version, min_ep_version, desc, author)
///
/// Call once in the plugin source file. Automatically generates the two
/// extern "C" entry points required by the EP loader:
///   - SpacemitPluginGetAbiVersion()
///   - SpacemitPluginGetMetadata()
///
/// Usage:
///   SPACEMIT_PLUGIN_DECLARE_VERSION("MyPlugin", "1.0.0", "2.0.0",
///                                   "My custom plugin", "Author Name");
#define SPACEMIT_PLUGIN_DECLARE_VERSION(plugin_name, plugin_version, ep_min_version, ...)                         \
    extern "C" __attribute__((visibility("default"))) uint32_t SpacemitPluginGetAbiVersion() {                    \
        return SPACEMIT_PLUGIN_ABI_VERSION;                                                                       \
    }                                                                                                             \
    extern "C" __attribute__((visibility("default"))) const ::spacemit::plugin::PluginMetadata *                  \
    SpacemitPluginGetMetadata() {                                                                                 \
        static const ::spacemit::plugin::PluginMetadata kMeta{ (plugin_name), (plugin_version), (ep_min_version), \
                                                               ##__VA_ARGS__ };                                   \
        return &kMeta;                                                                                            \
    }

}  // namespace plugin
}  // namespace spacemit

// ============================================================================
// Plugin entry point — must be implemented by every plugin
// ============================================================================

extern "C" void SpacemitPluginInit(::spacemit::plugin::PluginRegistrar * registrar);
