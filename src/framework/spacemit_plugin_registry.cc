// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "framework/spacemit_plugin_registry.h"

namespace spacemit::framework {
struct RegistrarCtx {
    std::string                     name;
    std::string                     version;
    std::unordered_set<std::string> registered_keys;
};

PluginRegistry::PluginRegistry() = default;

PluginRegistry::~PluginRegistry() {
    std::lock_guard<std::mutex> lock(mutex_);
    destroyed_ = true;
    registrar_contexts_.clear();
}

PluginRegistry & PluginRegistry::Instance() {
    static PluginRegistry instance;
    return instance;
}

void PluginRegistry::TrackContext(std::unique_ptr<RegistrarCtx> ctx) {
    std::lock_guard<std::mutex> lock(mutex_);
    registrar_contexts_.push_back(std::move(ctx));
}

void PluginRegistry::ReleaseContext(RegistrarCtx * ctx) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (destroyed_) {
        return;
    }
    auto it = std::find_if(registrar_contexts_.begin(), registrar_contexts_.end(),
                           [ctx](const std::unique_ptr<RegistrarCtx> & p) { return p.get() == ctx; });
    if (it != registrar_contexts_.end()) {
        registrar_contexts_.erase(it);
    }
}

std::unique_ptr<plugin::PluginRegistrar> PluginRegistry::CreateRegistrar(const std::string & plugin_name,
                                                                         const std::string & plugin_version) {
    auto registrar = std::make_unique<plugin::PluginRegistrar>();
    // Create the RegistrarCtx — owned by PluginRegistry to avoid cross-module
    // new/delete mismatches at program exit.
    auto ctx       = std::make_unique<RegistrarCtx>(RegistrarCtx{ plugin_name, plugin_version, {} });
    registrar->_SetContext(ctx.get());
    TrackContext(std::move(ctx));
    return registrar;
}

void PluginRegistry::RegisterOperatorImpl(const std::string &                plugin_name,
                                          const std::string &                plugin_version,
                                          const std::string &                op_type,
                                          const std::string &                domain,
                                          plugin::PluginOperatorKind         kind,
                                          plugin::PluginRegistrar::FactoryFn factory,
                                          plugin::PluginRegistrar::CheckerFn checker) {
    std::lock_guard<std::mutex> lock(mutex_);

    // 检查重复注册（按 domain+op_type normalized key 去重）
    std::string norm_key = domain.empty() ? op_type : (domain + "." + op_type);
    for (const auto & existing : registered_operators_) {
        std::string existing_key =
            existing.domain.empty() ? existing.op_type : (existing.domain + "." + existing.op_type);
        if (existing_key == norm_key) {
            std::cerr << "[SpacemiT-EP] Plugin '" << plugin_name << "' v" << plugin_version << " attempts to register '"
                      << norm_key << "' already claimed by '" << existing.plugin_name << "' v"
                      << existing.plugin_version << " — first registration wins, skipping";
            return;
        }
    }

    registered_operators_.push_back({ plugin_name, plugin_version, op_type, domain, kind, factory, checker });
}

void PluginRegistry::RollbackPlugin(const std::string & plugin_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    registered_operators_.erase(
        std::remove_if(registered_operators_.begin(), registered_operators_.end(),
                       [&plugin_name](const OperatorInfo & info) { return info.plugin_name == plugin_name; }),
        registered_operators_.end());
}

std::vector<PluginRegistry::OperatorInfo> PluginRegistry::Registrations() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return registered_operators_;
}

void PluginRegistry::UnregisterPlugin(const std::string & name) {
    RollbackPlugin(name);
}

}  // namespace spacemit::framework

namespace spacemit::plugin {
PluginRegistrar::~PluginRegistrar() {
    if (internal_ptr_) {
        // Delegate cleanup to framework::PluginRegistry which owns all framework::RegistrarCtx objects.
        // This avoids cross-module new/delete mismatches at program exit.
        framework::PluginRegistry::Instance().ReleaseContext(static_cast<framework::RegistrarCtx *>(internal_ptr_));
        internal_ptr_ = nullptr;
    }
}

void PluginRegistrar::AddImpl(const std::string & op_type,
                              const std::string & domain,
                              PluginOperatorKind  kind,
                              FactoryFn           factory,
                              CheckerFn           checker) {
    if (!internal_ptr_) {
        throw std::logic_error("PluginRegistrar not initialized");
    }
    auto * ctx = static_cast<framework::RegistrarCtx *>(internal_ptr_);

    // 检查插件内重复注册
    std::string key = domain.empty() ? op_type : (domain + "." + op_type);
    if (ctx->registered_keys.count(key)) {
        throw std::runtime_error("Duplicate operator registration within plugin: " + key);
    }
    ctx->registered_keys.insert(key);

    framework::PluginRegistry::Instance().RegisterOperatorImpl(ctx->name, ctx->version, op_type, domain, kind, factory,
                                                               checker);
}

size_t PluginRegistrar::Count() const noexcept {
    auto * ctx = static_cast<const framework::RegistrarCtx *>(internal_ptr_);
    return ctx ? ctx->registered_keys.size() : 0;
}

}  // namespace spacemit::plugin
