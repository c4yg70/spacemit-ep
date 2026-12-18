// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "framework/spacemit_plugin_loader.h"
#include "framework/spacemit_plugin_registry.h"
#include "spacemit_ep_plugin.h"
#include "utils/utils.h"
#include <dlfcn.h>

namespace spacemit::framework {

static std::vector<std::unique_ptr<PluginLibrary>> loaded_plugins_;
static std::mutex                                  plugin_load_mutex_;

// 简易 SemVer 比较（仅支持 major.minor.patch 格式）
static bool SemVerLessEqual(const std::string & lhs, const std::string & rhs) {
    auto parse = [](const std::string & v) -> std::tuple<int, int, int> {
        int major = 0, minor = 0, patch = 0;
        if (std::sscanf(v.c_str(), "%d.%d.%d", &major, &minor, &patch) != 3) {
            throw std::invalid_argument("Malformed version string: " + v);
        }
        return { major, minor, patch };
    };
    return parse(lhs) <= parse(rhs);
}

PluginLibrary::PluginLibrary(const std::string & path) : path_(path) {}

PluginLibrary::~PluginLibrary() {
    // Keep successfully loaded plugins resident until process exit.
    // Plugin registration stores factory/checker std::function objects whose
    // erased manager functions live in the plugin shared object. dlclose() here
    // can unload those code pages before global registries are destroyed, which
    // causes teardown-time crashes after an otherwise successful inference.
    Unload();
}

void PluginLibrary::Load() {
    handle_ = dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_) {
        const char * error = dlerror();
        SPINE_THROW_EX("Failed to load plugin: {}, error: {}", path_, (error ? error : "unknown"));
    }

    // ========================================================================
    // 1. ABI 版本协商（严格相等）
    // ========================================================================
    typedef uint32_t (*GetAbiVersionFunc)(void);
    auto get_abi_version = reinterpret_cast<GetAbiVersionFunc>(dlsym(handle_, "SpacemitPluginGetAbiVersion"));
    if (!get_abi_version) {
        Unload();
        SPINE_THROW_EX("Plugin missing SpacemitPluginGetAbiVersion: {}", path_);
    }

    uint32_t plugin_abi = get_abi_version();
    if (plugin_abi != kSpacemitEpAbiVersion) {
        Unload();
        SPINE_THROW_EX("ABI version mismatch: plugin={}, EP={} ({})", plugin_abi, kSpacemitEpAbiVersion, path_);
    }

    // ========================================================================
    // 2. 读取插件元数据（SemVer 兼容性检查）
    // ========================================================================
    typedef const ::spacemit::plugin::PluginMetadata * (*GetMetadataFunc)(void);
    auto get_metadata = reinterpret_cast<GetMetadataFunc>(dlsym(handle_, "SpacemitPluginGetMetadata"));
    if (!get_metadata) {
        Unload();
        SPINE_THROW_EX("Plugin missing SpacemitPluginGetMetadata: {}", path_);
    }

    const auto * meta = get_metadata();
    if (!meta || !meta->name || !meta->version || !meta->min_ep_version) {
        Unload();
        SPINE_THROW_EX("Plugin metadata incomplete: {}", path_);
    }

    plugin_name_    = meta->name;
    plugin_version_ = meta->version;
    min_ep_version_ = meta->min_ep_version;

    // 检查 EP 版本是否满足插件要求
    // 空字符串表示插件没有最低版本要求，跳过检查
    if (!min_ep_version_.empty() && !SemVerLessEqual(min_ep_version_, kSpacemitEpVersion)) {
        Unload();
        SPINE_THROW_EX("Plugin '{}' requires EP >= {}, but current EP is {} ({})", plugin_name_, min_ep_version_,
                       kSpacemitEpVersion, path_);
    }

    // ========================================================================
    // 3. Find and call plugin init function
    // ========================================================================
    typedef void (*InitFunc)(::spacemit::plugin::PluginRegistrar *);
    InitFunc init_func = reinterpret_cast<InitFunc>(dlsym(handle_, "SpacemitPluginInit"));
    if (!init_func) {
        Unload();
        SPINE_THROW_EX("Plugin missing SpacemitPluginInit: {}", path_);
    }

    // 创建 registrar 并传入插件，收集算子注册
    auto & registry  = PluginRegistry::Instance();
    auto   registrar = registry.CreateRegistrar(plugin_name_, plugin_version_);

    try {
        init_func(registrar.get());
    } catch (const std::exception & e) {
        registry.RollbackPlugin(plugin_name_);
        Unload();
        SPINE_THROW_EX("Plugin init failed: {} ({})", e.what(), path_);
    }

    std::cerr << "[SpacemiT-EP] loaded plugin '" << plugin_name_ << "' v" << plugin_version_ << " from " << path_;
}

void PluginLibrary::Unload() {
    if (handle_) {
        dlclose(handle_);
        handle_ = nullptr;
    }
}

std::string LoadPluginLibrary(const std::string & path) {
    std::lock_guard<std::mutex> lock(plugin_load_mutex_);
    for (const auto & plugin : loaded_plugins_) {
        if (plugin->GetPath() == path) {
            plugin->AcquireRef();
            return plugin->GetName();
        }
    }

    auto plugin = std::make_unique<PluginLibrary>(path);
    plugin->Load();
    plugin->AcquireRef();
    auto plugin_name = plugin->GetName();
    loaded_plugins_.push_back(std::move(plugin));
    return plugin_name;
}

void ReleasePluginLibrary(const std::string & path, const std::function<void(const std::string &)> & before_unload) {
    std::unique_ptr<PluginLibrary> plugin_to_unload;
    std::string                    plugin_name;

    {
        std::unique_lock<std::mutex> lock(plugin_load_mutex_);
        auto                         it = std::find_if(loaded_plugins_.begin(), loaded_plugins_.end(),
                                                       [&path](const auto & plugin) { return plugin->GetPath() == path; });
        if (it == loaded_plugins_.end()) {
            return;
        }

        if ((*it)->ReleaseRef() > 0) {
            return;
        }

        plugin_name      = (*it)->GetName();
        plugin_to_unload = std::move(*it);
        loaded_plugins_.erase(it);
    }

    before_unload(plugin_name);
}

std::vector<std::string> SplitPaths(const std::string & paths) {
    std::vector<std::string> result;
    std::istringstream       stream(paths);
    std::string              token;
    while (std::getline(stream, token, ';')) {
        // Trim leading and trailing whitespace
        token.erase(0, token.find_first_not_of(" \t\r\n"));
        token.erase(token.find_last_not_of(" \t\r\n") + 1);
        if (!token.empty()) {
            result.push_back(token);
        }
    }
    return result;
}

}  // namespace spacemit::framework
