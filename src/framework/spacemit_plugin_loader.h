// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "spacemit_ep_plugin.h"

namespace spacemit::framework {

// 当前 EP 的 ABI 版本号（编译时烘焙）
constexpr uint32_t kSpacemitEpAbiVersion = SPACEMIT_PLUGIN_ABI_VERSION;

// 当前 EP 的 SemVer（编译时烘焙，从 CMakeLists.txt 注入）
constexpr const char * kSpacemitEpVersion = SPACEMIT_EP_VERSION;

class PluginLibrary {
  public:
    explicit PluginLibrary(const std::string & path);
    ~PluginLibrary();

    // Non-copyable — double-dlclose risk
    PluginLibrary(const PluginLibrary &)             = delete;
    PluginLibrary & operator=(const PluginLibrary &) = delete;

    void Load();
    void Unload();

    const std::string & GetPath() const { return path_; }

    const std::string & GetName() const { return plugin_name_; }

    const std::string & GetVersion() const { return plugin_version_; }

    size_t AcquireRef() { return ++ref_count_; }

    size_t ReleaseRef() { return ref_count_ == 0 ? 0 : --ref_count_; }

    size_t RefCount() const { return ref_count_; }

  private:
    std::string path_;
    void *      handle_ = nullptr;

    std::string plugin_name_;
    std::string plugin_version_;
    std::string min_ep_version_;
    size_t      ref_count_ = 0;
};

/**
 * 加载插件库（线程安全）
 * 抛出 std::runtime_error 如果：
 *   - dlopen 失败
 *   - 缺少 SpacemitPluginGetAbiVersion / SpacemitPluginGetMetadata / SpacemitPluginInit
 *   - ABI 版本不匹配
 *   - EP 版本低于插件要求的 min_ep_version
 */
std::string LoadPluginLibrary(const std::string & path);

/**
 * Release a previously loaded plugin library. The last release removes global
 * plugin registrations before dlclose().
 */
void ReleasePluginLibrary(const std::string & path, const std::function<void(const std::string &)> & before_unload);

/**
 * 将 ';' 分隔的路径字符串拆分为 vector
 */
std::vector<std::string> SplitPaths(const std::string & paths);

}  // namespace spacemit::framework
