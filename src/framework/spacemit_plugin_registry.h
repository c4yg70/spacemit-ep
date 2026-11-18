// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_ep_plugin.h"
#include "utils/utils.h"

namespace spacemit::framework {
class PluginRegistry {
  public:
    struct OperatorInfo {
        std::string                        plugin_name, plugin_version, op_type, domain;
        plugin::PluginOperatorKind         kind;
        plugin::PluginRegistrar::FactoryFn factory;
        plugin::PluginRegistrar::CheckerFn checker;
    };

    static PluginRegistry &                  Instance();
    std::unique_ptr<plugin::PluginRegistrar> CreateRegistrar(const std::string & name, const std::string & version);
    std::vector<OperatorInfo>                Registrations() const;
    void                                     UnregisterPlugin(const std::string & name);
    void                                     RollbackPlugin(const std::string & name);

  private:
    friend class plugin::PluginRegistrar;
    PluginRegistry();
    ~PluginRegistry();
    void                                              RegisterOperatorImpl(const std::string &,
                                                                           const std::string &,
                                                                           const std::string &,
                                                                           const std::string &,
                                                                           plugin::PluginOperatorKind,
                                                                           plugin::PluginRegistrar::FactoryFn,
                                                                           plugin::PluginRegistrar::CheckerFn);
    void                                              TrackContext(std::unique_ptr<struct RegistrarCtx>);
    void                                              ReleaseContext(struct RegistrarCtx *);
    std::vector<OperatorInfo>                         registered_operators_;
    std::vector<std::unique_ptr<struct RegistrarCtx>> registrar_contexts_;
    mutable std::mutex                                mutex_;
    bool                                              destroyed_{ false };
};
}  // namespace spacemit::framework
