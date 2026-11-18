// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

// ort header files
#include "utils/utils.h"

#include "backend/spine_executor_factory.h"
#include "core/cpu_utils.h"
#include "frontend/onnxruntime/onnxruntime_wraptypes.h"
#include "spert.hpp"

namespace onnxruntime {

namespace spacemit {
// The spert backend name a core arch was resolved from, or nullptr when this
// build has no name for it. Declared next to the forward mapping so the two
// cannot drift apart.
const char * SpineCoreArchName(SpineCoreArchID arch);
}  // namespace spacemit

class SpaceMITExecutionProviderInfo {
  public:
    SpaceMITExecutionProviderInfo() : SpaceMITExecutionProviderInfo(std::unordered_map<std::string, std::string>{}) {}

    explicit SpaceMITExecutionProviderInfo(const std::unordered_map<std::string, std::string> & po);

    int64_t InterThreadNum() const;
    int64_t IntraThreadNum() const;

    static ProviderOptions ToProviderOptions(const SpaceMITExecutionProviderInfo & info);

    std::vector<std::string> disable_op_types{};
    std::vector<std::string> disable_passes{};
    std::vector<int>         intra_thread_affinity{};
    std::vector<std::string> disable_op_names{};

    bool    disable_float16_epilogue{ false };
    bool    disable_tls_release{ false };
    bool    dump_subgraphs{ false };
    bool    is_qdq_model{ false };
    bool    use_global_thread_pool{ false };
    bool    enable_blocklayout{ false };
    int64_t dense_accuracy_level{ 0 };
    // TileCompiler host-side compile fan-out; 0 = auto (see env.h).
    int64_t tile_compiler_compile_threads{ 0 };

    // Canonical device overrides after resolving provider/env aliases (env.h).
    // Empty selects the current mode/backend default.
    std::string tile_compiler_cxx;
    std::string tile_compiler_march;
    std::string tile_compiler_ccpkg_dir;

    std::string dump_tensors_prefix;
    std::string debug_profile_prefix;
    std::string spert_backend;
    std::string plugin_lib_path;
    // Non-empty puts the session in EPC export mode: the whole model must land
    // on the TileCompiler region and the artifacts are handed to the registered
    // export sink. See doc/tile_compiler/spine_epc_runtime.md.
    std::string epc_dir;

    ::spacemit::backend::SpineImplBackendKind impl_backend{ ::spacemit::backend::SpineImplBackendKind::kDefaultImpl };
    spert::BackendHandle                      backend_handle{};
    SpineArchInfoDef                          core_arch_info{ .value = 0 };

  protected:
    int64_t         inter_thread_num{ 1 };
    mutable int64_t intra_thread_num{ -1 };
};

/// Parsed provider options. The EP used to wrap these in an IExecutionProviderFactory,
/// which is an ORT-internal interface a plugin cannot implement; the options are now
/// handed straight to SpacemitEp at construction time.
struct SpaceMITProviderFactoryCreator {
    static SpaceMITExecutionProviderInfo Create(const std::unordered_map<std::string, std::string> & provider_options) {
        return SpaceMITExecutionProviderInfo{ provider_options };
    }
};
}  // namespace onnxruntime
