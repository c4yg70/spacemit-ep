// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "frontend/onnxruntime/spacemit_provider_factory_creator.h"
#include "core/env.h"
#include "utils/utils.h"

#include "frontend/onnxruntime/onnxruntime_wraptypes.h"

namespace onnxruntime {

namespace spacemit {
template <typename T, typename ParseFunc>
void ParseStrToVec(std::string parse_str, std::vector<T> & result, ParseFunc parse_func) {
    std::vector<std::string> str_vec =
        absl::StrSplit(parse_str, ::spacemit::core::SPACEMIT_EP_FILTERDELIMETER, absl::SkipEmpty());
    for (const auto & item_str : str_vec) {
        result.push_back(parse_func(item_str));
    }
}

void ParseCustomDisabelOps(std::string parse_str, std::vector<std::string> & disable_ops) {
    ParseStrToVec<std::string>(parse_str, disable_ops, [](const std::string & s) { return s; });
}

void ParseStrToIntVec(std::string parse_str, std::vector<int> & result) {
    ParseStrToVec<int>(parse_str, result, [](const std::string & s) { return std::stoi(s); });
}

template <typename T, typename ToStringFunc>
std::string VecToStr(const std::vector<T> & vec, ToStringFunc to_string_func) {
    std::ostringstream oss;
    for (size_t i = 0; i < vec.size(); ++i) {
        oss << to_string_func(vec[i]);
        if (i < vec.size() - 1) {
            oss << ",";
        }
    }
    return oss.str();
}

std::string VecStrToStr(const std::vector<std::string> & str_vec) {
    return VecToStr<std::string>(str_vec, [](const std::string & s) { return s; });
}

std::string VecIntToStr(const std::vector<int> & str_vec) {
    return VecToStr<int>(str_vec, [](const int v) { return std::to_string(v); });
}

const char * SpineCoreArchName(SpineCoreArchID arch) {
    return ::spacemit::core::SpineCoreArchName(arch);
}

SpineCoreArchID ParseSpertBackend(const std::string & prefer_core_arch) {
    for (const auto & target : ::spacemit::core::kSpineCoreTargets) {
        if (target.name == prefer_core_arch) {
            return target.arch;
        }
    }
    SPINE_THROW_EX("Unsupported prefer core arch id: {0}", prefer_core_arch);
}
}  // namespace spacemit

SpaceMITExecutionProviderInfo::SpaceMITExecutionProviderInfo(const std::unordered_map<std::string, std::string> & po) {
    for (const char * removed : { "SPACEMIT_EP_DEBUG_DEFAULT_V2", "SPACEMIT_EP_DISABLE_TILE_COMPILER" }) {
        const char * value = std::getenv(removed);
        SPINE_EXPECT(!po.count(removed) && (!value || !*value),
                     "{} has been removed; use provider option "
                     "SPACEMIT_EP_IMPL_BACKEND=default/default_legacy/tile_compiler/mlir",
                     removed);
    }
    if (const auto it = po.find(::spacemit::core::SPACEMIT_EP_IMPL_BACKEND); it != po.end()) {
        impl_backend = ::spacemit::backend::ParseSpineBackend(it->second);
    }
    SPINE_EXPECT(::spacemit::backend::IsSpineBackendBuilt(impl_backend), "implementation backend {} is not built",
                 ::spacemit::backend::SpineBackendName(impl_backend));

    inter_thread_num = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
        ::spacemit::core::SPACEMIT_EP_INTER_THREAD_NUM, 1);
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_INTER_THREAD_NUM); it != po.end()) {
        inter_thread_num = std::stoi(it->second);
    }
    inter_thread_num = std::min<int64_t>(4, std::max<int64_t>(1, inter_thread_num));

    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_INTRA_THREAD_NUM); it != po.end()) {
        intra_thread_num = std::stoi(it->second);
    }

    // intra thread affinity
    intra_thread_affinity.clear();
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_INTRA_THREAD_AFFINITY); it != po.end()) {
        spacemit::ParseStrToIntVec(it->second, intra_thread_affinity);
    }
    spacemit::ParseStrToIntVec(::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
                                   ::spacemit::core::SPACEMIT_EP_INTRA_THREAD_AFFINITY, ""),
                               intra_thread_affinity);

    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD); it != po.end()) {
        use_global_thread_pool = std::stoi(it->second) > 0;
    }

    backend_handle    = spert::default_backend();
    auto core_arch_id = SpineCoreArchID(spert::backend_info(backend_handle).core_arch_id);
    SpineCoreInfo::GetSpineCoreArchInfo(core_arch_info, core_arch_id);

    spert_backend =
        ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(::spacemit::core::SPERT_BACKEND, "");
    epc_dir =
        ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(::spacemit::core::SPACEMIT_EP_EPC_DIR, "");
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_EPC_DIR); it != po.end()) {
        epc_dir = it->second;
    }
    if (auto it = po.find(::spacemit::core::SPERT_BACKEND); it != po.end()) {
        spert_backend = it->second;
    }

    if (!spert_backend.empty()) {
        core_arch_id   = spacemit::ParseSpertBackend(spert_backend);
        backend_handle = spert::backend(spert_backend);
        if (!backend_handle.valid()) {
            SPINE_THROW_EX("Failed to select backend for core arch id: {0}", spert_backend);
        }
        SpineCoreInfo::GetSpineCoreArchInfo(core_arch_info, core_arch_id);
    }

    // disable_float16_epilogue
    disable_float16_epilogue = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
                                   ::spacemit::core::SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE, 0) > 0;
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE); it != po.end()) {
        disable_float16_epilogue = std::stoi(it->second) > 0;
    }

    enable_blocklayout = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
                             ::spacemit::core::SPACEMIT_EP_ENABLE_BLOCKLAYOUT, 0) > 0;
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_ENABLE_BLOCKLAYOUT); it != po.end()) {
        enable_blocklayout = std::stoi(it->second) > 0;
    }
    if (core_arch_info.fields.core_arch_id != SpineCoreArchID::CoreArchA100) {
        enable_blocklayout = false;
    }

    // disable_tls_release
    int64_t default_tls_release_int = 0;
    if (core_arch_info.fields.core_arch_id == SpineCoreArchID::CoreArchA100) {
        default_tls_release_int = 1;
    }
    disable_tls_release = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
                              ::spacemit::core::SPACEMIT_EP_DISABLE_TLS_RELEASE, default_tls_release_int) > 0;
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DISABLE_TLS_RELEASE); it != po.end()) {
        disable_tls_release = std::stoi(it->second) > 0;
    }

    // dump_subgraphs
    dump_subgraphs = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
                         ::spacemit::core::SPACEMIT_EP_DUMP_SUBGRAPHS, 0) > 0;
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DUMP_SUBGRAPHS); it != po.end()) {
        dump_subgraphs = std::stoi(it->second) > 0;
    }

    // dump_tensors_prefix
    dump_tensors_prefix = ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
        ::spacemit::core::SPACEMIT_EP_DUMP_TENSORS, "");
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DUMP_TENSORS); it != po.end()) {
        dump_tensors_prefix = it->second;
    }

    // debug_profile_prefix
    debug_profile_prefix = ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
        ::spacemit::core::SPACEMIT_EP_DEBUG_PROFILE, "");
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DEBUG_PROFILE); it != po.end()) {
        debug_profile_prefix = it->second;
    }

    // disable_op_types
    disable_op_types.clear();
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DISABLE_OP_TYPE_FILTER); it != po.end()) {
        spacemit::ParseCustomDisabelOps(it->second, disable_op_types);
    }
    spacemit::ParseCustomDisabelOps(::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
                                        ::spacemit::core::SPACEMIT_EP_DISABLE_OP_TYPE_FILTER, ""),
                                    disable_op_types);

    // disable_passes
    disable_passes.clear();
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DISABLE_PASSES_FILTER); it != po.end()) {
        spacemit::ParseCustomDisabelOps(it->second, disable_passes);
    }
    spacemit::ParseCustomDisabelOps(::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
                                        ::spacemit::core::SPACEMIT_EP_DISABLE_PASSES_FILTER, ""),
                                    disable_passes);

    // disable_op_names
    disable_op_names.clear();
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DISABLE_OP_NAME_FILTER); it != po.end()) {
        spacemit::ParseCustomDisabelOps(it->second, disable_op_names);
    }
    spacemit::ParseCustomDisabelOps(::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
                                        ::spacemit::core::SPACEMIT_EP_DISABLE_OP_NAME_FILTER, ""),
                                    disable_op_names);

    // set accurate level of dynam_quant matmul
    dense_accuracy_level = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
        ::spacemit::core::SPACEMIT_EP_DENSE_ACCURACY_LEVEL, 0);
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_DENSE_ACCURACY_LEVEL); it != po.end()) {
        dense_accuracy_level = std::stoi(it->second);
    }

    const auto bucket_key = ::spacemit::core::SPACEMIT_SHAPE_BUCKET_SIZE;
    const auto bucket_it  = po.find(bucket_key);
    if (const auto * value = bucket_it == po.end() ? std::getenv(bucket_key) : bucket_it->second.c_str()) {
        std::istringstream input(value);
        SPINE_EXPECT((input >> shape_bucket_size) && input.eof() && shape_bucket_size > 0,
                     "{} requires a positive integer, got '{}'", bucket_key, value);
    }

    // TileCompiler compile-time fan-out. Unlike the runtime knobs above this one
    // is a pure compile-time tradeoff: it changes how long the tile compiler
    // takes, never what it produces.
    tile_compiler_compile_threads = ::spacemit::utils::ParseEnvironmentVariableWithDefault<int64_t>(
        ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS, 0);
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS); it != po.end()) {
        tile_compiler_compile_threads = std::stoi(it->second);
    }

    // Resolve one priority layer before consulting the next. An explicitly
    // empty provider value resets to the backend default and masks the env.
    const auto device_override = [&po](const char * canonical, const char * alias) {
        const auto current = po.find(canonical);
        const auto legacy  = po.find(alias);
        if (current != po.end() || legacy != po.end()) {
            if (current != po.end() && legacy != po.end() && current->second != legacy->second) {
                SPINE_THROW_EX("conflicting provider options {} and {}", canonical, alias);
            }
            return current != po.end() ? current->second : legacy->second;
        }
        // Compiler paths and ISA flags can contain spaces; preserve the entire
        // environment value rather than using the scalar stream parser.
        const char *      current_env   = std::getenv(canonical);
        const char *      legacy_env    = std::getenv(alias);
        const std::string current_value = current_env != nullptr ? current_env : "";
        const std::string legacy_value  = legacy_env != nullptr ? legacy_env : "";
        if (!current_value.empty() && !legacy_value.empty() && current_value != legacy_value) {
            SPINE_THROW_EX("conflicting environment variables {} and {}", canonical, alias);
        }
        return !current_value.empty() ? current_value : legacy_value;
    };
    // The device C++ compiler is shared by every backend (JIT and EPC): the
    // canonical key is SPACEMIT_EPC_DEVICE_CXX; the TILE_COMPILER spellings are
    // legacy aliases (the short TILE_COMPILER_CXX form being the older one).
    tile_compiler_cxx           = device_override(::spacemit::core::SPACEMIT_EPC_DEVICE_CXX,
                                                  ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX);
    const auto legacy_short_cxx = device_override(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX,
                                                  ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_CXX);
    if (tile_compiler_cxx.empty() && !legacy_short_cxx.empty()) {
        tile_compiler_cxx = legacy_short_cxx;
    }
    if (!tile_compiler_cxx.empty() && !legacy_short_cxx.empty() && tile_compiler_cxx != legacy_short_cxx) {
        SPINE_THROW_EX("conflicting provider options {} and {}", ::spacemit::core::SPACEMIT_EPC_DEVICE_CXX,
                       ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_CXX);
    }
    // The device ISA override is shared by both backends: the canonical key is
    // SPACEMIT_EPC_DEVICE_MARCH; the TILE_COMPILER spellings are legacy
    // aliases (the short TILE_COMPILER_MARCH being the older one).
    tile_compiler_march           = device_override(::spacemit::core::SPACEMIT_EPC_DEVICE_MARCH,
                                                    ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH);
    const auto legacy_short_march = device_override(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH,
                                                    ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_MARCH);
    if (tile_compiler_march.empty() && !legacy_short_march.empty()) {
        tile_compiler_march = legacy_short_march;
    }
    if (!tile_compiler_march.empty() && !legacy_short_march.empty() && tile_compiler_march != legacy_short_march) {
        SPINE_THROW_EX("conflicting provider options {} and {}", ::spacemit::core::SPACEMIT_EPC_DEVICE_MARCH,
                       ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_MARCH);
    }
    // ccpkg is shared by every backend (JIT and EPC): the canonical key is
    // SPACEMIT_EPC_DEVICE_CCPKG_DIR; the TILE_COMPILER spelling is a legacy
    // alias. Same-priority conflicts are rejected like the CXX/MARCH aliases.
    const auto resolve_ccpkg_dir = [&po]() -> std::string {
        const char * canonical_env = std::getenv(::spacemit::core::SPACEMIT_EPC_DEVICE_CCPKG_DIR);
        const char * legacy_env    = std::getenv(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR);
        const auto   canonical_po  = po.find(::spacemit::core::SPACEMIT_EPC_DEVICE_CCPKG_DIR);
        const auto   legacy_po     = po.find(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR);
        if (canonical_po != po.end() && legacy_po != po.end() && canonical_po->second != legacy_po->second) {
            SPINE_THROW_EX("conflicting provider options {} and {}", ::spacemit::core::SPACEMIT_EPC_DEVICE_CCPKG_DIR,
                           ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR);
        }
        if (canonical_env && legacy_env && std::string(canonical_env) != std::string(legacy_env)) {
            SPINE_THROW_EX("conflicting environment variables {} and {}",
                           ::spacemit::core::SPACEMIT_EPC_DEVICE_CCPKG_DIR,
                           ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR);
        }
        if (canonical_po != po.end()) {
            return canonical_po->second;
        }
        if (legacy_po != po.end()) {
            return legacy_po->second;
        }
        if (canonical_env) {
            return canonical_env;
        }
        return legacy_env ? legacy_env : "";
    };
    tile_compiler_ccpkg_dir = resolve_ccpkg_dir();
    // Plugin library path: env var is the baseline, provider_options overrides
    plugin_lib_path         = ::spacemit::utils::ParseEnvironmentVariableWithDefault<std::string>(
        ::spacemit::core::SPACEMIT_EP_PLUGIN_LIB, "");
    if (auto it = po.find(::spacemit::core::SPACEMIT_EP_PLUGIN_LIB); it != po.end()) {
        plugin_lib_path = it->second;
    }
    if (!epc_dir.empty()) {
        using ::spacemit::backend::SpineImplBackendKind;
        SPINE_EXPECT(impl_backend == SpineImplBackendKind::kTileCompiler ||
                         impl_backend == SpineImplBackendKind::kSpineMLIRCompiler,
                     "EPC export requires SPACEMIT_EP_IMPL_BACKEND=tile_compiler or mlir");
    }
    SPINE_EXPECT(
        plugin_lib_path.empty() || impl_backend == ::spacemit::backend::SpineImplBackendKind::kDefaultLegacyImpl,
        "legacy operator plugins require SPACEMIT_EP_IMPL_BACKEND=default_legacy");
}

int64_t SpaceMITExecutionProviderInfo::InterThreadNum() const {
    return inter_thread_num;
}

int64_t SpaceMITExecutionProviderInfo::IntraThreadNum() const {
    if (intra_thread_num <= 0) {
        // ONNX Runtime's intra-op thread count lives in OrtSessionOptions, which a plugin
        // cannot read. Default to the AI core count instead; callers that need a specific
        // value pass SPACEMIT_EP_INTRA_THREAD_NUM explicitly.
        const auto ai_core_count = spert::backend_info(backend_handle).num_cores;
        intra_thread_num         = static_cast<int64_t>(std::max<size_t>(ai_core_count, 1));
    }
    // SpeRT hot-spin for ctx->sync() requires launch grid == checked-out CC
    // workers. Extra tiles are multiplexed and take the parking barrier path.
    const auto ai_core_count = spert::backend_info(backend_handle).num_cores;
    if (ai_core_count > 0 && intra_thread_num > static_cast<int64_t>(ai_core_count)) {
        LOGS_DEFAULT(WARNING) << "[SpacemiT-EP] intra thread num " << intra_thread_num << " exceeds SpeRT CC cores "
                              << ai_core_count << "; clamping to the CC count.";
        intra_thread_num = static_cast<int64_t>(ai_core_count);
    }
    if (intra_thread_num < 1) {
        intra_thread_num = 1;
    }
    return intra_thread_num;
}

ProviderOptions SpaceMITExecutionProviderInfo::ToProviderOptions(const SpaceMITExecutionProviderInfo & info) {
    const ProviderOptions options{
        { ::spacemit::core::SPACEMIT_EP_IMPL_BACKEND,                   ::spacemit::backend::SpineBackendName(info.impl_backend) },
        { ::spacemit::core::SPACEMIT_EP_INTER_THREAD_NUM,               std::to_string(info.InterThreadNum())                    },
        { ::spacemit::core::SPACEMIT_EP_INTRA_THREAD_NUM,               std::to_string(info.IntraThreadNum())                    },
        { ::spacemit::core::SPACEMIT_EP_INTRA_THREAD_AFFINITY,          spacemit::VecIntToStr(info.intra_thread_affinity)        },
        { ::spacemit::core::SPACEMIT_EP_USE_GLOBAL_INTRA_THREAD,        info.use_global_thread_pool ? "true" : "false"           },
        { ::spacemit::core::SPACEMIT_EP_DISABLE_FLOAT16_EPILOGUE,       info.disable_float16_epilogue ? "true" : "false"         },
        { ::spacemit::core::SPACEMIT_EP_ENABLE_BLOCKLAYOUT,             info.enable_blocklayout ? "true" : "false"               },
        { ::spacemit::core::SPERT_BACKEND,                              info.spert_backend                                       },
        { ::spacemit::core::SPACEMIT_EP_EPC_DIR,                        info.epc_dir                                             },
        { ::spacemit::core::SPACEMIT_EP_DISABLE_TLS_RELEASE,            info.disable_tls_release ? "true" : "false"              },
        { ::spacemit::core::SPACEMIT_EP_DUMP_SUBGRAPHS,                 info.dump_subgraphs ? "true" : "false"                   },
        { ::spacemit::core::SPACEMIT_EP_DUMP_TENSORS,                   info.dump_tensors_prefix                                 },
        { ::spacemit::core::SPACEMIT_EP_DEBUG_PROFILE,                  info.debug_profile_prefix                                },
        { ::spacemit::core::SPACEMIT_EP_DISABLE_OP_TYPE_FILTER,         spacemit::VecStrToStr(info.disable_op_types)             },
        { ::spacemit::core::SPACEMIT_EP_DISABLE_PASSES_FILTER,          spacemit::VecStrToStr(info.disable_passes)               },
        { ::spacemit::core::SPACEMIT_EP_DISABLE_OP_NAME_FILTER,         spacemit::VecStrToStr(info.disable_op_names)             },
        { ::spacemit::core::SPACEMIT_EP_DENSE_ACCURACY_LEVEL,           std::to_string(info.dense_accuracy_level)                },
        { ::spacemit::core::SPACEMIT_SHAPE_BUCKET_SIZE,                 std::to_string(info.shape_bucket_size)                   },
        { ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_COMPILE_THREADS,
         std::to_string(info.tile_compiler_compile_threads)                                                                      },
        { ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX,       info.tile_compiler_cxx                                   },
        { ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH,     info.tile_compiler_march                                 },
        { ::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR, info.tile_compiler_ccpkg_dir                             },
        { ::spacemit::core::SPACEMIT_EP_PLUGIN_LIB,                     info.plugin_lib_path                                     },
    };
    return options;
}

}  // namespace onnxruntime
