// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// The compile driver creates a session, collects its exported region and
// atomically publishes the bundle. Init runs on the compilation host to pack
// weights. Native riscv64 also warms up Forward; x86 never runs device code.

// clang-format off
#include "onnxruntime_c_api.h"
#include "onnxruntime_session_options_config_keys.h"
// clang-format on

#include "epc_cli/spine_epc_writer.h"
#include "epc_runtime/spine_epc_format.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "core/spine_exception.h"
#include "epc_cli/spine_epc_compile.h"

#include "core/env.h"

namespace spacemit::epc {
namespace {

// One EPC compilation at a time. The export sink is process-global -- the
// tile-compiler dispatch reaches it through ActiveSpineEpcSink() -- so two
// concurrent compilations would hand each other their artifacts.
std::mutex g_compile_mutex;

struct StatusGuard {
    const OrtApi * api;
    OrtStatus *    status;

    ~StatusGuard() {
        if (status != nullptr) {
            api->ReleaseStatus(status);
        }
    }
};

void Check(const OrtApi * api, OrtStatus * status, const std::string & what) {
    if (status == nullptr) {
        return;
    }
    const std::string message = api->GetErrorMessage(status);
    api->ReleaseStatus(status);
    SPINE_THROW_EX("{}: {}", what, message);
}

size_t OrtElementSize(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
            return 4;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
            return 2;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
            return 8;
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
            return 1;
        default:
            SPINE_THROW_EX("unsupported session input element type {}", static_cast<int>(type));
    }
}

// A staging directory next to the destination: a rename into place is only
// atomic within one filesystem, and the destination is where the caller wants
// the bundle to end up.
std::string StagingDirFor(const std::string & output_dir) {
    return output_dir + ".epc-staging-" + std::to_string(::getpid());
}

// Publishes `staging` as `output_dir`. The previous bundle, if any, stays intact
// until the replacement is complete, and is restored if the swap fails.
void PublishStaging(const std::string & staging, const std::string & output_dir) {
    std::error_code   error;
    const bool        had_previous = std::filesystem::exists(output_dir, error);
    const std::string backup       = output_dir + ".epc-previous-" + std::to_string(::getpid());

    if (had_previous) {
        std::filesystem::rename(output_dir, backup, error);
        if (error) {
            SPINE_THROW_EX("cannot move the existing bundle {} aside: {}", output_dir, error.message());
        }
    }
    std::filesystem::rename(staging, output_dir, error);
    if (error) {
        const std::string reason = error.message();
        if (had_previous) {
            std::error_code ignored;
            std::filesystem::rename(backup, output_dir, ignored);
        }
        SPINE_THROW_EX("cannot publish the new bundle as {}: {}", output_dir, reason);
    }
    if (had_previous) {
        std::error_code ignored;
        std::filesystem::remove_all(backup, ignored);
    }
}

}  // namespace

SpineEpcCompileResult CompileSpineModel(const SpineEpcCompileRequest & request, const OrtApi * ort_api) {
    const auto device_override = [](const std::string & canonical, const std::string & alias,
                                    const char * canonical_name, const char * alias_name) {
        if (!canonical.empty() && !alias.empty() && canonical != alias) {
            SPINE_THROW_EX("conflicting EPC options {} and {}", canonical_name, alias_name);
        }
        return !canonical.empty() ? canonical : alias;
    };
    const std::string device_cxx   = device_override(request.device_cxx, request.cxx, "device_cxx", "cxx");
    const std::string device_march = device_override(request.device_march, request.march, "device_march", "march");
    if (ort_api == nullptr) {
        SPINE_THROW_EX("CompileSpineModel needs the caller's OrtApi");
    }
    if (request.model_path.empty()) {
        SPINE_THROW_EX("SpineEpcCompileRequest::model_path is empty");
    }
    if (request.output_dir.empty()) {
        SPINE_THROW_EX("SpineEpcCompileRequest::output_dir is empty");
    }
    if (request.num_threads < 1) {
        SPINE_THROW_EX("SpineEpcCompileRequest::num_threads must be at least 1, got {}", request.num_threads);
    }
    {
        std::error_code error;
        if (!std::filesystem::exists(request.model_path, error)) {
            SPINE_THROW_EX("model {} does not exist", request.model_path);
        }
    }
    if (ActiveSpineEpcSink() != nullptr) {
        SPINE_THROW_EX("an EPC compilation is already in progress in this process");
    }

    std::lock_guard<std::mutex> compile_lock(g_compile_mutex);

    const std::string staging = StagingDirFor(request.output_dir);
    {
        std::error_code error;
        std::filesystem::remove_all(staging, error);
        std::filesystem::create_directories(staging, error);
        if (error) {
            SPINE_THROW_EX("cannot create the staging directory {}: {}", staging, error.message());
        }
    }

    // Anything below that throws must not leave the staging directory behind:
    // "no bundle" has to mean no trace of one.
    struct StagingCleanup {
        std::string path;
        bool        armed{ true };

        ~StagingCleanup() {
            if (armed) {
                std::error_code ignored;
                std::filesystem::remove_all(path, ignored);
            }
        }
    } cleanup{ staging };

    SpineEpcWriter    writer(staging, request.keep_generated_source, request.bundle_core_lib);
    SpineEpcSinkScope sink_scope(&writer);

    // Everything the compilation needs travels as a provider option: the export
    // staging directory, the thread count, the core arch and device
    // toolchain overrides. None of it touches the process environment, so a
    // session in this process that is not this compilation is unaffected.
    std::unordered_map<std::string, std::string> provider_options;
    provider_options[::spacemit::core::SPACEMIT_EP_IMPL_BACKEND]     = "tile_compiler";
    provider_options[::spacemit::core::SPACEMIT_EP_EPC_DIR]          = staging;
    provider_options[::spacemit::core::SPACEMIT_EP_INTRA_THREAD_NUM] = std::to_string(request.num_threads);
    // Keep session diagnostics outside staging: the session's profile is flushed
    // on destruction, after publication has renamed the staging directory.
    // Unset flags retain the existing, independent environment defaults.
    if (request.enable_dump || request.enable_profiling) {
        auto diagnostic_prefix = std::filesystem::absolute(request.output_dir).lexically_normal();
        if (diagnostic_prefix.filename().empty()) {
            diagnostic_prefix = diagnostic_prefix.parent_path();
        }
        if (request.enable_dump) {
            provider_options[::spacemit::core::SPACEMIT_EP_DUMP_TENSORS] = diagnostic_prefix.string() + ".dump";
        }
        if (request.enable_profiling) {
            provider_options[::spacemit::core::SPACEMIT_EP_DEBUG_PROFILE] = diagnostic_prefix.string() + ".profile";
        }
    }
    // The toolchain overrides are set only when the request carries one. A
    // provider option wins over its environment variable, so setting an empty
    // one would mask a kit the caller exported from cc_env.sh instead of
    // deferring to it.
    const auto set_toolchain_override = [&provider_options](const char * name, const std::string & value) {
        if (!value.empty()) {
            provider_options[name] = value;
        }
    };
    set_toolchain_override(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CXX, device_cxx);
    set_toolchain_override(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_MARCH, device_march);
    set_toolchain_override(::spacemit::core::SPACEMIT_EP_TILE_COMPILER_DEVICE_CCPKG_DIR, request.ccpkg_dir);
    if (!request.prefer_core_arch.empty()) {
        provider_options[::spacemit::core::SPERT_BACKEND] = request.prefer_core_arch;
    }

    OrtEnv *            env     = nullptr;
    OrtSession *        session = nullptr;
    OrtSessionOptions * options = nullptr;

    struct SessionCleanup {
        const OrtApi *      api{ nullptr };
        OrtEnv *            env{ nullptr };
        OrtSession *        session{ nullptr };
        OrtSessionOptions * options{ nullptr };

        ~SessionCleanup() {
            if (session != nullptr) {
                api->ReleaseSession(session);
            }
            if (options != nullptr) {
                api->ReleaseSessionOptions(options);
            }
            if (env != nullptr) {
                api->ReleaseEnv(env);
            }
        }
    } session_cleanup{ ort_api };

    Check(ort_api, ort_api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "spine_epc", &env),
          "cannot create an ORT environment");
    session_cleanup.env = env;
    Check(ort_api, ort_api->CreateSessionOptions(&options), "cannot create session options");
    session_cleanup.options = options;

    Check(ort_api, ort_api->DisableMemPattern(options), "cannot disable memory patterns");
    Check(ort_api, ort_api->DisableCpuMemArena(options), "cannot disable CPU memory arena");

    // THE admission mechanism. With CPU fallback disabled and no CPU EP
    // appended, ORT fails session creation the moment any node would land on the
    // CPU -- which is exactly the "the whole model must be on one region"
    // requirement, enforced by ORT rather than inferred by us. Appending the CPU
    // EP here is not merely unnecessary, it is an error ORT rejects.
    Check(ort_api, ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsDisableCPUEPFallback, "1"),
          "cannot disable CPU EP fallback");
    Check(ort_api, ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsQDQIsInt8Allowed, "1"),
          "cannot allow int8 QDQ");
    // TileCompiler prepares real-domain FP32 bias itself. ORT's bias rewrite
    // rounds bias/(input_scale*weight_scale) into INT32 without a range check,
    // which can corrupt valid QDQ models before they reach the compiler.
    Check(
        ort_api,
        ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsDisableSpecifiedOptimizers, "WeightBiasQuantization"),
        "cannot preserve floating-point QDQ bias");
    Check(ort_api, ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsConfigAllowInterOpSpinning, "0"),
          "cannot disable inter-op spinning");
    Check(ort_api, ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsConfigAllowIntraOpSpinning, "0"),
          "cannot disable intra-op spinning");
    Check(ort_api, ort_api->AddSessionConfigEntry(options, kOrtSessionOptionsDisableAheadOfTimeFunctionInlining, "1"),
          "cannot disable ahead-of-time function inlining");

    const char * ep_library = std::getenv("SPACEMIT_EP_LIB");
    if (ep_library == nullptr || ep_library[0] == '\0') {
        ep_library = "libonnxruntime_ep_spacemit.so";
    }
    Check(ort_api, ort_api->RegisterExecutionProviderLibrary(env, "spacemit_ep", ep_library),
          "cannot register the SpacemiT plugin library");
    const OrtEpDevice * const * devices      = nullptr;
    size_t                      device_count = 0;
    Check(ort_api, ort_api->GetEpDevices(env, &devices, &device_count), "cannot enumerate EP devices");
    const OrtEpDevice * device = nullptr;
    for (size_t i = 0; i < device_count; ++i) {
        const char * name = ort_api->EpDevice_EpName(devices[i]);
        if (name != nullptr && std::strcmp(name, "SpacemiTExecutionProvider") == 0) {
            device = devices[i];
            break;
        }
    }
    SPINE_EXPECT(device != nullptr, "no registered SpacemiTExecutionProvider device is available");
    std::vector<const char *> keys, values;
    for (const auto & option : provider_options) {
        keys.push_back(option.first.c_str());
        values.push_back(option.second.c_str());
    }
    Check(ort_api,
          ort_api->SessionOptionsAppendExecutionProvider_V2(options, env, &device, 1, keys.data(), values.data(),
                                                            keys.size()),
          "cannot append the SpacemiT plugin device");

    Check(ort_api, ort_api->CreateSession(env, request.model_path.c_str(), options, &session),
          "cannot create the compilation session for " + request.model_path);
    session_cleanup.session = session;

#if defined(__riscv)
    // Native device builds retain the warm-up execution check. On x86, session
    // creation already exported the device artifacts; creating inputs or calling
    // OrtApi::Run would attempt to execute a riscv64 Forward DSO in this process.
    // Dummy inputs from the model's own static shapes. The compiled artifacts do
    // not depend on the values -- lowering reads static shapes and attributes,
    // and the initializers are read from the model, not from these tensors -- so
    // the contents are irrelevant and are left zeroed.
    size_t input_count = 0;
    Check(ort_api, ort_api->SessionGetInputCount(session, &input_count), "cannot count session inputs");

    std::vector<std::string>               input_names;
    std::vector<std::vector<int64_t>>      input_shapes;
    std::vector<ONNXTensorElementDataType> input_types;
    std::vector<std::vector<uint8_t>>      input_buffers;
    input_names.reserve(input_count);
    input_shapes.reserve(input_count);
    input_types.reserve(input_count);
    input_buffers.reserve(input_count);

    for (size_t i = 0; i < input_count; ++i) {
        OrtAllocator * allocator = nullptr;
        Check(ort_api, ort_api->GetAllocatorWithDefaultOptions(&allocator), "cannot get the default allocator");
        char * name = nullptr;
        Check(ort_api, ort_api->SessionGetInputName(session, i, allocator, &name), "cannot read an input name");
        input_names.emplace_back(name != nullptr ? name : "");
        if (name != nullptr) {
            allocator->Free(allocator, name);
        }

        OrtTypeInfo * type_info = nullptr;
        Check(ort_api, ort_api->SessionGetInputTypeInfo(session, i, &type_info), "cannot read an input type");
        const OrtTensorTypeAndShapeInfo * tensor_info = nullptr;
        Check(ort_api, ort_api->CastTypeInfoToTensorInfo(type_info, &tensor_info), "input is not a tensor");
        ONNXTensorElementDataType element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        Check(ort_api, ort_api->GetTensorElementType(tensor_info, &element_type), "cannot read an element type");
        size_t rank = 0;
        Check(ort_api, ort_api->GetDimensionsCount(tensor_info, &rank), "cannot read a rank");
        std::vector<int64_t> shape(rank);
        Check(ort_api, ort_api->GetDimensions(tensor_info, shape.data(), rank), "cannot read dimensions");
        ort_api->ReleaseTypeInfo(type_info);

        int64_t elements = 1;
        for (const int64_t dim : shape) {
            if (dim <= 0) {
                SPINE_THROW_EX(
                    "input {} ('{}') has a non-static dimension; the EPC format requires a fully static model", i,
                    input_names.back());
            }
            elements *= dim;
        }
        // The manifest describes rank >= 1 tensors; a rank-0 input has no shape
        // to write down, so it is rejected here rather than producing a bundle
        // the loader would refuse.
        if (shape.empty()) {
            SPINE_THROW_EX("input {} ('{}') is a rank-0 scalar, which the EPC format does not describe", i,
                           input_names.back());
        }
        input_shapes.push_back(shape);
        input_types.push_back(element_type);
        input_buffers.emplace_back(static_cast<size_t>(elements) * OrtElementSize(element_type), 0);
    }

    std::vector<OrtValue *> input_values(input_count, nullptr);

    struct ValueCleanup {
        const OrtApi *          api{ nullptr };
        std::vector<OrtValue *> values;

        ~ValueCleanup() {
            for (auto * value : values) {
                if (value != nullptr) {
                    api->ReleaseValue(value);
                }
            }
        }
    } value_cleanup{ ort_api, input_values };

    OrtMemoryInfo * memory_info = nullptr;
    Check(ort_api, ort_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memory_info),
          "cannot create CPU memory info");

    struct MemoryInfoCleanup {
        const OrtApi *  api{ nullptr };
        OrtMemoryInfo * info{ nullptr };

        ~MemoryInfoCleanup() {
            if (info != nullptr) {
                api->ReleaseMemoryInfo(info);
            }
        }
    } memory_info_cleanup{ ort_api, memory_info };

    std::vector<const char *> input_name_ptrs(input_count);
    for (size_t i = 0; i < input_count; ++i) {
        input_name_ptrs[i] = input_names[i].c_str();
        Check(ort_api,
              ort_api->CreateTensorWithDataAsOrtValue(memory_info, input_buffers[i].data(), input_buffers[i].size(),
                                                      input_shapes[i].data(), input_shapes[i].size(), input_types[i],
                                                      &input_values[i]),
              "cannot build the dummy input tensor " + input_names[i]);
    }

    // Ask for the outputs by name rather than relying on the "all outputs" form:
    // the array ORT fills is caller-allocated, so the size has to come from
    // somewhere, and the session's own output list is the honest source. These
    // names are also the parent model's IO set, which is what the region's
    // descriptors have to match.
    size_t output_count = 0;
    Check(ort_api, ort_api->SessionGetOutputCount(session, &output_count), "cannot count session outputs");
    std::vector<std::string>  output_names(output_count);
    std::vector<const char *> output_name_ptrs(output_count);
    for (size_t i = 0; i < output_count; ++i) {
        OrtAllocator * allocator = nullptr;
        Check(ort_api, ort_api->GetAllocatorWithDefaultOptions(&allocator), "cannot get the default allocator");
        char * name = nullptr;
        Check(ort_api, ort_api->SessionGetOutputName(session, i, allocator, &name), "cannot read an output name");
        output_names[i]     = name != nullptr ? name : "";
        output_name_ptrs[i] = output_names[i].c_str();
        if (name != nullptr) {
            allocator->Free(allocator, name);
        }
    }

    // Native-device execution check after session compilation and export.
    std::vector<OrtValue *> outputs(output_count, nullptr);
    Check(ort_api,
          ort_api->Run(session, nullptr, input_name_ptrs.data(), input_values.data(), input_count,
                       output_name_ptrs.empty() ? nullptr : output_name_ptrs.data(), output_count, outputs.data()),
          "the warm-up run failed");
    for (auto * value : outputs) {
        if (value != nullptr) {
            ort_api->ReleaseValue(value);
        }
    }

#endif

    if (!writer.Exported()) {
        SPINE_THROW_EX(
            "session compilation produced no region to export: the model did not partition into a TileCompiler region");
    }

    PublishStaging(staging, request.output_dir);
    cleanup.armed = false;

    SpineEpcCompileResult result;
    result.bundle_dir    = request.output_dir;
    result.shared_object = request.output_dir + "/" + std::string(kDsoFileName);
    result.weights_file =
        writer.WeightsPath().empty() ? std::string() : request.output_dir + "/" + std::string(kWeightsFileName);
    result.manifest_file = request.output_dir + "/" + std::string(kManifestFileName);
    result.warnings      = writer.Warnings();
    return result;
}

}  // namespace spacemit::epc
