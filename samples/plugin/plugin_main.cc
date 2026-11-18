// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// =============================================================================
// Plugin entry example — CustomPlugin
// =============================================================================
//
// Usage:
//   1. Build this .so: run cmake && make in samples/plugin/ (produces
//      libcustom_plugin.so)
//   2. Set SPACEMIT_EP_PLUGIN_LIB to the .so path (provider option) so the EP
//      loads it, and pass it to onnxruntime_perf_test via --R so ORT registers
//      the custom-domain op schemas (RegisterCustomOps).
//   3. Run ONNX Runtime + SpacemiT EP as normal — plugins load automatically.
//
// Registration API:
//   - registrar->AddDispatch<T>("op_type") — dispatch overlay (Track 2)
//     op type must match an EP built-in operator; plugin provides compute only.
//   - registrar->AddOperator<T>("op_type"[, "domain"]) — custom operator (Track 1)
//     op type must NOT conflict with EP built-in operators;
//     plugin provides full Compile/ReCompile/KernelDispatch/Predict.
//
// Macros:
//   - SPACEMIT_PLUGIN_DECLARE_VERSION(name, version, min_ep_version, desc, author)
//       Auto-generates SpacemitPluginGetAbiVersion() and SpacemitPluginGetMetadata().
//   - SpacemitPluginInit(PluginRegistrar*)
//       Called by the EP; register all operators here.
// =============================================================================

#include "gelu_op.h"
#include "layernorm_op.h"
#include "onnxruntime_c_api.h"
#include "qgelu_op.h"
#include "spacemit_ep_plugin.h"
#include <climits>

// ---- Plugin metadata ---------------------------------------------------------
SPACEMIT_PLUGIN_DECLARE_VERSION("CustomPlugin",      // plugin name
                                "1.0.0",             // plugin version
                                "2.0.0",             // minimum EP version
                                "Example plugin",    // description
                                "SpacemiT AI Team")  // author

// ---- Operator registration ---------------------------------------------------
extern "C" __attribute__((visibility("default"))) void SpacemitPluginInit(
    ::spacemit::plugin::PluginRegistrar * registrar) {
    // Track 2 — dispatch overlay (op type matches EP built-in, replaces compute only)
    registrar->AddDispatch<demo_plugin::GeluOp>("Gelu");
    registrar->AddDispatch<demo_plugin::LayerNormOp>("LayerNormalization");

    // Track 1 — custom operator (custom domain, full Compile/ReCompile/Predict)
    registrar->AddOperator<demo_plugin::QuantizedGELUOp>("QuantizedGELU", "spacemit.custom");
}

// ---- ORT custom op schema stubs (for domain registration at model load) ------
// These stubs let ORT's graph validator accept spacemit.custom nodes.
// Actual computation is handled by SpaceMITExecutionProvider via SpacemitPluginInit.

#define SPACEMIT_STUB_OP(var_name, op_name, elem_type)                                                               \
    static const char * ORT_API_CALL var_name##_GetName(const OrtCustomOp *) {                                       \
        return op_name;                                                                                              \
    }                                                                                                                \
    static const char * ORT_API_CALL var_name##_GetEPType(const OrtCustomOp *) {                                     \
        return nullptr; /* schema stub — EP intercepts at GetCapability */                                         \
    }                                                                                                                \
    static ONNXTensorElementDataType ORT_API_CALL var_name##_GetInputType(const OrtCustomOp *, size_t) {             \
        return elem_type;                                                                                            \
    }                                                                                                                \
    static size_t ORT_API_CALL var_name##_GetInputTypeCount(const OrtCustomOp *) {                                   \
        return 1;                                                                                                    \
    }                                                                                                                \
    static ONNXTensorElementDataType ORT_API_CALL var_name##_GetOutputType(const OrtCustomOp *, size_t) {            \
        return elem_type;                                                                                            \
    }                                                                                                                \
    static size_t ORT_API_CALL var_name##_GetOutputTypeCount(const OrtCustomOp *) {                                  \
        return 1;                                                                                                    \
    }                                                                                                                \
    static void * ORT_API_CALL var_name##_CreateKernel(const OrtCustomOp *, const OrtApi *, const OrtKernelInfo *) { \
        return nullptr;                                                                                              \
    }                                                                                                                \
    static void ORT_API_CALL                                 var_name##_KernelCompute(void *, OrtKernelContext *) {} \
    static void ORT_API_CALL                                 var_name##_KernelDestroy(void *) {}                     \
    static OrtCustomOpInputOutputCharacteristic ORT_API_CALL var_name##_GetInputChar(const OrtCustomOp *, size_t) {  \
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;                                          \
    }                                                                                                                \
    static OrtCustomOpInputOutputCharacteristic ORT_API_CALL var_name##_GetOutputChar(const OrtCustomOp *, size_t) { \
        return OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL;                                          \
    }                                                                                                                \
    static OrtMemType ORT_API_CALL var_name##_GetInputMemType(const OrtCustomOp *, size_t) {                         \
        return OrtMemTypeDefault;                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetVariadicInputMinArity(const OrtCustomOp *) {                               \
        return 1;                                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetVariadicInputHomogeneity(const OrtCustomOp *) {                            \
        return 1;                                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetVariadicOutputMinArity(const OrtCustomOp *) {                              \
        return 1;                                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetVariadicOutputHomogeneity(const OrtCustomOp *) {                           \
        return 1;                                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetStartVersion(const OrtCustomOp *) {                                        \
        return 1;                                                                                                    \
    }                                                                                                                \
    static int ORT_API_CALL var_name##_GetEndVersion(const OrtCustomOp *) {                                          \
        return INT_MAX;                                                                                              \
    }                                                                                                                \
    static size_t ORT_API_CALL var_name##_GetMayInplace(int **, int **) {                                            \
        return 0;                                                                                                    \
    }                                                                                                                \
    static void ORT_API_CALL   var_name##_ReleaseMayInplace(int *, int *) {}                                         \
    static size_t ORT_API_CALL var_name##_GetAliasMap(int **, int **) {                                              \
        return 0;                                                                                                    \
    }                                                                                                                \
    static void ORT_API_CALL var_name##_ReleaseAliasMap(int *, int *) {}                                             \
    static OrtCustomOp       var_name = {                                                                            \
        ORT_API_VERSION,                                                                                       \
        var_name##_CreateKernel,                                                                               \
        var_name##_GetName,                                                                                    \
        var_name##_GetEPType,                                                                                  \
        var_name##_GetInputType,                                                                               \
        var_name##_GetInputTypeCount,                                                                          \
        var_name##_GetOutputType,                                                                              \
        var_name##_GetOutputTypeCount,                                                                         \
        var_name##_KernelCompute,                                                                              \
        var_name##_KernelDestroy,                                                                              \
        var_name##_GetInputChar,                                                                               \
        var_name##_GetOutputChar,                                                                              \
        var_name##_GetInputMemType,                                                                            \
        var_name##_GetVariadicInputMinArity,                                                                   \
        var_name##_GetVariadicInputHomogeneity,                                                                \
        var_name##_GetVariadicOutputMinArity,                                                                  \
        var_name##_GetVariadicOutputHomogeneity,                                                               \
        nullptr,                                                                                               \
        /* CreateKernelV2 */ nullptr,                                                                          \
        /* KernelComputeV2 */ nullptr, /* InferOutputShapeFn */                                                \
        var_name##_GetStartVersion,                                                                            \
        var_name##_GetEndVersion,                                                                              \
        var_name##_GetMayInplace,                                                                              \
        var_name##_ReleaseMayInplace,                                                                          \
        var_name##_GetAliasMap,                                                                                \
        var_name##_ReleaseAliasMap,                                                                            \
    }

SPACEMIT_STUB_OP(g_qgelu_op, "QuantizedGELU", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8);

extern "C" __attribute__((visibility("default"))) OrtStatus * ORT_API_CALL
RegisterCustomOps(OrtSessionOptions * options, const OrtApiBase * api_base) {
    const OrtApi *      api    = api_base->GetApi(ORT_API_VERSION);
    OrtCustomOpDomain * domain = nullptr;
    OrtStatus *         st     = api->CreateCustomOpDomain("spacemit.custom", &domain);
    if (st) {
        return st;
    }
    if ((st = api->CustomOpDomain_Add(domain, &g_qgelu_op))) {
        return st;
    }
    return api->AddCustomOpDomain(options, domain);
}
