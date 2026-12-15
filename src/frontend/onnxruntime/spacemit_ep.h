// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include "utils/utils.h"

#include "core/core.h"
#include "core/profiling.h"
#include "framework/spine_graph_executor.h"
#include "frontend/onnxruntime/onnxruntime_wraptypes.h"
#include "frontend/onnxruntime/ort_executor_pool.h"
#include "frontend/onnxruntime/spacemit_provider_factory_creator.h"
#include "frontend/spacemit_op_manager.h"

// onnxruntime_c_api.h already includes onnxruntime_ep_c_api.h, and the latter has no
// include guard, so it must not be included separately.
#include <onnxruntime_c_api.h>

struct OrtNode;
struct OrtKernelRegistry;
struct OrtEpGraphSupportInfo;
struct OrtEpDevice;
struct OrtSessionOptions;
struct OrtLogger;
struct OrtKernelContext;

namespace onnxruntime {
namespace spacemit {

/// SpacemiT execution provider, implemented as a standard ONNX Runtime plugin EP.
///
/// The previous implementation derived from onnxruntime::IExecutionProvider, an ORT-internal
/// interface that a plugin library cannot link against. This class owns an OrtEp instance and
/// implements the OrtEp C vtable declared in onnxruntime_ep_c_api.h.
///
/// GetCapability determines ORT subgraph admission directly from Default
/// capability (independent of the selected backend, plus user disable filters
/// and partition self-containment checks) so unsupported or boundary-broken
/// nodes fall back cleanly to ORT. Compile validates each fused SpineGraph
/// against the selected backend through CheckAndLegalizeGraph before
/// constructing its executor.
class SpacemitEp : public OrtEp {
  public:
    SpacemitEp(const OrtApi & ort_api, const OrtEpApi & ep_api, const SpaceMITExecutionProviderInfo & info);
    ~SpacemitEp();

    SpacemitEp(const SpacemitEp &)             = delete;
    SpacemitEp & operator=(const SpacemitEp &) = delete;

    /// The OrtEp instance to hand back to ONNX Runtime. Valid for the lifetime of this object.
    /// SpacemitEp *is* an OrtEp (public base), so the factory can pass `this` directly.
    OrtEp * GetOrtEp() { return this; }

    const SpaceMITExecutionProviderInfo & Info() const { return info_; }

    struct NodeFunctionState {
        bool                                                                    epc_compile_only = false;
        std::unique_ptr<::spacemit::frontend::OrtExecutorPool>                  executor_state;
        std::vector<std::unique_ptr<::spacemit::framework::SpineGraphExecutor>> subgraphs_executors;
    };

  private:
    static const char * ORT_API_CALL GetNameImpl(const OrtEp * this_ptr) noexcept;

    static OrtStatus * ORT_API_CALL OnRunStartImpl(OrtEp * this_ptr, const OrtRunOptions * run_options) noexcept;

    static OrtStatus * ORT_API_CALL OnRunEndImpl(OrtEp *               this_ptr,
                                                 const OrtRunOptions * run_options,
                                                 bool                  sync_stream) noexcept;

    static OrtStatus * ORT_API_CALL GetPreferredDataLayoutImpl(OrtEp *           this_ptr,
                                                               OrtEpDataLayout * preferred_data_layout) noexcept;

    static OrtStatus * ORT_API_CALL ShouldConvertDataLayoutForOpImpl(OrtEp *         this_ptr,
                                                                     const char *    domain,
                                                                     const char *    op_type,
                                                                     OrtEpDataLayout target_data_layout,
                                                                     int *           should_convert) noexcept;

    static OrtStatus * ORT_API_CALL GetCapabilityImpl(OrtEp *                 this_ptr,
                                                      const OrtGraph *        graph,
                                                      OrtEpGraphSupportInfo * graph_support_info) noexcept;

    static OrtStatus * ORT_API_CALL CompileImpl(OrtEp *               this_ptr,
                                                const OrtGraph **     graphs,
                                                const OrtNode **      fused_nodes,
                                                size_t                count,
                                                OrtNodeComputeInfo ** node_compute_infos,
                                                OrtNode **            ep_context_nodes) noexcept;

    static OrtStatus * ORT_API_CALL CreateStateImpl(OrtNodeComputeInfo *    this_ptr,
                                                    OrtNodeComputeContext * compute_context,
                                                    void **                 compute_state) noexcept;

    static OrtStatus * ORT_API_CALL ComputeImpl(OrtNodeComputeInfo * this_ptr,
                                                void *               compute_state,
                                                OrtKernelContext *   kernel_context) noexcept;

    static void ORT_API_CALL ReleaseStateImpl(OrtNodeComputeInfo * this_ptr, void * compute_state) noexcept;

    /// Releases the EP-owned compute handles before ONNX Runtime releases this EP.
    static void ORT_API_CALL ReleaseNodeComputeInfosImpl(OrtEp *               this_ptr,
                                                         OrtNodeComputeInfo ** node_compute_infos,
                                                         size_t                num_node_compute_infos) noexcept;

    OrtStatus * DoGetCapability(const OrtGraph & graph, OrtEpGraphSupportInfo & graph_support_info);

    OrtStatus * DoCompile(const OrtGraph * const * graphs,
                          const OrtNode * const *  fused_nodes,
                          size_t                   count,
                          OrtNodeComputeInfo **    node_compute_infos);

    /// Per-fused-node data owned by this EP, referenced by the OrtNodeComputeInfo this EP
    /// returns from Compile.
    struct ComputeInfoHandle {
        OrtNodeComputeInfo vtable{};
        SpacemitEp *       ep = nullptr;
        std::string        fused_node_name;
    };

    const OrtApi &                ort_api_;
    const OrtEpApi &              ep_api_;
    SpaceMITExecutionProviderInfo info_;
    SpineOpManager                op_manager_;

    std::unordered_map<std::string, std::unique_ptr<NodeFunctionState>> node_function_states_;

    /// Kept alive for as long as ORT holds the OrtNodeComputeInfo pointers returned by Compile.
    std::vector<std::unique_ptr<ComputeInfoHandle>> compute_info_handles_;

    std::unique_ptr<::spacemit::core::SpineProfile>                       spine_profile_{ nullptr };
    std::unordered_map<std::thread::id, ::spacemit::core::SpineTimePoint> spine_profile_start_points_;

    /// Plugin libraries loaded by this EP instance, released after owned executors die.
    std::vector<std::pair<std::string, std::string>> loaded_plugins_;

    /// Whole-model ONNX I/O order captured unconditionally in GetCapability for downstream consumers.
    std::vector<std::string> model_inputs_;
    std::vector<std::string> model_outputs_;
};

}  // namespace spacemit
}  // namespace onnxruntime
