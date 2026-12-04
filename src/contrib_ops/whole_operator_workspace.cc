// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/whole_operator_workspace.h"

#include "core/cpu_utils.h"

#include <algorithm>
#include <cstdint>

namespace mlir::speir::speoperator {
namespace workspace_detail {
uint64_t DefaultBackendArch() {
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(spert::backend_info().core_arch_id));
    return arch.value;
}
}  // namespace workspace_detail

int32_t BindContribOperatorWorkspace(SpineCompilerRuntimeContext * runtime, int64_t allocation_id) {
    if (!runtime || allocation_id < 0 || runtime->contrib_operator_ctx_count < 0) {
        return -1;
    }
    if (runtime->contrib_operator_ctx_count == 0) {
        return 0;
    }
    if (!runtime->contrib_operator_ctx) {
        return -1;
    }

    const uint32_t workers          = runtime->num_threads;
    size_t         max_worker_bytes = 0;
    for (int64_t i = 0; i < runtime->contrib_operator_ctx_count; ++i) {
        auto * header = static_cast<workspace_detail::SiteHeader *>(runtime->contrib_operator_ctx[i]);
        if (!header || header->magic != workspace_detail::kSiteHeaderMagic || header->workers != workers ||
            workspace_detail::AlignPadding(header->worker_bytes) != 0) {
            return -1;
        }
        max_worker_bytes = std::max(max_worker_bytes, header->worker_bytes);
    }

    void * aligned_base = nullptr;
    size_t stride       = 0;
    if (workers > 0 && max_worker_bytes > 0) {
        if (!runtime->alloc_with_id_fn || runtime->executor_handle == 0) {
            return -1;
        }
        constexpr size_t slack = workspace_detail::kAlignment - 1;
        if (max_worker_bytes > (workspace_detail::kLimit - slack) / workers) {
            return -1;
        }
        const size_t total = size_t(workers) * max_worker_bytes + slack;
        void * raw = runtime->alloc_with_id_fn(runtime->executor_handle, allocation_id, static_cast<int64_t>(total), 0);
        if (!raw) {
            return -2;
        }
        aligned_base = static_cast<uint8_t *>(raw) + workspace_detail::AlignPadding(reinterpret_cast<uintptr_t>(raw));
        stride       = max_worker_bytes;
    }

    for (int64_t i = 0; i < runtime->contrib_operator_ctx_count; ++i) {
        auto * header = static_cast<workspace_detail::SiteHeader *>(runtime->contrib_operator_ctx[i]);
        if (aligned_base && header->worker_bytes > 0) {
            header->workspace_base   = aligned_base;
            header->workspace_stride = stride;
        } else {
            header->workspace_base   = nullptr;
            header->workspace_stride = 0;
        }
    }
    return 0;
}

}  // namespace mlir::speir::speoperator
