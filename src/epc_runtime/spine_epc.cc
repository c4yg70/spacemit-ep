// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spacemit_epc.h"

#include <cstdio>
#include <memory>

#include "core/spine_exception.h"

namespace {
void Require(bool value, const char * message) {
    if (!value) {
        SPINE_THROW_EX("{}", message);
    }
}

template <class Function> int Guard(char * error, size_t capacity, Function && function) noexcept {
    if (error && capacity) {
        error[0] = '\0';
    }
    try {
        function();
        return 0;
    } catch (const std::exception & e) {
        if (error && capacity) {
            std::snprintf(error, capacity, "%s", e.what());
        }
    } catch (...) {
        if (error && capacity) {
            std::snprintf(error, capacity, "%s", "unknown EPC runtime error");
        }
    }
    return 1;
}

}  // namespace

struct SpacemitEpcSession {
    std::shared_ptr<spacemit::epc::SpineModel>      model;
    std::unique_ptr<spacemit::epc::SpineRunContext> context;
};

extern "C" uint32_t SpacemitEpcAbiVersion(void) {
    return SPACEMIT_EPC_ABI_VERSION;
}

extern "C" int SpacemitEpcCreate(const char *          bundle_dir,
                                 const char *          dump_dir,
                                 const char *          profile_prefix,
                                 SpacemitEpcSession ** session,
                                 char *                error,
                                 size_t                error_capacity) {
    if (session) {
        *session = nullptr;
    }
    return Guard(error, error_capacity, [&] {
        Require(session && bundle_dir && *bundle_dir, "bundle directory and session output are required");
        auto result   = std::make_unique<SpacemitEpcSession>();
        result->model = spacemit::epc::SpineModel::Load(bundle_dir);
        spacemit::epc::SpineRunOptions options;
        options.dump_dir       = dump_dir ? dump_dir : "";
        options.profile_prefix = profile_prefix ? profile_prefix : "";
        result->context        = result->model->CreateRunContext(options);
        *session               = result.release();
    });
}

extern "C" void SpacemitEpcDestroy(SpacemitEpcSession * session) {
    delete session;
}

extern "C" int SpacemitEpcGetInfo(const SpacemitEpcSession * session,
                                  size_t *                   input_count,
                                  size_t *                   output_count,
                                  uint32_t *                 grid_size,
                                  char *                     error,
                                  size_t                     error_capacity) {
    return Guard(error, error_capacity, [&] {
        Require(session && input_count && output_count && grid_size, "null session or metadata output");
        *input_count  = session->model->Inputs().size();
        *output_count = session->model->Outputs().size();
        *grid_size    = session->model->GridSize();
    });
}

extern "C" int SpacemitEpcGetTensorInfo(const SpacemitEpcSession * session,
                                        int                        is_output,
                                        size_t                     index,
                                        SpineTensorDesc *          info,
                                        char *                     error,
                                        size_t                     error_capacity) {
    return Guard(error, error_capacity, [&] {
        Require(session && info, "null session or tensor metadata output");
        Require(is_output == 0 || is_output == 1, "is_output must be zero or one");
        const auto & descriptors = is_output ? session->model->Outputs() : session->model->Inputs();
        Require(index < descriptors.size(), "tensor index out of range");
        *info = descriptors[index];
    });
}

extern "C" int SpacemitEpcRun(SpacemitEpcSession * session,
                              const DLTensor *     inputs,
                              size_t               input_count,
                              const DLTensor *     outputs,
                              size_t               output_count,
                              char *               error,
                              size_t               error_capacity) {
    return Guard(error, error_capacity, [&] {
        Require(session, "null session");
        Require(input_count <= INT64_MAX && output_count <= INT64_MAX, "tensor count exceeds int64 range");
        session->context->Run(inputs, static_cast<int64_t>(input_count), outputs, static_cast<int64_t>(output_count));
    });
}
