// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "spacemit_epc.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "spacemit_epc_runtime.h"

namespace {
struct FreeBuffer {
    void operator()(void * p) const { spacemit::core::Free(p); }
};

using Buffer = std::unique_ptr<void, FreeBuffer>;

void Require(bool value, const char * message) {
    if (!value) {
        throw std::runtime_error(message);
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

std::vector<Buffer> Allocate(const std::vector<spacemit::epc::SpineTensorDesc> & descriptors) {
    std::vector<Buffer> buffers;
    buffers.reserve(descriptors.size());
    for (const auto & desc : descriptors) {
        Buffer buffer(spacemit::core::Alloc(static_cast<int64_t>(desc.bytes)));
        if (!buffer) {
            throw std::bad_alloc();
        }
        buffers.push_back(std::move(buffer));
    }
    return buffers;
}
}  // namespace

struct SpacemitEpcSession {
    std::shared_ptr<spacemit::epc::SpineModel>      model;
    std::unique_ptr<spacemit::epc::SpineRunContext> context;
    std::vector<Buffer>                             inputs;
    std::vector<Buffer>                             outputs;
    std::mutex                                      mutex;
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
        result->inputs         = Allocate(result->model->Inputs());
        result->outputs        = Allocate(result->model->Outputs());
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
                                        SpacemitEpcTensorInfo *    info,
                                        char *                     error,
                                        size_t                     error_capacity) {
    return Guard(error, error_capacity, [&] {
        Require(session && info, "null session or tensor metadata output");
        Require(is_output == 0 || is_output == 1, "is_output must be zero or one");
        const auto & descriptors = is_output ? session->model->Outputs() : session->model->Inputs();
        Require(index < descriptors.size(), "tensor index out of range");
        const auto & desc = descriptors[index];
        *info = { desc.name.c_str(), static_cast<uint32_t>(desc.dtype), desc.shape.size(), desc.shape.data(),
                  desc.bytes };
    });
}

extern "C" int SpacemitEpcRun(SpacemitEpcSession *      session,
                              const SpacemitEpcBuffer * inputs,
                              size_t                    input_count,
                              const SpacemitEpcBuffer * outputs,
                              size_t                    output_count,
                              char *                    error,
                              size_t                    error_capacity) {
    return Guard(error, error_capacity, [&] {
        Require(session, "null session");
        std::unique_lock<std::mutex> lock(session->mutex, std::try_to_lock);
        Require(lock.owns_lock(), "session is already in use");
        const auto & in  = session->model->Inputs();
        const auto & out = session->model->Outputs();
        Require(input_count == in.size() && output_count == out.size(), "tensor count mismatch");
        Require((inputs || !input_count) && (outputs || !output_count), "null tensor buffer array");
        for (size_t i = 0; i < in.size(); ++i) {
            Require(inputs[i].data && inputs[i].bytes >= in[i].bytes, "input buffer capacity is insufficient");
        }
        for (size_t i = 0; i < out.size(); ++i) {
            Require(outputs[i].data && outputs[i].bytes >= out[i].bytes, "output buffer capacity is insufficient");
        }
        std::vector<spacemit::core::SpineMemref> input_views, output_views;
        input_views.reserve(in.size());
        output_views.reserve(out.size());
        for (size_t i = 0; i < in.size(); ++i) {
            std::memcpy(session->inputs[i].get(), inputs[i].data, in[i].bytes);
            input_views.push_back(in[i].View(session->inputs[i].get()));
        }
        for (size_t i = 0; i < out.size(); ++i) {
            output_views.push_back(out[i].View(session->outputs[i].get()));
        }
        session->context->Run(input_views.data(), input_views.size(), output_views.data(), output_views.size());
        for (size_t i = 0; i < out.size(); ++i) {
            std::memcpy(outputs[i].data, session->outputs[i].get(), out[i].bytes);
        }
    });
}
