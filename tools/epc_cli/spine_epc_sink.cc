// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "epc_cli/spine_epc_sink.h"

#include <mutex>

namespace spacemit::epc {
namespace {

std::mutex     g_sink_mutex;
SpineEpcSink * g_active_sink = nullptr;

}  // namespace

SpineEpcSinkScope::SpineEpcSinkScope(SpineEpcSink * sink) {
    std::lock_guard<std::mutex> lock(g_sink_mutex);
    previous_     = g_active_sink;
    g_active_sink = sink;
}

SpineEpcSinkScope::~SpineEpcSinkScope() {
    std::lock_guard<std::mutex> lock(g_sink_mutex);
    g_active_sink = previous_;
}

SpineEpcSink * ActiveSpineEpcSink() {
    std::lock_guard<std::mutex> lock(g_sink_mutex);
    return g_active_sink;
}

}  // namespace spacemit::epc
