// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "spine_kernel_ext/inc/spe_kernel_artifacts.h"

namespace cinn::ir {
struct Call;
}

namespace cinn::backends {

int SpeIntAttr(const ir::Call * op, const char * key, int fallback);
std::string SpeStringAttr(const ir::Call * op, const char * key, const std::string & fallback);
float SpeFloatAttr(const ir::Call * op, const char * key, float fallback);
int SpeElementBytes(const std::string & dtype);
int SpeRequiredIntAttr(const ir::Call * op, const char * key);
std::string SpeUnaryOpEnum(const std::string & semantic);
std::string SpeBinaryOpEnum(const std::string & semantic);
std::string SpeReduceOpEnum(const std::string & semantic);

using NsSelector = SpeKernelNs (*)(SpeKernelTarget arch, const ir::Call * op);
using TemplateMaker = std::string (*)(const ir::Call * op);

/// Metadata-only registry. Runtime argument expressions are owned by lowering
/// and live in `ir::Call::read_args`; this table contains only the lowering
/// namespace, selector/template callbacks, an optional arity check, and the
/// phase the kernel is legal in. Entries are keyed by (name_space, func_name);
/// `spe.name_space` is written by lowering and must match the entry.
struct KernelAbi {
    std::string_view name_space;
    std::string_view func_name;
    NsSelector selector{ nullptr };
    TemplateMaker template_maker{ nullptr };
    std::size_t min_reads{ 0 };
    std::size_t max_reads{ static_cast<std::size_t>(-1) };
    /// Init-only kernels (weight pack transforms) run in the spine_init
    /// prologue on the host arch; every other entry is a forward-tile kernel.
    bool init_only{ false };
};

const KernelAbi * GetKernelAbi(std::string_view name_space, std::string_view func_name);
// Name-only lookup retained for source compatibility with existing registry
// inspection code; codegen always uses the namespace-aware overload above.
const KernelAbi * GetKernelAbi(std::string_view func_name);
std::string MakeTemplate(const ir::Call * op);

}  // namespace cinn::backends
