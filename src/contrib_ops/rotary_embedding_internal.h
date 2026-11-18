// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_ep_core.h"
#include "spe_kernel_func_types.h"
#include "spert.hpp"

namespace mlir::speir::speoperator::rotary_detail {
// Private shared execution contract. Public whole-operator and SPE ABIs are
// unchanged; callers own descriptors, selected kernels and invocation scratch.
struct Attributes {
    int64_t heads{}, interleaved{}, rotary{};
};

struct Geometry {
    int64_t batch, heads, sequence, dimension, rotary;
};

struct Kernels {
    spekernel::spe_binary_function_def     multiply, add, subtract;
    spekernel::spe_permute_3d_function_def permute;
    spekernel::spe_memcpy_function_def     copy;
};

struct RotaryContext {
    uint64_t                   version;
    Attributes                 attributes;
    Geometry                   geometry;
    spacemit::core::SpineDType dtype;
    int64_t                    ranks[4], shapes[4][4], strides[4][4];
    const Kernels *            kernels;
};

Kernels      SelectKernels(spacemit::core::SpineDType dtype, uint64_t arch);
const char * Configure(const spacemit::core::SpineMemref * inputs,
                       int64_t                             input_size,
                       const spacemit::core::SpineMemref * outputs,
                       int64_t                             output_size,
                       const Attributes &                  attributes,
                       RotaryContext *                     context);

struct WorkspacePlan {
    int64_t rows{};
    size_t  plane_bytes{}, bytes{};
};

// A zero budget uses the explicit bounded row limit. Positive budgets are strict
// capacities; callers may request an uncapped single row as their minimum.
WorkspacePlan PlanWorkspace(const RotaryContext &, int64_t row_limit, size_t byte_budget = 0);
size_t        WorkspaceBytes(const RotaryContext &, int64_t row_limit, size_t preferred_budget = 0);
void          ExecuteRows(const RotaryContext &                 context,
                          spacemit::core::SpineMemref * const * inputs,
                          spacemit::core::SpineMemref &         output,
                          int64_t                               begin,
                          int64_t                               end,
                          spert::SharedBufferView               scratch);
}  // namespace mlir::speir::speoperator::rotary_detail
