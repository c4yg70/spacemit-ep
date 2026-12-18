// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_epc_core.h"
#include "spe_kernel_func_types.h"

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
namespace permute_expand_detail {
struct Selection {
    const spekernel::spe_fill_n_function_def *  fill_n;
    const spekernel::spe_permute_function_def * permute;
};

struct Geometry {
    int64_t n{ 0 }, c{ 0 }, h{ 0 }, w{ 0 };  // input, NCHW
    int64_t oh{ 0 }, ow{ 0 }, ca{ 0 };       // output, NHWC
    int64_t pad_h{ 0 }, pad_left{ 0 };
    int64_t in_strides[4]{}, out_strides[4]{};
};

// Binding copies the selection and geometry. Forward borrows only the current buffers.
struct Context {
    Geometry  geometry;
    Selection selection;
};

Selection    Select();
const char * BindPlan(const Selection &, const DLTensor *, int64_t, const DLTensor *, int64_t, Context &);
void Forward(const Context &, const DLTensor *, int64_t, const DLTensor *, int64_t, int64_t worker_id, int64_t workers);
}  // namespace permute_expand_detail

int32_t PermuteExpandSingleAxisPrepare(SpineCompilerRuntimeContext *,
                                       int64_t,
                                       const DLTensor *,
                                       int64_t,
                                       const DLTensor *,
                                       int64_t,
                                       const char *);
void    PermuteExpandSingleAxisForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
