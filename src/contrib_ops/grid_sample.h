// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spacemit_epc_core.h"

#include <array>
#include <string>

namespace spert {
class Context;
}

namespace mlir::speir::speoperator {
namespace grid_sample_detail {
// Shared by the Default and whole-operator paths. Callers own their tensor
// descriptors and prepared metadata.
struct Attributes {
    std::string mode{ "bilinear" }, padding_mode{ "zeros" }, data_format{ "NCHW" };
    bool        align_corners{ true };
};

// X and Y use logical [N,H,W,C] axes here. Their byte pitches still address
// the original NCHW or NHWC storage; the grid always has (x,y) last.
struct Layout {
    DLDataType             dtype;
    std::array<int64_t, 4> shape, pitches;

    int64_t Pixel(int64_t n, int64_t h, int64_t w) const { return n * pitches[0] + h * pitches[1] + w * pitches[2]; }

    bool operator==(const Layout & other) const {
        return dtype == other.dtype && shape == other.shape && pitches == other.pitches;
    }
};

struct Context;

struct Selection {
    using SampleFn = void (*)(const Context &, const uint8_t *, const uint8_t *, uint8_t *, int64_t, int64_t);
    SampleFn   sample;
    DLDataType image, grid;
    bool       nearest, align_corners, channels_first;
};

struct Context {
    std::array<Layout, 3> layouts;
    Selection             selection;
};

Selection    Select(const Attributes &, DLDataType image, DLDataType grid);
const char * BindPlan(const Selection &,
                      const DLTensor & image,
                      const DLTensor & grid,
                      const DLTensor & output,
                      Context &);

// PreparePlan copies metadata only. Each worker computes a disjoint set of pixels
// and its four taps fit on the stack, so Forward needs no external workspace.
const char * PreparePlan(const DLTensor &, const DLTensor &, const DLTensor &, const Attributes &, Context &);
bool         MatchesBindings(const Context &, const DLTensor &, const DLTensor &, const DLTensor &);
void Forward(const Context &, const void * image, const void * grid, void * output, int64_t worker_id, int64_t workers);
}  // namespace grid_sample_detail

int32_t GridSamplePrepare(SpineCompilerRuntimeContext *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const DLTensor *,
                          int64_t,
                          const char *);
void    GridSampleForward(spert::Context *, void *, const DLTensor *, int64_t, const DLTensor *, int64_t);
}  // namespace mlir::speir::speoperator
