// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "contrib_ops/grid_sample.h"

#include "contrib_ops/tensor_layout.h"
#include "contrib_ops/whole_operator_workspace.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_set>

namespace mlir::speir::speoperator {
namespace {
namespace dtype = ::spacemit::core::dtype;

using grid_sample_detail::Attributes;
using grid_sample_detail::Context;
using grid_sample_detail::Layout;

bool ParseAttributes(const char * text, Attributes & attributes) {
    if (!text) {
        return false;
    }
    std::istringstream              entries(text);
    std::unordered_set<std::string> seen;
    std::string                     entry;
    while (std::getline(entries, entry, ';')) {
        const auto split = entry.find('=');
        const auto key   = entry.substr(0, split);
        if (split == std::string::npos || !seen.insert(key).second) {
            return false;
        }
        const auto value = entry.substr(split + 1);
        if (key == "mode") {
            attributes.mode = value;
        } else if (key == "padding_mode") {
            attributes.padding_mode = value;
        } else if (key == "align_corners" && (value == "true" || value == "false")) {
            attributes.align_corners = value == "true";
        } else if (key == "data_format") {
            attributes.data_format = value;
        } else if (key != "source_name" && key != "source_domain" && key != "source_opset") {
            return false;
        }
    }
    return true;
}

bool ReadLayouts(const std::array<const DLTensor *, 3> & tensors,
                 bool                                    channels_first,
                 bool                                    live,
                 std::array<Layout, 3> &                 layouts) {
    for (size_t i = 0; i < layouts.size(); ++i) {
        auto tensor = *tensors[i];
        if (live && !tensor.data) {
            return false;
        }
        if (!live) {
            tensor.data = nullptr;
        }
        int64_t pitches[4];
        if (tensor.ndim != 4 || (tensor.dtype != dtype::kFloat16 && tensor.dtype != dtype::kFloat32) ||
            !tensor_detail::ReadByteStrides(tensor, pitches, i == 2 && !live)) {
            return false;
        }
        auto & layout = layouts[i];
        layout.dtype  = tensor.dtype;
        std::copy_n(tensor.shape, 4, layout.shape.begin());
        std::copy_n(pitches, 4, layout.pitches.begin());
        if (channels_first && i != 1) {
            std::rotate(layout.shape.begin() + 1, layout.shape.begin() + 2, layout.shape.end());
            std::rotate(layout.pitches.begin() + 1, layout.pitches.begin() + 2, layout.pitches.end());
        }
    }
    return true;
}

float Denormalize(float coordinate, int64_t size, bool align_corners) {
    return align_corners ? (coordinate + 1.f) * .5f * static_cast<float>(size - 1) :
                           ((coordinate + 1.f) * static_cast<float>(size) - 1.f) * .5f;
}

int64_t NearestEven(int64_t lower, float fraction) {
    return lower + (fraction > .5f || (fraction == .5f && lower % 2 != 0));
}

struct Tap {
    int64_t offset;
    float   weight;
};

// A finite footprint has at most four contributing pixels. Test it before
// converting the coordinates to integers, including for very distant grid values.
int FindTaps(const Layout & image, bool nearest, float x, float y, Tap (&taps)[4]) {
    if (!(x >= -1.f && x < static_cast<float>(INT64_MAX) && y >= -1.f && y < static_cast<float>(INT64_MAX))) {
        return 0;
    }
    const auto  x0 = static_cast<int64_t>(std::floor(x)), y0 = static_cast<int64_t>(std::floor(y));
    const float fx = x - static_cast<float>(x0), fy = y - static_cast<float>(y0);
    int         count = 0;
    auto        add   = [&](int64_t h, int64_t w, float weight) {
        if (h >= 0 && h < image.shape[1] && w >= 0 && w < image.shape[2]) {
            taps[count++] = { image.Pixel(0, h, w), weight };
        }
    };
    if (nearest) {
        add(NearestEven(y0, fy), NearestEven(x0, fx), 1.f);
    } else {
        add(y0, x0, (1.f - fy) * (1.f - fx));
        add(y0, x0 + 1, (1.f - fy) * fx);
        add(y0 + 1, x0, fy * (1.f - fx));
        add(y0 + 1, x0 + 1, fy * fx);
    }
    return count;
}

template <typename T> float Load(const uint8_t * address) {
    T value;
    std::memcpy(&value, address, sizeof(T));
    return static_cast<float>(value);
}

template <typename T, typename Grid>
void Sample(const Context & plan,
            const uint8_t * image_data,
            const uint8_t * grid_data,
            uint8_t *       output_data,
            int64_t         begin,
            int64_t         end) {
    const auto & [image, grid, result] = plan.layouts;
    for (auto pixel = begin; pixel < end; ++pixel) {
        const int64_t row = pixel / grid.shape[2];
        const int64_t n = row / grid.shape[1], h = row % grid.shape[1], w = pixel % grid.shape[2];
        const auto *  coord = grid_data + grid.Pixel(n, h, w);
        const float   x     = Denormalize(Load<Grid>(coord), image.shape[2], plan.selection.align_corners);
        const float  y = Denormalize(Load<Grid>(coord + grid.pitches[3]), image.shape[1], plan.selection.align_corners);
        Tap          taps[4];
        const int    count = FindTaps(image, plan.selection.nearest, x, y, taps);
        const auto * batch = image_data + n * image.pitches[0];
        auto *       dst   = output_data + result.Pixel(n, h, w);
        for (int64_t c = 0; c < image.shape[3]; ++c) {
            const auto * source = batch + c * image.pitches[3];
            auto *       target = dst + c * result.pitches[3];
            if (plan.selection.nearest && count) {
                std::memcpy(target, source + taps[0].offset, sizeof(T));
            } else {
                float value = 0.f;
                for (int i = 0; i < count; ++i) {
                    value += taps[i].weight * Load<T>(source + taps[i].offset);
                }
                const T narrowed = static_cast<T>(value);
                std::memcpy(target, &narrowed, sizeof(T));
            }
        }
    }
}

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "GridSampleForward: %s\n", reason);
    std::abort();
}
}  // namespace

namespace grid_sample_detail {
Selection Select(const Attributes & attributes, DLDataType image, DLDataType grid) {
    if ((attributes.mode != "bilinear" && attributes.mode != "nearest") || attributes.padding_mode != "zeros" ||
        (attributes.data_format != "NCHW" && attributes.data_format != "NHWC") ||
        (image != dtype::kFloat32 && image != dtype::kFloat16) ||
        (grid != dtype::kFloat32 && grid != dtype::kFloat16)) {
        return {};
    }
    const auto sample = image == dtype::kFloat32 ?
                            (grid == dtype::kFloat32 ? Sample<float, float> : Sample<float, _spe_fp16_>) :
                            (grid == dtype::kFloat32 ? Sample<_spe_fp16_, float> : Sample<_spe_fp16_, _spe_fp16_>);
    return {
        sample, image, grid, attributes.mode == "nearest", attributes.align_corners, attributes.data_format == "NCHW"
    };
}

const char * BindPlan(const Selection & selection,
                      const DLTensor &  x,
                      const DLTensor &  coordinates,
                      const DLTensor &  output,
                      Context &         plan) {
    if (!selection.sample || x.dtype != selection.image || coordinates.dtype != selection.grid ||
        output.dtype != selection.image) {
        return "invalid GridSample selection or operand types";
    }
    Context next{};
    next.selection = selection;
    if (!ReadLayouts({ &x, &coordinates, &output }, selection.channels_first, false, next.layouts)) {
        return "invalid rank-four FP16/FP32 descriptors";
    }
    const auto & [image, grid, result] = next.layouts;
    const std::array<int64_t, 4> expected{ image.shape[0], grid.shape[1], grid.shape[2], image.shape[3] };
    if (grid.shape[0] != image.shape[0] || grid.shape[3] != 2 || result.shape != expected) {
        return "inconsistent input, grid or output metadata";
    }
    plan = next;
    return nullptr;
}

const char * PreparePlan(const DLTensor &   x,
                         const DLTensor &   coordinates,
                         const DLTensor &   output,
                         const Attributes & attributes,
                         Context &          plan) {
    return BindPlan(Select(attributes, x.dtype, coordinates.dtype), x, coordinates, output, plan);
}

bool MatchesBindings(const Context & plan, const DLTensor & x, const DLTensor & grid, const DLTensor & output) {
    std::array<Layout, 3> live;
    return ReadLayouts({ &x, &grid, &output }, plan.selection.channels_first, true, live) && live == plan.layouts;
}

void Forward(const Context & plan,
             const void *    image,
             const void *    coordinates,
             void *          output,
             int64_t         id,
             int64_t         workers) {
    const auto * image_data  = static_cast<const uint8_t *>(image);
    const auto * grid_data   = static_cast<const uint8_t *>(coordinates);
    auto *       output_data = static_cast<uint8_t *>(output);
    const auto & grid        = plan.layouts[1];
    const auto [begin, end] =
        workspace_detail::PartitionWork(grid.shape[0] * grid.shape[1] * grid.shape[2], id, workers);
    plan.selection.sample(plan, image_data, grid_data, output_data, begin, end);
}
}  // namespace grid_sample_detail

int32_t GridSamplePrepare(SpineCompilerRuntimeContext * runtime,
                          int64_t                       ordinal,
                          const DLTensor *              inputs,
                          int64_t                       input_size,
                          const DLTensor *              outputs,
                          int64_t                       output_size,
                          const char *                  attributes) {
    Attributes attributes_parsed;
    if (!inputs || input_size != 2 || !outputs || output_size != 1 || inputs[0].data || inputs[1].data ||
        outputs->data || !ParseAttributes(attributes, attributes_parsed)) {
        std::fprintf(stderr, "GridSamplePrepare: expected two metadata-only inputs, one output and valid attributes\n");
        return -1;
    }
    Context plan{};
    if (const char * reason =
            grid_sample_detail::PreparePlan(inputs[0], inputs[1], *outputs, attributes_parsed, plan)) {
        std::fprintf(stderr, "GridSamplePrepare: %s\n", reason);
        return -1;
    }
    return workspace_detail::Prepare(runtime, ordinal, plan, 0);
}

void GridSampleForward(spert::Context * worker,
                       void *           site_ptr,
                       const DLTensor * inputs,
                       int64_t          input_size,
                       const DLTensor * outputs,
                       int64_t          output_size) {
    const workspace_detail::Site<Context> * site = nullptr;
    int64_t                                 id = 0, workers = 0;
    if (const char * error = workspace_detail::ValidateSiteForward(worker, site_ptr, &site, &id, &workers)) {
        Fail(error);
    }
    if (!inputs || input_size != 2 || !outputs || output_size != 1 ||
        !grid_sample_detail::MatchesBindings(site->context, inputs[0], inputs[1], *outputs)) {
        Fail("live descriptor metadata differs from Prepare");
    }
    grid_sample_detail::Forward(site->context, inputs[0].data, inputs[1].data, outputs->data, id, workers);
}
}  // namespace mlir::speir::speoperator
