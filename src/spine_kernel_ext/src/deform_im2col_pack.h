// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "spe_kernel_ext.h"
#include <algorithm>
#include <cmath>

namespace mlir::speir::spekernel_ext::deform_detail {

// Keep the four neighbor addresses and coefficients local to one sample.
// An invalid neighbor never participates in pointer arithmetic.
template <typename T> struct Sample {
    const T * pixels[4];
    float     weights[4];
    int       count = 0;
};

template <typename T>
inline const T * Pixel(const T * origin, int64_t y, int64_t x, int64_t row_bytes, int64_t pixel_bytes) {
    return reinterpret_cast<const T *>(reinterpret_cast<const uint8_t *>(origin) + y * row_bytes + x * pixel_bytes);
}

template <typename T> inline Sample<T> FindSample(const T * image, const DeformPack2D & g, float y, float x) {
    Sample<T> s{};
    // The open interval retains partially covered border pixels. Check it
    // before floor and integer conversion, including for NaN and infinities.
    if (!(y > -1.f && y < g.ih && x > -1.f && x < g.iw)) {
        return s;
    }
    const auto  y0 = static_cast<int64_t>(std::floor(y));
    const auto  x0 = static_cast<int64_t>(std::floor(x));
    const float dy = y - y0, dx = x - x0;
    if (y0 >= 0 && y0 + 1 < g.ih && x0 >= 0 && x0 + 1 < g.iw) {
        const auto * top    = Pixel(image, y0, x0, g.x_h_bytes, g.x_w_bytes);
        const auto * bottom = Pixel(top, 1, 0, g.x_h_bytes, g.x_w_bytes);
        return {
            { top, Pixel(top, 0, 1, g.x_h_bytes, g.x_w_bytes), bottom, Pixel(bottom, 0, 1, g.x_h_bytes, g.x_w_bytes) },
            { (1.f - dy) * (1.f - dx), (1.f - dy) * dx, dy * (1.f - dx), dy * dx },
            4
        };
    }
    const auto add = [&](int64_t h, int64_t w, float coeff) {
        if (h >= 0 && h < g.ih && w >= 0 && w < g.iw) {
            s.pixels[s.count]    = Pixel(image, h, w, g.x_h_bytes, g.x_w_bytes);
            s.weights[s.count++] = coeff;
        }
    };
    add(y0, x0, (1.f - dy) * (1.f - dx));
    add(y0, x0 + 1, (1.f - dy) * dx);
    add(y0 + 1, x0, dy * (1.f - dx));
    add(y0 + 1, x0 + 1, dy * dx);
    return s;
}

template <typename T, int MB, int KB, typename Store>
void Pack(const T *            image,
          const T *            offsets,
          const DeformPack2D & g,
          int64_t              first,
          int64_t              rows,
          T *                  packed,
          Store                store) {
    const int64_t k  = g.kh * g.kw * g.channels;
    const int64_t kc = (k - 1) / KB + 1;
    for (int64_t r = 0; r < rows; ++r) {
        const int64_t oy = (first + r) / g.ow, ox = (first + r) % g.ow;
        const auto *  delta = Pixel(offsets, oy, ox, g.offset_h_bytes, g.offset_w_bytes);
        T *           row   = packed + r * KB;
        for (int64_t ky = 0; ky < g.kh; ++ky) {
            const auto y = oy * g.sh - g.pad_top + ky * g.dh;
            for (int64_t kx = 0; kx < g.kw; ++kx) {
                const auto x      = ox * g.sw - g.pad_left + kx * g.dw;
                const auto tap    = ky * g.kw + kx;
                const auto sample = FindSample(image, g, y + float(delta[2 * tap]), x + float(delta[2 * tap + 1]));
                store(row, tap * g.channels, sample);
            }
        }
        if (k % KB) {
            auto * last = row + (kc - 1) * MB * KB;
            std::fill(last + k % KB, last + KB, T{});
        }
    }
    if (rows < MB) {
        for (int64_t block = 0; block < kc; ++block) {
            auto * dst = packed + block * MB * KB;
            std::fill(dst + rows * KB, dst + MB * KB, T{});
        }
    }
}
}  // namespace mlir::speir::spekernel_ext::deform_detail
