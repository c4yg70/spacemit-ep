// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Generic scalar CPU kernels (reference execution for constant folding). The
// element-wise ops are expressed as function templates over the op; reduce /
// matmul / pool / softmax are hand-written scalar loops.

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <vector>

#include "paddle/phi_meta/core/cpu_context.h"
#include "paddle/phi_meta/core/dense_tensor.h"
#include "paddle/phi_meta/core/dim_utils.h"

namespace phi {
namespace cpu {

// ---------------------------------------------------------------------------
// element-wise unary / binary
// ---------------------------------------------------------------------------

template <typename T, typename Fn>
void Unary(const CPUContext & /*ctx*/, const DenseTensor & x, DenseTensor * out, Fn && fn) {
    const T *  xd = x.data<T>();
    T *        od = out->data<T>();
    const int64_t n = x.numel();
    for (int64_t i = 0; i < n; ++i) {
        od[i] = fn(xd[i]);
    }
}

// Broadcast binary: out.dims() must already be the broadcast result.
template <typename T, typename Fn>
void Binary(const CPUContext & /*ctx*/, const DenseTensor & x, const DenseTensor & y, DenseTensor * out, Fn && fn) {
    auto xd = common::vectorize(x.dims());
    auto yd = common::vectorize(y.dims());
    auto od = common::vectorize(out->dims());
    const int64_t n = out->numel();
    T *           o = out->data<T>();
    const T *     xp = x.data<T>();
    const T *     yp = y.data<T>();
    for (int64_t i = 0; i < n; ++i) {
        // decompose linear index into output coords, then gather broadcasted x/y.
        int64_t rem = i;
        int64_t xi = 0;
        int64_t yi = 0;
        const int64_t rank = static_cast<int64_t>(od.size());
        int64_t xs = 1;
        int64_t ys = 1;
        for (int64_t r = rank - 1; r >= 0; --r) {
            const int64_t c = rem % od[r];
            rem /= od[r];
            const int64_t xdim = (r < static_cast<int64_t>(xd.size())) ? xd[xd.size() - 1 - (rank - 1 - r)] : 1;
            const int64_t ydim = (r < static_cast<int64_t>(yd.size())) ? yd[yd.size() - 1 - (rank - 1 - r)] : 1;
            xi += (xdim == 1 ? 0 : c) * xs;
            yi += (ydim == 1 ? 0 : c) * ys;
            xs *= xdim;
            ys *= ydim;
        }
        o[i] = fn(xp[xi], yp[yi]);
    }
}

// ---------------------------------------------------------------------------
// reduce
// ---------------------------------------------------------------------------

template <typename T, typename Reducer, typename Init>
void Reduce(const CPUContext & /*ctx*/,
            const DenseTensor & x,
            DenseTensor * out,
            const std::vector<int64_t> & axes,
            Reducer && reduce,
            Init && init) {
    auto xd = common::vectorize(x.dims());
    const int64_t rank = static_cast<int64_t>(xd.size());
    std::vector<bool> reduce_axis(rank, false);
    for (int64_t a : axes) {
        a = NormalizeAxis(a, rank);
        if (a >= 0 && a < rank) {
            reduce_axis[a] = true;
        }
    }
    const int64_t n = out->numel();
    const T *     xp = x.data<T>();
    T *           op = out->data<T>();
    for (int64_t i = 0; i < n; ++i) {
        // map output linear index -> input coords (1 on reduced axes).
        int64_t rem = i;
        std::vector<int64_t> base(rank);
        for (int64_t r = rank - 1; r >= 0; --r) {
            if (!reduce_axis[r]) {
                base[r] = rem % xd[r];
                rem /= xd[r];
            } else {
                base[r] = 0;
            }
        }
        // iterate the reduced axes.
        T acc = init();
        bool first = true;
        std::vector<int64_t> idx = base;
        while (true) {
            int64_t li = 0;
            int64_t stride = 1;
            for (int64_t r = rank - 1; r >= 0; --r) {
                li += idx[r] * stride;
                stride *= xd[r];
            }
            acc = first ? xp[li] : reduce(acc, xp[li]);
            first = false;
            // advance idx on reduced axes.
            int64_t k = rank - 1;
            while (k >= 0) {
                if (reduce_axis[k]) {
                    ++idx[k];
                    if (idx[k] < xd[k]) {
                        break;
                    }
                    idx[k] = 0;
                }
                --k;
            }
            if (k < 0) {
                break;
            }
        }
        op[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// matmul (2D)
// ---------------------------------------------------------------------------

template <typename T>
void MatMul(const CPUContext & /*ctx*/,
            const DenseTensor & x,
            const DenseTensor & y,
            bool transA,
            bool transB,
            DenseTensor * out) {
    auto xd = common::vectorize(x.dims());
    auto yd = common::vectorize(y.dims());
    const int64_t m = transA ? xd[1] : xd[0];
    const int64_t k = transA ? xd[0] : xd[1];
    const int64_t n = transB ? yd[0] : yd[1];
    const T *     xp = x.data<T>();
    const T *     yp = y.data<T>();
    T *           op = out->data<T>();
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            T acc = T(0);
            for (int64_t t = 0; t < k; ++t) {
                const T a = transA ? xp[t * m + i] : xp[i * k + t];
                const T b = transB ? yp[j * k + t] : yp[t * n + j];
                acc += a * b;
            }
            op[i * n + j] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// pool2d (max / average)
// ---------------------------------------------------------------------------

template <typename T>
void Pool2d(const CPUContext & /*ctx*/,
            const DenseTensor & x,
            DenseTensor * out,
            const std::vector<int64_t> & kernel,
            const std::vector<int64_t> & strides,
            const std::vector<int64_t> & paddings,
            bool is_max) {
    auto xd = common::vectorize(x.dims());
    auto od = common::vectorize(out->dims());
    const int64_t kh = kernel[0];
    const int64_t kw = kernel[1];
    const int64_t sh = strides[0];
    const int64_t sw = strides[1];
    const int64_t ph = paddings[0];
    const int64_t pw = paddings[1];
    const T *     xp = x.data<T>();
    T *           op = out->data<T>();
    for (int64_t n = 0; n < od[0]; ++n) {
        for (int64_t c = 0; c < od[1]; ++c) {
            for (int64_t h = 0; h < od[2]; ++h) {
                for (int64_t w = 0; w < od[3]; ++w) {
                    T acc = is_max ? -std::numeric_limits<T>::infinity() : T(0);
                    int64_t cnt = 0;
                    for (int64_t i = 0; i < kh; ++i) {
                        for (int64_t j = 0; j < kw; ++j) {
                            const int64_t ih = h * sh - ph + i;
                            const int64_t iw = w * sw - pw + j;
                            if (ih >= 0 && ih < xd[2] && iw >= 0 && iw < xd[3]) {
                                const T v = xp[((n * xd[1] + c) * xd[2] + ih) * xd[3] + iw];
                                acc = is_max ? std::max(acc, v) : acc + v;
                                ++cnt;
                            }
                        }
                    }
                    if (!is_max) {
                        acc /= static_cast<T>(cnt);
                    }
                    op[((n * od[1] + c) * od[2] + h) * od[3] + w] = acc;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// softmax (over the last dim)
// ---------------------------------------------------------------------------

template <typename T>
void Softmax(const CPUContext & /*ctx*/, const DenseTensor & x, DenseTensor * out) {
    auto xd = common::vectorize(x.dims());
    const int64_t inner = xd.back();
    const int64_t outer = x.numel() / inner;
    const T *     xp = x.data<T>();
    T *           op = out->data<T>();
    for (int64_t o = 0; o < outer; ++o) {
        const T * row = xp + o * inner;
        T *       orow = op + o * inner;
        T mx = row[0];
        for (int64_t i = 1; i < inner; ++i) {
            mx = std::max(mx, row[i]);
        }
        T sum = T(0);
        for (int64_t i = 0; i < inner; ++i) {
            orow[i] = std::exp(row[i] - mx);
            sum += orow[i];
        }
        for (int64_t i = 0; i < inner; ++i) {
            orow[i] /= sum;
        }
    }
}

}  // namespace cpu
}  // namespace phi
