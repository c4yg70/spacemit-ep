// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <vector>

namespace common::conv_transpose {

// This signed zero point bounds both the tap correction and the centered
// overlap sum for every zero point a dynamic quantizer can produce.
constexpr int kWorstCaseInputZeroPoint = std::numeric_limits<int8_t>::min();

// Match ColScale's F32 multiply, then divide (not a double intermediate).
inline bool QuantizedScaleSafe(const std::vector<double> & xs, const std::vector<double> & ws,
                               const std::vector<double> & ys) {
    if (xs.size() != 1 || ys.size() != 1 || ws.empty()) return false;
    if (!std::isfinite(xs[0]) || xs[0] <= 0 || !std::isfinite(ys[0]) || ys[0] <= 0) return false;
    for (double w : ws) {
        const float product = static_cast<float>(xs[0]) * static_cast<float>(w);
        const float scale = product / static_cast<float>(ys[0]);
        if (!std::isfinite(w) || w <= 0 || !std::isfinite(scale) || scale <= 0) return false;
    }
    return true;
}

// IOHW symmetric weights. A fixed output receives only taps in one
// dilation/stride residue class. Bound all partial sums, not just the final
// signed sum; cancellation must never hide an overflowing intermediate.
inline bool Int32AccumulationSafe(const std::vector<double> & weights, const std::vector<int64_t> & dims,
                                  int64_t groups, const std::vector<int64_t> & strides,
                                  const std::vector<int64_t> & dilations, double input_zp) {
    const size_t rank = dims.size() >= 2 ? dims.size() - 2 : 0;
    if (rank < 1 || rank > 3 || strides.size() != rank || dilations.size() != rank || groups <= 0 ||
        input_zp < -128 || input_zp > 127 || std::trunc(input_zp) != input_zp) return false;
    size_t count = 1;
    for (auto d : dims) {
        if (d <= 0 || static_cast<uint64_t>(d) > std::numeric_limits<size_t>::max() / count) return false;
        count *= d;
    }
    if (count != weights.size() || dims[0] % groups) return false;
    for (size_t a = 0; a < rank; ++a) {
        if (strides[a] <= 0 || dilations[a] <= 0 || dims[a+2] > INT64_MAX / dilations[a]) return false;
    }
    const int64_t bound = INT32_MAX;
    const int64_t zp = static_cast<int64_t>(input_zp);
    const int64_t centered = std::max(128 + zp, 127 - zp);
    const int64_t raw_and_correction = 128 + std::abs(zp);
    const int64_t ic = dims[0] / groups, oc = dims[1];
    int64_t taps = 1;
    for (size_t a = 2; a < dims.size(); ++a) {
        if (taps > INT64_MAX / dims[a]) return false;
        taps *= dims[a];
    }
    for (int64_t g = 0; g < groups; ++g) {
        for (int64_t c = 0; c < oc; ++c) {
            std::map<std::vector<int64_t>, int64_t> phases;
            for (int64_t t = 0; t < taps; ++t) {
                int64_t l1 = 0;
                for (int64_t k = 0; k < ic; ++k) {
                    const double w = weights[((g * ic + k) * oc + c) * taps + t];
                    if (!std::isfinite(w) || w < -128 || w > 127 || std::trunc(w) != w) return false;
                    l1 += std::abs(static_cast<int64_t>(w));
                    if (l1 > bound / raw_and_correction) return false;
                }
                std::vector<int64_t> phase(rank);
                int64_t coordinate = t;
                for (size_t a = rank; a-- > 0;) {
                    phase[a] = ((coordinate % dims[a + 2]) * dilations[a]) % strides[a];
                    coordinate /= dims[a + 2];
                }
                auto & sum = phases[phase];
                if (l1 > bound / centered - sum) return false;
                sum += l1;
            }
        }
    }
    return true;
}
}  // namespace common::conv_transpose
