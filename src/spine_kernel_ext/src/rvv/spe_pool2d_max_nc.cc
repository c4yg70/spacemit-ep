// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table max pooling, RVV specialization (design §10): the interior
// fast path keeps the v1 kernel's channel vectorization AND its pair-merged
// load sharing — adjacent output columns share (kw − sw/dw) taps per row when
// the column lattice aligns (sw % dw == 0), so each union column loads once
// and feeds both accumulators; the edge path resolves the valid kwi range
// ARITHMETICALLY per (khi, owi) — no tap array, no dependent load chain —
// and runs the channel block as direct-addressed vector maximums. Padding
// taps never enter a vector lane as data: floating sums start at -infinity,
// integer sums at the dtype minimum, exactly as in the scalar reference.

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

struct I8M1Ops {
    using Element = int8_t;
    using Vector  = vint8m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e8m1(count); }

    static Vector Low(size_t vl) { return __riscv_vmv_v_x_i8m1(std::numeric_limits<int8_t>::lowest(), vl); }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle8_v_i8m1(source, vl); }

    static Vector Max(Vector lhs, Vector rhs, size_t vl) { return __riscv_vmax_vv_i8m1(lhs, rhs, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse8_v_i8m1(destination, value, vl); }
};

struct F32M1Ops {
    using Element = float;
    using Vector  = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m1(count); }

    static Vector Low(size_t vl) { return __riscv_vfmv_v_f_f32m1(-std::numeric_limits<float>::infinity(), vl); }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static Vector Max(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfmax_vv_f32m1(lhs, rhs, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse32_v_f32m1(destination, value, vl); }
};

struct F32M2Ops {
    using Element = float;
    using Vector  = vfloat32m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m2(count); }

    static Vector Low(size_t vl) { return __riscv_vfmv_v_f_f32m2(-std::numeric_limits<float>::infinity(), vl); }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static Vector Max(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfmax_vv_f32m2(lhs, rhs, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse32_v_f32m2(destination, value, vl); }
};

struct F16M1Ops {
    using Element = _spe_fp16_;
    using Vector  = vfloat16m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m1(count); }

    static Vector Low(size_t vl) {
        return __riscv_vfmv_v_f_f16m1(static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity()), vl);
    }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle16_v_f16m1(source, vl); }

    static Vector Max(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfmax_vv_f16m1(lhs, rhs, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse16_v_f16m1(destination, value, vl); }
};

struct F16M2Ops {
    using Element = _spe_fp16_;
    using Vector  = vfloat16m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m2(count); }

    static Vector Low(size_t vl) {
        return __riscv_vfmv_v_f_f16m2(static_cast<_spe_fp16_>(-std::numeric_limits<float>::infinity()), vl);
    }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle16_v_f16m2(source, vl); }

    static Vector Max(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfmax_vv_f16m2(lhs, rhs, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse16_v_f16m2(destination, value, vl); }
};

// Smallest kwi with `owi*sw + kwi*dw >= bound` (dw > 0), clamped into [0, kw].
inline int64_t TapLower(int64_t bound, int64_t w, int64_t dw, int64_t kw) {
    const int64_t num = bound - w;
    const int64_t k   = num >= 0 ? (num + dw - 1) / dw : -((-num) / dw);
    return k < 0 ? 0 : (k > kw ? kw : k);
}

// 3x3 s1d1 interior fast path (the A100 vlen=1024 8-output shape): preload each
// row's 10 distinct input columns and max them into 8 accumulators. An asm
// barrier between the loads and the maxes keeps the compiler from interleaving
// them, which would compress the 8-accumulator ILP spacing below the vfmax
// latency — the same load/FMA grouping that fixed the dwconv fast path.
template <typename Ops>
__attribute__((noinline)) void PoolMax3x3S1D1Fast8(const typename Ops::Element * const * rows,
                                                   typename Ops::Element *               output,
                                                   int64_t                               ow,
                                                   int64_t                               iw_stride,
                                                   int64_t                               cin,
                                                   int64_t                               ow_stride) {
    constexpr int64_t kOutputs = 8;
    const size_t      vl       = Ops::SetVl(cin);

#define POOLMAX3X3_ROW(ROW)                                                  \
    {                                                                        \
        const typename Ops::Element * p  = (ROW) + owi * iw_stride;          \
        const auto                    c0 = Ops::Load(p + 0 * iw_stride, vl); \
        const auto                    c1 = Ops::Load(p + 1 * iw_stride, vl); \
        const auto                    c2 = Ops::Load(p + 2 * iw_stride, vl); \
        const auto                    c3 = Ops::Load(p + 3 * iw_stride, vl); \
        const auto                    c4 = Ops::Load(p + 4 * iw_stride, vl); \
        const auto                    c5 = Ops::Load(p + 5 * iw_stride, vl); \
        const auto                    c6 = Ops::Load(p + 6 * iw_stride, vl); \
        const auto                    c7 = Ops::Load(p + 7 * iw_stride, vl); \
        const auto                    c8 = Ops::Load(p + 8 * iw_stride, vl); \
        const auto                    c9 = Ops::Load(p + 9 * iw_stride, vl); \
        __asm__ volatile("" ::: "memory");                                   \
        m0 = Ops::Max(m0, c0, vl);                                           \
        m0 = Ops::Max(m0, c1, vl);                                           \
        m0 = Ops::Max(m0, c2, vl);                                           \
        m1 = Ops::Max(m1, c1, vl);                                           \
        m1 = Ops::Max(m1, c2, vl);                                           \
        m1 = Ops::Max(m1, c3, vl);                                           \
        m2 = Ops::Max(m2, c2, vl);                                           \
        m2 = Ops::Max(m2, c3, vl);                                           \
        m2 = Ops::Max(m2, c4, vl);                                           \
        m3 = Ops::Max(m3, c3, vl);                                           \
        m3 = Ops::Max(m3, c4, vl);                                           \
        m3 = Ops::Max(m3, c5, vl);                                           \
        m4 = Ops::Max(m4, c4, vl);                                           \
        m4 = Ops::Max(m4, c5, vl);                                           \
        m4 = Ops::Max(m4, c6, vl);                                           \
        m5 = Ops::Max(m5, c5, vl);                                           \
        m5 = Ops::Max(m5, c6, vl);                                           \
        m5 = Ops::Max(m5, c7, vl);                                           \
        m6 = Ops::Max(m6, c6, vl);                                           \
        m6 = Ops::Max(m6, c7, vl);                                           \
        m6 = Ops::Max(m6, c8, vl);                                           \
        m7 = Ops::Max(m7, c7, vl);                                           \
        m7 = Ops::Max(m7, c8, vl);                                           \
        m7 = Ops::Max(m7, c9, vl);                                           \
    }

    int64_t owi = 0;
    for (; owi + kOutputs <= ow; owi += kOutputs) {
        auto m0 = Ops::Low(vl), m1 = Ops::Low(vl), m2 = Ops::Low(vl), m3 = Ops::Low(vl);
        auto m4 = Ops::Low(vl), m5 = Ops::Low(vl), m6 = Ops::Low(vl), m7 = Ops::Low(vl);

        POOLMAX3X3_ROW(rows[0]);
        POOLMAX3X3_ROW(rows[1]);
        POOLMAX3X3_ROW(rows[2]);

        Ops::Store(output + (owi + 0) * ow_stride, m0, vl);
        Ops::Store(output + (owi + 1) * ow_stride, m1, vl);
        Ops::Store(output + (owi + 2) * ow_stride, m2, vl);
        Ops::Store(output + (owi + 3) * ow_stride, m3, vl);
        Ops::Store(output + (owi + 4) * ow_stride, m4, vl);
        Ops::Store(output + (owi + 5) * ow_stride, m5, vl);
        Ops::Store(output + (owi + 6) * ow_stride, m6, vl);
        Ops::Store(output + (owi + 7) * ow_stride, m7, vl);
    }
    // Tail columns ride the unchecked single-column loop.
    for (; owi < ow; ++owi) {
        auto m = Ops::Low(vl);
        for (size_t khi = 0; khi < 3; ++khi) {
            const auto * row = rows[khi] + owi * iw_stride;
            m                = Ops::Max(m, Ops::Load(row + 0 * iw_stride, vl), vl);
            m                = Ops::Max(m, Ops::Load(row + 1 * iw_stride, vl), vl);
            m                = Ops::Max(m, Ops::Load(row + 2 * iw_stride, vl), vl);
        }
        Ops::Store(output + owi * ow_stride, m, vl);
    }

#undef POOLMAX3X3_ROW
}

// Interior: every tap of every output position is valid. When adjacent output
// columns live on the same tap lattice (sw % dw == 0, sw/dw < kw) the pair
// form loads each union column ONCE and feeds both accumulators — the v1
// kernel's load sharing; otherwise each output column runs its own unchecked
// tap loop.
template <typename Ops, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void PoolMaxInterior(const typename Ops::Element * const * rows,
                     typename Ops::Element *               output,
                     int64_t                               ow,
                     int64_t                               iw_stride,
                     int64_t                               cin,
                     int64_t                               oh_stride,
                     int64_t                               ow_stride) {
    if constexpr (std::is_same<typename Ops::Element, float>::value && kh == 3 && kw == 3 && sh == 1 && sw == 1 &&
                  dh == 1 && dw == 1) {
        if (static_cast<int64_t>(Ops::SetVl(cin)) == cin) {
            PoolMax3x3S1D1Fast8<Ops>(rows, output, ow, iw_stride, cin, ow_stride);
            return;
        }
    }

    constexpr bool    kMerged = (sw % dw == 0) && (sw / dw < kw);
    constexpr int64_t s       = kMerged ? static_cast<int64_t>(sw / dw) : 0;
    auto *            out_row = output;
    int64_t           owi     = 0;
    if constexpr (kMerged) {
        for (; owi + 1 < ow; owi += 2) {
            for (int64_t channel = 0; channel < cin;) {
                const size_t vl = Ops::SetVl(cin - channel);
                auto         m0 = Ops::Low(vl);
                auto         m1 = Ops::Low(vl);
                for (size_t khi = 0; khi < kh; ++khi) {
                    const auto * row = rows[khi] + (owi * sw) * iw_stride + channel;
                    for (int64_t k = 0; k < s; ++k) {
                        m0 = Ops::Max(m0, Ops::Load(row + k * dw * iw_stride, vl), vl);
                    }
                    for (int64_t k = s; k < static_cast<int64_t>(kw); ++k) {
                        const auto v = Ops::Load(row + k * dw * iw_stride, vl);
                        m0           = Ops::Max(m0, v, vl);
                        m1           = Ops::Max(m1, v, vl);
                    }
                    for (int64_t k = static_cast<int64_t>(kw); k < static_cast<int64_t>(kw) + s; ++k) {
                        m1 = Ops::Max(m1, Ops::Load(row + k * dw * iw_stride, vl), vl);
                    }
                }
                Ops::Store(out_row + channel, m0, vl);
                Ops::Store(out_row + ow_stride + channel, m1, vl);
                channel += static_cast<int64_t>(vl);
            }
            out_row += 2 * ow_stride;
        }
    }
    for (; owi < ow; ++owi) {
        for (int64_t channel = 0; channel < cin;) {
            const size_t vl = Ops::SetVl(cin - channel);
            auto         m  = Ops::Low(vl);
            for (size_t khi = 0; khi < kh; ++khi) {
                const auto * row = rows[khi] + (owi * sw) * iw_stride + channel;
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    m = Ops::Max(m, Ops::Load(row + kwi * dw * iw_stride, vl), vl);
                }
            }
            Ops::Store(out_row + channel, m, vl);
            channel += static_cast<int64_t>(vl);
        }
        out_row += ow_stride;
    }
}

// Edge: the valid kwi range per (khi, owi) follows arithmetically from
// [valid_w_begin, valid_w_end) — the khi loop unrolls (kh is a template
// parameter) and the kwi loop addresses the row directly, so no tap array or
// dependent load chain sits between the validity check and the vector loads.
template <typename Ops, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void PoolMaxEdge(const typename Ops::Element * const * rows,
                 typename Ops::Element *               output,
                 int64_t                               valid_w_begin,
                 int64_t                               valid_w_end,
                 int64_t                               ow,
                 int64_t                               iw_stride,
                 int64_t                               cin,
                 int64_t                               ow_stride,
                 int64_t                               begin = 0) {
    for (int64_t owi = begin; owi < ow; ++owi) {
        const int64_t w   = owi * static_cast<int64_t>(sw);
        auto *        out = output + owi * ow_stride;
        for (int64_t channel = 0; channel < cin;) {
            const size_t vl = Ops::SetVl(cin - channel);
            auto         m  = Ops::Low(vl);
            for (size_t khi = 0; khi < kh; ++khi) {
                const auto * row = rows[khi];
                if (row == nullptr) {
                    continue;
                }
                const int64_t k_lo = TapLower(valid_w_begin, w, dw, kw);
                const int64_t k_hi = TapLower(valid_w_end, w, dw, kw);
                for (int64_t kwi = k_lo; kwi < k_hi; ++kwi) {
                    m = Ops::Max(m, Ops::Load(row + (w + kwi * dw - valid_w_begin) * iw_stride + channel, vl), vl);
                }
            }
            Ops::Store(out + channel, m, vl);
            channel += static_cast<int64_t>(vl);
        }
    }
}

// Keep padding edges local even when the scheduler folds a whole H/W tile.
// Row pointers refer to valid_w_begin, so shift only the proven interior.
template <typename Ops, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void PoolMaxRow(const typename Ops::Element * const * rows,
                typename Ops::Element *               output,
                int64_t                               valid_w_begin,
                int64_t                               valid_w_end,
                int64_t                               ow,
                int64_t                               iw_stride,
                int64_t                               cin,
                int64_t                               oh_stride,
                int64_t                               ow_stride) {
    int64_t       begin      = std::clamp<int64_t>((valid_w_begin + sw - 1) / sw, 0, ow);
    const int64_t last_start = valid_w_end - 1 - static_cast<int64_t>((kw - 1) * dw);
    int64_t       end        = last_start < 0 ? 0 : std::min<int64_t>(ow, last_start / sw + 1);
    for (size_t r = 0; r < kh; ++r) {
        if (rows[r] == nullptr) {
            end = 0;
        }
    }
    if (begin >= end) {
        PoolMaxEdge<Ops, kh, kw, sh, sw, dh, dw>(rows, output, valid_w_begin, valid_w_end, ow, iw_stride, cin,
                                                 ow_stride);
        return;
    }
    PoolMaxEdge<Ops, kh, kw, sh, sw, dh, dw>(rows, output, valid_w_begin, valid_w_end, begin, iw_stride, cin,
                                             ow_stride);
    const typename Ops::Element * interior[kh];
    for (size_t r = 0; r < kh; ++r) {
        interior[r] = rows[r] + (begin * sw - valid_w_begin) * iw_stride;
    }
    PoolMaxInterior<Ops, kh, kw, sh, sw, dh, dw>(interior, output + begin * ow_stride, end - begin, iw_stride, cin,
                                                 oh_stride, ow_stride);
    PoolMaxEdge<Ops, kh, kw, sh, sw, dh, dw>(rows, output, valid_w_begin, valid_w_end, ow, iw_stride, cin, ow_stride,
                                             end);
}

}  // namespace

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_max_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride) {
    (void) nb;
    (void) epilogue_type;  // max pooling carries no epilogue
    auto * out_t = static_cast<T *>(out);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const T * rows[kh];
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * sh + khi * dh;
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
        }
        auto * row_output = out_t + ohi * oh_stride;
        if constexpr (std::is_same<T, int8_t>::value) {
            PoolMaxRow<I8M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride,
                                                        cin, oh_stride, ow_stride);
        } else if constexpr (std::is_same<T, float>::value) {
            if (__riscv_vsetvlmax_e32m1() >= 32) {
                PoolMaxRow<F32M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            } else {
                PoolMaxRow<F32M2Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            }
        } else {
            if (__riscv_vsetvlmax_e16m1() >= 32) {
                PoolMaxRow<F16M1Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            } else {
                PoolMaxRow<F16M2Ops, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                             iw_stride, cin, oh_stride, ow_stride);
            }
        }
    }
}

// Float/half retain their existing geometry surface; i8 matches all scalar
// exports for NB32 and NB128, including the dilated 3x3/d2 shape.
#define INSTANTIATE_MAX_V2(T, NB, KH, KW, SH, SW, DH, DW)                                                  \
    template void                                                                                          \
    mlir::speir::spekernel_ext::rvv::spe_pool2d_max_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE>( \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t)

INSTANTIATE_MAX_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_MAX_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);

INSTANTIATE_MAX_V2(int8_t, 32, 2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_MAX_V2(int8_t, 128, 2, 2, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 5, 5, 1, 1, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 5, 5, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 7, 7, 2, 2, 1, 1);
INSTANTIATE_MAX_V2(int8_t, 128, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_MAX_V2

}  // namespace mlir::speir::spekernel_ext::rvv
