// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// v2 row-table average pooling, RVV specialization (design §10): the
// interior fast path accumulates in float — every tap is valid, so the
// divisor is the full kh*kw in BOTH count modes (an interior window's valid
// tap count IS kh*kw) — and shares union loads across adjacent output columns
// when the column lattice aligns (sw % dw == 0), the v1 kernel's load
// sharing. The edge path resolves the valid kwi range ARITHMETICALLY per
// (khi, owi) — no tap array, no dependent load chain; the divisor is
// per-position (kh*kw under count_include_pad, the valid tap count otherwise)
// and a zero-tap window stores zeros instead of dividing. fp16 rides the v1
// widening convention: load e16, accumulate f32, narrow on store, so per-step
// fp16 rounding cannot bias the average.

#include <riscv_vector.h>

#include <cstdint>
#include <type_traits>

#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {

// Match the scalar ordered test: NaN and negative zero pass through. A
// vector maximum against +0 would replace both lanes with positive zero.
inline vfloat32m1_t Relu(vfloat32m1_t value, size_t vl) {
    return __riscv_vfmerge_vfm_f32m1(value, 0.0f, __riscv_vmflt_vf_f32m1_b32(value, 0.0f, vl), vl);
}

inline vfloat32m2_t Relu(vfloat32m2_t value, size_t vl) {
    return __riscv_vfmerge_vfm_f32m2(value, 0.0f, __riscv_vmflt_vf_f32m2_b16(value, 0.0f, vl), vl);
}

struct F32M1Ops {
    using Element = float;
    using Vector  = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m1(count); }

    static Vector Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle32_v_f32m1(source, vl); }

    static Vector Add(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfadd_vv_f32m1(lhs, rhs, vl); }

    static Vector Divide(Vector value, float divisor, size_t vl) { return __riscv_vfdiv_vf_f32m1(value, divisor, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse32_v_f32m1(destination, value, vl); }
};

struct F32M2Ops {
    using Element = float;
    using Vector  = vfloat32m2_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e32m2(count); }

    static Vector Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static Vector Load(const Element * source, size_t vl) { return __riscv_vle32_v_f32m2(source, vl); }

    static Vector Add(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfadd_vv_f32m2(lhs, rhs, vl); }

    static Vector Divide(Vector value, float divisor, size_t vl) { return __riscv_vfdiv_vf_f32m2(value, divisor, vl); }

    static void Store(Element * destination, Vector value, size_t vl) { __riscv_vse32_v_f32m2(destination, value, vl); }
};

struct F16M1Ops {
    using Element = _spe_fp16_;
    using Vector  = vfloat32m2_t;  // the widened accumulator

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16m1(count); }

    static Vector Zero(size_t vl) { return __riscv_vfmv_v_f_f32m2(0.0f, vl); }

    static Vector Load(const Element * source, size_t vl) {
        return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(source, vl), vl);
    }

    static Vector Add(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfadd_vv_f32m2(lhs, rhs, vl); }

    static Vector Divide(Vector value, float divisor, size_t vl) { return __riscv_vfdiv_vf_f32m2(value, divisor, vl); }

    static void Store(Element * destination, Vector value, size_t vl) {
        __riscv_vse16_v_f16m1(destination, __riscv_vfncvt_f_f_w_f16m1(value, vl), vl);
    }
};

// Eight independent sums and ten union loads must fit together in 32
// vector registers. Widening mf2 to m1 keeps the FP16 fast path within that
// budget; narrower VLEN targets strip-mine the channel block without changing NB.
struct F16MF2Ops {
    using Element = _spe_fp16_;
    using Vector  = vfloat32m1_t;

    static size_t SetVl(int64_t count) { return __riscv_vsetvl_e16mf2(count); }

    static Vector Zero(size_t vl) { return __riscv_vfmv_v_f_f32m1(0.0f, vl); }

    static Vector Load(const Element * source, size_t vl) {
        return __riscv_vfwcvt_f_f_v_f32m1(__riscv_vle16_v_f16mf2(source, vl), vl);
    }

    static Vector Add(Vector lhs, Vector rhs, size_t vl) { return __riscv_vfadd_vv_f32m1(lhs, rhs, vl); }

    static Vector Divide(Vector value, float divisor, size_t vl) { return __riscv_vfdiv_vf_f32m1(value, divisor, vl); }

    static void Store(Element * destination, Vector value, size_t vl) {
        __riscv_vse16_v_f16mf2(destination, __riscv_vfncvt_f_f_w_f16mf2(value, vl), vl);
    }
};

// Smallest kwi with `owi*sw + kwi*dw >= bound` (dw > 0), clamped into [0, kw].
inline int64_t TapLower(int64_t bound, int64_t w, int64_t dw, int64_t kw) {
    const int64_t num = bound - w;
    const int64_t k   = num >= 0 ? (num + dw - 1) / dw : -((-num) / dw);
    return k < 0 ? 0 : (k > kw ? kw : k);
}

template <typename T, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
inline bool WindowFullyValid(const T * const * input_rows,
                             int64_t           input_row_count,
                             int64_t           valid_w_begin,
                             int64_t           valid_w_end,
                             int64_t           oh,
                             int64_t           ow) {
    if (valid_w_begin != 0) {
        return false;
    }
    // The row requirement derives from the call's OUTPUT ROW count (oh), the
    // column requirement from its output width (ow) — deriving rows from ow
    // misroutes every oh != ow call to the edge path (see the dwconv kernel's
    // copy of this test).
    const int64_t required_rows = (0 < oh ? (oh - 1) : 0) * static_cast<int64_t>(sh) +
                                  (static_cast<int64_t>(kh) - 1) * static_cast<int64_t>(dh) + 1;
    const int64_t required_w = (0 < ow ? (ow - 1) : 0) * static_cast<int64_t>(sw) +
                               (static_cast<int64_t>(kw) - 1) * static_cast<int64_t>(dw) + 1;
    if (input_row_count < required_rows || valid_w_end < required_w) {
        return false;
    }
    for (int64_t r = 0; r < required_rows; ++r) {
        if (input_rows[r] == nullptr) {
            return false;
        }
    }
    return true;
}

template <typename Ops, bool kRelu>
void PoolAvg3x3S1D1Fast8(const typename Ops::Element * const * rows,
                         typename Ops::Element *               output,
                         int64_t                               ow,
                         int64_t                               iw_stride,
                         int64_t                               cin,
                         int64_t                               ow_stride);

// Interior: every tap of every output position is valid, so the divisor is
// the full tap count in BOTH count modes (an interior window's valid tap
// count IS kh*kw). When adjacent output columns live on the same tap lattice
// (sw % dw == 0, sw/dw < kw) the pair form loads each union column ONCE and
// feeds both accumulators — the v1 kernel's load sharing.
template <typename Ops, bool kRelu, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void PoolAvgInterior(const typename Ops::Element * const * rows,
                     typename Ops::Element *               output,
                     int64_t                               ow,
                     int64_t                               iw_stride,
                     int64_t                               cin,
                     int64_t                               oh_stride,
                     int64_t                               ow_stride) {
    if constexpr (kh == 3 && kw == 3 && sh == 1 && sw == 1 && dh == 1 && dw == 1) {
        if constexpr (std::is_same<typename Ops::Element, _spe_fp16_>::value) {
            for (int64_t channel = 0; channel < cin;) {
                const auto         vl         = F16MF2Ops::SetVl(cin - channel);
                const _spe_fp16_ * shifted[3] = { rows[0] + channel, rows[1] + channel, rows[2] + channel };
                PoolAvg3x3S1D1Fast8<F16MF2Ops, kRelu>(shifted, output + channel, ow, iw_stride, vl, ow_stride);
                channel += vl;
            }
            return;
        } else if (static_cast<int64_t>(Ops::SetVl(cin)) == cin) {
            PoolAvg3x3S1D1Fast8<Ops, kRelu>(rows, output, ow, iw_stride, cin, ow_stride);
            return;
        }
    }

    constexpr bool    kMerged = (sw % dw == 0) && (sw / dw < kw);
    constexpr int64_t s       = kMerged ? static_cast<int64_t>(sw / dw) : 0;
    const float       divisor = static_cast<float>(static_cast<int64_t>(kh) * static_cast<int64_t>(kw));
    auto *            out_row = output;
    int64_t           owi     = 0;
    if constexpr (kMerged) {
        for (; owi + 1 < ow; owi += 2) {
            for (int64_t channel = 0; channel < cin;) {
                const size_t vl = Ops::SetVl(cin - channel);
                auto         a0 = Ops::Zero(vl);
                auto         a1 = Ops::Zero(vl);
                for (size_t khi = 0; khi < kh; ++khi) {
                    const auto * row = rows[khi] + (owi * sw) * iw_stride + channel;
                    for (int64_t k = 0; k < s; ++k) {
                        a0 = Ops::Add(a0, Ops::Load(row + k * dw * iw_stride, vl), vl);
                    }
                    for (int64_t k = s; k < static_cast<int64_t>(kw); ++k) {
                        const auto v = Ops::Load(row + k * dw * iw_stride, vl);
                        a0           = Ops::Add(a0, v, vl);
                        a1           = Ops::Add(a1, v, vl);
                    }
                    for (int64_t k = static_cast<int64_t>(kw); k < static_cast<int64_t>(kw) + s; ++k) {
                        a1 = Ops::Add(a1, Ops::Load(row + k * dw * iw_stride, vl), vl);
                    }
                }
                a0 = Ops::Divide(a0, divisor, vl);
                a1 = Ops::Divide(a1, divisor, vl);
                if constexpr (kRelu) {
                    a0 = Relu(a0, vl);
                    a1 = Relu(a1, vl);
                }
                Ops::Store(out_row + channel, a0, vl);
                Ops::Store(out_row + ow_stride + channel, a1, vl);
                channel += static_cast<int64_t>(vl);
            }
            out_row += 2 * ow_stride;
        }
    }
    for (; owi < ow; ++owi) {
        for (int64_t channel = 0; channel < cin;) {
            const size_t vl  = Ops::SetVl(cin - channel);
            auto         sum = Ops::Zero(vl);
            for (size_t khi = 0; khi < kh; ++khi) {
                const auto * row = rows[khi] + (owi * sw) * iw_stride + channel;
                for (size_t kwi = 0; kwi < kw; ++kwi) {
                    sum = Ops::Add(sum, Ops::Load(row + kwi * dw * iw_stride, vl), vl);
                }
            }
            sum = Ops::Divide(sum, divisor, vl);
            if constexpr (kRelu) {
                sum = Relu(sum, vl);
            }
            Ops::Store(out_row + channel, sum, vl);
            channel += static_cast<int64_t>(vl);
        }
        out_row += ow_stride;
    }
}

// 3x3 s1d1 interior fast path: preload each
// row's 10 distinct input columns and accumulate them into 8 sums, then divide
// by the full kh*kw tap count once per output. An asm barrier between the loads
// and the adds keeps the compiler from interleaving them and compressing the
// 8-accumulator ILP spacing below the vfadd latency — the same grouping that
// fixed the dwconv and max-pool fast paths.
template <typename Ops, bool kRelu>
__attribute__((noinline)) void PoolAvg3x3S1D1Fast8(const typename Ops::Element * const * rows,
                                                   typename Ops::Element *               output,
                                                   int64_t                               ow,
                                                   int64_t                               iw_stride,
                                                   int64_t                               cin,
                                                   int64_t                               ow_stride) {
    constexpr int64_t kOutputs = 8;
    const size_t      vl       = Ops::SetVl(cin);
    const float       divisor  = 9.0f;  // kh * kw for an interior 3x3 window

#define POOLAVG3X3_ROW(ROW)                                                  \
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
        a0 = Ops::Add(a0, c0, vl);                                           \
        a0 = Ops::Add(a0, c1, vl);                                           \
        a0 = Ops::Add(a0, c2, vl);                                           \
        a1 = Ops::Add(a1, c1, vl);                                           \
        a1 = Ops::Add(a1, c2, vl);                                           \
        a1 = Ops::Add(a1, c3, vl);                                           \
        a2 = Ops::Add(a2, c2, vl);                                           \
        a2 = Ops::Add(a2, c3, vl);                                           \
        a2 = Ops::Add(a2, c4, vl);                                           \
        a3 = Ops::Add(a3, c3, vl);                                           \
        a3 = Ops::Add(a3, c4, vl);                                           \
        a3 = Ops::Add(a3, c5, vl);                                           \
        a4 = Ops::Add(a4, c4, vl);                                           \
        a4 = Ops::Add(a4, c5, vl);                                           \
        a4 = Ops::Add(a4, c6, vl);                                           \
        a5 = Ops::Add(a5, c5, vl);                                           \
        a5 = Ops::Add(a5, c6, vl);                                           \
        a5 = Ops::Add(a5, c7, vl);                                           \
        a6 = Ops::Add(a6, c6, vl);                                           \
        a6 = Ops::Add(a6, c7, vl);                                           \
        a6 = Ops::Add(a6, c8, vl);                                           \
        a7 = Ops::Add(a7, c7, vl);                                           \
        a7 = Ops::Add(a7, c8, vl);                                           \
        a7 = Ops::Add(a7, c9, vl);                                           \
    }

    int64_t owi = 0;
    for (; owi + kOutputs <= ow; owi += kOutputs) {
        auto a0 = Ops::Zero(vl), a1 = Ops::Zero(vl), a2 = Ops::Zero(vl), a3 = Ops::Zero(vl);
        auto a4 = Ops::Zero(vl), a5 = Ops::Zero(vl), a6 = Ops::Zero(vl), a7 = Ops::Zero(vl);

        POOLAVG3X3_ROW(rows[0]);
        POOLAVG3X3_ROW(rows[1]);
        POOLAVG3X3_ROW(rows[2]);

        a0 = Ops::Divide(a0, divisor, vl);
        a1 = Ops::Divide(a1, divisor, vl);
        a2 = Ops::Divide(a2, divisor, vl);
        a3 = Ops::Divide(a3, divisor, vl);
        a4 = Ops::Divide(a4, divisor, vl);
        a5 = Ops::Divide(a5, divisor, vl);
        a6 = Ops::Divide(a6, divisor, vl);
        a7 = Ops::Divide(a7, divisor, vl);
        if constexpr (kRelu) {
            a0 = Relu(a0, vl);
            a1 = Relu(a1, vl);
            a2 = Relu(a2, vl);
            a3 = Relu(a3, vl);
            a4 = Relu(a4, vl);
            a5 = Relu(a5, vl);
            a6 = Relu(a6, vl);
            a7 = Relu(a7, vl);
        }

        Ops::Store(output + (owi + 0) * ow_stride, a0, vl);
        Ops::Store(output + (owi + 1) * ow_stride, a1, vl);
        Ops::Store(output + (owi + 2) * ow_stride, a2, vl);
        Ops::Store(output + (owi + 3) * ow_stride, a3, vl);
        Ops::Store(output + (owi + 4) * ow_stride, a4, vl);
        Ops::Store(output + (owi + 5) * ow_stride, a5, vl);
        Ops::Store(output + (owi + 6) * ow_stride, a6, vl);
        Ops::Store(output + (owi + 7) * ow_stride, a7, vl);
    }
    // Tail columns ride the unchecked single-column loop (divisor is still
    // kh*kw: an interior window's valid tap count is always full).
    for (; owi < ow; ++owi) {
        auto a = Ops::Zero(vl);
        for (size_t khi = 0; khi < 3; ++khi) {
            const auto * row = rows[khi] + owi * iw_stride;
            a                = Ops::Add(a, Ops::Load(row + 0 * iw_stride, vl), vl);
            a                = Ops::Add(a, Ops::Load(row + 1 * iw_stride, vl), vl);
            a                = Ops::Add(a, Ops::Load(row + 2 * iw_stride, vl), vl);
        }
        a = Ops::Divide(a, divisor, vl);
        if constexpr (kRelu) {
            a = Relu(a, vl);
        }
        Ops::Store(output + owi * ow_stride, a, vl);
    }

#undef POOLAVG3X3_ROW
}

// Edge: the valid kwi range per (khi, owi) follows arithmetically from
// [valid_w_begin, valid_w_end) — the khi loop unrolls (kh is a template
// parameter) and the kwi loop addresses the row directly, so no tap array or
// dependent load chain sits between the validity check and the vector loads.
// The divisor follows the count mode (design §9.3); a zero-tap window stores
// zeros — never a divide-by-zero.
template <typename Ops, bool kRelu, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw>
void PoolAvgEdge(const typename Ops::Element * const * rows,
                 typename Ops::Element *               output,
                 int64_t                               valid_w_begin,
                 int64_t                               valid_w_end,
                 int64_t                               ow,
                 int64_t                               iw_stride,
                 int64_t                               cin,
                 int64_t                               ow_stride,
                 int64_t                               count_include_pad) {
    const float full_taps = static_cast<float>(static_cast<int64_t>(kh) * static_cast<int64_t>(kw));

    for (int64_t owi = 0; owi < ow; ++owi) {
        const int64_t w         = owi * static_cast<int64_t>(sw);
        int64_t       tap_count = 0;
        for (size_t khi = 0; khi < kh; ++khi) {
            if (rows[khi] == nullptr) {
                continue;
            }
            tap_count += TapLower(valid_w_end, w, dw, kw) - TapLower(valid_w_begin, w, dw, kw);
        }
        const float divisor = (count_include_pad != 0) ? full_taps : static_cast<float>(tap_count);

        auto * out = output + owi * ow_stride;
        for (int64_t channel = 0; channel < cin;) {
            const size_t vl  = Ops::SetVl(cin - channel);
            auto         sum = Ops::Zero(vl);
            for (size_t khi = 0; khi < kh; ++khi) {
                const auto * row = rows[khi];
                if (row == nullptr) {
                    continue;
                }
                const int64_t k_lo = TapLower(valid_w_begin, w, dw, kw);
                const int64_t k_hi = TapLower(valid_w_end, w, dw, kw);
                for (int64_t kwi = k_lo; kwi < k_hi; ++kwi) {
                    sum = Ops::Add(sum, Ops::Load(row + (w + kwi * dw - valid_w_begin) * iw_stride + channel, vl), vl);
                }
            }
            if (tap_count > 0) {
                sum = Ops::Divide(sum, divisor, vl);
            }
            if constexpr (kRelu) {
                sum = Relu(sum, vl);
            }
            Ops::Store(out + channel, sum, vl);
            channel += static_cast<int64_t>(vl);
        }
    }
}

}  // namespace

template <typename T, size_t nb, size_t kh, size_t kw, size_t sh, size_t sw, size_t dh, size_t dw, size_t epilogue_type>
void spe_pool2d_avg_nc(const T * const * input_rows,
                       void *            out,
                       int64_t           input_row_count,
                       int64_t           valid_w_begin,
                       int64_t           valid_w_end,
                       int64_t           iw_stride,
                       int64_t           cin,
                       int64_t           oh,
                       int64_t           ow,
                       int64_t           oh_stride,
                       int64_t           ow_stride,
                       int64_t           count_include_pad) {
    (void) nb;
    constexpr bool kRelu = AveragePoolRelu<epilogue_type>();
    auto *         out_t = static_cast<T *>(out);

    const bool interior =
        WindowFullyValid<T, kh, kw, sh, sw, dh, dw>(input_rows, input_row_count, valid_w_begin, valid_w_end, oh, ow);

    for (int64_t ohi = 0; ohi < oh; ++ohi) {
        const T * rows[kh];
        for (size_t khi = 0; khi < kh; ++khi) {
            const int64_t row_index = ohi * sh + khi * dh;
            rows[khi]               = row_index < input_row_count ? input_rows[row_index] : nullptr;
        }
        auto * row_output = out_t + ohi * oh_stride;
        if (interior) {
            if constexpr (std::is_same<T, float>::value) {
                if (__riscv_vsetvlmax_e32m1() >= 32) {
                    PoolAvgInterior<F32M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                             oh_stride, ow_stride);
                } else {
                    PoolAvgInterior<F32M2Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                             oh_stride, ow_stride);
                }
            } else {
                PoolAvgInterior<F16M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, ow, iw_stride, cin,
                                                                         oh_stride, ow_stride);
            }
        } else {
            if constexpr (std::is_same<T, float>::value) {
                if (__riscv_vsetvlmax_e32m1() >= 32) {
                    PoolAvgEdge<F32M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(
                        rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride, cin, ow_stride, count_include_pad);
                } else {
                    PoolAvgEdge<F32M2Ops, kRelu, kh, kw, sh, sw, dh, dw>(
                        rows, row_output, valid_w_begin, valid_w_end, ow, iw_stride, cin, ow_stride, count_include_pad);
                }
            } else {
                PoolAvgEdge<F16M1Ops, kRelu, kh, kw, sh, sw, dh, dw>(rows, row_output, valid_w_begin, valid_w_end, ow,
                                                                     iw_stride, cin, ow_stride, count_include_pad);
            }
        }
    }
}

// Same instantiation surface as the scalar reference (nb rides the op attr —
// the f16 7x7 pool carries nb=64).
#define INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE)                                        \
    template void mlir::speir::spekernel_ext::rvv::spe_pool2d_avg_nc<T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE>(      \
        const T * const *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, \
        int64_t)

// Plain ONNX AveragePool and legacy ReLU callers have distinct epilogues.
#define INSTANTIATE_AVG_V2(T, NB, KH, KW, SH, SW, DH, DW)                           \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_NONE); \
    INSTANTIATE_AVG_V2_EPILOGUE(T, NB, KH, KW, SH, SW, DH, DW, EPILOGUE_TYPE_MINMAXCLIP)

INSTANTIATE_AVG_V2(float, 32, 2, 2, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(_spe_fp16_, 64, 7, 7, 2, 2, 1, 1);
INSTANTIATE_AVG_V2(float, 32, 3, 3, 1, 1, 2, 2);
INSTANTIATE_AVG_V2(_spe_fp16_, 32, 3, 3, 1, 1, 2, 2);

#undef INSTANTIATE_AVG_V2
#undef INSTANTIATE_AVG_V2_EPILOGUE

}  // namespace mlir::speir::spekernel_ext::rvv
