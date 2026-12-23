// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include <riscv_vector.h>

#include <algorithm>
#include <climits>
#include <cmath>

#include "spe_kernel_ext_common_inner.h"

namespace mlir::speir::spekernel_ext::rvv {
namespace {
using namespace reduce_detail;

// Only loads, VL selection and the scalar seed need an explicit vector type.
// Arithmetic and stores use the overloaded RVV intrinsics.
template <typename T> struct Vector;

#define SPE_REDUCE_VECTOR(T, BITS, TYPE, MOVE)                               \
    template <> struct Vector<T> {                                           \
        static size_t SetVl(int64_t count) {                                 \
            return __riscv_vsetvl_e##BITS##m4(count);                        \
        }                                                                    \
        static auto Load(const T * p, size_t vl) {                           \
            return __riscv_vle##BITS##_v_##TYPE##m4(p, vl);                  \
        }                                                                    \
        static auto Seed(T x) {                                              \
            return __riscv_##MOVE##_##TYPE##m1(x, 1);                        \
        }                                                                    \
        template <typename V> static void Store(T * p, V value, size_t vl) { \
            __riscv_vse##BITS(p, value, vl);                                 \
        }                                                                    \
    };

SPE_REDUCE_VECTOR(_spe_fp16_, 16, f16, vfmv_s_f)
SPE_REDUCE_VECTOR(float, 32, f32, vfmv_s_f)
SPE_REDUCE_VECTOR(double, 64, f64, vfmv_s_f)
SPE_REDUCE_VECTOR(int8_t, 8, i8, vmv_s_x)
SPE_REDUCE_VECTOR(uint8_t, 8, u8, vmv_s_x)
SPE_REDUCE_VECTOR(int16_t, 16, i16, vmv_s_x)
SPE_REDUCE_VECTOR(uint16_t, 16, u16, vmv_s_x)
SPE_REDUCE_VECTOR(int32_t, 32, i32, vmv_s_x)
SPE_REDUCE_VECTOR(uint32_t, 32, u32, vmv_s_x)
SPE_REDUCE_VECTOR(int64_t, 64, i64, vmv_s_x)
SPE_REDUCE_VECTOR(uint64_t, 64, u64, vmv_s_x)

#undef SPE_REDUCE_VECTOR

// Integer sums wrap at the input width. Only averages need wider integer lanes.
template <typename T>
using WideInteger = std::conditional_t<(sizeof(T) < 4),
                                       std::conditional_t<std::is_signed_v<T>, int32_t, uint32_t>,
                                       std::conditional_t<std::is_signed_v<T>, int64_t, uint64_t>>;

template <Op op, typename T>
using Accumulator = std::conditional_t<op == Op::ReduceMean && std::is_integral_v<T>,
                                       WideInteger<T>,
                                       std::conditional_t<kAdditive<op> && std::is_same_v<T, _spe_fp16_>, float, T>>;

template <typename A, typename T> inline auto Load(const T * p, size_t vl) {
    if constexpr (std::is_same_v<T, A>) {
        return Vector<T>::Load(p, vl);
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return __riscv_vfwcvt_f(__riscv_vle16_v_f16m2(p, vl), vl);
    } else if constexpr (std::is_same_v<T, int8_t>) {
        return __riscv_vsext_vf4(__riscv_vle8_v_i8m1(p, vl), vl);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        return __riscv_vzext_vf4(__riscv_vle8_v_u8m1(p, vl), vl);
    } else if constexpr (std::is_same_v<T, int16_t>) {
        return __riscv_vsext_vf2(__riscv_vle16_v_i16m2(p, vl), vl);
    } else if constexpr (std::is_same_v<T, uint16_t>) {
        return __riscv_vzext_vf2(__riscv_vle16_v_u16m2(p, vl), vl);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        return __riscv_vsext_vf2(__riscv_vle32_v_i32m2(p, vl), vl);
    } else {
        static_assert(std::is_same_v<T, uint32_t>);
        return __riscv_vzext_vf2(__riscv_vle32_v_u32m2(p, vl), vl);
    }
}

template <Op op, Layout layout, typename A, typename V> inline V Combine(V a, V b, size_t vl) {
    // CN shares partials across different VLs. NC keeps one VL throughout
    // a column block and can use tail-agnostic operations.
    constexpr bool keep_tail = layout == Layout::CN;
    if constexpr (kAdditive<op>) {
        if constexpr (std::is_integral_v<A>) {
            return keep_tail ? __riscv_vadd_tu(a, a, b, vl) : __riscv_vadd(a, b, vl);
        } else {
            return keep_tail ? __riscv_vfadd_tu(a, a, b, vl) : __riscv_vfadd(a, b, vl);
        }
    } else if constexpr (!std::is_integral_v<A>) {
        if constexpr (op == Op::ReduceMin) {
            return keep_tail ? __riscv_vfmin_tu(a, a, b, vl) : __riscv_vfmin(a, b, vl);
        } else {
            return keep_tail ? __riscv_vfmax_tu(a, a, b, vl) : __riscv_vfmax(a, b, vl);
        }
    } else if constexpr (std::is_signed_v<A>) {
        if constexpr (op == Op::ReduceMin) {
            return keep_tail ? __riscv_vmin_tu(a, a, b, vl) : __riscv_vmin(a, b, vl);
        } else {
            return keep_tail ? __riscv_vmax_tu(a, a, b, vl) : __riscv_vmax(a, b, vl);
        }
    } else {
        if constexpr (op == Op::ReduceMin) {
            return keep_tail ? __riscv_vminu_tu(a, a, b, vl) : __riscv_vminu(a, b, vl);
        } else {
            return keep_tail ? __riscv_vmaxu_tu(a, a, b, vl) : __riscv_vmaxu(a, b, vl);
        }
    }
}

template <Op op, typename A, typename V> inline A Horizontal(V a, A first, size_t vl) {
    // Extrema use a data seed to preserve infinities and all-NaN windows.
    const auto seed = Vector<A>::Seed(kAdditive<op> ? A{ 0 } : first);
    if constexpr (kAdditive<op>) {
        if constexpr (std::is_integral_v<A>) {
            return __riscv_vmv_x(__riscv_vredsum(a, seed, vl));
        } else {
            return __riscv_vfmv_f(__riscv_vfredusum(a, seed, vl));
        }
    } else if constexpr (!std::is_integral_v<A>) {
        return __riscv_vfmv_f(op == Op::ReduceMin ? __riscv_vfredmin(a, seed, vl) : __riscv_vfredmax(a, seed, vl));
    } else if constexpr (std::is_signed_v<A>) {
        return __riscv_vmv_x(op == Op::ReduceMin ? __riscv_vredmin(a, seed, vl) : __riscv_vredmax(a, seed, vl));
    } else {
        return __riscv_vmv_x(op == Op::ReduceMin ? __riscv_vredminu(a, seed, vl) : __riscv_vredmaxu(a, seed, vl));
    }
}

template <Op op, typename A, typename T, typename V> inline void Store(T * p, V value, int64_t n, size_t vl) {
    if constexpr (op == Op::ReduceMean) {
        if constexpr (!std::is_integral_v<A>) {
            value = __riscv_vfmul(value, A{ 1 } / static_cast<A>(n), vl);
        } else if constexpr (std::is_signed_v<A>) {
            value = __riscv_vdiv(value, static_cast<A>(n), vl);
        } else {
            value = __riscv_vdivu(value, static_cast<A>(n), vl);
        }
    }
    if constexpr (std::is_same_v<T, A>) {
        Vector<T>::Store(p, value, vl);
    } else if constexpr (std::is_same_v<T, _spe_fp16_>) {
        __riscv_vse16(p, __riscv_vfncvt_f(value, vl), vl);
    } else if constexpr (sizeof(T) == 1) {
        __riscv_vse8(p, __riscv_vncvt_x(__riscv_vncvt_x(value, vl), vl), vl);
    } else if constexpr (sizeof(T) == 2) {
        __riscv_vse16(p, __riscv_vncvt_x(value, vl), vl);
    } else {
        __riscv_vse32(p, __riscv_vncvt_x(value, vl), vl);
    }
}

// Four pairs of LMUL=2 registers for narrow loads and four LMUL=4
// temporaries leave v24 and v28 for the NC accumulator groups.
#define SPE_FP_REDUCE_SCRATCH                                                                                    \
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", \
        "v17", "v18", "v19", "v20", "v21", "v22", "v23"

constexpr int64_t kNcBlockRows = 4;

template <int lmul, typename T>
inline void AddNcBlocks(const T *      even,
                        const T *      odd,
                        int64_t        step,
                        int64_t        blocks,
                        size_t         vl,
                        vfloat32m4_t & a,
                        vfloat32m4_t & b) {
    // Explicit widening allows vfadd to update each accumulator in place,
    // avoiding the register-group copies from compiler-generated vfwadd.
    // The first pair is preloaded. A full block consumes two pairs.
    // Only preload the next first pair when a full block remains.
    // The VL fits the selected LMUL. Restore m4 for the intrinsic tail.
    asm volatile(
        "vsetvli                zero, %[vl], e32, m%c[m], ta, ma  \n\t"
        ".if                    %c[half]                          \n\t"
        "vle16.v                v0, (%[even])                     \n\t"
        "vle16.v                v2, (%[odd])                      \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "1:                                                       \n\t"
        ".if                    %c[m] == 1                        \n\t"
        "vsetvli                zero, zero, e16, mf2, ta, ma      \n\t"
        ".elseif                %c[m] == 2                        \n\t"
        "vsetvli                zero, zero, e16, m1, ta, ma       \n\t"
        ".else                                                    \n\t"
        "vsetvli                zero, zero, e16, m2, ta, ma       \n\t"
        ".endif                                                   \n\t"
        "vfwcvt.f.f.v           v8, v0                            \n\t"
        "vfwcvt.f.f.v           v12, v2                           \n\t"
        "vle16.v                v4, (%[even])                     \n\t"
        "vle16.v                v6, (%[odd])                      \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "vfwcvt.f.f.v           v16, v4                           \n\t"
        "vfwcvt.f.f.v           v20, v6                           \n\t"
        "vsetvli                zero, zero, e32, m%c[m], ta, ma   \n\t"
        "vfadd.vv               %[a], %[a], v8                    \n\t"
        "vfadd.vv               %[b], %[b], v12                   \n\t"
        "addi                   %[blocks], %[blocks], -1          \n\t"
        "beqz                   %[blocks], 2f                     \n\t"
        "vle16.v                v0, (%[even])                     \n\t"
        "vle16.v                v2, (%[odd])                      \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "vfadd.vv               %[a], %[a], v16                   \n\t"
        "vfadd.vv               %[b], %[b], v20                   \n\t"
        "j                      1b                                \n\t"
        "2:                                                       \n\t"
        "vfadd.vv               %[a], %[a], v16                   \n\t"
        "vfadd.vv               %[b], %[b], v20                   \n\t"
        ".else                                                    \n\t"
        "vle32.v                v0, (%[even])                     \n\t"
        "vle32.v                v4, (%[odd])                      \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "1:                                                       \n\t"
        "vle32.v                v8, (%[even])                     \n\t"
        "vle32.v                v12, (%[odd])                     \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "vfadd.vv               %[a], %[a], v0                    \n\t"
        "vfadd.vv               %[b], %[b], v4                    \n\t"
        "addi                   %[blocks], %[blocks], -1          \n\t"
        "beqz                   %[blocks], 2f                     \n\t"
        "vle32.v                v0, (%[even])                     \n\t"
        "vle32.v                v4, (%[odd])                      \n\t"
        "add                    %[even], %[even], %[step]         \n\t"
        "add                    %[odd], %[odd], %[step]           \n\t"
        "vfadd.vv               %[a], %[a], v8                    \n\t"
        "vfadd.vv               %[b], %[b], v12                   \n\t"
        "j                      1b                                \n\t"
        "2:                                                       \n\t"
        "vfadd.vv               %[a], %[a], v8                    \n\t"
        "vfadd.vv               %[b], %[b], v12                   \n\t"
        ".endif                                                   \n\t"
        "vsetvli                zero, %[vl], e32, m4, ta, ma      \n\t"
        : [even] "+&r"(even), [odd] "+&r"(odd), [blocks] "+&r"(blocks), [a] "+&vr"(a), [b] "+&vr"(b)
        : [vl] "r"(vl), [step] "r"(step), [half] "i"(sizeof(T) == 2), [m] "i"(lmul)
        : SPE_FP_REDUCE_SCRATCH, "memory");
}

// Interleave two independent rows to cover load and horizontal-reduction
// latency. The last odd row uses the same sequence with the second row
// assembled out. Do not change the strip boundaries of either row.
template <Op op, typename T, bool pair> inline void ReduceCnRows(const T * x, const T * y, T * out, int64_t n) {
    // Tail-agnostic temporaries never feed inactive lanes. Only v16/v20
    // need tail-undisturbed updates. Horizontal reduction uses the initial
    // VL even when the last strip leaves fewer than that many lanes active.
    int64_t left = n;
    size_t  first, step;
    float   a, b;
    asm volatile(
        "vsetvli                %[first], %[left], e%c[bits], m%c[bytes], ta, ma  \n\t"
        ".if                    %c[bytes] == 2                                    \n\t"
        "vle16.v                v0, (%[x])                                        \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vle16.v                v4, (%[y])                                        \n\t"
        ".endif                                                                   \n\t"
        "vfwcvt.f.f.v           v16, v0                                           \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vfwcvt.f.f.v           v20, v4                                           \n\t"
        ".endif                                                                   \n\t"
        ".else                                                                    \n\t"
        "vle32.v                v16, (%[x])                                       \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vle32.v                v20, (%[y])                                       \n\t"
        ".endif                                                                   \n\t"
        ".endif                                                                   \n\t"
        "sub                    %[left], %[left], %[first]                        \n\t"
        "beqz                   %[left], 2f                                       \n\t"
        "mv                     %[step], %[first]                                 \n\t"
        "1:                                                                       \n\t"
        "slli                   %[step], %[step], %c[shift]                       \n\t"
        "add                    %[x], %[x], %[step]                               \n\t"
        ".if                    %c[pair]                                          \n\t"
        "add                    %[y], %[y], %[step]                               \n\t"
        ".endif                                                                   \n\t"
        ".if                    %c[bytes] == 2                                    \n\t"
        "vsetvli                %[step], %[left], e16, m2, ta, ma                 \n\t"
        "vle16.v                v0, (%[x])                                        \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vle16.v                v4, (%[y])                                        \n\t"
        ".endif                                                                   \n\t"
        "vfwcvt.f.f.v           v8, v0                                            \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vfwcvt.f.f.v           v12, v4                                           \n\t"
        ".endif                                                                   \n\t"
        "vsetvli                zero, zero, e32, m4, tu, ma                       \n\t"
        ".else                                                                    \n\t"
        "vsetvli                %[step], %[left], e32, m4, tu, ma                 \n\t"
        "vle32.v                v8, (%[x])                                        \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vle32.v                v12, (%[y])                                       \n\t"
        ".endif                                                                   \n\t"
        ".endif                                                                   \n\t"
        "vfadd.vv               v16, v16, v8                                      \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vfadd.vv               v20, v20, v12                                     \n\t"
        ".endif                                                                   \n\t"
        "sub                    %[left], %[left], %[step]                         \n\t"
        "bnez                   %[left], 1b                                       \n\t"
        "2:                                                                       \n\t"
        "vsetvli                zero, %[first], e32, m4, ta, ma                   \n\t"
        "vmv.s.x                v0, zero                                          \n\t"
        "vfredusum.vs           v1, v16, v0                                       \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vfredusum.vs           v2, v20, v0                                       \n\t"
        ".endif                                                                   \n\t"
        "vfmv.f.s               %[a], v1                                          \n\t"
        ".if                    %c[pair]                                          \n\t"
        "vfmv.f.s               %[b], v2                                          \n\t"
        ".endif                                                                   \n\t"
        : [x] "+&r"(x), [y] "+&r"(y), [left] "+&r"(left), [first] "=&r"(first), [step] "=&r"(step), [a] "=f"(a),
          [b] "=f"(b)
        : [pair] "i"(pair), [bits] "i"(8 * sizeof(T)), [bytes] "i"(sizeof(T)), [shift] "i"(sizeof(T) == 2 ? 1 : 2)
        : SPE_FP_REDUCE_SCRATCH, "memory");
    if constexpr (op == Op::ReduceMean) {
        a /= static_cast<float>(n);
        if constexpr (pair) {
            b /= static_cast<float>(n);
        }
    }
    out[0] = static_cast<T>(a);
    if constexpr (pair) {
        out[1] = static_cast<T>(b);
    }
}

#undef SPE_FP_REDUCE_SCRATCH

template <Op op, bool preload, typename T> inline void ReduceNc(Input<T> input, T * output, int64_t c, int64_t n) {
    using A                 = Accumulator<op, T>;
    constexpr Layout layout = Layout::NC;
    // Each lane owns one output column. Two independent chains span rows.
    for (int64_t ci = 0; ci < c;) {
        const size_t vl = Vector<A>::SetVl(c - ci);
        auto         a  = Load<A>(input.Row(0) + ci, vl);
        if (n >= 2) {
            auto    b  = Load<A>(input.Row(1) + ci, vl);
            int64_t ni = 2;
            if constexpr (preload) {
                const int64_t blocks = (n - 2) / kNcBlockRows;
                const auto *  even   = input.Row(2) + ci;
                const auto *  odd    = input.Row(3) + ci;
                const int64_t step   = 2 * input.pitch;
                // A short column strip only uses the low registers of each
                // FP32 accumulator. Choose the smallest group covering VL.
                const size_t  lanes  = __riscv_vlenb() / sizeof(float);
                if (vl <= lanes) {
                    AddNcBlocks<1>(even, odd, step, blocks, vl, a, b);
                } else if (vl <= 2 * lanes) {
                    AddNcBlocks<2>(even, odd, step, blocks, vl, a, b);
                } else {
                    AddNcBlocks<4>(even, odd, step, blocks, vl, a, b);
                }
                ni += kNcBlockRows * blocks;
            }
            for (; ni + 1 < n; ni += 2) {
                a = Combine<op, layout, A>(a, Load<A>(input.Row(ni) + ci, vl), vl);
                b = Combine<op, layout, A>(b, Load<A>(input.Row(ni + 1) + ci, vl), vl);
            }
            a = Combine<op, layout, A>(a, b, vl);
            if (ni < n) {
                a = Combine<op, layout, A>(a, Load<A>(input.Row(ni) + ci, vl), vl);
            }
        }
        Store<op, A>(output + ci, a, n, vl);
        ci += static_cast<int64_t>(vl);
    }
}

// Each lane owns one output column. Keep the scalar order within each
// column so a half-way result rounds consistently when narrowed to FP16.
template <typename T> inline vfloat32m4_t L2NcBlock(Input<T> input, int64_t ci, int64_t ni, int64_t end, size_t vl) {
    auto sum = __riscv_vfmv_v_f_f32m4(0, vl);
    for (; ni < end; ++ni) {
        const auto * p = input.Row(ni) + ci;
        if constexpr (std::is_same_v<T, _spe_fp16_>) {
            const auto x = __riscv_vle16_v_f16m2(p, vl);
            sum          = __riscv_vfwmacc(sum, x, x, vl);
        } else {
            const auto x = Vector<float>::Load(p, vl);
            sum          = __riscv_vfmacc(sum, x, x, vl);
        }
    }
    return sum;
}

template <Layout layout, typename T> void ReduceL2(Input<T> input, T * output, int64_t c, int64_t n) {
    if constexpr (layout == Layout::NC) {
        for (int64_t ci = 0; ci < c;) {
            const size_t vl  = Vector<float>::SetVl(c - ci);
            auto         sum = L2NcBlock(input, ci, 0, std::min(n, kL2Block), vl);
            if (n > kL2Block) {
                auto total = __riscv_vfwcvt_f(sum, vl);
                for (int64_t ni = kL2Block; ni < n;) {
                    const int64_t end  = ni + std::min(n - ni, kL2Block);
                    const auto    part = L2NcBlock(input, ci, ni, end, vl);
                    total              = __riscv_vfadd(total, __riscv_vfwcvt_f(part, vl), vl);
                    ni                 = end;
                }
                sum = __riscv_vfncvt_f(total, vl);
            }
            Store<Op::ReduceL2, float>(output + ci, __riscv_vfsqrt(sum, vl), n, vl);
            ci += static_cast<int64_t>(vl);
        }
    } else {
        for (int64_t ci = 0; ci < c; ++ci) {
            const T * row = input.Row(ci);
            double    sum = 0;
            for (int64_t ni = 0; ni < n;) {
                const int64_t end  = ni + std::min(n - ni, kL2Block);
                // Carry the FP32 scalar sum through consecutive strips, including the tail.
                auto          part = Vector<float>::Seed(0);
                while (ni < end) {
                    const auto vl = Vector<float>::SetVl(end - ni);
                    const auto x  = Load<float>(row + ni, vl);
                    part          = __riscv_vfredosum(__riscv_vfmul(x, x, vl), part, vl);
                    ni += static_cast<int64_t>(vl);
                }
                sum += __riscv_vfmv_f(part);
            }
            output[ci] = static_cast<T>(std::sqrt(static_cast<float>(sum)));
        }
    }
}

template <Op op, Layout layout, typename T> void Reduce(Input<T> input, T * output, int64_t c, int64_t n) {
    using A                     = Accumulator<op, T>;
    constexpr bool floating_sum = kAdditive<op> && std::is_same_v<A, float>;
    if constexpr (op == Op::ReduceMean && std::is_integral_v<T>) {
        // Each extra accumulator bit doubles the number of worst-case terms.
        constexpr int64_t max_count = int64_t{ 1 } << ((sizeof(A) - sizeof(T)) * CHAR_BIT);
        if (n > max_count) {
            return IntegerAverage<layout>(input, output, c, n);
        }
    }

    if constexpr (op == Op::ReduceL2) {
        ReduceL2<layout>(input, output, c, n);
    } else if constexpr (layout == Layout::NC) {
        if constexpr (floating_sum) {
            // Keep the short path free of pipeline setup. Two rows seed
            // the accumulators before the first four-row block.
            if (n >= 2 + kNcBlockRows) {
                return ReduceNc<op, true>(input, output, c, n);
            }
        }
        return ReduceNc<op, false>(input, output, c, n);
    } else if constexpr (floating_sum) {
        int64_t ci = 0;
        for (; ci + 1 < c; ci += 2) {
            ReduceCnRows<op, T, true>(input.Row(ci), input.Row(ci + 1), output + ci, n);
        }
        if (ci < c) {
            ReduceCnRows<op, T, false>(input.Row(ci), nullptr, output + ci, n);
        }
    } else {
        // The last strip can be short. Tail-undisturbed updates retain the
        // other partials for the single horizontal reduction at the initial VL.
        const size_t initial_vl = Vector<A>::SetVl(n);
        for (int64_t ci = 0; ci < c; ++ci) {
            const T * row = input.Row(ci);
            auto      a   = Load<A>(row, initial_vl);
            for (int64_t ni = static_cast<int64_t>(initial_vl); ni < n;) {
                const size_t vl = Vector<A>::SetVl(n - ni);
                a               = Combine<op, layout, A>(a, Load<A>(row + ni, vl), vl);
                ni += static_cast<int64_t>(vl);
            }
            A value = Horizontal<op, A>(a, static_cast<A>(row[0]), initial_vl);
            if constexpr (op == Op::ReduceMean) {
                value /= static_cast<A>(n);
            }
            output[ci] = static_cast<T>(value);
        }
    }
}

}  // namespace

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_nc(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<in_type, out_type>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    if (c == 1 && in_stride[0] == sizeof(in_type)) {
        return Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
    }
    Reduce<op, reduce_detail::Layout::NC>(input, output, c, n);
}

template <typename in_type, typename out_type, spekernel::spe_reduce_op op>
void spe_reduce_cn(MEMREF_ARGDEF_STRIDEN_CXX(in_type, in, 2),
                   MEMREF_ARGDEF_STRIDEN_CXX(out_type, out, 2),
                   int64_t c,
                   int64_t n) {
    static_assert(std::is_same_v<in_type, out_type>);
    assert(c > 0 && n > 0);
    assert(in_stride[1] == sizeof(in_type) && out_stride[0] == sizeof(out_type));
    const reduce_detail::Input<in_type> input{ static_cast<const uint8_t *>(in) + in_offset, in_stride[0] };
    auto *                              output = reinterpret_cast<out_type *>(static_cast<uint8_t *>(out) + out_offset);
    Reduce<op, reduce_detail::Layout::CN>(input, output, c, n);
}

}  // namespace mlir::speir::spekernel_ext::rvv

SPE_REDUCE_NUMERIC_TYPES(SPE_INSTANTIATE_REDUCE, rvv)
SPE_INSTANTIATE_REDUCE_OP(rvv, float, ReduceL2)
SPE_INSTANTIATE_REDUCE_OP(rvv, _spe_fp16_, ReduceL2)
