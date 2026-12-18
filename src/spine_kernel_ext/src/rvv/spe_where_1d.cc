// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "spe_kernel_cxx.h"
#include "spe_kernel_ext.h"

#include <cstring>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv {
namespace {

template <size_t ElementBytes> uint64_t ReadBits(const void * source) {
    using Bits = std::conditional_t<
        ElementBytes == 1, uint8_t,
        std::conditional_t<ElementBytes == 2, uint16_t, std::conditional_t<ElementBytes == 4, uint32_t, uint64_t>>>;
    Bits value;
    std::memcpy(&value, source, ElementBytes);
    return value;
}

template <size_t ElementBytes> void Fill(uint8_t * destination, const void * source, int64_t count) {
    const auto value = ReadBits<ElementBytes>(source);
    while (count > 0) {
        int64_t lanes;
        asm volatile(
            "vsetvli                %[lanes], %[count], e%c[bits], m8, ta, ma        \n\t"
            "vmv.v.x                v8, %[value]                                     \n\t"
            "vse%c[bits].v          v8, (%[destination])"
            : [lanes] "=&r"(lanes)
            : [count] "r"(count), [bits] "i"(ElementBytes * 8), [value] "r"(value), [destination] "r"(destination)
            : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
        destination += lanes * ElementBytes;
        count -= lanes;
    }
}

}  // namespace

template <size_t ElementBytes>
void spe_where_1d(const uint8_t * condition,
                  const void *    x,
                  const void *    y,
                  void *          output,
                  int64_t         count,
                  bool            condition_broadcast,
                  bool            x_broadcast,
                  bool            y_broadcast) {
    if (count <= 0) {
        return;
    }

    auto * destination = static_cast<uint8_t *>(output);
    if (condition_broadcast || count == 1) {
        const bool   select_x = *condition != 0;
        const auto * source   = select_x ? x : y;
        if (count == 1) {
            std::memmove(output, source, ElementBytes);
        } else if (select_x ? x_broadcast : y_broadcast) {
            Fill<ElementBytes>(destination, source, count);
        } else if (source != output) {
            spekernel::rvv::spe_memcpy(output, source, count * ElementBytes);
        }
        return;
    }

    auto *     x_element = static_cast<const uint8_t *>(x);
    auto *     y_element = static_cast<const uint8_t *>(y);
    const auto x_step    = x_broadcast ? 0 : ElementBytes;
    const auto y_step    = y_broadcast ? 0 : ElementBytes;
    const auto x_value   = x_broadcast ? ReadBits<ElementBytes>(x) : 0;
    const auto y_value   = y_broadcast ? ReadBits<ElementBytes>(y) : 0;
    while (count > 0) {
        int64_t lanes;
        // Matching VLMAX values keep the byte predicates and element lanes in
        // the same order. Mask-undisturbed loads retain the previously chosen
        // lanes, so each element is stored only once.
        asm volatile(
            "vsetvli                %[lanes], %[count], e8, m%c[mask_lmul], ta, ma   \n\t"
            "vle8.v                 v8, (%[condition])                               \n\t"
            "vmsne.vi               v0, v8, 0                                        \n\t"
            "vsetvli                zero, %[lanes], e%c[bits], m8, ta, mu            \n\t"
            "bnez                   %[x_step], .Lwhere_load_x%=                      \n\t"
            "vmv.v.x                v8, %[x_value]                                   \n\t"
            "j                      .Lwhere_choose_y%=                               \n\t"
            ".Lwhere_load_x%=:                                                       \n\t"
            "vle%c[bits].v          v8, (%[x]), v0.t                                 \n\t"
            ".Lwhere_choose_y%=:                                                     \n\t"
            "vmnot.m                v0, v0                                           \n\t"
            "bnez                   %[y_step], .Lwhere_load_y%=                      \n\t"
            "vmerge.vxm             v8, v8, %[y_value], v0                           \n\t"
            "j                      .Lwhere_store%=                                  \n\t"
            ".Lwhere_load_y%=:                                                       \n\t"
            "vle%c[bits].v          v8, (%[y]), v0.t                                 \n\t"
            ".Lwhere_store%=:                                                        \n\t"
            "vse%c[bits].v          v8, (%[destination])"
            : [lanes] "=&r"(lanes)
            : [count] "r"(count), [condition] "r"(condition), [mask_lmul] "i"(8 / ElementBytes),
              [bits] "i"(ElementBytes * 8), [x] "r"(x_element), [y] "r"(y_element), [x_step] "r"(x_step),
              [y_step] "r"(y_step), [x_value] "r"(x_value), [y_value] "r"(y_value), [destination] "r"(destination)
            : "v0", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory");
        condition += lanes;
        x_element += lanes * x_step;
        y_element += lanes * y_step;
        destination += lanes * ElementBytes;
        count -= lanes;
    }
}

#define INSTANTIATE_WHERE(BYTES) \
    template void spe_where_1d<BYTES>(const uint8_t *, const void *, const void *, void *, int64_t, bool, bool, bool)
INSTANTIATE_WHERE(1);
INSTANTIATE_WHERE(2);
INSTANTIATE_WHERE(4);
INSTANTIATE_WHERE(8);
#undef INSTANTIATE_WHERE

}  // namespace mlir::speir::spekernel_ext::rvv
