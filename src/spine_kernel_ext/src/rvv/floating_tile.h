// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spe_kernel_data_types.h"
#include <cstdint>
#include <riscv_vector.h>
#include <type_traits>

namespace mlir::speir::spekernel_ext::rvv::detail {
// Matching lane counts permit FP16 widening and FP32 arithmetic at every VLEN.
template <typename T> inline vfloat32m2_t LoadFloat(const T * p, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        return __riscv_vle32_v_f32m2(p, vl);
    } else {
        return __riscv_vfwcvt_f_f_v_f32m2(__riscv_vle16_v_f16m1(p, vl), vl);
    }
}

template <typename T> inline void StoreFloat(T * p, vfloat32m2_t v, size_t vl) {
    if constexpr (std::is_same_v<T, float>) {
        __riscv_vse32_v_f32m2(p, v, vl);
    } else {
        __riscv_vse16_v_f16m1(p, __riscv_vfncvt_f_f_w_f16m1(v, vl), vl);
    }
}

// Layout transforms copy bits, including NaN payloads, without conversions.
template <typename T> inline void CopyStrided(const T * src, T * dst, int64_t count, int64_t stride) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m2(count);
        if constexpr (sizeof(T) == 4) {
            const auto v = stride == 1 ?
                               __riscv_vle32_v_u32m2(reinterpret_cast<const uint32_t *>(src), vl) :
                               __riscv_vlse32_v_u32m2(reinterpret_cast<const uint32_t *>(src), stride * sizeof(T), vl);
            __riscv_vse32_v_u32m2(reinterpret_cast<uint32_t *>(dst), v, vl);
        } else if constexpr (sizeof(T) == 2) {
            const auto v = stride == 1 ?
                               __riscv_vle16_v_u16m1(reinterpret_cast<const uint16_t *>(src), vl) :
                               __riscv_vlse16_v_u16m1(reinterpret_cast<const uint16_t *>(src), stride * sizeof(T), vl);
            __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(dst), v, vl);
        } else {
            static_assert(sizeof(T) == 1);
            const auto v = stride == 1 ? __riscv_vle8_v_u8mf2(reinterpret_cast<const uint8_t *>(src), vl) :
                                         __riscv_vlse8_v_u8mf2(reinterpret_cast<const uint8_t *>(src), stride, vl);
            __riscv_vse8_v_u8mf2(reinterpret_cast<uint8_t *>(dst), v, vl);
        }
        src += vl * stride;
        dst += vl;
        count -= vl;
    }
}

template <typename T> inline void Zero(T * dst, int64_t count) {
    while (count > 0) {
        const size_t vl = __riscv_vsetvl_e32m2(count);
        if constexpr (sizeof(T) == 4) {
            __riscv_vse32_v_u32m2(reinterpret_cast<uint32_t *>(dst), __riscv_vmv_v_x_u32m2(0, vl), vl);
        } else if constexpr (sizeof(T) == 2) {
            __riscv_vse16_v_u16m1(reinterpret_cast<uint16_t *>(dst), __riscv_vmv_v_x_u16m1(0, vl), vl);
        } else {
            static_assert(sizeof(T) == 1);
            __riscv_vse8_v_u8mf2(reinterpret_cast<uint8_t *>(dst), __riscv_vmv_v_x_u8mf2(0, vl), vl);
        }
        dst += vl;
        count -= vl;
    }
}
}  // namespace mlir::speir::spekernel_ext::rvv::detail
