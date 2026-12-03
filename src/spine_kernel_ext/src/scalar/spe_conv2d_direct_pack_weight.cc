// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Pack a conv2d weight [oc, ic, kh, kw] into the direct-conv rhs layout
// [g, nc, kc, kh, kw, nb, kb] for pd_op.conv2d_direct_pack_weight.
//
// Direct conv (spe_direct_conv2d) keeps kh/kw as INDEPENDENT sliding
// dimensions instead of folding them into the reduction axis (as
// im2col+mmt4d does). Its reduction axis is k = ic, so the weight's kc block
// indexes the INPUT CHANNELS (kc = ceil(ic/kb)), and the [kh, kw] planes are
// retained between kc and the inner [nb, kb] tile. This is exactly the rhs
// layout the scalar/ime2 `spe_direct_conv2d` consumes (see
// thirdparty/spine-kernel/benchmarks/kernels/bench_direct_conv2d.cc for the
// authoritative stride derivation):
//
//   weight_stride[0] = kb*kc*kh*kw*nb   (nc)
//   weight_stride[1] = kh*kw*nb*kb       (kc)
//   weight_stride[2] = kw*nb*kb          (kh)
//   weight_stride[3] = nb*kb             (kw)
//
// oc = nc*nb + nb_i, ic = kc_i*kb + kb_i, inner tile order [nb, kb] (no
// perm_inner -- direct conv reads rhs as [nb, kb] only).
//
// A grouped conv is `group` INDEPENDENT problems sharing one weight tensor:
// group g owns output channels [g*ocg, (g+1)*ocg) and reads input channels
// [g*ic, (g+1)*ic) -- the ONNX filter is stored [oc, ic, kh, kw] with the
// per-group channel count in dim 1, which is the same memory as
// [g, ocg, ic, kh, kw]. So `ic` is the PER-GROUP input channel count (the
// weight's own dim 1) while `oc` is the FULL output channel count, and the
// packed tensor is blocked per group: its group stride is exactly one group's
// `nc*kc*kh*kw*nb*kb` block. nc and kc are per-group block counts, so a
// consumer selects a block as `g*nc + (oc % ocg)/nb`, never `oc/nb`.

#include <cstdint>

#include "spe_kernel_ext.h"

namespace mlir::speir::spekernel_ext {
namespace scalar {

template <typename T, size_t nb, size_t kb>
inline void spe_conv2d_direct_pack_weight(void *  weight,  // [oc, ic, kh, kw]
                                          void *  packed,  // [g, nc, kc, kh, kw, nb, kb]
                                          int64_t oc,      // FULL output channels (m-tail zero-pad guard)
                                          int64_t ic,      // per-group input channels (weight dim 1)
                                          int64_t kh,
                                          int64_t kw,
                                          int64_t group,     // number of groups
                                          int64_t nc_start,  // per-group N block index (within [0, nc))
                                          int64_t nc_count,
                                          void *  pad) {
    const T *     w           = static_cast<const T *>(weight);
    T *           p           = static_cast<T *>(packed);
    const int64_t kc          = (ic + kb - 1) / kb;
    const int64_t ocg         = oc / group;
    const int64_t nc          = (ocg + nb - 1) / nb;
    const T       pad_value   = pad == nullptr ? T{ 0 } : *static_cast<const T *>(pad);
    const int64_t group_numel = nc * kc * kh * kw * static_cast<int64_t>(nb) * static_cast<int64_t>(kb);
    for (int64_t g = 0; g < group; ++g) {
        const T * wg = w + g * ocg * ic * kh * kw;
        T *       pg = p + g * group_numel;
        for (int64_t nci = 0; nci < nc_count; ++nci) {
            const int64_t nc_block = nc_start + nci;
            for (int64_t nbi = 0; nbi < static_cast<int64_t>(nb); ++nbi) {
                const int64_t oc_i = nc_block * nb + nbi;
                for (int64_t kci = 0; kci < kc; ++kci) {
                    for (int64_t kbi = 0; kbi < static_cast<int64_t>(kb); ++kbi) {
                        const int64_t ic_i = kci * kb + kbi;
                        for (int64_t khi = 0; khi < kh; ++khi) {
                            for (int64_t kwi = 0; kwi < kw; ++kwi) {
                                T val = pad_value;
                                if (oc_i < ocg && ic_i < ic) {
                                    val = wg[((oc_i * ic + ic_i) * kh + khi) * kw + kwi];
                                }
                                pg[((((nci * kc + kci) * kh + khi) * kw + kwi) * nb + nbi) * kb + kbi] = val;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace scalar
}  // namespace mlir::speir::spekernel_ext

#define SPINE_INSTANTIATE_CONV2D_DIRECT_PACK_WEIGHT(T, NB, KB)                                  \
    template void mlir::speir::spekernel_ext::scalar::spe_conv2d_direct_pack_weight<T, NB, KB>( \
        void *, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *)

SPINE_INSTANTIATE_CONV2D_DIRECT_PACK_WEIGHT(_spe_fp16_, 32, 8);
SPINE_INSTANTIATE_CONV2D_DIRECT_PACK_WEIGHT(int8_t, 32, 16);
SPINE_INSTANTIATE_CONV2D_DIRECT_PACK_WEIGHT(int8_t, 16, 8);

#undef SPINE_INSTANTIATE_CONV2D_DIRECT_PACK_WEIGHT
