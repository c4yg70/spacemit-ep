// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
//
// pd_op.permute_expand_single_axis: NCHW int8 -> padded, channel-aligned NHWC
// int8. This is the transport that makes an int8 activation consumable by the
// IME2 fused im2col pack (pd_op.conv2d_expand_im2col_mmt4d), whose channel
// stride is fixed at the alignment and which has no spatial padding of its own.
//
// Descriptor contract (see operator_call.cc's registry: two inputs, one output):
//   inputs[0]  the feature,    i8 [N, C, H, W]  (NCHW)
//   inputs[1]  the fill value, i8, at least one element; element 0 is used
//   outputs[0] the result,     i8 [N, OH, OW, CA] (NHWC)
//
// Every padded position -- out-of-image spatial taps AND the channel lanes the
// alignment adds -- is filled with the activation zero point, so the padded
// activation is neutral once the weight pack zero-fills the matching reduction
// lanes. INT8 ONLY: the whole path exists for the int8 IME2 pack, and both
// kernels below are resolved at a one-byte element width.
//
// GEOMETRY IS DERIVED FROM THE SHAPES, and the compiler proves the derivation
// matches the op's own `paddings`: the convolution paddings this op applies are
// symmetric (the specialization only matches symmetric pads), so
//     pad_h = (OH - H) / 2   and   pad_left = pad_h,
// with the right side absorbing the one-to-two extra columns the EXPANDED
// kernel width reads (OW = W + pad_left + pad_right). The lowering asserts that
// identity before emitting the call, so a PIR shape that the runtime cannot
// derive is a compile-time error here rather than a silent mis-pad at runtime.
//
// SHAPE OF THE WORK (the reference SpinePermuteExpandImpl's structure, without
// its image-size special cases):
//
//   * contiguous output pixels share one spe_fill_n for the complete padded
//     row. With a larger physical pixel pitch, fill only each pixel's CA lanes
//     so caller-owned holes remain untouched;
//   * the interior of a data row is one [C, W] -> [W, C] transpose, emitted as
//     a single spe_permute, which is the vectorised/IME2 transpose the library
//     already ships;
//   * workers partition the OUTPUT ROWS (n, oh). One worker therefore both
//     fills and overwrites the same rows: the fill of a row precedes its own
//     interior overwrite in program order, so no grid barrier is needed and no
//     two workers touch the same byte.
//
// TWO ENTRY POINTS. `PermuteExpandSingleAxisPrepare` runs once per region compile
// on the host thread, before any storage exists, so its descriptors carry metadata
// only (base == nullptr): it derives the row geometry and resolves the two kernel
// functions into the site's context. `PermuteExpandSingleAxisForward` then runs
// once per worker and reads that context instead of re-deriving both. The context
// is raw allocator memory that is never constructed and never destroyed, so it
// holds POINTERS to the kernel definitions -- a std::function member would need a
// destructor the ABI never runs -- and nothing that depends on a storage address.
//
// The operator allocates nothing else -- not DDR, not the shared buffer -- so it
// cannot perturb the region's own scratch budget.
#include "contrib_ops/permute_expand_single_axis.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef __riscv_v_intrinsic
#include "riscv_vector.h"
#endif

#include "spe_kernel_cxx_helper.h"
#include "spert.hpp"
// Provides SPINE_CACHE_LINE and, through it, the SpineCoreInfo lookup that maps
// the Spert backend to the kernel registry's `march` word.
#include "core/cpu_utils.h"

namespace mlir::speir::speoperator {
using ::spacemit::core::SpineDType;
using ::spacemit::core::SpineMemref;

namespace {

namespace sk = mlir::speir::spekernel;

[[noreturn]] void Fail(const char * reason) {
    std::fprintf(stderr, "PermuteExpandSingleAxisForward: %s\n", reason);
    std::abort();
}

uint64_t March() {
    SpineArchInfoDef arch{};
    SpineCoreInfo::GetSpineCoreArchInfo(arch, static_cast<SpineCoreArchID>(spert::backend_info().core_arch_id));
    return arch.value;
}

// The kernel registry lookup is a process-wide constant (arch and element width
// never change here), so it happens once rather than once per operator call.
// Element width is one byte: this operator is int8 by contract.
const sk::spe_fill_n_function_def & FillKernel() {
    static const sk::spe_fill_n_function_def kernel = sk::get_spe_fill_n_function(March(), sizeof(int8_t));
    return kernel;
}

const sk::spe_permute_function_def & PermuteKernel() {
    static const sk::spe_permute_function_def kernel = sk::get_spe_permute_function(March(), sizeof(int8_t));
    return kernel;
}

// Bound the absolute byte span without constructing unvalidated pointers.
bool ValidDescriptor(const SpineMemref & value, bool output) {
    if (value.rank != 4 || value.reserved != 0 || value.base == nullptr || value.shape == nullptr ||
        value.strides == nullptr) {
        return false;
    }
    if (value.dtype != SpineDType::kInt8) {
        return false;
    }
    uint64_t   span  = 1;
    const auto limit = static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max());
    for (int64_t axis = 0; axis < 4; ++axis) {
        if (value.shape[axis] <= 0) {
            return false;
        }
        if (output && value.shape[axis] > 1 && value.strides[axis] == 0) {
            return false;
        }
        const auto stride = value.strides[axis] < 0 ? uint64_t{ 0 } - static_cast<uint64_t>(value.strides[axis]) :
                                                      static_cast<uint64_t>(value.strides[axis]);
        const auto count  = static_cast<uint64_t>(value.shape[axis] - 1);
        if (count > 0 && stride > (limit - span) / count) {
            return false;
        }
        span += count * stride;
    }
    return true;
}

// The Prepare-time descriptor contract. Geometry, rank, dtype and the innermost
// stride must match the live contract exactly, and base must be ABSENT: Prepare
// runs before the region's storage exists and its generated caller has no storage
// expression in scope, so a non-null base there means the caller and the operator
// disagree about which entry point they are in. Byte spans are checked in Forward
// only -- they bound real storage, which Prepare has none of.
bool ValidPrepareDescriptor(const SpineMemref & value) {
    if (value.base != nullptr || value.reserved != 0 || value.shape == nullptr || value.strides == nullptr) {
        return false;
    }
    if (value.rank != 4 || value.dtype != SpineDType::kInt8) {
        return false;
    }
    for (int64_t axis = 0; axis < 4; ++axis) {
        if (value.shape[axis] <= 0) {
            return false;
        }
    }
    return true;
}

// The Prepare-time counterpart of ValidFillDescriptor: same relaxed rank contract,
// but base must be absent for the same reason as ValidPrepareDescriptor.
bool ValidPrepareFillDescriptor(const SpineMemref & value) {
    if (value.base != nullptr || value.reserved != 0 || value.dtype != SpineDType::kInt8 || value.rank < 0) {
        return false;
    }
    if (value.rank > 0 && value.shape == nullptr) {
        return false;
    }
    int64_t elements = 1;
    for (int64_t axis = 0; axis < value.rank; ++axis) {
        if (value.shape[axis] <= 0) {
            return false;
        }
        elements *= value.shape[axis];
    }
    return elements >= 1;
}

// The fill value is a scalar or a short vector, not a feature: only its first
// element is read, so it needs no rank contract beyond "has at least one
// element". A rank-zero descriptor carries no shape at all.
bool ValidFillDescriptor(const SpineMemref & value) {
    if (value.reserved != 0 || value.base == nullptr || value.dtype != SpineDType::kInt8 || value.rank < 0) {
        return false;
    }
    if (value.rank > 0 && value.shape == nullptr) {
        return false;
    }
    int64_t elements = 1;
    for (int64_t axis = 0; axis < value.rank; ++axis) {
        if (value.shape[axis] <= 0) {
            return false;
        }
        elements *= value.shape[axis];
    }
    return elements >= 1;
}

struct Geometry {
    int64_t n{ 0 }, c{ 0 }, h{ 0 }, w{ 0 };  // input, NCHW
    int64_t oh{ 0 }, ow{ 0 }, ca{ 0 };       // output, NHWC
    int64_t pad_h{ 0 }, pad_left{ 0 };
};

// Returns nullptr on success, or a diagnostic. Prepare is the only caller: it
// reports a diagnostic as a non-zero status (the host reports it, the compile
// thread must not abort) and stores the result in the site's context. Forward
// consumes that geometry through MatchesPreparedGeometry instead of deriving it
// again, so the region's shapes are validated once per compile, not once per
// launch per worker.
const char * DeriveGeometry(const SpineMemref & in, const SpineMemref & out, Geometry * geometry) {
    Geometry g;
    g.n  = in.shape[0];
    g.c  = in.shape[1];
    g.h  = in.shape[2];
    g.w  = in.shape[3];
    g.oh = out.shape[1];
    g.ow = out.shape[2];
    g.ca = out.shape[3];
    if (out.shape[0] != g.n) {
        return "the batch extent must survive the move";
    }
    if (g.ca < g.c) {
        return "the channel alignment must not shrink the channel axis";
    }
    // The vertical padding is the only place the op's own `paddings` is
    // recoverable from shapes alone, and the specialization only admits
    // symmetric pads; the horizontal split keeps the same left inset and lets
    // the right side absorb the expanded kernel width's extra columns.
    const int64_t h_growth = g.oh - g.h;
    if (h_growth < 0 || h_growth % 2 != 0) {
        return "the vertical padding must be symmetric and non-negative";
    }
    g.pad_h    = h_growth / 2;
    g.pad_left = g.pad_h;
    if (g.ow - g.w - g.pad_left < 0) {
        return "the horizontal padding must not be negative";
    }
    // One [C, W] -> [W, C] transpose per input row is emitted through the
    // library kernel, whose inner strides are one element on both sides. A
    // non-dense innermost axis would silently transpose the wrong bytes, and
    // the compiler always materializes these two boundaries densely.
    if (in.strides[3] != 1 || out.strides[3] != 1) {
        return "the feature and result channel-last axis must be contiguous";
    }
    *geometry = g;
    return nullptr;
}

// Everything a site needs that depends only on descriptor METADATA and on
// process-wide constants. It is raw allocator memory: never constructed, never
// destroyed, so only trivially copyable members are legal -- which is why the two
// kernels are held as POINTERS to the process-wide std::function objects rather
// than by value -- and it must never hold a storage address (the buffers are
// rebound between launches; the region's shapes are not, which is what makes the
// cached geometry valid).
struct PermuteExpandContext {
    int64_t                              version;
    Geometry                             geometry;
    const sk::spe_fill_n_function_def *  fill_n;
    const sk::spe_permute_function_def * permute;
};

constexpr int64_t kPermuteExpandContextVersion = 1;

// A site that has not been prepared yet, or whose context was built by a version
// this Forward does not understand, must not run. Forward validates the marker
// before it reads anything else, so a stale or foreign context cannot be used.
bool UsableContext(const void * operator_ctx) {
    const auto * context = static_cast<const PermuteExpandContext *>(operator_ctx);
    return context != nullptr && context->version == kPermuteExpandContextVersion && context->fill_n != nullptr &&
           context->permute != nullptr;
}

#if defined(__riscv_v)
namespace rvv {

// The padded, channel-aligned NHWC pixel as a NATIVE 32-bit word: lanes [0, C)
// carry one channel each, lanes [C, 4) the fill. A four-byte pixel is what makes
// this form possible at all -- the four lanes are the four bytes of one word --
// and four IS the contract's alignment: the only producer of
// `channel_align` (spine_transpose_conv_expand) emits 4, and it is what the IME2
// fused im2col pack it feeds demands. Any other alignment keeps the generic path
// below, which the pixel-per-pixel form cannot express.
//
// One row of W pixels costs W/vl iterations of: C byte-row loads, a widening and
// a shift-or per channel, and ONE contiguous store. That is why this exists
// next to the generic path: the generic transpose writes the same bytes through
// spe_permute, whose one-byte inner transpose is a strided SEGMENT store -- one
// byte per pixel per channel, ~50 cycles per 16-byte store on the K3, and the
// single largest cost of this operator.
void ExpandRow(const uint8_t * const * planes, uint8_t * dst, int64_t width, int64_t channels, uint8_t fill) {
    // Keep data lanes zero for the OR writes; only absent channels carry fill.
    // A full four-channel pixel has no padding and must not shift by 32.
    const uint32_t padding_mask = channels == 4 ? 0 : ~uint32_t{ 0 } << (8 * channels);
    const uint32_t fill_word    = (static_cast<uint32_t>(fill) * 0x01010101U) & padding_mask;
    for (int64_t pixel = 0; pixel < width;) {
        const size_t lanes = __riscv_vsetvl_e32m4(static_cast<size_t>(width - pixel));
        vuint32m4_t  word  = __riscv_vmv_v_x_u32m4(fill_word, lanes);
        for (int64_t channel = 0; channel < channels; ++channel) {
            const vuint8m1_t  byte    = __riscv_vle8_v_u8m1(planes[channel] + pixel, lanes);
            const vuint32m4_t widened = __riscv_vzext_vf4_u32m4(byte, lanes);
            const vuint32m4_t shifted = __riscv_vsll_vx_u32m4(widened, static_cast<size_t>(8 * channel), lanes);
            word                      = __riscv_vor_vv_u32m4(word, shifted, lanes);
        }
        // The public INT8 descriptor permits byte-aligned destinations. K1
        // traps on an unaligned e32 store, so keep the packed C4 bytes but
        // store them through the byte-width vector view.
        __riscv_vse8_v_u8m4(dst + pixel * 4, __riscv_vreinterpret_v_u32m4_u8m4(word), lanes * 4);
        pixel += static_cast<int64_t>(lanes);
    }
}

// Whether a row can take the word form: a four-byte channel alignment and a
// pixel-contiguous result. `in.strides[3] == 1` is already a Prepare-time
// requirement, which is what lets a whole plane row be read as a byte vector.
bool WordFormAvailable(const Geometry & g, const SpineMemref & out) {
    return g.ca == 4 && out.strides[2] == 4;
}

}  // namespace rvv
#endif  // defined(__riscv_v)

// One worker's rows, each written EXACTLY ONCE. The padded row is three
// contiguous runs when pixels are compact. Pitched pixels use their actual
// byte mapping for the same logical padding and interior lanes.
void Run(const SpineMemref &          in,
         const SpineMemref &          out,
         int8_t                       fill,
         const Geometry &             g,
         const PermuteExpandContext & context,
         int64_t                      begin,
         int64_t                      end) {
    auto *       src     = static_cast<uint8_t *>(in.base);
    auto *       dst     = static_cast<uint8_t *>(out.base);
    const auto & fill_n  = *context.fill_n;
    const auto & permute = *context.permute;
#if defined(__riscv_v)
    const bool word_form = rvv::WordFormAvailable(g, out);
#endif

    const auto pad_columns = [&](uint8_t * row, int64_t columns) {
        if (columns <= 0) {
            return;
        }
        if (out.strides[2] == g.ca) {
            fill_n(row, columns * g.ca, &fill);
        } else {
            for (int64_t column = 0; column < columns; ++column) {
                fill_n(row + column * out.strides[2], g.ca, &fill);
            }
        }
    };

    for (int64_t row = begin; row < end; ++row) {
        const int64_t n       = row / g.oh;
        const int64_t oh      = row % g.oh;
        auto *        out_row = dst + n * out.strides[0] + oh * out.strides[1];
        const int64_t ih      = oh - g.pad_h;
        const bool    inside  = ih >= 0 && ih < g.h;
#if defined(__riscv_v)
        if (word_form && inside) {
            const uint8_t * planes[4] = {};
            for (int64_t channel = 0; channel < g.c; ++channel) {
                planes[channel] = src + n * in.strides[0] + ih * in.strides[2] + channel * in.strides[1];
            }
            pad_columns(out_row, g.pad_left);
            rvv::ExpandRow(planes, out_row + g.pad_left * g.ca, g.w, g.c, static_cast<uint8_t>(fill));
            pad_columns(out_row + (g.pad_left + g.w) * g.ca, g.ow - g.pad_left - g.w);
            continue;
        }
#endif
        // Fill logical pixel lanes only. A compact row retains one stream;
        // a pitched row leaves the holes between pixels untouched. The
        // transpose overwrites [0, C), retaining this fill in [C, CA).
        pad_columns(out_row, g.ow);

        if (!inside) {
            continue;
        }
        // One transpose per input row: the [C, W] channel-plane row becomes W
        // channel-last pixels. `in_stride[0]` walks the channel axis (its byte
        // stride in the NCHW feature); the result walks the pixel pitch.
        permute(src + n * in.strides[0] + ih * in.strides[2], 0, { in.strides[1], in.strides[3] },
                out_row + g.pad_left * out.strides[2], 0, { out.strides[2], out.strides[3] }, { g.c, g.w }, nullptr);
    }
}

// The cached geometry is only meaningful for the descriptors it was derived from;
// this is the check that keeps that a guarantee rather than an assumption.
bool MatchesPreparedGeometry(const SpineMemref & in, const SpineMemref & out, const Geometry & g) {
    return in.shape[0] == g.n && in.shape[1] == g.c && in.shape[2] == g.h && in.shape[3] == g.w &&
           out.shape[1] == g.oh && out.shape[2] == g.ow && out.shape[3] == g.ca && in.strides[3] == 1 &&
           out.strides[3] == 1;
}

void Worker(SpineMemref *                inputs,
            int64_t                      input_size,
            SpineMemref *                outputs,
            int64_t                      output_size,
            const PermuteExpandContext & context,
            int64_t                      worker_id,
            int64_t                      worker_count) {
    if (input_size != 2 || output_size != 1) {
        Fail("the operator takes the feature and the fill value and returns one tensor");
    }
    if (worker_count <= 0 || worker_id < 0 || worker_id >= worker_count) {
        Fail("invalid worker identity");
    }
    const auto & in  = inputs[0];
    const auto & out = outputs[0];
    if (!ValidDescriptor(in, false) || !ValidDescriptor(out, true)) {
        Fail("invalid feature or result descriptor");
    }
    if (!ValidFillDescriptor(inputs[1])) {
        Fail("invalid fill-value descriptor");
    }
    // The live views must agree with the geometry the site was prepared with. Both
    // generated chains are emitted from the SAME memref nodes, so a disagreement
    // means the two emissions diverged -- exactly the case that would otherwise
    // become a silent out-of-bounds write. The comparison is a handful of integer
    // compares, in place of re-deriving (and re-validating) the geometry per worker.
    if (!MatchesPreparedGeometry(in, out, context.geometry)) {
        Fail("the live descriptors do not match the prepared geometry");
    }
    const Geometry & g = context.geometry;

    int8_t fill = 0;
    std::memcpy(&fill, inputs[1].base, sizeof(fill));

    const int64_t total     = g.n * g.oh;
    const int64_t quotient  = total / worker_count;
    const int64_t remainder = total % worker_count;
    const int64_t begin     = worker_id * quotient + std::min(worker_id, remainder);
    const int64_t end       = begin + quotient + (worker_id < remainder ? 1 : 0);
    Run(in, out, fill, g, context, begin, end);
}

}  // namespace

// Prepare ABI: (rt_ctx, site, inputs, input_size, outputs, output_size). Runs once
// per region compile on the host thread, before any launch and before the region's
// outputs and intermediates have storage. Allocates this site's context on first
// use and re-fills it on every call, so a re-Prepare after a shape change
// refreshes the geometry. It never releases the context: the generated Init does,
// at the next generation boundary.
int32_t PermuteExpandSingleAxisPrepare(SpineCompilerRuntimeContext * rt_ctx,
                                       int64_t                       site,
                                       const SpineMemref *           inputs,
                                       int64_t                       input_size,
                                       const SpineMemref *           outputs,
                                       int64_t                       output_size,
                                       const char *                  attributes) {
    // The ABI hands every whole operator its serialized attributes; this one is
    // fully described by its two descriptors, so there is nothing here to parse.
    // A parameter this operator later grows belongs in this text, next to the
    // validation that reads it.
    (void) attributes;
    if (rt_ctx == nullptr || rt_ctx->contrib_operator_ctx == nullptr || rt_ctx->alloc_fn == nullptr ||
        rt_ctx->free_fn == nullptr || site < 0 || site >= rt_ctx->contrib_operator_ctx_count) {
        return -1;
    }
    if (inputs == nullptr || outputs == nullptr || input_size != 2 || output_size != 1) {
        return -1;
    }
    if (!ValidPrepareDescriptor(inputs[0]) || !ValidPrepareDescriptor(outputs[0]) ||
        !ValidPrepareFillDescriptor(inputs[1])) {
        std::fprintf(stderr, "PermuteExpandSingleAxisPrepare: invalid metadata-only descriptor\n");
        return -1;
    }
    auto ** slot = &rt_ctx->contrib_operator_ctx[site];
    if (*slot == nullptr) {
        void * cell = rt_ctx->alloc_fn(rt_ctx->executor_handle, sizeof(PermuteExpandContext), 0);
        if (cell == nullptr) {
            return -2;
        }
        *slot = cell;
    }
    Geometry derived{};
    if (const char * reason = DeriveGeometry(inputs[0], outputs[0], &derived)) {
        std::fprintf(stderr, "PermuteExpandSingleAxisPrepare: %s\n", reason);
        return -1;
    }
    if (!FillKernel() || !PermuteKernel()) {
        std::fprintf(stderr, "PermuteExpandSingleAxisPrepare: one-byte kernels are unavailable on this target\n");
        return -1;
    }
    auto * context    = static_cast<PermuteExpandContext *>(*slot);
    context->version  = kPermuteExpandContextVersion;
    context->geometry = derived;
    context->fill_n   = &FillKernel();
    context->permute  = &PermuteKernel();
    return 0;
}

// Six-argument whole-operator ABI: (ctx, operator_ctx, inputs, input_count,
// outputs, output_count). Each launch worker calls once; the operator owns its
// output-row partition, reads its prepared context and allocates nothing.
void PermuteExpandSingleAxisForward(spert::Context * ctx,
                                    void *           operator_ctx,
                                    SpineMemref *    inputs,
                                    int64_t          input_size,
                                    SpineMemref *    outputs,
                                    int64_t          output_size) {
    if (ctx == nullptr || ctx->grid_dim(1) != 1 || ctx->grid_dim(2) != 1 || !UsableContext(operator_ctx)) {
        Fail("a real Spert Context, a prepared site context and a one-dimensional worker grid are required");
    }
    Worker(inputs, input_size, outputs, output_size, *static_cast<const PermuteExpandContext *>(operator_ctx),
           ctx->program_id(0), ctx->grid_dim(0));
}

}  // namespace mlir::speir::speoperator
