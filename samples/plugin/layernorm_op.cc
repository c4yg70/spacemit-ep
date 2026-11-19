// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// IMPORTANT: LayerNorm is an EP built-in operator.
//
// This plugin is registered as a Track 2 dispatch overlay (same op_type as
// EP's built-in LayerNormalization). ReCompile is NOT called for DispatchOnly
// plugins — the EP built-in operator handles shape inference authoritatively.
//
// Only Compile / KernelDispatch are used. Computation is provided by a
// SpineCustomDispatch installed in KernelDispatch.

#include "layernorm_op.h"

#include <numeric>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__riscv_v)
#include <riscv_vector.h>
#endif

namespace demo_plugin {

// ---------------------------------------------------------------------------
// Helper: scalar LayerNorm (processes batch slice [batch_start, batch_end)).
// ---------------------------------------------------------------------------
static void layernorm_scalar(const float *                src,
                             float *                      dst,
                             float                        eps,
                             int64_t                      batch_start,
                             int64_t                      batch_end,
                            int64_t                       last) {

    for (int64_t b = batch_start; b < batch_end; ++b) {
        const float * row = src + b * last;
        float *       out = dst + b * last;

        // Compute mean.
        float sum = 0.0f;
        for (int64_t i = 0; i < last; ++i) {
            sum += row[i];
        }
        float mean = sum / static_cast<float>(last);

        // Compute variance.
        float var = 0.0f;
        for (int64_t i = 0; i < last; ++i) {
            float diff = row[i] - mean;
            var += diff * diff;
        }
        var = var / static_cast<float>(last);

        // Normalize: y = (x - mean) / sqrt(var + eps)  (gamma=1, beta=0 for demo).
        float inv_std = 1.0f / sqrtf(var + eps);
        for (int64_t i = 0; i < last; ++i) {
            out[i] = (row[i] - mean) * inv_std;
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: RVV-accelerated LayerNorm (processes batch slice).
// ---------------------------------------------------------------------------
#if defined(__riscv_v)
static void layernorm_rvv(const float *                src,
                          float *                      dst,
                          float                        eps,
                          int64_t                      batch_start,
                          int64_t                      batch_end,
                          int64_t                      last) {
    const float inv_N = 1.0f / static_cast<float>(last);

    size_t vl = __riscv_vsetvlmax_e32m8();

    for (int64_t b = batch_start; b < batch_end; ++b) {
        const float * row = src + b * last;
        float *       out = dst + b * last;

        // Pass 1: compute sum (for mean).
        float        sum      = 0.0f;
        vfloat32m1_t vsum_acc = __riscv_vfmv_s_f_f32m1(0.0f, vl);

        for (int64_t i = 0; i < last; i += vl) {
            size_t remaining = static_cast<size_t>(last - i);
            if (remaining < vl) {
                vl = __riscv_vsetvl_e32m8(remaining);
            } else {
                vl = __riscv_vsetvlmax_e32m8();
            }

            vfloat32m8_t vx = __riscv_vle32_v_f32m8(row + i, vl);
            vsum_acc        = __riscv_vfredusum_vs_f32m8_f32m1(vx, vsum_acc, vl);
        }
        sum        = __riscv_vfmv_f_s_f32m1_f32(vsum_acc);
        float mean = sum * inv_N;

        // Pass 2: compute variance.
        float        var_sum  = 0.0f;
        vfloat32m1_t vvar_acc = __riscv_vfmv_s_f_f32m1(0.0f, vl);

        vl = __riscv_vsetvlmax_e32m8();
        for (int64_t i = 0; i < last; i += vl) {
            size_t remaining = static_cast<size_t>(last - i);
            if (remaining < vl) {
                vl = __riscv_vsetvl_e32m8(remaining);
            } else {
                vl = __riscv_vsetvlmax_e32m8();
            }

            vfloat32m8_t vx    = __riscv_vle32_v_f32m8(row + i, vl);
            vfloat32m8_t vdiff = __riscv_vfsub_vf_f32m8(vx, mean, vl);
            vfloat32m8_t vsq   = __riscv_vfmul_vv_f32m8(vdiff, vdiff, vl);
            vvar_acc           = __riscv_vfredusum_vs_f32m8_f32m1(vsq, vvar_acc, vl);
        }
        var_sum       = __riscv_vfmv_f_s_f32m1_f32(vvar_acc);
        float var     = var_sum * inv_N;
        float inv_std = 1.0f / sqrtf(var + eps);

        // Pass 3: normalize.
        vl = __riscv_vsetvlmax_e32m8();
        for (int64_t i = 0; i < last; i += vl) {
            size_t remaining = static_cast<size_t>(last - i);
            if (remaining < vl) {
                vl = __riscv_vsetvl_e32m8(remaining);
            } else {
                vl = __riscv_vsetvlmax_e32m8();
            }

            vfloat32m8_t vx      = __riscv_vle32_v_f32m8(row + i, vl);
            vfloat32m8_t vdiff   = __riscv_vfsub_vf_f32m8(vx, mean, vl);
            vfloat32m8_t vresult = __riscv_vfmul_vf_f32m8(vdiff, inv_std, vl);
            __riscv_vse32_v_f32m8(out + i, vresult, vl);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// LayerNormDispatch: the LayerNorm computation, bridged from SpineCustomDispatch.
//
// Demonstrates the SpineCustomDispatch contract for a normalization op:
//   - Support()    — only FLOAT32 with a non-empty shape is handled here.
//   - ReDispatch()  — recompute the (batch, last) factorization on shape change.
//   - operator()    — normalize the thread's slice of the batch dimension.
// ---------------------------------------------------------------------------
class LayerNormDispatch : public ::spacemit::plugin::SpineCustomDispatch {
  public:
    LayerNormDispatch(LayerNormOp * op) {
        epsilon_ = op->epsilon();
        axis_   = op->axis();
    }

    // Support: LayerNorm normalizes over the last axis, so we require a ranked,
    // statically-shaped FLOAT32 tensor. Returning false leaves the node on the
    // EP built-in LayerNormalization dispatch. Mirrors EP-internal Support().
    bool Support(::spacemit::plugin::SpinePluginContext & ctx) override {
        dtype_ = ctx.GetInputTensor(0).DataType();
        return dtype_ == ::spacemit::core::dtype::kFloat32;
    }


    void Dispatch(::spacemit::plugin::SpinePluginContext & ctx) override {
        dtype_ = ctx.GetInputTensor(0).DataType();
        if (dtype_ != ::spacemit::core::dtype::kFloat32) {
            throw std::invalid_argument("unsupported data type for LayerNormDispatch");
        }
#if defined(__riscv_v)
        compute_func_ = layernorm_rvv;
#else
        compute_func_ = layernorm_scalar;
#endif
    }

    // ReDispatch: refresh the cached shape factorization (batch rows × last-axis
    // width) when the input shape changes. operator() relies on these values, so
    // they must be recomputed here rather than per inference. Mirrors the
    // EP-internal ReDispatch() convention (e.g. SpineGatherImpl::ReDispatch).
    void ReDispatch(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto   input_tensor = ctx.GetInputTensor(0);
        const auto   rank         = input_tensor.Rank();
        const auto * shape        = input_tensor.Shape();
        const auto   axis         = axis_ < 0 ? rank + axis_ : axis_;
        if (!shape || axis < 0 || axis >= rank) {
            batch_ = last_ = 0;
            return;
        }
        batch_ = std::accumulate(shape, shape + axis, int64_t{ 1 }, std::multiplies<int64_t>());
        last_  = std::accumulate(shape + axis, shape + rank, int64_t{ 1 }, std::multiplies<int64_t>());
    }

    void operator()(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto input_tensor  = ctx.GetInputTensor(0);
        auto       output_tensor = ctx.GetOutputTensor(0);

        auto dtype = input_tensor.DataType();
        if (batch_ <= 0 || last_ <= 0) {
            return;
        }

        // Thread-slice over batch dimension (EP-managed parallelism).
        ptrdiff_t tid         = ctx.GetThreadIndex();
        ptrdiff_t tnum        = ctx.GetThreadCount();
        int64_t   per_thread  = (batch_ + static_cast<int64_t>(tnum) - 1) / static_cast<int64_t>(tnum);
        int64_t   batch_start = static_cast<int64_t>(tid) * per_thread;
        int64_t   batch_end   = std::min(batch_start + per_thread, batch_);

        const float * src = static_cast<const float *>(input_tensor.Data());
        float *       dst = static_cast<float *>(output_tensor.Data());
        compute_func_(src, dst, epsilon_, batch_start, batch_end, last_);
    }

  private:
    float                        epsilon_;
    int64_t                      axis_;
    DLDataType                   dtype_;
    int64_t                     batch_ = 0;
    int64_t                     last_  = 0;

    std::function<void(const float *, float *, float, int64_t, int64_t, int64_t)> compute_func_;
};

// ---------------------------------------------------------------------------
// Compile
// ---------------------------------------------------------------------------
void LayerNormOp::Compile(::spacemit::plugin::SpinePluginContext & ctx) {
    const auto & node = ctx.GetNode();
    epsilon_          = node.GetAttributeFloat("epsilon", 1e-5f);
    axis_             = node.GetAttributeInt("axis", -1);
}

// ---------------------------------------------------------------------------
// KernelDispatch: install the custom compute dispatch.
//
// to the dispatch. Support() gates installation; ReDispatch() refreshes the
// cached factorization later if the shape changes.
// ---------------------------------------------------------------------------
void LayerNormOp::KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) {
    auto dispatch = std::make_unique<LayerNormDispatch>(this);
    if (dispatch->Support(ctx)) {
        ctx.SetCustomDispatch(dispatch.release());
    }
}

}  // namespace demo_plugin
