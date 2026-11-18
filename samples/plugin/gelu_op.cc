// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "gelu_op.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__riscv_v)
#include <riscv_vector.h>
#endif

namespace demo_plugin {

static constexpr float kSqrt2OverPi = 0.7978845608028654f;
static constexpr float kGeluCoeff   = 0.044715f;

// ---------------------------------------------------------------------------
// GeluDispatch: GELU computation, bridged from SpineCustomDispatch.
//
// This dispatch demonstrates the full SpineCustomDispatch contract:
//   - Support()    — gate installation on tensor compatibility (dtype check).
//   - ReDispatch()  — recompute cached, shape-dependent state on shape changes.
//   - operator()    — execute one EP-assigned thread grain using the cache.
// ---------------------------------------------------------------------------
class GeluDispatch : public ::spacemit::plugin::SpineCustomDispatch {
  public:
    // The element count is captured at KernelDispatch time (shapes are already
    // bound there) and refreshed by ReDispatch() whenever the shape changes.
    GeluDispatch(GeluOp *op) {
        (void) op;
    }

    // Support: invoked by the EP before this dispatch is installed. Mirrors the
    // EP-internal Support() convention (e.g. SpinePadImpl::Support) of rejecting
    // tensor configurations the kernel cannot handle. Returning false here lets
    // the EP keep its built-in dispatch instead of this overlay — so the RVV
    // GELU path below only claims FLOAT32 tensors and declines everything else.
    bool Support(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto & input_tensor = ctx.GetInputTensor(0);
        dtype_                    = input_tensor.GetDataType();
        return dtype_ == ::spacemit::core::SpineDType::kFloat32;
    }

    // ReDispatch: invoked by the EP on shape changes (dynamic shapes). Recompute
    // any cached, shape-derived state here so operator() never has to. Mirrors
    // the EP-internal ReDispatch() convention (e.g. SpineCastImpl::ReDispatch,
    // which recomputes its element count from the new output shape).
    void ReDispatch(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto & input_tensor = ctx.GetInputTensor(0);
        dtype_                    = input_tensor.GetDataType();
        total_elems_              = ElementCount(input_tensor.GetShape());
    }

    void operator()(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto & input_tensor  = ctx.GetInputTensor(0);
        auto &       output_tensor = ctx.GetOutputTensor(0);

        auto   dtype       = input_tensor.GetDataType();
        // Use the cached element count populated by KernelDispatch/ReDispatch.
        size_t total_elems = total_elems_;
        if (total_elems == 0) {
            return;
        }

        ptrdiff_t tid        = ctx.GetThreadIndex();
        ptrdiff_t tnum       = ctx.GetThreadCount();
        size_t    per_thread = (total_elems + static_cast<size_t>(tnum) - 1) / static_cast<size_t>(tnum);
        size_t    start      = static_cast<size_t>(tid) * per_thread;
        size_t    end        = std::min(start + per_thread, total_elems);

        if (dtype == ::spacemit::core::SpineDType::kFloat32) {
            const float * src = static_cast<const float *>(input_tensor.GetData());
            float *       dst = static_cast<float *>(output_tensor.GetMutableData());
#if defined(__riscv_v)
            gelu_rvv(src, dst, start, end);
#else
            gelu_scalar(src, dst, start, end);
#endif
        } else {
            size_t byte_size = total_elems * ::spacemit::plugin::DataTypeByteSize(dtype);
            if (byte_size == 0) {
                byte_size = total_elems * 4;
            }
            std::memcpy(output_tensor.GetMutableData(), input_tensor.GetData(), byte_size);
        }
    }

  private:
    static size_t ElementCount(const std::vector<int64_t> & shape) {
        size_t total = 1;
        for (auto d : shape) {
            if (d <= 0) {
                return 0;
            }
            total *= static_cast<size_t>(d);
        }
        return total;
    }

    ::spacemit::core::SpineDType dtype_;
    size_t                       total_elems_;

    static void gelu_scalar(const float * src, float * dst, size_t start, size_t end) {
        for (size_t i = start; i < end; ++i) {
            float x = src[i], x3 = x * x * x;
            dst[i] = 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * (x + kGeluCoeff * x3)));
        }
    }

#if defined(__riscv_v)
    static void gelu_rvv(const float * src, float * dst, size_t start, size_t end) {
        const size_t vlmax = __riscv_vsetvlmax_e32m8();
        size_t       vl    = __riscv_vsetvlmax_e32m8();
        for (size_t i = start; i < end; i += vl) {
            size_t remaining = end - i;
            if (remaining < vl) {
                vl = __riscv_vsetvl_e32m8(remaining);
            }
            vfloat32m8_t      vx     = __riscv_vle32_v_f32m8(src + i, vl);
            vfloat32m8_t      vx2    = __riscv_vfmul_vv_f32m8(vx, vx, vl);
            vfloat32m8_t      vx3    = __riscv_vfmul_vv_f32m8(vx2, vx, vl);
            vfloat32m8_t      vinner = __riscv_vfmacc_vf_f32m8(vx, kGeluCoeff, vx3, vl);
            vfloat32m8_t      varg   = __riscv_vfmul_vf_f32m8(vinner, kSqrt2OverPi, vl);
            alignas(64) float tanh_in[vlmax], tanh_out[vlmax];
            __riscv_vse32_v_f32m8(tanh_in, varg, vl);
            for (size_t j = 0; j < vl; ++j) {
                tanh_out[j] = tanhf(tanh_in[j]);
            }
            vfloat32m8_t vtanh = __riscv_vle32_v_f32m8(tanh_out, vl);
            vfloat32m8_t vone  = __riscv_vfmv_v_f_f32m8(1.0f, vl);
            vfloat32m8_t vsum  = __riscv_vfadd_vv_f32m8(vone, vtanh, vl);
            vfloat32m8_t vres  = __riscv_vfmul_vv_f32m8(vx, vsum, vl);
            vres               = __riscv_vfmul_vf_f32m8(vres, 0.5f, vl);
            __riscv_vse32_v_f32m8(dst + i, vres, vl);
        }
    }
#endif
};

// ---------------------------------------------------------------------------
// KernelDispatch: install the custom compute dispatch.
//
// Shapes are already bound at this point, so we capture the dtype and element
// count up front and hand them to the dispatch. Support() then decides whether
// the overlay is installed; if it declines, the EP keeps its built-in dispatch.
// ---------------------------------------------------------------------------
void GeluOp::KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) {
    auto dispatch = std::make_unique<GeluDispatch>(this);
    if (dispatch->Support(ctx)) {
        ctx.SetCustomDispatch(dispatch.release());
    }
}

}  // namespace demo_plugin
