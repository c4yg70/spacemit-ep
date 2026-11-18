// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "qgelu_op.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__riscv_v)
#include <riscv_vector.h>
#endif

namespace demo_plugin {

// GELU tanh-approximation constants.
static constexpr float kSqrt2OverPi = 0.7978845608028654f;
static constexpr float kGeluCoeff   = 0.044715f;

// ---------------------------------------------------------------------------
// Helper: scalar GELU kernel.
// ---------------------------------------------------------------------------
static float gelu_scalar(float x) {
    float x3  = x * x * x;
    float arg = kSqrt2OverPi * (x + kGeluCoeff * x3);
    return 0.5f * x * (1.0f + tanhf(arg));
}

// ---------------------------------------------------------------------------
// Helper: quantize float32 to int8.
// ---------------------------------------------------------------------------
static int8_t quantize_f32_to_s8(float val, float scale, int zero_point) {
    float q = roundf(val / scale) + static_cast<float>(zero_point);
    if (q > 127.0f) {
        q = 127.0f;
    }
    if (q < -128.0f) {
        q = -128.0f;
    }
    return static_cast<int8_t>(q);
}

// ---------------------------------------------------------------------------
// Helper: dequantize int8 to float32.
// ---------------------------------------------------------------------------
static float dequantize_s8_to_f32(int8_t val, float scale, int zero_point) {
    return scale * (static_cast<float>(val) - static_cast<float>(zero_point));
}

// ---------------------------------------------------------------------------
// Helper: scalar dequant → GELU → quant.
// ---------------------------------------------------------------------------
static void qgelu_scalar(const int8_t * src,
                         int8_t *       dst,
                         size_t         start,
                         size_t         end,
                         float          in_scale,
                         int            in_zp,
                         float          out_scale,
                         int            out_zp) {
    for (size_t i = start; i < end; ++i) {
        float val_f32  = dequantize_s8_to_f32(src[i], in_scale, in_zp);
        float gelu_val = gelu_scalar(val_f32);
        dst[i]         = quantize_f32_to_s8(gelu_val, out_scale, out_zp);
    }
}

// ---------------------------------------------------------------------------
// Helper: RVV-accelerated dequant → GELU → quant.
// ---------------------------------------------------------------------------
#if defined(__riscv_v)
static void qgelu_rvv(const int8_t * src,
                      int8_t *       dst,
                      size_t         start,
                      size_t         end,
                      float          in_scale,
                      int            in_zp,
                      float          out_scale,
                      int            out_zp) {
    const size_t vlmax     = __riscv_vsetvlmax_e32m8();
    const float  in_s      = in_scale;
    const float  in_zpf    = static_cast<float>(in_zp);
    const float  inv_out_s = 1.0f / out_scale;
    const float  out_zpf   = static_cast<float>(out_zp);

    size_t vl = __riscv_vsetvlmax_e32m8();

    alignas(64) int8_t  src_s8[vlmax];
    alignas(64) int32_t widended[vlmax];
    alignas(64) float   f32_buf[vlmax];
    alignas(64) float   tanh_in[vlmax];
    alignas(64) float   tanh_out[vlmax];
    alignas(64) int8_t  dst_s8[vlmax];

    for (size_t i = start; i < end; i += vl) {
        size_t remaining = end - i;
        if (remaining < vl) {
            vl = __riscv_vsetvl_e32m8(remaining);
        }

        for (size_t j = 0; j < vl; ++j) {
            src_s8[j] = src[i + j];
        }

        for (size_t j = 0; j < vl; ++j) {
            widended[j] = static_cast<int32_t>(src_s8[j]);
        }

        for (size_t j = 0; j < vl; ++j) {
            f32_buf[j] = in_s * (static_cast<float>(widended[j]) - in_zpf);
        }

        vfloat32m8_t vx = __riscv_vle32_v_f32m8(f32_buf, vl);

        vfloat32m8_t vx2    = __riscv_vfmul_vv_f32m8(vx, vx, vl);
        vfloat32m8_t vx3    = __riscv_vfmul_vv_f32m8(vx2, vx, vl);
        vfloat32m8_t vinner = __riscv_vfmacc_vf_f32m8(vx, kGeluCoeff, vx3, vl);
        vfloat32m8_t varg   = __riscv_vfmul_vf_f32m8(vinner, kSqrt2OverPi, vl);

        __riscv_vse32_v_f32m8(tanh_in, varg, vl);

        for (size_t j = 0; j < vl; ++j) {
            tanh_out[j] = tanhf(tanh_in[j]);
        }

        vfloat32m8_t vtanh = __riscv_vle32_v_f32m8(tanh_out, vl);
        vfloat32m8_t vone  = __riscv_vfmv_v_f_f32m8(1.0f, vl);
        vfloat32m8_t vsum  = __riscv_vfadd_vv_f32m8(vone, vtanh, vl);
        vfloat32m8_t vres  = __riscv_vfmul_vv_f32m8(vx, vsum, vl);
        vres               = __riscv_vfmul_vf_f32m8(vres, 0.5f, vl);

        __riscv_vse32_v_f32m8(f32_buf, vres, vl);

        for (size_t j = 0; j < vl; ++j) {
            float f = f32_buf[j];
            float q = roundf(f * inv_out_s) + out_zpf;
            if (q > 127.0f) {
                q = 127.0f;
            }
            if (q < -128.0f) {
                q = -128.0f;
            }
            dst_s8[j] = static_cast<int8_t>(q);
        }

        for (size_t j = 0; j < vl; ++j) {
            dst[i + j] = dst_s8[j];
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// QuantizedGELUDispatch: the QuantizedGELU computation, bridged from SpineCustomDispatch.
//
// Demonstrates the SpineCustomDispatch contract for a quantized custom op:
//   - Support()    — only INT8 in/out is handled (this is a quantized kernel).
//   - ReDispatch()  — recompute the cached element count on shape changes.
//   - operator()    — dequant → GELU → quant over the thread's slice.
// ---------------------------------------------------------------------------
class QuantizedGELUDispatch : public ::spacemit::plugin::SpineCustomDispatch {
  public:
    QuantizedGELUDispatch(QuantizedGELUOp * op) :
        input_scale_(op->input_scale()),
        input_zero_point_(op->input_zero_point()),
        output_scale_(op->output_scale()),
        output_zero_point_(op->output_zero_point()) {}

    // Support: this is an INT8 quantized kernel, so it only claims INT8 tensors.
    // For a Track 1 custom op the EP has no built-in fallback, so returning false
    // here means the op runs through the default Predict() path instead. Mirrors
    // the EP-internal Support() convention of dtype gating (e.g. SpineSplitOptImpl).
    bool Support(::spacemit::plugin::SpinePluginContext & ctx) override {
        dtype_ = ctx.GetInputTensor(0).GetDataType();
        return dtype_ == ::spacemit::core::SpineDType::kInt8;
    }

    // ReDispatch: recompute the cached element count from the new shape. Called
    // by the EP on shape changes. Mirrors the EP-internal ReDispatch() convention
    // (e.g. SpineCastImpl::ReDispatch recomputing numel from the output shape).
    void ReDispatch(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto & input_tensor = ctx.GetInputTensor(0);
        total_elems_              = 1;
        for (auto d : input_tensor.GetShape()) {
            if (d <= 0) {
                total_elems_ = 0;
                break;
            }
            total_elems_ *= static_cast<size_t>(d);
        }
    }

    void operator()(::spacemit::plugin::SpinePluginContext & ctx) override {
        const auto & input_tensor  = ctx.GetInputTensor(0);
        auto &       output_tensor = ctx.GetOutputTensor(0);

        auto   dtype       = input_tensor.GetDataType();
        size_t total_elems = total_elems_;

        if (total_elems == 0) {
            return;
        }

        // EP-managed thread slicing.
        ptrdiff_t tid        = ctx.GetThreadIndex();
        ptrdiff_t tnum       = ctx.GetThreadCount();
        size_t    per_thread = (total_elems + static_cast<size_t>(tnum) - 1) / static_cast<size_t>(tnum);
        size_t    start      = static_cast<size_t>(tid) * per_thread;
        size_t    end        = std::min(start + per_thread, total_elems);

        if (dtype == ::spacemit::core::SpineDType::kInt8) {
            const int8_t * src = static_cast<const int8_t *>(input_tensor.GetData());
            int8_t *       dst = static_cast<int8_t *>(output_tensor.GetMutableData());

#if defined(__riscv_v)
            qgelu_rvv(src, dst, start, end, input_scale_, input_zero_point_, output_scale_, output_zero_point_);
#else
            qgelu_scalar(src, dst, start, end, input_scale_, input_zero_point_, output_scale_, output_zero_point_);
#endif
        } else {
            std::memcpy(output_tensor.GetMutableData(), input_tensor.GetData(), total_elems * sizeof(int8_t));
        }
    }

  private:
    float                        input_scale_;
    int                          input_zero_point_;
    float                        output_scale_;
    int                          output_zero_point_;
    ::spacemit::core::SpineDType dtype_;
    size_t                       total_elems_;
};

// ---------------------------------------------------------------------------
// Compile: read quantization parameters from node attributes.
// ---------------------------------------------------------------------------
void QuantizedGELUOp::Compile(::spacemit::plugin::SpinePluginContext & ctx) {
    const auto & node  = ctx.GetNode();
    input_scale_       = node.GetAttributeFloat("input_scale", 1.0f);
    input_zero_point_  = static_cast<int>(node.GetAttributeInt("input_zero_point", 0));
    output_scale_      = node.GetAttributeFloat("output_scale", 1.0f);
    output_zero_point_ = static_cast<int>(node.GetAttributeInt("output_zero_point", 0));
}

// ---------------------------------------------------------------------------
// ReCompile: set output shape same as input, output dtype = INT8.
// ---------------------------------------------------------------------------
void QuantizedGELUOp::ReCompile(::spacemit::plugin::SpinePluginContext & ctx) {
    const auto & input_tensor = ctx.GetInputTensor(0);
    auto         input_shape  = input_tensor.GetShape();

    ctx.SetOutputTensorInfo(0, ::spacemit::core::SpineDType::kInt8, input_shape);
}

// ---------------------------------------------------------------------------
// KernelDispatch: install the custom compute dispatch. Support() gates install.
// ---------------------------------------------------------------------------
void QuantizedGELUOp::KernelDispatch(::spacemit::plugin::SpinePluginContext & ctx) {
    auto dispatch = std::make_unique<QuantizedGELUDispatch>(this);
    if (dispatch->Support(ctx)) {
        ctx.SetCustomDispatch(dispatch.release());
    }
    // Not INT8 — unique_ptr frees it; the op falls back to Predict().
}

// ---------------------------------------------------------------------------
// CheckCapability: accepts INT8 input, 1 input / 1 output.
// ---------------------------------------------------------------------------
std::pair<bool, int64_t> QuantizedGELUOp::CheckCapability(
    const ::spacemit::plugin::SpinePluginNode &        node,
    const ::spacemit::plugin::SpinePluginGraphViewer & graph_viewer) const {
    (void) graph_viewer;
    if (node.GetOpType() == "QuantizedGELU" && node.GetDomain() == "spacemit.custom") {
        return { true, 100 };
    }
    return { false, 0 };
}

}  // namespace demo_plugin
