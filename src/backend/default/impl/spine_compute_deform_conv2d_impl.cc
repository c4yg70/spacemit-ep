// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "contrib_ops/deform_conv2d.h"
#include "paddle/common/deform_conv_geometry.h"

namespace spacemit::operator_impl {
namespace {
namespace deform = mlir::speir::speoperator::deform_conv2d;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

class DeformConvDispatch final : public ComputeDispatch {
  public:
    DeformConvDispatch(const OperatorItem &                 item,
                       const std::vector<SpineTensorInfo> & inputs,
                       const SpineTensorInfo &              output,
                       const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConvConfig(item)) {
        SPINE_EXPECT(config_.groups == 1 && config_.kernel.size() == 2 &&
                         item.GetStringAttribute("data_format") == "NHWC" && inputs.size() == 4 && item.HasInput(1) &&
                         item.HasInput(2) && item.HasInput(3) && item.IsConstantInput(1) && item.IsConstantInput(3) &&
                         inputs[1].dtype == output.dtype && inputs[2].dtype == output.dtype &&
                         inputs[3].dtype == core::dtype::kFloat32,
                     "DeformConv requires NHWC input, packed weights, offsets and prepared FP32 bias");
        plan_.matrix = detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                                 config_.kb, config_.perm_inner, EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP);
        SPINE_EXPECT(plan_.matrix, "missing DeformConv matrix kernel");
    }

    std::string_view Name() const override { return "deform_conv2d_mmt4d"; }

    size_t WorkspaceBytes() const override { return Multiply(plan_.worker_bytes, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto &                       x     = inputs[0].shape;
        const auto &                       delta = inputs[2].shape;
        const auto &                       y     = output.shape;
        const ::common::DeformConvGeometry geometry{ config_.kernel, config_.strides, config_.paddings,
                                                     config_.dilations };
        SPINE_EXPECT(
            y.size() == 4 && geometry.Output(x, delta, y[3], true) == y && inputs[3].shape == core::SpineDims{ y[3] },
            "invalid DeformConv geometry");
        // A change in C can retain the same padded KC but move every tap.
        const core::SpineDims logical{ y[3], x[3], config_.kernel[0], config_.kernel[1] };
        SPINE_EXPECT(item.GetIntsAttribute("logical_weight_shape") == logical,
                     "DeformConv activation and logical weight disagree");
        const detail::PackedMatrixLayout packed(config_, inputs, output,
                                                detail::PackedMatrixLayout::Source::DeformConv);
        for (size_t i = 0; i < inputs.size(); ++i) {
            layouts_[i] = detail::Layout(inputs[i]);
        }
        SPINE_EXPECT(layouts_[1].Compact() && layouts_[3].Compact(), "DeformConv parameters must be compact");
        y_layout_ = detail::Layout(output);
        auto & p  = plan_;
        workers_  = options.workers;
        p.mb      = config_.mb;
        p.nb      = config_.nb;
        p.k       = packed.k;
        p.n       = packed.n;
        p.pack    = deform::SelectPack(options.arch, output.dtype, p.mb, config_.kb, packed.ic);
        SPINE_EXPECT(p.pack, "missing DeformConv sampling kernel");
        const auto & sx       = layouts_[0].strides;
        const auto & sd       = layouts_[2].strides;
        p.geometry            = { x[1],
                                  x[2],
                                  x[3],
                                  y[2],
                                  config_.kernel[0],
                                  config_.kernel[1],
                                  config_.strides[0],
                                  config_.strides[1],
                                  config_.dilations[0],
                                  config_.dilations[1],
                                  config_.paddings[0],
                                  config_.paddings[1],
                                  sx[1],
                                  sx[2],
                                  sd[1],
                                  sd[2] };
        p.image_pixels        = Multiply(y[1], y[2]);
        p.blocks_per_image    = CeilDivide(p.image_pixels, p.mb);
        p.tasks               = Multiply(y[0], p.blocks_per_image);
        p.x_batch             = sx[0];
        p.offset_batch        = sd[0];
        p.y_batch             = y_layout_.strides[0];
        p.y_row               = y_layout_.strides[1];
        p.y_pixel             = y_layout_.strides[2];
        p.flat_output         = p.y_row == Multiply(y[2], p.y_pixel);
        p.a_stride            = { packed.a_row, packed.a_block };
        p.b_stride            = { packed.b_row, packed.b_block };
        p.y_stride            = { Multiply(p.mb, p.y_pixel), p.y_pixel };
        p.a_bytes             = Align(packed.a_row);
        const auto bias_bytes = p.n % p.nb ? Align(Multiply(Multiply(CeilDivide(p.n, p.nb), p.nb), sizeof(float))) : 0;
        p.worker_bytes        = detail::Add(p.a_bytes, bias_bytes);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        SPINE_EXPECT(workspace, "missing DeformConv workspace");
        if (!bindings_validated_) {
            y_layout_.ValidateBase(outputs[0]->data);
            for (size_t i = 0; i < inputs.size(); ++i) {
                layouts_[i].ValidateBase(inputs[i]->data);
                SPINE_EXPECT(!LayoutsOverlap(inputs[i]->data, layouts_[i].span, outputs[0]->data, y_layout_.span),
                             "DeformConv output aliases input");
            }
        }
        deform::Forward(plan_, inputs[0]->data, inputs[1]->data, inputs[2]->data, static_cast<float *>(inputs[3]->data),
                        outputs[0]->data, worker_id, worker_num,
                        context ? context->shared_buffer() : spert::SharedBufferView{}, workspace);
    }

  private:
    const ConvKernelConfig      config_;
    std::array<TensorLayout, 4> layouts_;
    TensorLayout                y_layout_;
    deform::Plan                plan_{};
    int64_t                     workers_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateDeformConvDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    return std::make_unique<DeformConvDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
