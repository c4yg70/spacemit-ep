// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/impl/spine_pointwise_quant_utils.h"
#include "backend/default/impl/spine_pointwise_tcm.h"

namespace spacemit::operator_impl {
namespace {

class SpineBinaryInt8Dispatch final : public ComputeDispatch {
  public:
    SpineBinaryInt8Dispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) :
        compute_dtype_(detail::PointwiseComputeDtype(item)),
        quantize_dtype_(detail::QuantizeDivisionDtype(item)),
        compute_bytes_(core::DTypeBytes(compute_dtype_)),
        encoding_(detail::ReadPointwiseEncoding(item, inputs, output, true)),
        kernels_(SelectKernels(item, options.arch)),
        staging_(core::dtype::kInt8, options, kernels_.native != nullptr) {}

    std::string_view Name() const override { return "binary_int8"; }

    size_t WorkspaceBytes() const override { return scratch_.WorkspaceBytes(); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateBinaryGeometry(item, inputs, output);
        SPINE_EXPECT(inputs.size() >= 2, "Default binary requires two operands");
        Schedule(inputs[0], inputs[1], output, options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        void * output = detail::BufferData(outputs[0]);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        int64_t begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num),
                end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(inputs[1]) || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing INT8 binary binding");
        }
        void * storage = kernels_.native ? nullptr : scratch_.Storage(workspace, worker_id, context);
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[0]), lhs_layout_, output, output_layout_,
                                             core::dtype::kInt8);
        }
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(detail::BufferData(inputs[1]), rhs_layout_, output, output_layout_,
                                             core::dtype::kInt8);
        }
        while (begin < end) {
            const auto rectangle = schedule_.Slice(begin, end, kernels_.native ? INT64_MAX : scratch_.Capacity());
            if (kernels_.native) {
                staging_.ComputeBinary(kernels_.native, rectangle, detail::BufferData(inputs[0]),
                                       detail::BufferData(inputs[1]), output, context, encoding_.lhs_scale,
                                       encoding_.lhs_zero, encoding_.rhs_scale, encoding_.rhs_zero,
                                       encoding_.output_scale, encoding_.output_zero);
            } else {
                auto *        lhs       = scratch_.Buffer(storage, 0);
                auto *        rhs       = scratch_.Buffer(storage, 1);
                auto *        computed  = scratch_.Buffer(storage, 2);
                const int64_t lhs_bytes = rectangle.lhs_cols * compute_bytes_;
                const int64_t rhs_bytes = rectangle.rhs_cols * compute_bytes_;
                const int64_t out_bytes = rectangle.cols * compute_bytes_;
                kernels_.decode(detail::BufferData(inputs[0]), rectangle.lhs_offset, rectangle.lhs_pitch, lhs, 0,
                                lhs_bytes, rectangle.lhs_rows, rectangle.lhs_cols, encoding_.lhs_scale,
                                encoding_.lhs_zero);
                kernels_.decode(detail::BufferData(inputs[1]), rectangle.rhs_offset, rectangle.rhs_pitch, rhs, 0,
                                rhs_bytes, rectangle.rhs_rows, rectangle.rhs_cols, encoding_.rhs_scale,
                                encoding_.rhs_zero);
                kernels_.floating(lhs, 0, lhs_bytes, rhs, 0, rhs_bytes, computed, 0, out_bytes, rectangle.lhs_rows,
                                  rectangle.lhs_cols, rectangle.rhs_rows, rectangle.rhs_cols);
                kernels_.encode(computed, 0, out_bytes, output, rectangle.output_offset, rectangle.output_pitch,
                                rectangle.rows, rectangle.cols, encoding_.output_scale, encoding_.output_zero);
            }
            begin += rectangle.rows * rectangle.cols;
        }
    }

  private:
    void Schedule(const SpineTensorInfo &     lhs,
                  const SpineTensorInfo &     rhs,
                  const SpineTensorInfo &     output,
                  const NativeKernelOptions & options) {
        detail::ValidateOptions(options);
        TensorBytes(lhs);
        TensorBytes(rhs);
        TensorBytes(output);
        workers_       = options.workers;
        lhs_layout_    = detail::Layout(lhs);
        rhs_layout_    = detail::Layout(rhs);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(lhs, rhs, output);
        staging_.Schedule(options, lhs.shape == rhs.shape);
        if (!kernels_.native) {
            scratch_.Schedule(schedule_.Count(), options, 3, compute_bytes_);
        }
    }

    struct Kernels {
        detail::BinaryInt8_2DFunction native{};
        detail::Binary2DFunction      floating{};
        detail::Dequantize2DFunction  decode{};
        detail::Quantize2DFunction    encode{};
    };

    Kernels SelectKernels(const OperatorItem & item, uint64_t arch) const {
        std::string kind = item.OpType();
        if (kind == "pd_op.mod") {
            const auto fmod = item.GetIntAttribute("fmod", 0);
            SPINE_EXPECT(fmod == 1, "Default quantized Mod requires fmod=1");
            kind = "pd_op.mod_trunc";
        }
        const auto op = detail::BinaryOperation(kind);
        // Native integer arithmetic cannot elide the source FP16 DQ/op roundings.
        if (compute_dtype_ == core::dtype::kFloat32 && quantize_dtype_ == core::dtype::kUndefined &&
            detail::NativePointwiseEncodingSupported(item, encoding_)) {
            if (auto native = detail::SelectBinaryInt8_2D(arch, op)) {
                return { native };
            }
        }
        return { nullptr, detail::SelectBinary2D(arch, compute_dtype_, op),
                 detail::SelectDequantize2D(arch, core::dtype::kInt8, compute_dtype_),
                 detail::SelectQuantize2D(arch, compute_dtype_, core::dtype::kInt8, quantize_dtype_) };
    }

    const DLDataType                compute_dtype_, quantize_dtype_;
    const int64_t                   compute_bytes_;
    const detail::PointwiseEncoding encoding_;
    const Kernels                   kernels_;

    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    detail::PointwiseQdqScratch     scratch_;
    detail::BinaryBroadcastSchedule schedule_;
    detail::PointwiseTcmStaging     staging_;
    int64_t                         workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateInt8BinaryDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    return std::make_unique<SpineBinaryInt8Dispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
