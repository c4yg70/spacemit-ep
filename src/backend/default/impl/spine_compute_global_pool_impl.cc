// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_physical_row_reduction.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_ext.h"
#include "spine_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

namespace {
using QuantReduce =
    decltype(&ext::scalar::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>);

template <typename T, bool average> sk::spe_reduce_max_nc_function_def SelectReduction(uint64_t arch, int dtype) {
    const auto ns = average ? artifacts::SelectSpeReduceAvgNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP) :
                              artifacts::SelectSpeReduceMaxNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE);
#ifdef __riscv_v
    if (ns.arch == artifacts::SpeKernelArch::kRvv) {
        if constexpr (average) {
            return ext::rvv::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
        } else {
            return ext::rvv::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>;
        }
    }
#endif
    if (ns.arch != artifacts::SpeKernelArch::kScalar) {
        SPINE_THROW_INVALID_ARGUMENT("global pool reduction artifact unavailable");
    }
    if constexpr (average) {
        return ext::scalar::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
    } else {
        return ext::scalar::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>;
    }
}

bool IsAverage(const OperatorItem & item) {
    if (item.OpType() == "pd_op.poolnd_global_avg") {
        return true;
    }
    if (item.OpType() == "pd_op.poolnd_global_max") {
        return false;
    }
    SPINE_THROW_INVALID_ARGUMENT("invalid global pool operation");
}

// A global pool reduces the spatial product using the existing NC reduction
// ABI for affine physical rows, with a bounded accumulator for row gaps.
class SpineGlobalPoolDispatch final : public ComputeDispatch {
  public:
    SpineGlobalPoolDispatch(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output,
                            const NativeKernelOptions &          options) :
        average_(IsAverage(item)),
        dtype_(output.dtype),
        nb_(item.GetIntAttribute("nb", 32)),
        op_type_(item.OpType()),
        options_(options),
        specs_(inputs) {
        const auto format           = item.GetStringAttribute("data_format", "NHWC");
        const bool supported_format = format == "NWC" || format == "NHWC" || format == "NDHWC" || format == "NCW" ||
                                      format == "NCHW" || format == "NCDHW";
        if (nb_ <= 0 ||
            (dtype_ != core::dtype::kFloat32 && dtype_ != core::dtype::kFloat16 && dtype_ != core::dtype::kInt8) ||
            item.GetBoolAttribute("adaptive") || item.GetIntAttribute("storage_order") ||
            item.GetStringAttribute("activation", "None") != "None" || !supported_format) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported global pool contract");
        }
        if (dtype_ == core::dtype::kInt8 && (average_ || inputs.size() > 1)) {
            if (inputs.size() != 5) {
                SPINE_THROW_INVALID_ARGUMENT("quantized global pool requires boundary scalars");
            }
            for (size_t i = 1; i < 5; ++i) {
                if (!item.IsConstantInput(i) || !item.GetInput(i).data || detail::Product(inputs[i].shape) != 1 ||
                    inputs[i].dtype != (i % 2 ? core::dtype::kFloat32 : core::dtype::kInt8)) {
                    SPINE_THROW_INVALID_ARGUMENT("global pool encodings must be immutable scalars");
                }
            }
            input_scale_  = *static_cast<const float *>(item.GetInput(1).data);
            input_zp_     = *static_cast<const int8_t *>(item.GetInput(2).data);
            output_scale_ = *static_cast<const float *>(item.GetInput(3).data);
            output_zp_    = *static_cast<const int8_t *>(item.GetInput(4).data);
            if (!std::isfinite(input_scale_) || input_scale_ <= 0 || !std::isfinite(output_scale_) ||
                output_scale_ <= 0 || (!average_ && (input_scale_ != output_scale_ || input_zp_ != output_zp_))) {
                SPINE_THROW_INVALID_ARGUMENT("invalid global pool quantization encoding");
            }
        }
        if (dtype_ == core::dtype::kFloat32) {
            const auto d = static_cast<int>(artifacts::SpeKernelDType::kFloat32);
            reduction_   = average_ ? SelectReduction<float, true>(options.arch, d) :
                                      SelectReduction<float, false>(options.arch, d);
        } else if (dtype_ == core::dtype::kFloat16) {
            const auto d = static_cast<int>(artifacts::SpeKernelDType::kFloat16);
            reduction_   = average_ ? SelectReduction<_spe_fp16_, true>(options.arch, d) :
                                      SelectReduction<_spe_fp16_, false>(options.arch, d);
        } else if (!average_) {
            reduction_ =
                SelectReduction<int8_t, false>(options.arch, static_cast<int>(artifacts::SpeKernelDType::kInt8));
        } else {
            const auto d = static_cast<int>(artifacts::SpeKernelDType::kInt8);
            const auto ns =
                artifacts::SelectSpeReduceAvgQuantizeNcNs(options.arch, d, d, EPILOGUE_TYPE_MINMAXCLIP_REQUANT);
#ifdef __riscv_v
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                quantized_ = ext::rvv::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>;
            } else
#endif
                if (ns.arch == artifacts::SpeKernelArch::kScalar) {
                quantized_ = ext::scalar::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>;
            } else {
                SPINE_THROW_INVALID_ARGUMENT("quantized global pool artifact unavailable");
            }
        }
        physical_.Initialize(dtype_, options.arch);
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override {
        if (dtype_ == core::dtype::kInt8) {
            return average_ ? "poolnd_global_avg_int8" : "poolnd_global_max_int8";
        }
        return average_ ? "poolnd_global_avg" : "poolnd_global_max";
    }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, options_.workers); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        if (item.OpType() != op_type_ || IsAverage(item) != average_ || item.GetIntAttribute("nb", 32) != nb_ ||
            options.arch != options_.arch || options.vector_bits != options_.vector_bits ||
            inputs.size() != specs_.size() || inputs.empty() || inputs[0].dtype != dtype_ || output.dtype != dtype_ ||
            inputs[0].shape.size() < 3 || inputs[0].shape.size() > 5 ||
            inputs[0].shape.size() != specs_[0].shape.size() || output.shape.size() != inputs[0].shape.size()) {
            SPINE_THROW_INVALID_ARGUMENT("global pool redispatch changes selected algorithm");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (inputs[i].dtype != specs_[i].dtype || inputs[i].shape != specs_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("global pool redispatch changes immutable encoding");
            }
        }
        input_layout_         = detail::Layout(inputs[0]);
        output_layout_        = detail::Layout(output);
        input_bytes_          = input_layout_.span;
        output_bytes_         = output_layout_.span;
        const auto & in       = inputs[0].shape;
        auto         expected = in;
        int64_t      spatial  = 1;
        for (size_t axis = 1; axis + 1 < in.size(); ++axis) {
            if (in[axis] <= 0) {
                SPINE_THROW_INVALID_ARGUMENT("global pool requires nonempty spatial dimensions");
            }
            spatial        = detail::Multiply(spatial, in[axis]);
            expected[axis] = 1;
        }
        if (in.back() <= 0 || output.shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("global pool output geometry mismatch");
        }
        batches_      = in[0];
        channels_     = in.back();
        spatial_      = spatial;
        bytes_        = core::DTypeBytes(dtype_);
        options_      = options;
        worker_bytes_ = batches_ && input_layout_.RowRun(0, spatial_) < spatial_ ?
                            detail::PhysicalRowReduction::WorkspaceBytes(nb_) :
                            0;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, options_.workers);
        if (!output_bytes_) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(outputs[0])) {
            SPINE_THROW_INVALID_ARGUMENT("missing global pool binding");
        }
        const auto a = reinterpret_cast<uintptr_t>(detail::BufferData(inputs[0])),
                   b = reinterpret_cast<uintptr_t>(detail::BufferData(outputs[0]));
        if (!bindings_validated_ && ((a <= b && b - a < input_bytes_) || (b < a && a - b < output_bytes_))) {
            SPINE_THROW_INVALID_ARGUMENT("global pool requires nonoverlapping input/output");
        }
        const auto blocks = detail::CeilDivide(channels_, nb_), tasks = detail::Multiply(batches_, blocks);
        const auto end = detail::PartitionStart(tasks, worker_id + 1, worker_num);
        for (auto task = detail::PartitionStart(tasks, worker_id, worker_num); task < end; ++task) {
            const auto batch = task / blocks, channel = task % blocks * nb_, count = std::min(nb_, channels_ - channel);
            auto *     input = static_cast<uint8_t *>(detail::BufferData(inputs[0])) +
                           input_layout_.Offset(batch * spatial_ * channels_ + channel);
            auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0])) +
                            output_layout_.Offset(batch * channels_ + channel);
            if (input_layout_.RowRun(batch * spatial_, (batch + 1) * spatial_) < spatial_) {
                physical_.Run(detail::BufferData(inputs[0]), input_layout_, batch, spatial_, channels_, channel, count,
                              average_, output, static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_,
                              input_scale_, input_zp_, output_scale_, output_zp_);
                continue;
            }
            // Reduction strides are bytes, unlike the window row-table ABI.
            if (quantized_) {
                quantized_(reinterpret_cast<int8_t *>(input), 0, { input_layout_.RowStride(), 1 },
                           reinterpret_cast<int8_t *>(output), 0, { 1, 1 }, spatial_, count, channel, input_scale_,
                           input_zp_, output_scale_, output_zp_, nullptr);
            } else {
                reduction_(input, 0, { input_layout_.RowStride(), bytes_ }, output, 0, { bytes_, bytes_ }, spatial_,
                           count, channel, nullptr);
            }
        }
    }

  private:
    TensorLayout                       input_layout_, output_layout_;
    detail::PhysicalRowReduction       physical_;
    int64_t                            worker_bytes_{ 0 };
    const bool                         average_;
    const DLDataType                   dtype_;
    const int64_t                      nb_;
    const std::string                  op_type_;
    NativeKernelOptions                options_;
    const std::vector<SpineTensorInfo> specs_;
    sk::spe_reduce_max_nc_function_def reduction_{};
    QuantReduce                        quantized_{};
    float                              input_scale_{}, output_scale_{};
    int32_t                            input_zp_{}, output_zp_{};
    size_t                             input_bytes_{}, output_bytes_{};
    int64_t                            batches_{}, spatial_{}, channels_{}, bytes_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateGlobalPoolDispatch(const OperatorItem &                 item,
                                                          const std::vector<SpineTensorInfo> & inputs,
                                                          const SpineTensorInfo &              output,
                                                          const NativeKernelOptions &          options) {
    return std::make_unique<SpineGlobalPoolDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
