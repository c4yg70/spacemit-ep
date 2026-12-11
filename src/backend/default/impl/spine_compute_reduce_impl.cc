// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_pointwise_kernels.h"
#include "backend/default/operator_item.h"
#include "spe_kernel_artifacts.h"

namespace spacemit::operator_impl {
namespace {
namespace sk        = mlir::speir::spekernel;
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;
using Kernel        = sk::spe_reduce_sum_cn_function_def;
using QuantizedKernel =
    decltype(&ext::scalar::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>);

// Extension CN reduces non-trailing rows [C,N]->[1,N]; extension NC reduces
// trailing contiguous rows [N,C]->[N,1]. Select each exact artifact once.
template <typename T> Kernel SelectRows(uint64_t arch, const std::string & kind) {
    if constexpr (std::is_same_v<T, int8_t>) {
        SPINE_EXPECT(kind == "pd_op.max", "unencoded INT8 reduction must be Max");
        const auto ns = artifacts::SelectSpeReduceMaxCnExtNs(arch, int(artifacts::SpeKernelDType::kInt8),
                                                             int(artifacts::SpeKernelDType::kInt8), EPILOGUE_TYPE_NONE);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            return ext::rvv::spe_reduce_max_cn<int8_t, int8_t, EPILOGUE_TYPE_NONE>;
        }
#else
        UNUSED_PARAMETER(ns);
#endif
        return ext::scalar::spe_reduce_max_cn<int8_t, int8_t, EPILOGUE_TYPE_NONE>;
    } else {
        const auto dtype =
            int(std::is_same_v<T, float> ? artifacts::SpeKernelDType::kFloat32 : artifacts::SpeKernelDType::kFloat16);
        const auto ns = kind == "pd_op.sum" ?
                            artifacts::SelectSpeReduceSumCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP) :
                            (kind == "pd_op.mean" ?
                                 artifacts::SelectSpeReduceAvgCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP) :
                                 artifacts::SelectSpeReduceMaxCnExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            if (kind == "pd_op.sum") {
                return &ext::rvv::spe_reduce_sum_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
            }
            if (kind == "pd_op.mean") {
                return &ext::rvv::spe_reduce_avg_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
            }
            return &ext::rvv::spe_reduce_max_cn<T, T, EPILOGUE_TYPE_NONE>;
        }
#else
        UNUSED_PARAMETER(ns);
#endif
        if (kind == "pd_op.sum") {
            return &ext::scalar::spe_reduce_sum_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
        }
        if (kind == "pd_op.mean") {
            return &ext::scalar::spe_reduce_avg_cn<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
        }
        return &ext::scalar::spe_reduce_max_cn<T, T, EPILOGUE_TYPE_NONE>;
    }
}

template <typename T> Kernel SelectTrailing(uint64_t arch, const std::string & kind) {
    if constexpr (std::is_same_v<T, int8_t>) {
        SPINE_EXPECT(kind == "pd_op.max", "unencoded INT8 reduction must be Max");
        const auto ns = artifacts::SelectSpeReduceMaxNcExtNs(arch, int(artifacts::SpeKernelDType::kInt8),
                                                             int(artifacts::SpeKernelDType::kInt8), EPILOGUE_TYPE_NONE);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            return ext::rvv::spe_reduce_max_nc<int8_t, int8_t, EPILOGUE_TYPE_NONE>;
        }
#else
        UNUSED_PARAMETER(ns);
#endif
        return ext::scalar::spe_reduce_max_nc<int8_t, int8_t, EPILOGUE_TYPE_NONE>;
    } else {
        const auto dtype =
            int(std::is_same_v<T, float> ? artifacts::SpeKernelDType::kFloat32 : artifacts::SpeKernelDType::kFloat16);
        const auto ns = kind == "pd_op.sum" ?
                            artifacts::SelectSpeReduceSumNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP) :
                            (kind == "pd_op.mean" ?
                                 artifacts::SelectSpeReduceAvgNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_MINMAXCLIP) :
                                 artifacts::SelectSpeReduceMaxNcExtNs(arch, dtype, dtype, EPILOGUE_TYPE_NONE));
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            if (kind == "pd_op.sum") {
                return &ext::rvv::spe_reduce_sum_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
            }
            if (kind == "pd_op.mean") {
                return &ext::rvv::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
            }
            return &ext::rvv::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>;
        }
#else
        UNUSED_PARAMETER(ns);
#endif
        if (kind == "pd_op.sum") {
            return &ext::scalar::spe_reduce_sum_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
        }
        if (kind == "pd_op.mean") {
            return &ext::scalar::spe_reduce_avg_nc<T, T, EPILOGUE_TYPE_MINMAXCLIP>;
        }
        return &ext::scalar::spe_reduce_max_nc<T, T, EPILOGUE_TYPE_NONE>;
    }
}

class ReductionDispatch final : public ComputeDispatch {
  public:
    ReductionDispatch(const OperatorItem &                 item,
                      const std::vector<SpineTensorInfo> & inputs,
                      const SpineTensorInfo &              output,
                      const NativeKernelOptions &          options) :
        kind_(item.OpType()),
        dtype_(output.dtype),
        arch_(options.arch),
        axes_(item.GetIntsAttribute("axis")),
        keep_(item.GetBoolAttribute("keepdim", false)) {
        SPINE_EXPECT(kind_ == "pd_op.mean" || kind_ == "pd_op.max" || kind_ == "pd_op.sum", "unknown reduction kind");
        SPINE_EXPECT(dtype_ == core::dtype::kFloat32 || dtype_ == core::dtype::kFloat16 || dtype_ == core::dtype::kInt8,
                     "unsupported reduction dtype");
        if (dtype_ == core::dtype::kInt8) {
            if (kind_ == "pd_op.max") {
                direct_    = SelectRows<int8_t>(arch_, kind_);
                direct_nc_ = gathered_ = SelectTrailing<int8_t>(arch_, kind_);
            } else {
                ValidateDataSlots(item, 5);
                for (size_t slot = 1; slot < 5; ++slot) {
                    SPINE_EXPECT(item.IsConstantInput(slot) && item.GetInput(slot).data &&
                                     inputs[slot].dtype == (slot % 2 ? core::dtype::kFloat32 : core::dtype::kInt8) &&
                                     (inputs[slot].shape.empty() || inputs[slot].shape == core::SpineDims{ 1 }),
                                 "INT8 reduction requires immutable scalar encodings");
                }
                input_scale_  = *static_cast<const float *>(item.GetInput(1).data);
                output_scale_ = *static_cast<const float *>(item.GetInput(3).data);
                input_zero_   = *static_cast<const int8_t *>(item.GetInput(2).data);
                output_zero_  = *static_cast<const int8_t *>(item.GetInput(4).data);
                SPINE_EXPECT(std::isfinite(input_scale_) && input_scale_ > 0 && std::isfinite(output_scale_) &&
                                 output_scale_ > 0,
                             "INT8 reduction requires positive finite scales");
                const auto d = int(artifacts::SpeKernelDType::kInt8);
                const auto ns =
                    kind_ == "pd_op.mean" ?
                        artifacts::SelectSpeReduceAvgQuantizeNcNs(arch_, d, d, EPILOGUE_TYPE_MINMAXCLIP_REQUANT) :
                        artifacts::SelectSpeReduceSumQuantizeNcNs(arch_, d, d, EPILOGUE_TYPE_MINMAXCLIP_REQUANT);
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
                if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                    quantized_ =
                        kind_ == "pd_op.mean" ?
                            ext::rvv::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT> :
                            ext::rvv::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>;
                } else
#else
                UNUSED_PARAMETER(ns);
#endif
                {
                    quantized_ =
                        kind_ == "pd_op.mean" ?
                            ext::scalar::spe_reduce_avg_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT> :
                            ext::scalar::spe_reduce_sum_quantize_nc<int8_t, int8_t, EPILOGUE_TYPE_MINMAXCLIP_REQUANT>;
                }
            }
        } else {
            direct_    = dtype_ == core::dtype::kFloat32 ? SelectRows<float>(arch_, kind_) :
                                                           SelectRows<_spe_fp16_>(arch_, kind_);
            direct_nc_ = dtype_ == core::dtype::kFloat32 ? SelectTrailing<float>(arch_, kind_) :
                                                           SelectTrailing<_spe_fp16_>(arch_, kind_);
            gathered_  = SelectTrailing<float>(arch_, kind_);
        }
        copy_ = sk::get_spe_memcpy_function(arch_);
        if (dtype_ == core::dtype::kFloat16) {
            decode_ = detail::SelectCast2D(arch_, dtype_, core::dtype::kFloat32);
            encode_ = detail::SelectCast2D(arch_, core::dtype::kFloat32, dtype_);
        }
        neutral_.parameters.MinMaxClip.f_min_value = -std::numeric_limits<float>::infinity();
        neutral_.parameters.MinMaxClip.f_max_value = std::numeric_limits<float>::infinity();
        SPINE_EXPECT(((direct_ && direct_nc_ && gathered_) || quantized_) && copy_, "reduction kernels unavailable");
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return dtype_ == core::dtype::kInt8 ? "reduce_int8" : "reduce"; }

    size_t WorkspaceBytes() const override { return detail::Multiply(worker_bytes_, workers_); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, quantized_ ? 5 : 1);
        SPINE_EXPECT(output.dtype == dtype_ && inputs[0].dtype == dtype_ && options.arch == arch_ &&
                         item.GetIntsAttribute("axis") == axes_ && item.GetBoolAttribute("keepdim", false) == keep_,
                     "reduction redispatch changed its immutable contract");
        input_  = detail::Layout(inputs[0]);
        output_ = detail::Layout(output);
        logical_strides_.resize(input_.shape.size());
        int64_t logical_pitch = 1;
        for (size_t axis = input_.shape.size(); axis-- > 0;) {
            logical_strides_[axis] = logical_pitch;
            logical_pitch          = detail::Multiply(logical_pitch, input_.shape[axis]);
        }
        reduced_.clear();
        retained_.clear();
        auto normalized = axes_;
        if (normalized.empty()) {
            normalized.resize(input_.shape.size());
            std::iota(normalized.begin(), normalized.end(), 0);
        }
        for (auto & axis : normalized) {
            if (axis < 0) {
                axis += int64_t(input_.shape.size());
            }
            SPINE_EXPECT(axis >= 0 && axis < int64_t(input_.shape.size()), "reduction axis outside rank");
        }
        std::sort(normalized.begin(), normalized.end());
        SPINE_EXPECT(std::adjacent_find(normalized.begin(), normalized.end()) == normalized.end(),
                     "duplicate reduction axis");
        core::SpineDims expected;
        reduction_count_ = 1;
        for (size_t axis = 0; axis < input_.shape.size(); ++axis) {
            if (std::binary_search(normalized.begin(), normalized.end(), int64_t(axis))) {
                SPINE_EXPECT(input_.shape[axis] > 0, "empty reduction domain");
                reduced_.push_back(axis);
                reduction_count_ = detail::Multiply(reduction_count_, input_.shape[axis]);
                if (keep_) {
                    expected.push_back(1);
                }
            } else {
                retained_.push_back(axis);
                expected.push_back(input_.shape[axis]);
            }
        }
        SPINE_EXPECT(dtype_ != core::dtype::kInt8 || reduction_count_ <= INT64_MAX / 255,
                     "INT8 reduction sum overflows int64");
        SPINE_EXPECT(output.shape == expected, "reduction output shape mismatch");
        workers_   = options.workers;
        affine_    = !reduced_.empty();
        inner_     = 1;
        row_pitch_ = input_.element_bytes;
        if (affine_) {
            row_pitch_   = input_.strides[reduced_.back()];
            int64_t rows = 1;
            for (size_t i = reduced_.size(); i-- > 0;) {
                const auto axis = reduced_[i];
                affine_ &= (i + 1 == reduced_.size() || reduced_[i + 1] == axis + 1) &&
                           input_.strides[axis] == detail::Multiply(rows, row_pitch_);
                rows = detail::Multiply(rows, input_.shape[axis]);
            }
            for (size_t axis = reduced_.back() + 1; axis < input_.shape.size(); ++axis) {
                inner_ = detail::Multiply(inner_, input_.shape[axis]);
            }
        }
        trailing_ = affine_ && !quantized_ && inner_ == 1 && row_pitch_ == input_.element_bytes;
        worker_bytes_ =
            affine_ || !output_.count ?
                0 :
                detail::Align(detail::Multiply(reduction_count_, dtype_ == core::dtype::kInt8 ? 1 : sizeof(float)));
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto * input  = detail::BufferData(inputs[0]);
        auto * output = detail::BufferData(outputs[0]);
        if (!bindings_validated_) {
            input_.ValidateBase(input);
            output_.ValidateBase(output);
            SPINE_EXPECT(!LayoutsOverlap(input, input_.span, output, output_.span),
                         "reduction requires distinct output storage");
        }
        const auto begin = detail::PartitionStart(output_.count, worker_id, worker_num);
        const auto end   = detail::PartitionStart(output_.count, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (trailing_) {
            const int64_t row_bytes = detail::Multiply(reduction_count_, input_.element_bytes);
            for (auto position = begin; position < end;) {
                const auto logical  = InputIndex(position);
                const auto base     = input_.Offset(logical);
                const auto out_run  = output_.Run(position, end);
                const auto in_elems = input_.Run(logical, logical + detail::Multiply(out_run, reduction_count_));
                const auto rows     = std::max<int64_t>(1, std::min(out_run, in_elems / reduction_count_));
                direct_nc_(input, base, { row_bytes, input_.element_bytes }, output, output_.Offset(position),
                           { output_.element_bytes, output_.element_bytes }, reduction_count_, rows, 0,
                           const_cast<sk::spe_epilogue_params_t<float> *>(&neutral_));
                position += rows;
            }
            return;
        }
        if (affine_) {
            for (auto position = begin; position < end;) {
                const auto logical   = InputIndex(position);
                const auto base      = input_.Offset(logical);
                const auto remaining = std::min(end - position, inner_ - position % inner_);
                const auto channels  = std::min({ remaining, output_.Run(position, position + remaining),
                                                  input_.Run(logical, logical + remaining) });
                if (quantized_) {
                    quantized_(input, base, { row_pitch_, 1 }, output, output_.Offset(position), { 1, 1 },
                               reduction_count_, channels, 0, input_scale_, input_zero_, output_scale_, output_zero_,
                               nullptr);
                } else {
                    direct_(input, base, { row_pitch_, input_.element_bytes }, output, output_.Offset(position),
                            { output_.element_bytes, output_.element_bytes }, reduction_count_, channels, 0,
                            const_cast<sk::spe_epilogue_params_t<float> *>(&neutral_));
                }
                position += channels;
            }
            return;
        }
        SPINE_EXPECT(workspace, "reduction requires external gather workspace");
        auto * scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        for (auto position = begin; position < end; ++position) {
            const auto base = input_.Offset(InputIndex(position));
            for (int64_t index = 0; index < reduction_count_; ++index) {
                auto coordinate = index, offset = base;
                for (size_t i = reduced_.size(); i-- > 0;) {
                    const auto axis = reduced_[i];
                    offset += (coordinate % input_.shape[axis]) * input_.strides[axis];
                    coordinate /= input_.shape[axis];
                }
                if (dtype_ == core::dtype::kInt8) {
                    copy_(scratch + index, static_cast<const uint8_t *>(input) + offset, 1);
                } else if (decode_) {
                    decode_(input, offset, input_.element_bytes, scratch, index * sizeof(float), sizeof(float), 1, 1);
                } else {
                    copy_(scratch + index * sizeof(float), static_cast<const uint8_t *>(input) + offset, sizeof(float));
                }
            }
            if (dtype_ == core::dtype::kInt8) {
                if (quantized_) {
                    quantized_(scratch, 0, { 1, 1 }, output, output_.Offset(position), { 1, 1 }, reduction_count_, 1, 0,
                               input_scale_, input_zero_, output_scale_, output_zero_, nullptr);
                } else {
                    gathered_(scratch, 0, { reduction_count_, 1 }, output, output_.Offset(position), { 1, 1 },
                              reduction_count_, 1, 0, nullptr);
                }
                continue;
            }
            float value;
            gathered_(scratch, 0,
                      { detail::Multiply(reduction_count_, static_cast<int64_t>(sizeof(float))),
                        static_cast<int64_t>(sizeof(float)) },
                      &value, 0, { sizeof(float), sizeof(float) }, reduction_count_, 1, 0,
                      const_cast<sk::spe_epilogue_params_t<float> *>(&neutral_));
            if (encode_) {
                encode_(&value, 0, sizeof(float), output, output_.Offset(position), output_.element_bytes, 1, 1);
            } else {
                copy_(static_cast<uint8_t *>(output) + output_.Offset(position), &value, sizeof(value));
            }
        }
    }

  private:
    int64_t InputIndex(int64_t output_index) const {
        int64_t offset = 0;
        for (size_t i = retained_.size(); i-- > 0;) {
            const auto axis = retained_[i];
            offset += (output_index % input_.shape[axis]) * logical_strides_[axis];
            output_index /= input_.shape[axis];
        }
        return offset;
    }

    std::string                 kind_;
    DLDataType                  dtype_;
    uint64_t                    arch_;
    core::SpineDims             axes_, logical_strides_;
    bool                        keep_, affine_{ false }, trailing_{ false };
    std::vector<size_t>         reduced_, retained_;
    TensorLayout                input_, output_;
    int64_t                     reduction_count_{ 1 }, row_pitch_{ 0 }, inner_{ 1 }, workers_{ 1 }, worker_bytes_{ 0 };
    Kernel                      direct_{ nullptr }, direct_nc_{ nullptr }, gathered_{ nullptr };
    QuantizedKernel             quantized_{ nullptr };
    float                       input_scale_{ 1 }, output_scale_{ 1 };
    int32_t                     input_zero_{ 0 }, output_zero_{ 0 };
    sk::spe_memcpy_function_def copy_;
    detail::Cast2DFunction      decode_{ nullptr }, encode_{ nullptr };
    sk::spe_epilogue_params_t<float> neutral_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateReduceDispatch(const OperatorItem &                 item,
                                                      const std::vector<SpineTensorInfo> & inputs,
                                                      const SpineTensorInfo &              output,
                                                      const NativeKernelOptions &          options) {
    return std::make_unique<ReductionDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
