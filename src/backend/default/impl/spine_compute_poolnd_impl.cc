// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_pool_schedule.h"
#include "backend/default/operator_item.h"
#include "paddle/common/pool_geometry.h"
#include "spe_kernel_ext.h"
#include "spert.hpp"
#include "spine_kernel_artifacts.h"
#include <tuple>

namespace spacemit::operator_impl {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

namespace {

struct PoolNdConfig {
    int64_t         rank, nb;
    bool            average, ceil, include_pad;
    core::SpineDims kernel, strides, pads, dilations;
    std::string     algorithm, format;

    auto Key() const {
        return std::tie(rank, nb, average, ceil, include_pad, kernel, strides, pads, dilations, algorithm, format);
    }
};

PoolNdConfig ReadConfig(const OperatorItem & item) {
    const auto    kind = item.OpType();
    const int64_t rank = kind == "pd_op.pool1d_avg" || kind == "pd_op.pool1d_max" ? 1 :
                         kind == "pd_op.pool2d_avg" || kind == "pd_op.pool2d_max" ? 2 :
                         kind == "pd_op.pool3d_avg" || kind == "pd_op.pool3d_max" ? 3 :
                                                                                    0;
    if (!rank) {
        SPINE_THROW_INVALID_ARGUMENT("expected concrete local Pool1D/Pool2D/Pool3D operation");
    }
    const bool   include = item.HasAttribute("count_include_pad") ? item.GetBoolAttribute("count_include_pad") :
                                                                    !item.GetBoolAttribute("exclusive", true);
    PoolNdConfig config{ rank,
                         item.GetIntAttribute("nb", 32),
                         kind == "pd_op.pool1d_avg" || kind == "pd_op.pool2d_avg" || kind == "pd_op.pool3d_avg",
                         item.GetBoolAttribute("ceil_mode", false),
                         include,
                         item.GetIntsAttribute("kernel_size"),
                         item.GetIntsAttribute("strides", core::SpineDims(rank, 1)),
                         item.GetIntsAttribute("paddings", core::SpineDims(2 * rank, 0)),
                         item.GetIntsAttribute("dilations", core::SpineDims(rank, 1)),
                         item.GetStringAttribute("padding_algorithm", "EXPLICIT"),
                         item.GetStringAttribute("data_format", rank == 1 ? "NWC" :
                                                                rank == 2 ? "NHWC" :
                                                                            "NDHWC") };
    if (config.nb <= 0 || config.kernel.size() != rank || config.strides.size() != rank ||
        config.pads.size() != 2 * rank || config.dilations.size() != rank ||
        (rank == 1 && config.format != "NWC" && config.format != "NCW") ||
        (rank == 2 && config.format != "NHWC" && config.format != "NCHW") ||
        (rank == 3 && config.format != "NDHWC" && config.format != "NCDHW") ||
        item.GetBoolAttribute("adaptive", false) || item.GetIntAttribute("storage_order", 0) ||
        item.GetStringAttribute("activation", "None") != "None") {
        SPINE_THROW_INVALID_ARGUMENT("unsupported Default PoolND semantics or attribute rank");
    }
    // Resolve symbolic extents once to validate immutable attributes without
    // depending on the current input shape.
    ::cinn::common::ResolvePoolNdGeometry(core::SpineDims(rank, -1), config.kernel, config.strides, config.pads,
                                          config.dilations, config.ceil, config.algorithm);
    return config;
}

template <typename T> class SpinePoolNdWindowDispatch final : public ComputeDispatch {
    using Max      = decltype(&ext::scalar::spe_poolnd_max_nc<T>);
    using Avg      = decltype(&ext::scalar::spe_poolnd_avg_nc<T>);
    using QuantAvg = decltype(&ext::scalar::spe_poolnd_avg_quantize_nc<int8_t>);

  public:
    SpinePoolNdWindowDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        config_(ReadConfig(item)),
        dtype_(output.dtype),
        arch_(options.arch),
        vector_bits_(options.vector_bits) {
        if (inputs.size() != 6 || !item.HasInput(0)) {
            SPINE_THROW_INVALID_ARGUMENT("local PoolND requires the six-slot operand schema");
        }
        if constexpr (std::is_same_v<T, int8_t>) {
            for (size_t index = 2; index < 6; ++index) {
                if (!item.HasInput(index) || !item.IsConstantInput(index) || !item.GetInput(index).data ||
                    detail::Product(inputs[index].shape) != 1 ||
                    inputs[index].dtype != (index % 2 ? core::dtype::kInt8 : core::dtype::kFloat32)) {
                    SPINE_THROW_INVALID_ARGUMENT("PoolND encodings must be immutable per-tensor I8 scalars");
                }
            }
            input_scale_  = *static_cast<const float *>(item.GetInput(2).data);
            input_zp_     = *static_cast<const int8_t *>(item.GetInput(3).data);
            output_scale_ = *static_cast<const float *>(item.GetInput(4).data);
            output_zp_    = *static_cast<const int8_t *>(item.GetInput(5).data);
            if (!std::isfinite(input_scale_) || input_scale_ <= 0 || !std::isfinite(output_scale_) ||
                output_scale_ <= 0 ||
                (!config_.average && (input_scale_ != output_scale_ || input_zp_ != output_zp_))) {
                SPINE_THROW_INVALID_ARGUMENT("invalid PoolND quantization encoding");
            }
        }
        const auto dtype = static_cast<int>(std::is_same_v<T, float>  ? artifacts::SpeKernelDType::kFloat32 :
                                            std::is_same_v<T, int8_t> ? artifacts::SpeKernelDType::kInt8 :
                                                                        artifacts::SpeKernelDType::kFloat16);
        const auto ns    = !config_.average          ? artifacts::SelectSpePoolNdMaxNcNs(arch_, dtype) :
                           std::is_same_v<T, int8_t> ? artifacts::SelectSpePoolNdAvgQuantizeNcNs(arch_, dtype) :
                                                       artifacts::SelectSpePoolNdAvgNcNs(arch_, dtype);
        if (ns.arch != artifacts::SpeKernelArch::kScalar && ns.arch != artifacts::SpeKernelArch::kRvv) {
            SPINE_THROW_INVALID_ARGUMENT("PoolND reduction artifact unavailable");
        }
        if (config_.average) {
            if constexpr (std::is_same_v<T, int8_t>) {
                quantized_ = ext::scalar::spe_poolnd_avg_quantize_nc<int8_t>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
                if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                    quantized_ = ext::rvv::spe_poolnd_avg_quantize_nc<int8_t>;
                }
#endif
            } else {
                average_ = ext::scalar::spe_poolnd_avg_nc<T>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
                if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                    average_ = ext::rvv::spe_poolnd_avg_nc<T>;
                }
#endif
            }
        } else {
            maximum_ = ext::scalar::spe_poolnd_max_nc<T>;
#ifdef SPINE_OPERATOR_IMPL_HAS_RVV
            if (ns.arch == artifacts::SpeKernelArch::kRvv) {
                maximum_ = ext::rvv::spe_poolnd_max_nc<T>;
            }
#endif
        }
#ifndef SPINE_OPERATOR_IMPL_HAS_RVV
        if (ns.arch == artifacts::SpeKernelArch::kRvv) {
            SPINE_THROW_INVALID_ARGUMENT("PoolND selected an uncompiled RVV dispatch");
        }
#endif
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override {
        if constexpr (std::is_same_v<T, int8_t>) {
            switch (config_.rank) {
                case 1:
                    return config_.average ? "pool1d_avg_int8" : "pool1d_max_int8";
                case 2:
                    return config_.average ? "pool2d_avg_int8" : "pool2d_max_int8";
                default:
                    return config_.average ? "pool3d_avg_int8" : "pool3d_max_int8";
            }
        }
        switch (config_.rank) {
            case 1:
                return config_.average ? "pool1d_avg" : "pool1d_max";
            case 2:
                return config_.average ? "pool2d_avg" : "pool2d_max";
            default:
                return config_.average ? "pool3d_avg" : "pool3d_max";
        }
    }

    size_t WorkspaceBytes() const override { return workspace_bytes_; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        if (ReadConfig(item).Key() != config_.Key() || inputs.size() != 6 || inputs[0].dtype != dtype_ ||
            output.dtype != dtype_ || options.arch != arch_ || options.vector_bits != vector_bits_ ||
            inputs[0].shape.size() != config_.rank + 2 || output.shape.size() != config_.rank + 2) {
            SPINE_THROW_INVALID_ARGUMENT("PoolND redispatch changes selected semantics or dtype");
        }
        input_layout_    = detail::Layout(inputs[0]);
        output_layout_   = detail::Layout(output);
        input_bytes_     = input_layout_.span;
        output_bytes_    = output_layout_.span;
        const auto & in  = inputs[0].shape;
        const auto & out = output.shape;
        channels_        = in.back();
        if (channels_ <= 0 || in[0] != out[0] || out.back() != channels_) {
            SPINE_THROW_INVALID_ARGUMENT("PoolND requires positive channels and matching batch/channels");
        }
        core::SpineDims spatial(in.begin() + 1, in.end() - 1);
        const auto      geometry = ::cinn::common::ResolvePoolNdGeometry(
            spatial, config_.kernel, config_.strides, config_.pads, config_.dilations, config_.ceil, config_.algorithm);
        pads_          = geometry.paddings;
        input_volume_  = detail::Product(spatial);
        output_volume_ = detail::Product(geometry.output);
        taps_          = detail::Product(config_.kernel);
        if (taps_ > INT64_MAX / 255) {
            SPINE_THROW_OVERFLOW("PoolND I8 accumulator bound exceeded");
        }
        int64_t leading_rows = 1;
        for (int64_t axis = 0; axis < config_.rank; ++axis) {
            if (spatial[axis] <= 0 || out[axis + 1] != geometry.output[axis]) {
                SPINE_THROW_INVALID_ARGUMENT("PoolND requires positive input extents and the resolved output shape");
            }
            input_[axis] = spatial[axis];
            detail::Add(input_[axis], pads_[axis + config_.rank]);
            output_[axis] = geometry.output[axis];
            if (axis + 1 < config_.rank) {
                leading_rows = detail::Multiply(leading_rows, output_[axis]);
            }
            // Prove coordinate arithmetic safe, including ceil-only tail taps.
            if (output_[axis]) {
                detail::Add(detail::Multiply(output_[axis] - 1, config_.strides[axis]),
                            detail::Multiply(config_.kernel[axis] - 1, config_.dilations[axis]));
            }
            if (config_.average && output_volume_ && in[0]) {
                const auto lower = config_.include_pad ? -pads_[axis] : 0;
                const auto upper =
                    config_.include_pad ? detail::Add(input_[axis], pads_[axis + config_.rank]) : input_[axis];
                for (int64_t index = 0; index < output_[axis]; ++index) {
                    const auto start = detail::Multiply(index, config_.strides[axis]) - pads_[axis];
                    const auto first = start < lower ? detail::CeilDivide(lower - start, config_.dilations[axis]) : 0;
                    if (first >= config_.kernel[axis] ||
                        start + detail::Multiply(first, config_.dilations[axis]) >= upper) {
                        SPINE_THROW_INVALID_ARGUMENT("PoolND average has an empty divisor");
                    }
                }
            }
        }
        // Project only scheduling axes: PIR identity/geometry remains 1D/2D/3D.
        schedule_ = detail::Pool2DSchedule({ in[0], leading_rows, output_[config_.rank - 1], channels_ }, config_.nb,
                                           options.workers);
        workers_  = options.workers;
        shared_mem_bytes_ = options.shared_mem_bytes;
        worker_bytes_     = output_bytes_ ? detail::Align(detail::Multiply(taps_, sizeof(const T *))) : 0;
        workspace_bytes_  = detail::Multiply(worker_bytes_, workers_);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!output_bytes_) {
            return;
        }
        const auto * input  = static_cast<const T *>(detail::BufferData(inputs[0]));
        auto *       output = static_cast<T *>(detail::BufferData(outputs[0]));
        const auto   a = reinterpret_cast<uintptr_t>(input), b = reinterpret_cast<uintptr_t>(output);
        if (!input || !output ||
            (!bindings_validated_ && ((a <= b && b - a < input_bytes_) || (b < a && a - b < output_bytes_)))) {
            SPINE_THROW_INVALID_ARGUMENT("PoolND requires non-null nonoverlapping input/output bindings");
        }
        auto * local = context && shared_mem_bytes_ >= static_cast<size_t>(worker_bytes_) &&
                               context->shared_buffer().size >= static_cast<size_t>(worker_bytes_) ?
                           static_cast<uint8_t *>(context->shared_buffer().data) :
                           nullptr;
        if (local && reinterpret_cast<uintptr_t>(local) % core::kSpineMemoryAlignment) {
            local = nullptr;
        }
        if (!local) {
            if (!workspace) {
                SPINE_THROW_INVALID_ARGUMENT("missing externally planned PoolND workspace");
            }
            local = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        }
        auto ** pointers = reinterpret_cast<const T **>(local);
        schedule_.ForEach(
            worker_id, worker_num,
            [&](int64_t batch, int64_t first_row, int64_t last_row, int64_t first_x, int64_t last_x, int64_t first_c,
                int64_t last_c) {
                const auto channel     = first_c * config_.nb;
                const auto channel_end = last_c == schedule_.channel_blocks ? channels_ : last_c * config_.nb;
                const auto count       = channel_end - channel;
                for (auto row = first_row; row < last_row; ++row) {
                    std::array<int64_t, 3> coordinates{};
                    auto                   row_cursor = row;
                    for (int64_t axis = config_.rank - 2; axis >= 0; --axis) {
                        coordinates[axis] = row_cursor % output_[axis];
                        row_cursor /= output_[axis];
                    }
                    for (auto x = first_x; x < last_x;) {
                        coordinates[config_.rank - 1] = x;
                        bool    interior              = true;
                        int64_t last_point            = 0;
                        for (int64_t axis = 0; axis < config_.rank; ++axis) {
                            const auto first = coordinates[axis] * config_.strides[axis] - pads_[axis];
                            const auto last  = first + (config_.kernel[axis] - 1) * config_.dilations[axis];
                            interior &= first >= 0 && last < input_[axis];
                            last_point = last;
                        }
                        // Leading coordinates are fixed. A complete interior window
                        // may slide across the owned final-axis range without rebuilding
                        // its tap table; boundary windows keep exact validity/divisors.
                        const int64_t run =
                            interior ?
                                std::min(last_x - x,
                                         (input_[config_.rank - 1] - 1 - last_point) / config_.strides.back() + 1) :
                                1;
                        int64_t valid = 0, divisor = 0;
                        for (int64_t tap = 0; tap < taps_; ++tap) {
                            auto    cursor   = tap;
                            int64_t position = 0;
                            bool    inside = true, declared = true;
                            for (int64_t axis = config_.rank - 1; axis >= 0; --axis) {
                                const auto point = coordinates[axis] * config_.strides[axis] - pads_[axis] +
                                                   (cursor % config_.kernel[axis]) * config_.dilations[axis];
                                cursor /= config_.kernel[axis];
                                inside &= point >= 0 && point < input_[axis];
                                declared &= point >= -pads_[axis] && point < input_[axis] + pads_[axis + config_.rank];
                                // Only valid coordinates may enter address arithmetic.
                                if (point >= 0 && point < input_[axis]) {
                                    position += point * (input_layout_.strides[axis + 1] / sizeof(T));
                                }
                            }
                            if (inside) {
                                pointers[valid++] =
                                    input + batch * (input_layout_.strides[0] / sizeof(T)) + position + channel;
                            }
                            divisor += config_.include_pad ? declared : inside;
                        }
                        auto * destination = output +
                                             output_layout_.Offset(
                                                 ((batch * schedule_.height + row) * schedule_.width + x) * channels_) /
                                                 sizeof(T) +
                                             channel;
                        // When run>1, the proven second interior window bounds this
                        // element step by the input allocation. No advance is needed
                        // for a single boundary window or after the final output.
                        const auto step =
                            run > 1 ? config_.strides.back() * (input_layout_.strides[config_.rank] / sizeof(T)) : 0;
                        for (int64_t index = 0; index < run; ++index) {
                            if (maximum_) {
                                maximum_(pointers, destination, valid, count);
                            } else if constexpr (std::is_same_v<T, int8_t>) {
                                quantized_(pointers, destination, valid, count, divisor, input_scale_, input_zp_,
                                           output_scale_, output_zp_);
                            } else {
                                average_(pointers, destination, valid, count, divisor);
                            }
                            if (index + 1 < run) {
                                for (int64_t tap = 0; tap < valid; ++tap) {
                                    pointers[tap] += step;
                                }
                                destination += output_layout_.strides[config_.rank] / sizeof(T);
                            }
                        }
                        x += run;
                    }
                }
            });
    }

  private:
    TensorLayout           input_layout_, output_layout_;
    const PoolNdConfig     config_;
    const DLDataType       dtype_;
    const uint64_t         arch_;
    const int64_t          vector_bits_;
    Max                    maximum_{};
    Avg                    average_{};
    QuantAvg               quantized_{};
    detail::Pool2DSchedule schedule_;
    core::SpineDims        pads_;
    std::array<int64_t, 3> input_{}, output_{};
    float                  input_scale_{ 1 }, output_scale_{ 1 };
    int32_t                input_zp_{}, output_zp_{};
    size_t                 input_bytes_{}, output_bytes_{}, workspace_bytes_{}, shared_mem_bytes_{};
    int64_t                input_volume_{}, output_volume_{}, channels_{}, taps_{}, workers_{ 1 }, worker_bytes_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePoolNdWindowDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    switch (core::DTypeKey(output.dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return std::make_unique<SpinePoolNdWindowDispatch<float>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kFloat16):
            return std::make_unique<SpinePoolNdWindowDispatch<_spe_fp16_>>(item, inputs, output, options);
        case core::DTypeKey(core::dtype::kInt8):
            return std::make_unique<SpinePoolNdWindowDispatch<int8_t>>(item, inputs, output, options);
        default:
            SPINE_THROW_INVALID_ARGUMENT("PoolND supports only F32/F16/static I8");
    }
}
}  // namespace spacemit::operator_impl
