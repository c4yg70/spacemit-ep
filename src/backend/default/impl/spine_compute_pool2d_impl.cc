// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_pool_schedule.h"
#include "backend/default/operator_item.h"
#include "paddle/common/pool_geometry.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"
#include "spe_kernel_ext_utils.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

namespace {

// Pool2D has no fused activation operands. A following Clip/ReLU is a
// distinct operation and cannot alter the signed average here.
constexpr auto kPlainAverage = ext::AveragePoolEpilogue(ext::EpilogueKind::kNone).value();

template <typename T, bool average>
using WindowKernel = std::conditional_t<
    average,
    std::conditional_t<std::is_same_v<T, int8_t>,
                       decltype(&ext::scalar::spe_pool2d_avg_quantize_nc<int8_t, 32, 3, 3, 2, 2, 1, 1, kPlainAverage>),
                       decltype(&ext::scalar::spe_pool2d_avg_nc<T, 32, 3, 3, 1, 1, 1, 1, kPlainAverage>)>,
    decltype(&ext::scalar::spe_pool2d_max_nc<T, 32, 3, 3, 1, 1, 1, 1, EPILOGUE_TYPE_NONE>)>;

template <typename T, bool average, int NB, int K, int S, int Dil>
WindowKernel<T, average> SelectKernel(artifacts::SpeKernelArch arch) {
#ifdef __riscv_v
    // The floating k3s2 average artifact is scalar-only. Do not reference an
    // unexported RVV instantiation even when this compilation targets RVV.
    if constexpr (!(average && !std::is_same_v<T, int8_t> && K == 3 && S == 2)) {
        if (arch == artifacts::SpeKernelArch::kRvv) {
            if constexpr (average && std::is_same_v<T, int8_t>) {
                return ext::rvv::spe_pool2d_avg_quantize_nc<T, NB, K, K, S, S, Dil, Dil, kPlainAverage>;
            } else if constexpr (average) {
                return ext::rvv::spe_pool2d_avg_nc<T, NB, K, K, S, S, Dil, Dil, kPlainAverage>;
            } else {
                return ext::rvv::spe_pool2d_max_nc<T, NB, K, K, S, S, Dil, Dil, EPILOGUE_TYPE_NONE>;
            }
        }
    }
#endif
    if (arch != artifacts::SpeKernelArch::kScalar) {
        SPINE_THROW_INVALID_ARGUMENT("pool row-table artifact unavailable");
    }
    if constexpr (average && std::is_same_v<T, int8_t>) {
        return ext::scalar::spe_pool2d_avg_quantize_nc<T, NB, K, K, S, S, Dil, Dil, kPlainAverage>;
    } else if constexpr (average) {
        return ext::scalar::spe_pool2d_avg_nc<T, NB, K, K, S, S, Dil, Dil, kPlainAverage>;
    } else {
        return ext::scalar::spe_pool2d_max_nc<T, NB, K, K, S, S, Dil, Dil, EPILOGUE_TYPE_NONE>;
    }
}

template <bool average, int NB>
WindowKernel<int8_t, average> SelectInt8(artifacts::SpeKernelArch arch, int64_t k, int64_t s, int64_t d) {
    if (k == 2 && s == 2 && d == 1) {
        return SelectKernel<int8_t, average, NB, 2, 2, 1>(arch);
    }
    if (k == 3 && s == 1 && d == 1) {
        return SelectKernel<int8_t, average, NB, 3, 1, 1>(arch);
    }
    if (k == 3 && s == 2 && d == 1) {
        return SelectKernel<int8_t, average, NB, 3, 2, 1>(arch);
    }
    if (k == 5 && s == 1 && d == 1) {
        return SelectKernel<int8_t, average, NB, 5, 1, 1>(arch);
    }
    if (k == 5 && s == 2 && d == 1) {
        return SelectKernel<int8_t, average, NB, 5, 2, 1>(arch);
    }
    if (k == 7 && s == 2 && d == 1) {
        return SelectKernel<int8_t, average, NB, 7, 2, 1>(arch);
    }
    if (k == 3 && s == 1 && d == 2) {
        return SelectKernel<int8_t, average, NB, 3, 1, 2>(arch);
    }
    return nullptr;
}

template <typename T, bool average>
WindowKernel<T, average> SelectWindow(uint64_t arch, int64_t nb, int64_t k, int64_t s, int64_t d) {
    if constexpr (std::is_same_v<T, int8_t>) {
        const auto dtype = static_cast<int>(artifacts::SpeKernelDType::kInt8);
        const auto ns =
            average ? artifacts::SelectSpePool2dAvgQuantizeNcV2Ns(arch, dtype, nb, k, k, s, s, d, d, kPlainAverage) :
                      artifacts::SelectSpePool2dMaxNcV2Ns(arch, dtype, nb, k, k, s, s, d, d, EPILOGUE_TYPE_NONE);
        if (nb == 32) {
            return SelectInt8<average, 32>(ns.arch, k, s, d);
        }
        if (nb == 128) {
            return SelectInt8<average, 128>(ns.arch, k, s, d);
        }
    } else {
        const auto dtype = static_cast<int>(std::is_same_v<T, float> ? artifacts::SpeKernelDType::kFloat32 :
                                                                       artifacts::SpeKernelDType::kFloat16);
        const auto ns    = average ?
                               artifacts::SelectSpePool2dAvgNcV2Ns(arch, dtype, nb, k, k, s, s, d, d, kPlainAverage) :
                               artifacts::SelectSpePool2dMaxNcV2Ns(arch, dtype, nb, k, k, s, s, d, d, EPILOGUE_TYPE_NONE);
        if constexpr (!average) {
            if (nb == 32 && k == 3 && s == 1 && d == 1) {
                return SelectKernel<T, false, 32, 3, 1, 1>(ns.arch);
            }
            if (nb == 32 && k == 3 && s == 2 && d == 1) {
                return SelectKernel<T, false, 32, 3, 2, 1>(ns.arch);
            }
            if (nb == 32 && k == 5 && s == 1 && d == 1) {
                return SelectKernel<T, false, 32, 5, 1, 1>(ns.arch);
            }
            if (nb == 32 && k == 3 && s == 1 && d == 2) {
                return SelectKernel<T, false, 32, 3, 1, 2>(ns.arch);
            }
            return nullptr;
        }
        if constexpr (average) {
            if (nb == 32 && k == 3 && s == 1 && d == 1) {
                return SelectKernel<T, true, 32, 3, 1, 1>(ns.arch);
            }
            if (nb == 32 && k == 3 && s == 1 && d == 2) {
                return SelectKernel<T, true, 32, 3, 1, 2>(ns.arch);
            }
            if constexpr (std::is_same_v<T, float>) {
                if (nb == 32 && k == 2 && s == 2 && d == 1) {
                    return SelectKernel<T, true, 32, 2, 2, 1>(ns.arch);
                }
                if (nb == 32 && k == 3 && s == 2 && d == 1) {
                    return SelectKernel<T, true, 32, 3, 2, 1>(ns.arch);
                }
                if (nb == 32 && k == 7 && s == 2 && d == 1) {
                    return SelectKernel<T, true, 32, 7, 2, 1>(ns.arch);
                }
            } else {
                if (nb == 64 && k == 3 && s == 2 && d == 1) {
                    return SelectKernel<T, true, 64, 3, 2, 1>(ns.arch);
                }
                if (nb == 64 && k == 7 && s == 2 && d == 1) {
                    return SelectKernel<T, true, 64, 7, 2, 1>(ns.arch);
                }
            }
        }
    }
    return nullptr;
}

template <typename T, bool average> class SpinePool2DDispatch final : public ComputeDispatch {
  public:
    SpinePool2DDispatch(const OperatorItem &                 item,
                        const std::vector<SpineTensorInfo> & inputs,
                        const SpineTensorInfo &              output,
                        const NativeKernelOptions &          options) :
        mb_(item.GetIntAttribute("mb")),
        nb_(item.GetIntAttribute("nb")),
        dtype_(output.dtype),
        kernel_(item.GetIntsAttribute("kernel_size")),
        strides_(item.GetIntsAttribute("strides", { 1, 1 })),
        declared_pads_(item.GetIntsAttribute("paddings", { 0, 0, 0, 0 })),
        dilations_(item.GetIntsAttribute("dilations", { 1, 1 })),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")),
        include_(item.GetBoolAttribute("count_include_pad", true)),
        specs_(inputs),
        options_(options) {
        if (mb_ <= 0 || nb_ <= 0 || kernel_.size() != 2 || strides_.size() != 2 || declared_pads_.size() != 4 ||
            dilations_.size() != 2 || item.GetBoolAttribute("ceil_mode") ||
            (item.GetStringAttribute("data_format", "NHWC") != "NHWC" &&
             item.GetStringAttribute("data_format", "NHWC") != "NCHW")) {
            SPINE_THROW_INVALID_ARGUMENT("invalid pool2d row-table contract");
        }
        if constexpr (std::is_same_v<T, int8_t>) {
            if (inputs.size() != 6) {
                SPINE_THROW_INVALID_ARGUMENT("quantized pool requires four boundary scalars");
            }
            for (size_t i = 2; i < 6; ++i) {
                if (!item.IsConstantInput(i) || !item.GetInput(i).data || detail::Product(inputs[i].shape) != 1 ||
                    inputs[i].dtype != (i % 2 ? core::dtype::kInt8 : core::dtype::kFloat32)) {
                    SPINE_THROW_INVALID_ARGUMENT("pool2d quantization encodings must be immutable scalars");
                }
            }
            input_scale_  = *static_cast<const float *>(item.GetInput(2).data);
            input_zp_     = *static_cast<const int8_t *>(item.GetInput(3).data);
            output_scale_ = *static_cast<const float *>(item.GetInput(4).data);
            output_zp_    = *static_cast<const int8_t *>(item.GetInput(5).data);
            if (!std::isfinite(input_scale_) || input_scale_ <= 0 || !std::isfinite(output_scale_) ||
                output_scale_ <= 0 || (!average && (input_scale_ != output_scale_ || input_zp_ != output_zp_))) {
                SPINE_THROW_INVALID_ARGUMENT("invalid pool2d quantization encoding");
            }
        }
        pool_ = SelectWindow<T, average>(options.arch, nb_, kernel_[0], strides_[0], dilations_[0]);
        if (!pool_) {
            SPINE_THROW_INVALID_ARGUMENT("unsupported pool2d row-table kernel");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override {
        if constexpr (std::is_same_v<T, int8_t>) {
            return average ? "pool2d_avg_int8" : "pool2d_max_int8";
        } else {
            return average ? "pool2d_avg" : "pool2d_max";
        }
    }

    size_t WorkspaceBytes() const override { return size_t(detail::Multiply(worker_bytes_, options_.workers)); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        if (item.OpType() != (average ? "pd_op.pool2d_avg" : "pd_op.pool2d_max") || options.arch != options_.arch ||
            options.vector_bits != options_.vector_bits || inputs.size() != specs_.size() || inputs.empty() ||
            inputs[0].dtype != dtype_ || output.dtype != dtype_ || inputs[0].shape.size() != 4 ||
            output.shape.size() != 4 || item.GetIntAttribute("mb") != mb_ || item.GetIntAttribute("nb") != nb_ ||
            item.GetIntsAttribute("kernel_size") != kernel_ || item.GetIntsAttribute("strides", { 1, 1 }) != strides_ ||
            item.GetIntsAttribute("paddings", { 0, 0, 0, 0 }) != declared_pads_ ||
            item.GetStringAttribute("padding_algorithm", "EXPLICIT") != padding_algorithm_ ||
            item.GetIntsAttribute("dilations", { 1, 1 }) != dilations_ ||
            item.GetBoolAttribute("count_include_pad", true) != include_ || item.GetBoolAttribute("ceil_mode")) {
            SPINE_THROW_INVALID_ARGUMENT("pool2d redispatch changes selected algorithm");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (inputs[i].dtype != specs_[i].dtype || inputs[i].shape != specs_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("pool2d redispatch changes immutable parameters");
            }
        }
        input_layout_    = detail::Layout(inputs[0]);
        output_layout_   = detail::Layout(output);
        input_bytes_     = input_layout_.span;
        output_bytes_    = output_layout_.span;
        const auto & in  = inputs[0].shape;
        const auto & out = output.shape;
        if (in[1] <= 0 || in[2] <= 0 || in[3] <= 0 || in[0] != out[0] || in[3] != out[3]) {
            SPINE_THROW_INVALID_ARGUMENT("pool2d activation geometry mismatch");
        }
        const auto geometry = ::cinn::common::ResolvePool2dGeometry({ in[1], in[2] }, kernel_, strides_, declared_pads_,
                                                                    dilations_, false, padding_algorithm_);
        pads_               = geometry.paddings;
        for (size_t d = 0; d < 2; ++d) {
            const auto expected = geometry.output[d];
            if (out[d + 1] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("pool2d output shape mismatch");
            }
            // Preserve the generic dispatch's rejection of empty average divisors.
            if constexpr (average) {
                if (!include_) {
                    for (int64_t index = 0; index < expected; ++index) {
                        const auto start = index * strides_[d] - pads_[d];
                        const auto tap   = start < 0 ? detail::CeilDivide(-start, dilations_[d]) : 0;
                        if (tap >= kernel_[d] || start + tap * dilations_[d] >= in[d + 1]) {
                            SPINE_THROW_INVALID_ARGUMENT("pool2d average has an empty divisor");
                        }
                    }
                }
            }
        }
        shape_    = in;
        output_   = out;
        options_  = options;
        schedule_ = detail::Pool2DSchedule(out, nb_, options.workers);
        row_span_ = detail::Add(detail::Multiply(kernel_[0] - 1, dilations_[0]), 1);
        row_count_ =
            schedule_.max_height ? detail::Add(detail::Multiply(schedule_.max_height - 1, strides_[0]), row_span_) : 0;
        worker_bytes_ = detail::Align(detail::Multiply(row_count_, sizeof(void *)));
        interior_h_   = detail::PoolInterior(in[1], out[1], kernel_[0], strides_[0], dilations_[0], pads_[0]);
        interior_w_   = detail::PoolInterior(in[2], out[2], kernel_[1], strides_[1], dilations_[1], pads_[1]);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, options_.workers);
        if (!output_bytes_) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(outputs[0])) {
            SPINE_THROW_INVALID_ARGUMENT("missing pool2d binding");
        }
        const auto a = reinterpret_cast<uintptr_t>(detail::BufferData(inputs[0])),
                   b = reinterpret_cast<uintptr_t>(detail::BufferData(outputs[0]));
        if (!bindings_validated_ && ((a <= b && b - a < input_bytes_) || (b < a && a - b < output_bytes_))) {
            SPINE_THROW_INVALID_ARGUMENT("pool2d requires nonoverlapping input/output");
        }
        auto * local = context && options_.shared_mem_bytes >= size_t(worker_bytes_) &&
                               context->shared_buffer().size >= size_t(worker_bytes_) ?
                           static_cast<uint8_t *>(context->shared_buffer().data) :
                           nullptr;
        if (local && reinterpret_cast<uintptr_t>(local) % core::kSpineMemoryAlignment) {
            local = nullptr;
        }
        if (!local) {
            if (!workspace) {
                SPINE_THROW_INVALID_ARGUMENT("missing pool2d row table workspace");
            }
            local = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        }
        auto **      rows     = reinterpret_cast<const T **>(local);
        const auto   channels = shape_[3];
        const auto * input    = static_cast<const T *>(detail::BufferData(inputs[0]));
        auto *       output   = static_cast<T *>(detail::BufferData(outputs[0]));
        schedule_.ForEach(
            worker_id, worker_num,
            [&](int64_t batch, int64_t first_y, int64_t last_y, int64_t first_x, int64_t last_x, int64_t first_c,
                int64_t last_c) {
                // INT8 kernels vectorize channels inside each output position.
                // Keep the owned NHWC range together instead of rescanning the
                // whole spatial slab per NB block. Floating average retains NB
                // so its exact-VL interior fast path remains available.
                const auto block_step = std::is_same_v<T, int8_t> ? last_c - first_c : 1;
                for (auto block = first_c; block < last_c; block += block_step) {
                    const auto channel = block * nb_;
                    const auto end_channel =
                        block + block_step == schedule_.channel_blocks ? channels : (block + block_step) * nb_;
                    const auto count = end_channel - channel;
                    for (auto y = first_y; y < last_y;) {
                        auto end_y = last_y;
                        if constexpr (average && !std::is_same_v<T, int8_t>) {
                            if (y < interior_h_.first) {
                                end_y = std::min(end_y, interior_h_.first);
                            } else if (y < interior_h_.second) {
                                end_y = std::min(end_y, interior_h_.second);
                            }
                        }
                        const auto   height = end_y - y, row_count = (height - 1) * strides_[0] + row_span_;
                        const auto   top   = y * strides_[0] - pads_[0];
                        const auto * image = input + batch * (input_layout_.strides[0] / sizeof(T)) + channel;
                        for (int64_t h = 0; h < row_count; ++h) {
                            const auto ih = top + h;
                            rows[h] = ih >= 0 && ih < shape_[1] ? image + ih * (input_layout_.strides[1] / sizeof(T)) :
                                                                  nullptr;
                        }
                        const auto call = [&](int64_t x, int64_t end_x, bool interior) {
                            if (x == end_x) {
                                return;
                            }
                            const auto shift = interior ? x * strides_[1] - pads_[1] : 0;
                            // Average's whole-call interior path requires begin=0.
                            // Restore the image-column origin for the following edge.
                            if (shift) {
                                for (int64_t h = 0; h < row_count; ++h) {
                                    rows[h] += shift * (input_layout_.strides[2] / sizeof(T));
                                }
                            }
                            const auto begin  = interior ? 0 : pads_[1] - x * strides_[1];
                            const auto finish = interior ? shape_[2] - shift : begin + shape_[2];
                            auto *     destination =
                                output +
                                output_layout_.Offset(((batch * output_[1] + y) * output_[2] + x) * channels) /
                                    sizeof(T) +
                                channel;
                            if constexpr (average && std::is_same_v<T, int8_t>) {
                                pool_(rows, destination, row_count, begin, finish, input_layout_.strides[2] / sizeof(T),
                                      count, height, end_x - x, output_layout_.strides[1] / sizeof(T),
                                      output_layout_.strides[2] / sizeof(T), include_, input_scale_, input_zp_,
                                      output_scale_, output_zp_);
                            } else if constexpr (average) {
                                pool_(rows, destination, row_count, begin, finish, input_layout_.strides[2] / sizeof(T),
                                      count, height, end_x - x, output_layout_.strides[1] / sizeof(T),
                                      output_layout_.strides[2] / sizeof(T), include_);
                            } else {
                                pool_(rows, destination, row_count, begin, finish, input_layout_.strides[2] / sizeof(T),
                                      count, height, end_x - x, output_layout_.strides[1] / sizeof(T),
                                      output_layout_.strides[2] / sizeof(T));
                            }
                            if (shift) {
                                for (int64_t h = 0; h < row_count; ++h) {
                                    rows[h] -= shift * (input_layout_.strides[2] / sizeof(T));
                                }
                            }
                        };
                        if constexpr (average && !std::is_same_v<T, int8_t>) {
                            if (y >= interior_h_.first && y < interior_h_.second) {
                                const auto left  = std::clamp(interior_w_.first, first_x, last_x);
                                const auto right = std::clamp(interior_w_.second, left, last_x);
                                call(first_x, left, false);
                                call(left, right, true);
                                call(right, last_x, false);
                            } else {
                                call(first_x, last_x, false);
                            }
                        } else {
                            call(first_x, last_x, false);
                        }
                        y = end_y;
                    }
                }
            });
    }

  private:
    TensorLayout                       input_layout_, output_layout_;
    const int64_t                      mb_, nb_;
    const DLDataType                   dtype_;
    const core::SpineDims              kernel_, strides_, declared_pads_, dilations_;
    const std::string                  padding_algorithm_;
    core::SpineDims                    pads_;
    const bool                         include_;
    const std::vector<SpineTensorInfo> specs_;
    NativeKernelOptions                options_;
    core::SpineDims                    shape_, output_;
    WindowKernel<T, average>           pool_{};
    detail::Pool2DSchedule             schedule_;
    std::pair<int64_t, int64_t>        interior_h_, interior_w_;
    int64_t                            row_span_{}, row_count_{}, worker_bytes_{};
    size_t                             input_bytes_{}, output_bytes_{};
    float                              input_scale_{}, output_scale_{};
    int32_t                            input_zp_{}, output_zp_{};
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePool2DRowTableDispatch(const OperatorItem &                 item,
                                                              const std::vector<SpineTensorInfo> & inputs,
                                                              const SpineTensorInfo &              output,
                                                              const NativeKernelOptions &          options) {
    if (output.dtype == core::dtype::kInt8) {
        if (item.OpType() == "pd_op.pool2d_avg") {
            return std::make_unique<SpinePool2DDispatch<int8_t, true>>(item, inputs, output, options);
        }
        return std::make_unique<SpinePool2DDispatch<int8_t, false>>(item, inputs, output, options);
    }
    if (output.dtype == core::dtype::kFloat32) {
        if (item.OpType() == "pd_op.pool2d_max") {
            return std::make_unique<SpinePool2DDispatch<float, false>>(item, inputs, output, options);
        }
        return std::make_unique<SpinePool2DDispatch<float, true>>(item, inputs, output, options);
    }
    if (output.dtype == core::dtype::kFloat16) {
        if (item.OpType() == "pd_op.pool2d_max") {
            return std::make_unique<SpinePool2DDispatch<_spe_fp16_, false>>(item, inputs, output, options);
        }
        return std::make_unique<SpinePool2DDispatch<_spe_fp16_, true>>(item, inputs, output, options);
    }
    return nullptr;
}
}  // namespace spacemit::operator_impl
