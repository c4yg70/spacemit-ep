// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace {
namespace sk = mlir::speir::spekernel;
using core::SpineDims;

// Rank-one scheduling keeps M on output width. The K1 static path reuses the
// existing 1xKW Direct2D kernel; K3 dequant uses the genuine Direct1D kernel.
class SpineConv1dDirectDispatch final : public ComputeDispatch {
  public:
    SpineConv1dDirectDispatch(const OperatorItem &                 item,
                              const std::vector<SpineTensorInfo> & inputs,
                              const SpineTensorInfo &              output,
                              const NativeKernelOptions &          options) :
        specs_(inputs),
        output_(output),
        options_(options),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == 9 && inputs[0].shape.size() == 3 && output.shape.size() == 3,
                     "Conv1D Direct requires rank-three activations and nine operand slots");
        config_        = detail::AlgorithmConfigForShape(item, inputs[0]);
        const auto & c = config_;
        SPINE_EXPECT(c.kernel.size() == 1 && !c.perm_inner && c.strides[0] == 1 &&
                         inputs[0].dtype == core::dtype::kInt8 && inputs[1].dtype == core::dtype::kInt8 &&
                         inputs[0].shape.back() > 0 && output.shape.back() > 0 &&
                         inputs[0].shape.back() % c.groups == 0 && output.shape.back() % c.groups == 0,
                     "Conv1D Direct geometry/dtype is unsupported");
        const SpineArchInfoDef arch{ options.arch };
        const bool             narrow = (arch.fields.core_arch_id == SpineCoreArchID::CoreArchA60 ||
                             arch.fields.core_arch_id == SpineCoreArchID::CoreArchX100) &&
                            options.vector_bits == 256;
        const bool wide  = arch.fields.core_arch_id == SpineCoreArchID::CoreArchA100 && options.vector_bits == 1024;
        const auto flags = item.GetIntAttribute("epilogue");
        const auto kw = c.kernel[0], dilation = c.dilations[0];
        dequant_ = output.dtype == core::dtype::kFloat32;
        SPINE_EXPECT(
            (narrow && output.dtype == core::dtype::kInt8 && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_REQUANT &&
             (kw == 3 || kw == 5 || kw == 7 || kw == 11) && dilation == 1 && c.mb == 8 && c.nb == 16 && c.kb == 8) ||
                (wide && dequant_ && flags == EPILOGUE_TYPE_ADD_BIAS_MINMAXCLIP_DEQUANT &&
                 (kw == 3 || kw == 7 || kw == 11) && (dilation == 1 || dilation == 3 || dilation == 5) && c.mb == 16 &&
                 c.nb == 32 && c.kb == 16),
            "Conv1D Direct tuple is outside the legacy kernel contract");
        ic_  = inputs[0].shape.back();
        oc_  = output.shape.back();
        icg_ = ic_ / c.groups;
        n_   = oc_ / c.groups;
        kc_  = detail::CeilDivide(icg_, c.kb);
        const SpineDims packed{ c.groups, detail::CeilDivide(n_, c.nb), kc_, kw, c.nb, c.kb };
        SPINE_EXPECT(inputs[1].shape == packed, "Conv1D Direct packed weight must be [G,NC,KC,KW,NB,KB]");
        SPINE_EXPECT(
            item.HasInput(5) && detail::ValidDenseConvPad(inputs[0], inputs[5], flags, detail::Multiply(kc_, c.kb)),
            "Conv1D Direct requires an aligned-channel padding row or an INT8 DEQUANT scalar");
        SPINE_EXPECT(item.HasInput(6) && item.HasInput(7), "Conv1D Direct requires prepared scale and correction");
        const std::array<int, 3> block{ int(c.mb), int(c.nb), int(c.kb) };
        if (dequant_) {
            kernel1d_ = sk::get_spe_direct_conv1d_quantize_channel_function(
                options.arch, typeid(int8_t), typeid(int8_t), typeid(float), block, kw, flags);
            SPINE_EXPECT(kernel1d_, "Conv1D Direct dequant kernel unavailable");
        } else {
            kernel2d_ = sk::get_spe_direct_conv2d_quantize_channel_function(options.arch, typeid(int8_t),
                                                                            typeid(int8_t), typeid(int8_t), block, 1,
                                                                            { 1, int(kw) }, { 1, 1 }, { 1, 1 }, flags);
            SPINE_EXPECT(kernel2d_, "Conv1D Direct requant kernel unavailable");
        }
        const auto layout = detail::PackTileLayout(inputs[0].dtype, c.mb, c.kb);
        pack_             = sk::get_spe_pack_function_v2(options.arch, layout);
        slide_            = sk::get_spe_pack_slide_function_v2(options.arch, layout);
        scalar_slide_     = sk::get_spe_pack_slide_function_v2(0, layout);
        SPINE_EXPECT(pack_ && slide_ && scalar_slide_, "Conv1D Direct packing artifact unavailable");
        if (dilation > 1) {
            shuffle_        = sk::get_spe_pack_slide_shuffle_function(options.arch, 1, 1, c.mb, c.kb, false, false);
            scalar_shuffle_ = sk::get_spe_pack_slide_shuffle_function(0, 1, 1, c.mb, c.kb, false, false);
            SPINE_EXPECT(shuffle_ && scalar_shuffle_, "Conv1D Direct dilation requires shuffle packing");
        }
        b_block_  = detail::Multiply(c.nb, c.kb);
        b_row_    = detail::Multiply(detail::Multiply(kc_, kw), b_block_);
        b_group_  = detail::Multiply(detail::CeilDivide(n_, c.nb), b_row_);
        has_bias_ = item.HasInput(2);
        epilogue_.Initialize(item, inputs, oc_, c.groups, c.nb, dequant_);
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "conv1d_direct_int8"; }

    size_t WorkspaceBytes() const override { return size_t(schedule_.workspace_bytes); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(inputs.size() == specs_.size() && inputs[0].shape.size() == 3 && output.shape.size() == 3,
                     "Conv1D Direct redispatch changes rank/arity");
        const auto next = detail::AlgorithmConfigForShape(item, inputs[0]);
        SPINE_EXPECT(padding_algorithm_ == item.GetStringAttribute("padding_algorithm", "EXPLICIT") &&
                         detail::SameAlgorithmConfig(config_, next, detail::AlgorithmRuntimePadding(item)) &&
                         item.GetIntAttribute("epilogue") == epilogue_.flags && options.arch == options_.arch &&
                         options.vector_bits == options_.vector_bits && inputs[0].dtype == specs_[0].dtype &&
                         output.dtype == output_.dtype && inputs[0].shape.back() == ic_ && output.shape.back() == oc_ &&
                         inputs[0].shape[0] == output.shape[0],
                     "Conv1D Direct redispatch changes immutable kernel selection");
        for (size_t i = 1; i < inputs.size(); ++i) {
            SPINE_EXPECT(inputs[i].shape == specs_[i].shape && inputs[i].dtype == specs_[i].dtype,
                         "Conv1D Direct redispatch changes a prepared operand");
        }
        epilogue_.CheckRuntimeDequantLayouts(item, inputs);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        const auto effective = detail::Add(detail::Multiply(next.kernel[0] - 1, next.dilations[0]), 1);
        const auto padded    = detail::Add(detail::Add(inputs[0].shape[1], next.paddings[0]), next.paddings[1]);
        const auto expected  = padded < effective ? 0 : padded - effective + 1;
        SPINE_EXPECT(output.shape[1] == expected, "Conv1D Direct output shape mismatch");
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        specs_[0]      = inputs[0];
        output_        = output;
        options_       = options;
        config_        = next;
        MakeSchedule();
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, options_.workers);
        SPINE_EXPECT(worker_num == options_.workers, "Conv1D Direct runtime worker count mismatch");
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.group_begin >= config_.groups || range.m_begin == range.m_end || range.n_begin == range.n_end) {
            return;
        }
        SPINE_EXPECT(detail::BufferData(inputs[0]) && detail::BufferData(inputs[1]) && detail::BufferData(inputs[5]) &&
                         detail::BufferData(inputs[6]) && detail::BufferData(inputs[7]) && workspace &&
                         detail::BufferData(outputs[0]) && (!has_bias_ || detail::BufferData(inputs[2])),
                     "Conv1D Direct runtime storage is missing");
        const auto & c         = config_;
        const auto & p         = schedule_;
        auto *       scratch   = static_cast<uint8_t *>(workspace) + worker_id * p.worker_bytes;
        auto *       shared    = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool   tcm       = detail::CanUseDenseTcm(p.tcm, shared, context ? context->shared_buffer().size : 0);
        auto *       a         = tcm && p.tcm.a_offset >= 0 ? shared + p.tcm.a_offset : scratch;
        auto *       b         = tcm && p.tcm.b_offset >= 0 ? shared + p.tcm.b_offset : nullptr;
        auto *       metadata  = tcm && p.tcm.bias_offset >= 0 ? shared + p.tcm.bias_offset : scratch + p.bias_offset;
        const auto   out_bytes = core::DTypeBytes(output_.dtype);
        const auto   width     = output_.shape[1];
        void *       pad       = detail::BufferData(inputs[5]);
        if (shuffle_pad_bytes_) {
            // The dilation shuffle selects a whole padding row for missing input positions.
            pad = std::memset(scratch + p.worker_bytes - shuffle_pad_bytes_, *static_cast<const uint8_t *>(pad),
                              shuffle_pad_bytes_);
        }
        for (int64_t group = range.group_begin; group < c.groups; group += range.group_step) {
            epilogue_.CopyGroup(metadata, group, inputs);
            auto ep = epilogue_.Bind(inputs, 0, c.nb, metadata);
            for (int64_t batch = 0; batch < output_.shape[0]; ++batch) {
                int64_t previous_m = -1, previous_n = -1;
                auto    run_tile = [&](int64_t m, int64_t n) {
                    const auto mt = std::min(p.m_tile, range.m_end - m), nt = std::min(p.n_tile, range.n_end - n);
                    const auto mc            = PackedPanels(mt);
                    const auto a_mc          = detail::Multiply(kc_, detail::Multiply(c.mb, c.kb));
                    const auto residue_bytes = detail::Multiply(mc, a_mc);
                    if (m != previous_m) {
                        PackA(inputs, batch, group, m, mt, mc, residue_bytes, a, pad);
                        previous_m = m;
                    }
                    auto * weight = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1])) +
                                                             group * b_group_ + (n / c.nb) * b_row_);
                    if (b) {
                        if (n != previous_n) {
                            spe_memcpy(b, weight, detail::CeilDivide(nt, c.nb) * b_row_);
                        }
                        weight = b;
                    }
                    previous_n = n;
                    auto * out = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(outputs[0]))) +
                                 output_layout_.Offset((batch * width + m) * oc_ + group * n_ + n);
                    if (dequant_) {
                        for (int64_t r = 0; r < c.dilations[0]; ++r) {
                            const auto count = mt > r ? detail::CeilDivide(mt - r, c.dilations[0]) : 0;
                            if (!count) {
                                continue;
                            }
                            kernel1d_(a + r * residue_bytes, 0, { residue_bytes, a_mc, c.mb * c.kb }, weight, 0,
                                         { b_row_, b_block_ }, out + r * output_layout_.strides[1], 0,
                                         { output_layout_.strides[0], c.dilations[0] * output_layout_.strides[1] }, 1,
                                         count, nt, icg_, m + r, n, &ep);
                        }
                    } else {
                        kernel2d_(a, 0, { residue_bytes, residue_bytes, a_mc, c.mb * c.kb }, weight, 0,
                                     { b_row_, c.kernel[0] * b_block_, c.kernel[0] * b_block_, b_block_ }, out, 0,
                                     { output_layout_.strides[0], output_layout_.strides[0], output_layout_.strides[1] },
                                     1, 1, mt, nt, icg_, m, n, &ep);
                    }
                };
                if (p.order == detail::DenseLoopOrder::MN) {
                    for (int64_t m = range.m_begin; m < range.m_end; m += p.m_tile) {
                        for (int64_t n = range.n_begin; n < range.n_end; n += p.n_tile) {
                            run_tile(m, n);
                        }
                    }
                } else {
                    for (int64_t n = range.n_begin; n < range.n_end; n += p.n_tile) {
                        for (int64_t m = range.m_begin; m < range.m_end; m += p.m_tile) {
                            run_tile(m, n);
                        }
                    }
                }
            }
        }
    }

  private:
    int64_t PackedPanels(int64_t m) const {
        // IME kernels read full output panels plus sliding lookahead, even for
        // masked output tails. Every dilation residue owns its physical guard.
        const auto count     = detail::CeilDivide(m, config_.dilations[0]);
        const auto lookahead = dequant_ ? 1 : detail::CeilDivide(config_.kernel[0] - 1, config_.mb);
        return detail::Add(detail::CeilDivide(count, config_.mb), lookahead);
    }

    void MakeSchedule() {
        SPINE_EXPECT(options_.shared_mem_bytes <= size_t(INT64_MAX), "Conv1D Direct TCM size overflow");
        const auto & c = config_;
        auto &       p = schedule_;
        p              = {};
        p.m            = output_.shape[0] ? output_.shape[1] : 0;
        p.n            = n_;
        p.k            = icg_;
        p.groups       = c.groups;
        p.workers      = options_.workers;
        p.mb           = c.mb;
        p.nb           = c.nb;
        p.kb           = c.kb;
        p.group_teams  = std::min(c.groups, p.workers);
        p.team_workers = p.workers / p.group_teams;
        p.m_tile       = c.mb;
        p.n_tile       = c.nb;
        if (!p.m) {
            return;
        }
        const auto a_size = [&](int64_t mt, int64_t) {
            return detail::Align(detail::Multiply(detail::Multiply(PackedPanels(mt), c.dilations[0]),
                                                  detail::Multiply(kc_, detail::Multiply(c.mb, c.kb))));
        };
        const auto b_size = [&](int64_t nt, int64_t) {
            return detail::Align(detail::Multiply(detail::CeilDivide(nt, c.nb), b_row_));
        };
        const int64_t              capacity = options_.shared_mem_bytes;
        const auto                 metadata = detail::Align(epilogue_.MetadataBytes());
        const SpineArchInfoDef     arch{ options_.arch };
        detail::MatMulTileAnalysis analysis(p.m, p.n, detail::Multiply(kc_, c.kb), p.team_workers, a_size, b_size,
                                            capacity, arch.fields.core_arch_id,
                                            [=](int64_t, int64_t) { return metadata; });
        detail::MatMulTileConfig   tile{ c.mb, c.nb, c.kb, 1, 1 };
        analysis.BestTileConfig(tile);
        p.m_tile     = tile.m_tile;
        p.n_tile     = tile.n_tile;
        p.m_threads  = tile.m_thread;
        p.n_threads  = tile.n_thread;
        p.a_bytes    = a_size(p.m_tile, 0);
        p.b_bytes    = b_size(p.n_tile, 0);
        p.bias_bytes = metadata;
        p.tcm        = detail::PlaceDenseStorage(p.a_bytes, p.b_bytes, metadata, capacity, arch.fields.core_arch_id);
        p.order = detail::CeilDivide(n_, detail::Multiply(p.n_tile, p.n_threads)) > 1 ? detail::DenseLoopOrder::NM :
                                                                                        detail::DenseLoopOrder::MN;
        p.bias_offset      = p.a_bytes;
        shuffle_pad_bytes_ = specs_[5].shape.empty() && c.dilations[0] > 1 ? detail::Multiply(kc_, c.kb) : 0;
        p.worker_bytes     = detail::Align(detail::Add(detail::Add(p.a_bytes, metadata), shuffle_pad_bytes_));
        p.workspace_bytes  = detail::Multiply(p.worker_bytes, p.workers);
    }

    void PackA(const std::vector<DLTensor *> & inputs,
               int64_t                         batch,
               int64_t                         group,
               int64_t                         m,
               int64_t                         count,
               int64_t                         mc,
               int64_t                         residue_bytes,
               uint8_t *                       output,
               void *                          pad) const {
        const auto & c         = config_;
        const auto   dilation  = c.dilations[0];
        const auto   start     = m - c.paddings[0];
        const auto   span      = detail::Add(count, detail::Multiply(c.kernel[0] - 1, dilation));
        const auto   first     = std::clamp<int64_t>(start, 0, specs_[0].shape[1]);
        const auto   end       = start > 0 ? detail::Add(start, span) : span + start;
        const auto   available = std::max<int64_t>(0, std::min(specs_[0].shape[1], end) - first);
        if (!available) {
            sk::scalar::spe_fill_n<1>(output, detail::Multiply(residue_bytes, dilation), pad);
            return;
        }
        auto * input = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[0]))) +
                       (batch * input_layout_.strides[0] + first * input_layout_.strides[1] + group * icg_);
        const auto                   a_mc = detail::Multiply(kc_, detail::Multiply(c.mb, c.kb));
        const std::array<int64_t, 2> in_stride{ input_layout_.strides[1], 1 }, out_stride{ a_mc, c.mb * c.kb };
        const std::array<int64_t, 4> out_size{ mc, kc_, c.mb, c.kb };
        const auto                   left = start < 0 ? -start : 0;
        if (dilation > 1) {
            std::array<sk::MemRef2D, 5>           destinations{};
            std::array<std::array<int64_t, 4>, 5> sizes{};
            for (int64_t r = 0; r < dilation; ++r) {
                destinations[r].ptr    = output + r * residue_bytes;
                destinations[r].stride = out_stride;
                sizes[r]               = out_size;
            }
            const auto & shuffle = detail::CeilDivide(left, dilation) > c.mb ? scalar_shuffle_ : shuffle_;
            shuffle(input, 0, in_stride, destinations.data(), { available, icg_ }, sizes.data(), { left, 0 }, dilation,
                    pad);
        } else if (left) {
            const auto & slide = left > c.mb ? scalar_slide_ : slide_;
            slide(input, 0, in_stride, output, 0, out_stride, { available, icg_ }, out_size, { left, 0 }, pad);
        } else {
            pack_(input, 0, in_stride, output, 0, out_stride, { available, icg_ }, out_size, pad);
        }
    }

    TensorLayout                 input_layout_, output_layout_;
    std::vector<SpineTensorInfo> specs_;
    SpineTensorInfo              output_;
    NativeKernelOptions          options_;
    ConvKernelConfig             config_;
    detail::AlgorithmEpilogue    epilogue_;
    detail::DenseSchedule        schedule_;
    std::string                  padding_algorithm_;
    bool                         dequant_{ false }, has_bias_{ false };
    int64_t                      shuffle_pad_bytes_{ 0 };
    int64_t ic_{ 0 }, oc_{ 0 }, icg_{ 0 }, n_{ 0 }, kc_{ 0 }, b_block_{ 0 }, b_row_{ 0 }, b_group_{ 0 };
    sk::spe_direct_conv1d_quantize_channel_function_def kernel1d_;
    sk::spe_direct_conv2d_function_def                  kernel2d_;
    sk::spe_pack_function_def                           pack_;
    sk::spe_pack_slide_function_def                     slide_, scalar_slide_;
    sk::spe_pack_slide_shuffle_function_def             shuffle_, scalar_shuffle_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConv1dDirectDispatch(const OperatorItem &                 item,
                                                            const std::vector<SpineTensorInfo> & inputs,
                                                            const SpineTensorInfo &              output,
                                                            const NativeKernelOptions &          options) {
    return std::make_unique<SpineConv1dDirectDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
