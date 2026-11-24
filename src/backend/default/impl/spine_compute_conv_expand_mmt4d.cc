// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
#ifdef __riscv_v
using sk::rvv::spe_fill_n;
#else
using sk::scalar::spe_fill_n;
#endif
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

class SpineConvExpandMmt4dDispatch final : public ComputeDispatch {
  public:
    SpineConvExpandMmt4dDispatch(const OperatorItem &                 item,
                                 const std::vector<SpineTensorInfo> & inputs,
                                 const SpineTensorInfo &              output,
                                 const NativeKernelOptions &          options) :
        config_(detail::AlgorithmConfigForShape(item, inputs.at(0))),
        specs_(inputs),
        output_(output),
        options_(options),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {
        if (inputs.size() < 6 || !item.HasInput(0) || !item.HasInput(1)) {
            SPINE_THROW_INVALID_ARGUMENT("native dense algorithm requires activation and packed weight");
        }
        if (inputs[0].dtype != core::dtype::kInt8 || inputs[1].dtype != core::dtype::kInt8 || config_.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("expanded Conv MMT4D requires INT8 prepared operands");
        }
        epilogue_.Initialize(item, inputs, output.shape.back(), config_.groups, config_.nb);
        bytes_                        = core::DTypeBytes(inputs[0].dtype);
        const auto &             type = detail::PointwiseType(inputs[0].dtype);
        const std::array<int, 3> block{ int(config_.mb), int(config_.nb), int(config_.kb) };
        matrix_kernel_ = sk::get_spe_mmt4d_quantize_function(
            options.arch, type, type, detail::PointwiseType(output.dtype), block, false, epilogue_.flags);
        if (config_.kernel.size() != 2 || config_.groups != 1 || config_.paddings != core::SpineDims{ 0, 0, 0, 0 } ||
            config_.dilations != core::SpineDims{ 1, 1 } || config_.strides != core::SpineDims{ 2, 2 } ||
            inputs[0].shape.back() != 4) {
            SPINE_THROW_INVALID_ARGUMENT("expanded algorithm requires padded NHWC/C4 input and stride two");
        }
        expanded_pack_ =
            sk::get_spe_im2col_pack_2d_function(options.arch, 1, 1, config_.mb, config_.kb,
                                                { int(config_.kernel[0]), int(config_.kernel[1]) }, { 2, 2 }, { 1, 1 });
        if (!matrix_kernel_ || !expanded_pack_) {
            SPINE_THROW_INVALID_ARGUMENT("native packed dense artifact unavailable");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "conv2d_expand_im2col_mmt4d_int8"; }

    size_t WorkspaceBytes() const override { return static_cast<size_t>(Multiply(worker_bytes_, options_.workers)); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto next_config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        if (padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(config_, next_config, detail::AlgorithmRuntimePadding(item)) ||
            item.GetIntAttribute("epilogue") != epilogue_.flags || options.arch != options_.arch ||
            options.vector_bits != options_.vector_bits || inputs.size() != specs_.size() ||
            inputs[0].dtype != specs_[0].dtype || output.dtype != output_.dtype ||
            inputs[0].shape.size() != specs_[0].shape.size() || output.shape.size() != output_.shape.size() ||
            inputs[0].shape.back() != specs_[0].shape.back() || output.shape.back() != output_.shape.back()) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes immutable selection");
        }
        for (size_t i = 1; i < inputs.size(); ++i) {
            if (inputs[i].dtype != specs_[i].dtype || inputs[i].shape != specs_[i].shape) {
                SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes prepared operand");
            }
        }
        config_ = next_config;
        TensorBytes(inputs[0]);
        TensorBytes(output);
        ic_ = inputs[0].shape.back();
        oc_ = output.shape.back();
        if (ic_ <= 0 || oc_ <= 0 || ic_ % config_.groups || oc_ % config_.groups) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense channel/group mismatch");
        }
        n_              = oc_ / config_.groups;
        icg_            = ic_ / config_.groups;
        const auto rank = config_.kernel.size();
        if (inputs[0].shape.size() != rank + 2 || output.shape.size() != rank + 2 ||
            inputs[0].shape[0] != output.shape[0]) {
            SPINE_THROW_INVALID_ARGUMENT("packed Conv activation rank/batch mismatch");
        }
        in_spatial_  = { inputs[0].shape.begin() + 1, inputs[0].shape.end() - 1 };
        out_spatial_ = { output.shape.begin() + 1, output.shape.end() - 1 };
        for (size_t d = 0; d < rank; ++d) {
            const auto padded   = Add(Add(in_spatial_[d], config_.paddings[d]), config_.paddings[d + rank]);
            const auto extent   = Add(Multiply(config_.kernel[d] - 1, config_.dilations[d]), 1);
            const auto expected = padded < extent ? 0 : (padded - extent) / config_.strides[d] + 1;
            if (out_spatial_[d] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("packed Conv output shape mismatch");
            }
        }
        k_        = Multiply(icg_, detail::Product(config_.kernel));
        input_m_  = detail::Product(in_spatial_);
        output_m_ = detail::Product(out_spatial_);
        m_        = Multiply(output.shape[0], output_m_);
        nc_       = CeilDivide(n_, config_.nb);
        kc_       = CeilDivide(k_, config_.kb);
        if (inputs[5].dtype != inputs[0].dtype ||
            TensorBytes(inputs[5]) < size_t(Multiply(Multiply(kc_, config_.kb), bytes_))) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense requires an explicit aligned-K padding row");
        }
        core::SpineDims expected{ nc_, kc_, config_.perm_inner ? config_.kb : config_.nb,
                                  config_.perm_inner ? config_.nb : config_.kb };
        expected.insert(expected.begin(), config_.groups);
        if (inputs[1].shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("native dense packed tensor layout mismatch");
        }
        TensorBytes(inputs[1]);
        a_block_         = Multiply(Multiply(config_.mb, config_.kb), bytes_);
        b_block_         = Multiply(Multiply(config_.nb, config_.kb), bytes_);
        a_row_           = Multiply(kc_, a_block_);
        b_row_           = Multiply(kc_, b_block_);
        b_group_         = Multiply(nc_, b_row_);
        input_layout_    = detail::Layout(inputs[0]);
        output_layout_   = detail::Layout(output);
        options_         = options;
        specs_[0]        = inputs[0];
        output_          = output;
        // Score in pixels, as Default does, before rounding execution to full
        // output rows. Pricing a row as one pixel can move packed A out of TCM.
        schedule_        = {};
        schedule_.m      = m_ ? Multiply(output.shape[0], output.shape[1]) : 0;
        schedule_.n      = n_;
        schedule_.k      = k_;
        schedule_.groups = schedule_.group_teams = 1;
        schedule_.workers = schedule_.team_workers = options.workers;
        schedule_.mb                               = 1;
        schedule_.nb                               = config_.nb;
        schedule_.kb                               = config_.kb;
        schedule_.bias_bytes                       = Align(epilogue_.MetadataBytes());
        stage_h_ = stage_bytes_ = 0;
        if (m_) {
            const SpineArchInfoDef arch{ options.arch };
            SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "expanded Conv TCM size overflow");
            const auto capacity = static_cast<int64_t>(options.shared_mem_bytes);
            auto       a_size   = [&](int64_t pixels, int64_t) {
                // Score in pixels, but price the complete rows execution packs.
                const auto rows = std::min(output.shape[1], std::max<int64_t>(1, pixels / output.shape[2]));
                return Align(Multiply(CeilDivide(Multiply(rows, output.shape[2]), config_.mb), a_row_));
            };
            auto b_size = [&](int64_t channels, int64_t) {
                return Align(Multiply(CeilDivide(channels, config_.nb), b_row_));
            };
            detail::MatMulTileAnalysis analysis(m_, n_, Multiply(kc_, config_.kb), options.workers, a_size, b_size,
                                                capacity, arch.fields.core_arch_id,
                                                [&](int64_t, int64_t) { return schedule_.bias_bytes; });
            detail::MatMulTileConfig   tile{ config_.mb, config_.nb, config_.kb, 1, 1 };
            analysis.BestTileConfig(tile);
            schedule_.m_tile        = std::min(output.shape[1], std::max<int64_t>(1, tile.m_tile / output.shape[2]));
            schedule_.n_tile        = tile.n_tile;
            schedule_.m_threads     = tile.m_thread;
            schedule_.n_threads     = tile.n_thread;
            const auto tile_pixels  = Multiply(schedule_.m_tile, output.shape[2]);
            schedule_.a_bytes       = a_size(tile_pixels, 0);
            schedule_.b_bytes       = b_size(schedule_.n_tile, 0);
            schedule_.a_offset      = 0;
            schedule_.a_cache_bytes = 0;
            schedule_.order         = detail::DenseLoopOrder::MN;
            schedule_.worker_bytes  = schedule_.a_bytes;
            const auto guarded_rows =
                CeilDivide(Multiply(CeilDivide(tile_pixels, config_.mb), config_.mb), output.shape[2]);
            stage_h_     = Add(Multiply(guarded_rows - 1, config_.strides[0]), config_.kernel[0]);
            stage_bytes_ = Align(Multiply(Multiply(stage_h_, inputs[0].shape[2]), ic_));
        }
        if (!output_layout_.Compact()) {
            schedule_.m_tile = 1;
        }
        if (m_) {
            schedule_.bias_offset    = Add(schedule_.a_offset, schedule_.a_bytes);
            schedule_.a_cache_offset = Add(schedule_.bias_offset, schedule_.bias_bytes);
            schedule_.worker_bytes   = Align(Add(schedule_.a_cache_offset, schedule_.a_cache_bytes));
            const SpineArchInfoDef arch{ options.arch };
            schedule_.tcm = detail::PlaceDenseStorage(schedule_.a_bytes, schedule_.b_bytes, schedule_.bias_bytes,
                                                      options.shared_mem_bytes, arch.fields.core_arch_id);
        }
        worker_bytes_             = Add(schedule_.worker_bytes, stage_bytes_);
        schedule_.workspace_bytes = Multiply(worker_bytes_, options_.workers);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, options_.workers);
        if (worker_num != options_.workers) {
            SPINE_THROW_INVALID_ARGUMENT("algorithm worker count mismatch");
        }
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= config_.groups) {
            return;
        }
        if ((TensorBytes(specs_[0]) && !detail::BufferData(inputs[0])) || !detail::BufferData(inputs[1]) ||
            !detail::BufferData(outputs[0]) || !workspace || !detail::BufferData(inputs[5])) {
            SPINE_THROW_INVALID_ARGUMENT("missing prepared dense algorithm buffers");
        }
        auto *     scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool tcm     = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto * a = tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * b_tcm         = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        const auto out_bytes = core::DTypeBytes(output_.dtype);
        for (int64_t g = range.group_begin; g < config_.groups; g += range.group_step) {
            auto * metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                      scratch + schedule_.bias_offset;
            epilogue_.CopyGroup(metadata, g, inputs);
            int64_t previous_m = -1, previous_n = -1;
            auto    tile = [&](int64_t mi, int64_t ni) {
                auto       rows     = std::min(schedule_.m_tile, range.m_end - mi);
                auto       linear_m = mi;
                const auto batch    = mi / output_.shape[1];
                rows                = std::min(rows, output_.shape[1] - mi % output_.shape[1]);
                linear_m            = mi * output_.shape[2];
                rows *= output_.shape[2];
                const auto cols = std::min(schedule_.n_tile, range.n_end - ni);
                if (mi != previous_m) {
                    const auto   top        = (mi % output_.shape[1]) * config_.strides[0];
                    const auto   input_rows = (rows / output_.shape[2] - 1) * config_.strides[0] + config_.kernel[0];
                    const auto   input_columns = (output_.shape[2] - 1) * config_.strides[1] + config_.kernel[1];
                    const auto * source =
                        static_cast<const uint8_t *>(detail::BufferData(inputs[0])) + batch * input_layout_.strides[0];
                    // Both input paths contain the spatial padding already.
                    if (input_layout_.strides[2] == ic_ && rows % config_.mb == 0 &&
                        top + input_rows <= in_spatial_[0] && input_columns <= in_spatial_[1]) {
                        expanded_pack_(const_cast<uint8_t *>(source), 0, { input_layout_.strides[1], ic_ }, a, 0,
                                          { a_row_, a_block_ }, in_spatial_.data(), out_spatial_.data(), 0, 0, 0, 0,
                                          (mi % output_.shape[1]) * output_.shape[2], rows, detail::BufferData(inputs[5]));
                    } else {
                        // IME2's final partial MB reads complete windows. Give
                        // those unstored lanes initialized rows within this tile.
                        auto * stage = scratch + schedule_.worker_bytes;
                        spe_fill_n<1>(stage, stage_bytes_, detail::BufferData(inputs[5]));
                        const auto copy_h = std::min(stage_h_, in_spatial_[0] - top);
                        for (int64_t h = 0; h < copy_h; ++h) {
                            if (input_layout_.strides[2] == ic_) {
                                spe_memcpy(stage + h * in_spatial_[1] * ic_,
                                              source + (top + h) * input_layout_.strides[1], in_spatial_[1] * ic_);
                            } else {
                                for (int64_t x = 0; x < in_spatial_[1]; ++x) {
                                    spe_memcpy(
                                        stage + (h * in_spatial_[1] + x) * ic_,
                                        source + (top + h) * input_layout_.strides[1] + x * input_layout_.strides[2],
                                        ic_);
                                }
                            }
                        }
                        // Exclude the guard rows from the kernel's logical window.
                        const int64_t in_shape[]{ input_rows, input_columns };
                        const int64_t out_shape[]{ rows / output_.shape[2], output_.shape[2] };
                        expanded_pack_(stage, 0, { in_spatial_[1] * ic_, ic_ }, a, 0, { a_row_, a_block_ }, in_shape,
                                          out_shape, 0, 0, 0, 0, 0, rows, detail::BufferData(inputs[5]));
                    }
                    previous_m = mi;
                }
                auto * b = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1]))) +
                           g * b_group_ + (ni / config_.nb) * b_row_;
                if (b_tcm) {
                    if (ni != previous_n) {
                        spe_memcpy(b_tcm, b, CeilDivide(cols, config_.nb) * b_row_);
                    }
                    b = b_tcm;
                }
                previous_n = ni;
                auto ep    = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                matrix_kernel_(a, 0, { a_row_, a_block_ }, b, 0, { b_row_, b_block_ }, detail::BufferData(outputs[0]),
                                  output_layout_.Offset(linear_m * oc_ + g * n_ + ni),
                                  { config_.mb * output_layout_.strides[2], output_layout_.strides[2] }, rows, cols, k_, 0,
                                  0, &ep);
                return rows / output_.shape[2];
            };
            for (auto m = range.m_begin; m < range.m_end;) {
                int64_t step = 0;
                for (auto n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                    step = tile(m, n);
                }
                m += step;
            }
        }
    }

  private:
    TensorLayout                 input_layout_, output_layout_;
    ConvKernelConfig             config_;
    std::vector<SpineTensorInfo> specs_;
    SpineTensorInfo              output_;
    NativeKernelOptions          options_;
    detail::AlgorithmEpilogue    epilogue_;
    std::string                  padding_algorithm_;
    int64_t                      bytes_, ic_, oc_, icg_, n_, k_, m_, nc_, kc_, input_m_, output_m_;
    int64_t               a_block_, b_block_, a_row_, b_row_, b_group_, worker_bytes_, stage_h_{ 0 }, stage_bytes_{ 0 };
    core::SpineDims       in_spatial_, out_spatial_;
    detail::DenseSchedule schedule_;
    decltype(sk::get_spe_im2col_pack_2d_function(0, 1, 1, 8, 8, { 3, 4 }, { 2, 2 }, { 1, 1 })) expanded_pack_;
    decltype(sk::get_spe_mmt4d_function(0, typeid(float), typeid(float), typeid(float), { 8, 16, 8 }, false, 0))
        matrix_kernel_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConvExpandMmt4dDispatch(const OperatorItem &                 item,
                                                               const std::vector<SpineTensorInfo> & inputs,
                                                               const SpineTensorInfo &              output,
                                                               const NativeKernelOptions &          options) {
    return std::make_unique<SpineConvExpandMmt4dDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
