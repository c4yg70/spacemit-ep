// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_analysis.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "backend/default/impl/spine_compute_packed_kernels.h"
#include "core/core.h"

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
        packed_(config_, inputs, output, detail::PackedMatrixLayout::Source::Convolution),
        padding_algorithm_(item.GetStringAttribute("padding_algorithm", "EXPLICIT")) {
        if (config_.perm_inner) {
            SPINE_THROW_INVALID_ARGUMENT("expanded Conv MMT4D requires INT8 prepared operands");
        }
        epilogue_.Initialize(item, inputs, output.shape.back(), config_.groups, config_.nb);
        if (TensorBytes(inputs[5]) < size_t(Multiply(Multiply(packed_.kc, config_.kb), packed_.bytes))) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense requires an explicit aligned-K padding row");
        }
        matrix_kernel_ = detail::SelectMmt4dKernel(options.arch, inputs[0].dtype, output.dtype, config_.mb, config_.nb,
                                                   config_.kb, config_.perm_inner, epilogue_.flags);
        if (config_.kernel.size() != 2 || config_.groups != 1 || config_.paddings != core::SpineDims{ 0, 0, 0, 0 } ||
            config_.dilations != core::SpineDims{ 1, 1 } || config_.strides != core::SpineDims{ 2, 2 } ||
            inputs[0].shape.back() != 4) {
            SPINE_THROW_INVALID_ARGUMENT("expanded algorithm requires padded NHWC/C4 input and stride two");
        }
        expanded_pack_ = sk::get_spe_im2col_pack_2d_function_v2(
            options.arch, detail::PackTileLayout(inputs[0].dtype, config_.mb, config_.kb),
            { int(config_.kernel[0]), int(config_.kernel[1]) }, { 2, 2 }, { 1, 1 });
        if (!matrix_kernel_ || !expanded_pack_) {
            SPINE_THROW_INVALID_ARGUMENT("native packed dense artifact unavailable");
        }
    }

    std::string_view Name() const override { return "conv2d_expand_im2col_mmt4d_int8"; }

    size_t WorkspaceBytes() const override { return static_cast<size_t>(Multiply(worker_bytes_, schedule_.workers)); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        const auto next_config = detail::AlgorithmConfigForShape(item, inputs.at(0));
        if (padding_algorithm_ != item.GetStringAttribute("padding_algorithm", "EXPLICIT") ||
            !detail::SameAlgorithmConfig(config_, next_config, detail::AlgorithmRuntimePadding(item)) ||
            item.GetIntAttribute("epilogue") != epilogue_.flags || inputs[0].shape.size() != packed_.rank ||
            output.shape.size() != packed_.rank || inputs[0].shape.back() != packed_.ic ||
            output.shape.back() != packed_.oc) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense redispatch changes immutable selection");
        }
        epilogue_.CheckPreparedOperands(inputs, output);
        TensorBytes(inputs[0]);
        TensorBytes(output);
        const auto rank = config_.kernel.size();
        if (inputs[0].shape[0] != output.shape[0]) {
            SPINE_THROW_INVALID_ARGUMENT("packed Conv activation rank/batch mismatch");
        }
        in_spatial_  = { inputs[0].shape.begin() + 1, inputs[0].shape.end() - 1 };
        out_spatial_ = { output.shape.begin() + 1, output.shape.end() - 1 };
        for (size_t d = 0; d < rank; ++d) {
            const auto padded   = Add(Add(in_spatial_[d], next_config.paddings[d]), next_config.paddings[d + rank]);
            const auto extent   = Add(Multiply(config_.kernel[d] - 1, config_.dilations[d]), 1);
            const auto expected = padded < extent ? 0 : (padded - extent) / config_.strides[d] + 1;
            if (out_spatial_[d] != expected) {
                SPINE_THROW_INVALID_ARGUMENT("packed Conv output shape mismatch");
            }
        }
        const auto m     = Multiply(output.shape[0], detail::Product(out_spatial_));
        input_layout_    = detail::Layout(inputs[0]);
        output_layout_   = detail::Layout(output);
        // Score in pixels, as Default does, before rounding execution to full
        // output rows. Pricing a row as one pixel can move packed A out of TCM.
        schedule_        = {};
        schedule_.m      = m ? Multiply(output.shape[0], output.shape[1]) : 0;
        schedule_.n      = packed_.n;
        schedule_.k      = packed_.k;
        schedule_.groups = schedule_.group_teams = 1;
        schedule_.workers = schedule_.team_workers = options.workers;
        schedule_.mb                               = 1;
        schedule_.nb                               = config_.nb;
        schedule_.kb                               = config_.kb;
        schedule_.bias_bytes                       = Align(epilogue_.MetadataBytes());
        stage_h_ = stage_bytes_ = 0;
        if (m) {
            const SpineArchInfoDef arch{ options.arch };
            SPINE_EXPECT(options.shared_mem_bytes <= size_t(INT64_MAX), "expanded Conv TCM size overflow");
            const auto    capacity     = static_cast<int64_t>(options.shared_mem_bytes);
            const int64_t image_pixels = Multiply(output.shape[1], output.shape[2]);
            auto          a_size       = [&](int64_t pixels, int64_t) {
                // Score in pixels, pricing complete rows per image and scaling across batches.
                const auto full_images = pixels / image_pixels;
                const auto rem_pixels  = pixels % image_pixels;
                int64_t    bytes       = 0;
                if (full_images > 0) {
                    bytes = Multiply(full_images, Align(Multiply(CeilDivide(image_pixels, config_.mb), packed_.a_row)));
                }
                if (rem_pixels > 0 || full_images == 0) {
                    const auto rows = std::min(output.shape[1], std::max<int64_t>(1, rem_pixels / output.shape[2]));
                    bytes = Add(
                        bytes, Align(Multiply(CeilDivide(Multiply(rows, output.shape[2]), config_.mb), packed_.a_row)));
                }
                return bytes;
            };
            auto b_size = [&](int64_t channels, int64_t) {
                return Align(Multiply(CeilDivide(channels, config_.nb), packed_.b_row));
            };
            detail::DenseAnalysisOptions analysis_options;
            analysis_options.element_bytes = 1;
            analysis_options.ops_per_mnk   = 2.0;
            analysis_options.allow_a_cache = false;
            analysis_options.allow_nm      = false;
            detail::MatMulTileAnalysis analysis(
                m, packed_.n, Multiply(packed_.kc, config_.kb), options.workers, a_size, b_size, capacity,
                arch.fields.core_arch_id, [&](int64_t, int64_t) { return schedule_.bias_bytes; }, {}, analysis_options);
            detail::MatMulTileConfig tile{ config_.mb, config_.nb, config_.kb, 1, 1 };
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
            stage_bytes_ = Align(Multiply(Multiply(stage_h_, inputs[0].shape[2]), packed_.ic));
        }
        if (!output_layout_.Compact()) {
            schedule_.m_tile = 1;
        }
        if (m) {
            schedule_.bias_offset    = Add(schedule_.a_offset, schedule_.a_bytes);
            schedule_.a_cache_offset = Add(schedule_.bias_offset, schedule_.bias_bytes);
            schedule_.worker_bytes   = Align(Add(schedule_.a_cache_offset, schedule_.a_cache_bytes));
            const SpineArchInfoDef arch{ options.arch };
            schedule_.tcm = detail::PlaceDenseStorage(schedule_.a_bytes, schedule_.b_bytes, schedule_.bias_bytes,
                                                      options.shared_mem_bytes, arch.fields.core_arch_id);
        }
        worker_bytes_             = Add(schedule_.worker_bytes, stage_bytes_);
        schedule_.workspace_bytes = Multiply(worker_bytes_, schedule_.workers);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        detail::ValidateWorker(worker_id, worker_num, schedule_.workers);
        if (worker_num != schedule_.workers) {
            SPINE_THROW_INVALID_ARGUMENT("algorithm worker count mismatch");
        }
        const auto range = detail::GetDenseWorkerRange(schedule_, worker_id);
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= config_.groups) {
            return;
        }
        if ((input_layout_.count && !detail::BufferData(inputs[0])) || !detail::BufferData(inputs[1]) ||
            !detail::BufferData(outputs[0]) || !workspace || !detail::BufferData(inputs[5])) {
            SPINE_THROW_INVALID_ARGUMENT("missing prepared dense algorithm buffers");
        }
        auto *     scratch = static_cast<uint8_t *>(workspace) + worker_id * worker_bytes_;
        auto *     shared  = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const bool tcm     = detail::CanUseDenseTcm(schedule_.tcm, shared, context ? context->shared_buffer().size : 0);
        auto * a = tcm && schedule_.tcm.a_offset >= 0 ? shared + schedule_.tcm.a_offset : scratch + schedule_.a_offset;
        auto * b_tcm = tcm && schedule_.tcm.b_offset >= 0 ? shared + schedule_.tcm.b_offset : nullptr;
        for (int64_t g = range.group_begin; g < config_.groups; g += range.group_step) {
            auto * metadata = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                      scratch + schedule_.bias_offset;
            epilogue_.CopyGroup(metadata, g, inputs);
            int64_t previous_m = -1, previous_n = -1;
            auto    tile = [&](int64_t mi, int64_t ni) {
                auto       rows     = std::min(schedule_.m_tile, range.m_end - mi);
                auto       linear_m = mi;
                const auto batch    = mi / output_layout_.shape[1];
                rows                = std::min(rows, output_layout_.shape[1] - mi % output_layout_.shape[1]);
                linear_m            = mi * output_layout_.shape[2];
                rows *= output_layout_.shape[2];
                const auto cols = std::min(schedule_.n_tile, range.n_end - ni);
                if (mi != previous_m) {
                    const auto top = (mi % output_layout_.shape[1]) * config_.strides[0];
                    const auto input_rows =
                        (rows / output_layout_.shape[2] - 1) * config_.strides[0] + config_.kernel[0];
                    const auto   input_columns = (output_layout_.shape[2] - 1) * config_.strides[1] + config_.kernel[1];
                    const auto * source =
                        static_cast<const uint8_t *>(detail::BufferData(inputs[0])) + batch * input_layout_.strides[0];
                    // Both input paths contain the spatial padding already.
                    if (input_layout_.strides[2] == packed_.ic && rows % config_.mb == 0 &&
                        top + input_rows <= in_spatial_[0] && input_columns <= in_spatial_[1]) {
                        expanded_pack_(const_cast<uint8_t *>(source), 0, { input_layout_.strides[1], packed_.ic }, a, 0,
                                          { packed_.a_row, packed_.a_block }, in_spatial_.data(), out_spatial_.data(), 0,
                                          0, 0, 0, (mi % output_layout_.shape[1]) * output_layout_.shape[2], rows,
                                          detail::BufferData(inputs[5]));
                    } else {
                        // IME2's final partial MB reads complete windows. Give
                        // those unstored lanes initialized rows within this tile.
                        auto * stage = scratch + schedule_.worker_bytes;
                        spe_fill_n<1>(stage, stage_bytes_, detail::BufferData(inputs[5]));
                        const auto copy_h = std::min(stage_h_, in_spatial_[0] - top);
                        for (int64_t h = 0; h < copy_h; ++h) {
                            if (input_layout_.strides[2] == packed_.ic) {
                                spe_memcpy(stage + h * in_spatial_[1] * packed_.ic,
                                              source + (top + h) * input_layout_.strides[1], in_spatial_[1] * packed_.ic);
                            } else {
                                for (int64_t x = 0; x < in_spatial_[1]; ++x) {
                                    spe_memcpy(
                                        stage + (h * in_spatial_[1] + x) * packed_.ic,
                                        source + (top + h) * input_layout_.strides[1] + x * input_layout_.strides[2],
                                        packed_.ic);
                                }
                            }
                        }
                        // Exclude the guard rows from the kernel's logical window.
                        const int64_t in_shape[]{ input_rows, input_columns };
                        const int64_t out_shape[]{ rows / output_layout_.shape[2], output_layout_.shape[2] };
                        expanded_pack_(stage, 0, { in_spatial_[1] * packed_.ic, packed_.ic }, a, 0,
                                          { packed_.a_row, packed_.a_block }, in_shape, out_shape, 0, 0, 0, 0, 0, rows,
                                          detail::BufferData(inputs[5]));
                    }
                    previous_m = mi;
                }
                auto * b = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1]))) +
                           g * packed_.b_group + (ni / config_.nb) * packed_.b_row;
                if (b_tcm) {
                    if (ni != previous_n) {
                        spe_memcpy(b_tcm, b, CeilDivide(cols, config_.nb) * packed_.b_row);
                    }
                    b = b_tcm;
                }
                previous_n = ni;
                auto ep    = epilogue_.Bind(inputs, ni, config_.nb, metadata);
                matrix_kernel_(a, 0, { packed_.a_row, packed_.a_block }, b, 0, { packed_.b_row, packed_.b_block },
                                  detail::BufferData(outputs[0]),
                                  output_layout_.Offset(linear_m * packed_.oc + g * packed_.n + ni),
                                  { config_.mb * output_layout_.strides[2], output_layout_.strides[2] }, rows, cols,
                                  packed_.k, 0, 0, &ep);
                return rows / output_layout_.shape[2];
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
    const ConvKernelConfig              config_;
    const detail::PackedMatrixLayout    packed_;
    const std::string                   padding_algorithm_;
    detail::AlgorithmEpilogue           epilogue_;
    sk::spe_mmt4d_function_def          matrix_kernel_;
    sk::spe_im2col_pack_2d_function_def expanded_pack_;

    TensorLayout          input_layout_, output_layout_;
    detail::DenseSchedule schedule_;
    int64_t               worker_bytes_{ 0 };
    int64_t               stage_h_{ 0 }, stage_bytes_{ 0 };
    core::SpineDims       in_spatial_, out_spatial_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateConvExpandMmt4dDispatch(const OperatorItem &                 item,
                                                               const std::vector<SpineTensorInfo> & inputs,
                                                               const SpineTensorInfo &              output,
                                                               const NativeKernelOptions &          options) {
    detail::ValidatePackedDenseTypes(item, inputs, output);
    SPINE_EXPECT(inputs[0].dtype == core::dtype::kInt8, "expanded Conv MMT4D requires INT8 operands");
    return std::make_unique<SpineConvExpandMmt4dDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
