// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_compute_algorithm_common.h"
#include "backend/default/impl/spine_compute_dense_schedule.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
using detail::Add;
using detail::Align;
using detail::CeilDivide;
using detail::Multiply;

class SpineMatmulMmt4dConstantDispatch final : public ComputeDispatch {
  public:
    SpineMatmulMmt4dConstantDispatch(const OperatorItem &                 item,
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
        quantized_ = inputs[0].dtype == core::dtype::kInt8;
        if (inputs[1].dtype != inputs[0].dtype || (!quantized_ && inputs[0].dtype != output.dtype) ||
            (quantized_ && config_.perm_inner)) {
            SPINE_THROW_INVALID_ARGUMENT("native dense algorithm dtype/packing mismatch");
        }
        const bool dequant = quantized_ &&
                             (output.dtype == core::dtype::kFloat32 || output.dtype == core::dtype::kFloat16) &&
                             (item.GetIntAttribute("epilogue") & (1u << sk::spe_epilogue_type::DEQUANT));
        epilogue_.Initialize(item, inputs, output.shape.back(), config_.groups, config_.nb, dequant);
        bytes_                        = core::DTypeBytes(inputs[0].dtype);
        const auto &             type = detail::PointwiseType(inputs[0].dtype);
        const std::array<int, 3> block{ int(config_.mb), int(config_.nb), int(config_.kb) };
        if (quantized_) {
            matrix_kernel_ = sk::get_spe_mmt4d_quantize_function(
                options.arch, type, type, detail::PointwiseType(output.dtype), block, false, epilogue_.flags);
        } else if (config_.perm_inner) {
            matrix_kernel_ =
                sk::get_spe_mmt4d_transb_function(options.arch, type, type, type, block, false, epilogue_.flags);
        } else {
            matrix_kernel_ = sk::get_spe_mmt4d_function(options.arch, type, type, type, block, false, epilogue_.flags);
        }
        pack_ = sk::get_spe_pack_function(options.arch, bytes_, bytes_, config_.mb, config_.kb, false, false);
        if (!matrix_kernel_ || !pack_) {
            SPINE_THROW_INVALID_ARGUMENT("native constant MatMul MMT4D artifact unavailable");
        }
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override {
        return quantized_ ? "matmul_mmt4d_constant_int8" : "matmul_mmt4d_constant";
    }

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
        for (const size_t slot : { 6, 7 }) {
            if (slot < inputs.size() && item.HasInput(slot) && !item.IsConstantInput(slot)) {
                SPINE_EXPECT(detail::Layout(inputs[slot]).Compact(), "runtime dequant parameters must be compact");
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
        n_ = oc_ / config_.groups;
        if (config_.groups != 1 || output.shape.size() < 2 || inputs[0].shape.size() != output.shape.size() ||
            !std::equal(inputs[0].shape.begin(), inputs[0].shape.end() - 1, output.shape.begin())) {
            SPINE_THROW_INVALID_ARGUMENT("constant MatMul requires matching batch/row dimensions");
        }
        k_  = ic_;
        m_  = detail::Product({ output.shape.begin(), output.shape.end() - 1 });
        nc_ = CeilDivide(n_, config_.nb);
        kc_ = CeilDivide(k_, config_.kb);
        if (inputs[5].dtype != inputs[0].dtype ||
            TensorBytes(inputs[5]) < size_t(Multiply(Multiply(kc_, config_.kb), bytes_))) {
            SPINE_THROW_INVALID_ARGUMENT("packed dense requires an explicit aligned-K padding row");
        }
        core::SpineDims expected{ nc_, kc_, config_.perm_inner ? config_.kb : config_.nb,
                                  config_.perm_inner ? config_.nb : config_.kb };
        if (inputs[1].shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("native dense packed tensor layout mismatch");
        }
        TensorBytes(inputs[1]);
        a_block_       = Multiply(Multiply(config_.mb, config_.kb), bytes_);
        b_block_       = Multiply(Multiply(config_.nb, config_.kb), bytes_);
        a_row_         = Multiply(kc_, a_block_);
        b_row_         = Multiply(kc_, b_block_);
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        options_       = options;
        specs_[0]      = inputs[0];
        output_        = output;
        schedule_      = detail::MakeDenseSchedule(
            m_, n_, k_, config_.groups, bytes_, [&](int64_t, int64_t) { return epilogue_.MetadataBytes(); }, false,
            config_, options);
        if (!input_layout_.Compact() || !output_layout_.Compact()) {
            schedule_.a_cache_bytes = 0;
        }
        stage_offset_ = schedule_.worker_bytes;
        stage_bytes_  = input_layout_.Compact() ? 0 : Align(Multiply(Multiply(schedule_.m_tile, k_), bytes_));
        worker_bytes_ = Add(stage_offset_, stage_bytes_);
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
        if (range.m_begin == range.m_end || range.n_begin == range.n_end || range.group_begin >= 1) {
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
        auto *     metadata  = tcm && schedule_.tcm.bias_offset >= 0 ? shared + schedule_.tcm.bias_offset :
                                                                       scratch + schedule_.bias_offset;
        epilogue_.CopyGroup(metadata, 0, inputs);
        int64_t previous_m = -1, previous_n = -1;
        auto    tile = [&](int64_t mi, int64_t ni) {
            auto       rows         = std::min(schedule_.m_tile, output_layout_.RowRun(mi, range.m_end));
            auto       linear_m     = mi;
            const auto cols         = std::min(schedule_.n_tile, range.n_end - ni);
            const auto packed_bytes = Multiply(CeilDivide(rows, config_.mb), a_row_);
            if (mi != previous_m) {
                auto * cache = schedule_.a_cache_bytes ?
                                      scratch + schedule_.a_cache_offset +
                                       ((mi - range.m_begin) / schedule_.m_tile) * schedule_.a_bytes :
                                      nullptr;
                if (schedule_.a_cache_bytes && schedule_.order == detail::DenseLoopOrder::NM && ni != range.n_begin) {
                    spe_memcpy(a, cache, packed_bytes);
                } else {
                    const auto * x      = static_cast<const uint8_t *>(detail::BufferData(inputs[0]));
                    const void * source = x;
                    int64_t      offset = input_layout_.Offset(linear_m * ic_), stride = input_layout_.RowStride();
                    if (input_layout_.RowRun(linear_m, linear_m + rows) < rows) {
                        auto * stage = scratch + stage_offset_;
                        for (int64_t row = 0; row < rows; ++row) {
                            spe_memcpy(stage + row * k_ * bytes_, x + input_layout_.Offset((linear_m + row) * ic_),
                                          k_ * bytes_);
                        }
                        source = stage;
                        offset = 0;
                        stride = k_ * bytes_;
                    }
                    pack_(const_cast<void *>(source), offset, { stride, bytes_ }, a, 0, { a_row_, a_block_ },
                             { rows, k_ }, { CeilDivide(rows, config_.mb), kc_, config_.mb, config_.kb },
                             detail::BufferData(inputs[5]));
                    if (schedule_.a_cache_bytes) {
                        spe_memcpy(cache, a, packed_bytes);
                    }
                }
                previous_m = mi;
            }
            auto * b = const_cast<uint8_t *>(static_cast<const uint8_t *>(detail::BufferData(inputs[1]))) +
                       (ni / config_.nb) * b_row_;
            if (b_tcm) {
                if (ni != previous_n) {
                    spe_memcpy(b_tcm, b, CeilDivide(cols, config_.nb) * b_row_);
                }
                b = b_tcm;
            }
            previous_n = ni;
            auto ep    = epilogue_.Bind(inputs, ni, config_.nb, metadata);
            matrix_kernel_(a, 0, { a_row_, a_block_ }, b, 0, { b_row_, b_block_ }, detail::BufferData(outputs[0]),
                              output_layout_.Offset(linear_m * n_ + ni),
                              { config_.mb * output_layout_.RowStride(), output_layout_.RowStride() }, rows, cols, k_, 0,
                              0, &ep);
            return rows;
        };
        if (schedule_.order == detail::DenseLoopOrder::MN) {
            for (auto m = range.m_begin; m < range.m_end;) {
                int64_t step = 0;
                for (auto n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                    step = tile(m, n);
                }
                m += step;
            }
        } else {
            for (auto n = range.n_begin; n < range.n_end; n += schedule_.n_tile) {
                for (auto m = range.m_begin; m < range.m_end;) {
                    m += tile(m, n);
                }
            }
        }
    }

  private:
    TensorLayout                 input_layout_, output_layout_;
    int64_t                      stage_offset_{ 0 }, stage_bytes_{ 0 };
    ConvKernelConfig             config_;
    std::vector<SpineTensorInfo> specs_;
    SpineTensorInfo              output_;
    NativeKernelOptions          options_;
    detail::AlgorithmEpilogue    epilogue_;
    bool                         quantized_;
    std::string                  padding_algorithm_;
    int64_t                      bytes_, ic_, oc_, n_, k_, m_, nc_, kc_;
    int64_t                      a_block_, b_block_, a_row_, b_row_, worker_bytes_;
    detail::DenseSchedule        schedule_;
    sk::spe_pack_function_def    pack_;
    decltype(sk::get_spe_mmt4d_function(0, typeid(float), typeid(float), typeid(float), { 8, 16, 8 }, false, 0))
        matrix_kernel_;
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateMatmulMmt4dConstantDispatch(const OperatorItem &                 item,
                                                                   const std::vector<SpineTensorInfo> & inputs,
                                                                   const SpineTensorInfo &              output,
                                                                   const NativeKernelOptions &          options) {
    return std::make_unique<SpineMatmulMmt4dConstantDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
