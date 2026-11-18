// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/operator_item.h"
#include "core/cpu_utils.h"
#include "spert.hpp"

namespace spacemit::operator_impl {
namespace sk = mlir::speir::spekernel;

namespace {
// Preserve the legacy A100 three-buffer, 128-byte transpose tile contract.
constexpr int64_t kBlockBytes   = 128;
constexpr int64_t kBlockBuffers = 3;

class SpinePermuteDispatch final : public ComputeDispatch {
  public:
    SpinePermuteDispatch(const OperatorItem &            item,
                         const std::vector<TensorSpec> & inputs,
                         const TensorSpec &              output,
                         const NativeKernelOptions &     options) :
        from_(item.GetIntAttribute("from", -1)),
        to_(item.GetIntAttribute("to", -1)),
        dtype_(output.dtype),
        arch_(options.arch),
        vector_bits_(options.vector_bits) {
        bytes_ = core::SpineDTypeToBytes(dtype_);
        if (bytes_ != 1 && bytes_ != 2 && bytes_ != 4 && bytes_ != 8) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute requires a 1/2/4/8-byte element type");
        }
        permute_     = sk::get_spe_permute_function(arch_, bytes_);
        // IME specializations assume compact matrix tiles. Select the generic
        // RVV/scalar function now for arbitrary DDR row pitches and slices.
        ddr_permute_ = sk::get_spe_permute_function(detail::PreparationArch(arch_), bytes_);
        copy_        = sk::get_spe_memcpy2d_function(arch_, bytes_);
        // SPE has no 8-byte permute artifact; memcpy2d preserves its bit pattern.
        if (!copy_ || (bytes_ != 8 && (!permute_ || !ddr_permute_))) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute kernel unavailable");
        }
        block_elements_ = kBlockBytes / bytes_;
        block_bytes_    = block_elements_ * block_elements_ * bytes_;
        ReDispatch(item, inputs, output, options);
    }

    std::string_view Name() const override { return "permute_single_axis"; }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        detail::ValidateOptions(options);
        ValidateDataSlots(item, 1);
        if (inputs.size() != 1 || inputs[0].dtype != dtype_ || output.dtype != dtype_ ||
            item.GetIntAttribute("from", -1) != from_ || item.GetIntAttribute("to", -1) != to_ ||
            options.arch != arch_ || options.vector_bits != vector_bits_) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute redispatch cannot change kernel metadata");
        }
        const auto &  shape = inputs[0].shape;
        const int64_t rank  = shape.size();
        if (from_ < 0 || to_ < 0 || from_ >= rank || to_ >= rank) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute axis is outside the input rank");
        }
        auto       expected = shape;
        const auto moved    = expected[from_];
        expected.erase(expected.begin() + from_);
        expected.insert(expected.begin() + to_, moved);
        if (output.shape != expected) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute output shape mismatch");
        }
        const auto bytes = TensorBytes(inputs[0]);
        TensorBytes(output);
        if (bytes > static_cast<size_t>(INT64_MAX)) {
            SPINE_THROW_OVERFLOW("Default permute byte range overflow");
        }
        input_layout_           = detail::Layout(inputs[0]);
        output_layout_          = detail::Layout(output);
        mapped_strides_         = input_layout_.strides;
        const auto moved_stride = mapped_strides_[from_];
        mapped_strides_.erase(mapped_strides_.begin() + from_);
        mapped_strides_.insert(mapped_strides_.begin() + to_, moved_stride);
        physical_inner_ = 1;
        for (size_t d = output.shape.size(); d-- > 0;) {
            if (output.shape[d] > 1 && (mapped_strides_[d] != physical_inner_ * bytes_ ||
                                        output_layout_.strides[d] != physical_inner_ * bytes_)) {
                break;
            }
            physical_inner_ *= output.shape[d];
        }
        total_bytes_ = bytes;
        workers_     = options.workers;
        tiled_       = false;
        matrix_      = false;
        copy_only_   = from_ == to_;
        if (!total_bytes_ || copy_only_) {
            return;
        }
        auto product = [&](int64_t first, int64_t last) {
            return detail::Product(core::SpineDims(shape.begin() + first, shape.begin() + last));
        };
        batch_  = product(0, std::min(from_, to_));
        m_axes_ = n_axes_ = 1;
        if (from_ < to_) {
            m_ = shape[from_];
            if (to_ == rank - 1) {
                n_ = product(from_ + 1, rank);
            } else {
                m_axes_ = product(from_ + 1, to_);
                n_      = shape[to_];
                n_axes_ = product(to_ + 1, rank);
            }
        } else {
            n_ = shape[from_];
            if (from_ == rank - 1) {
                m_ = product(to_, from_);
            } else {
                m_      = shape[to_];
                m_axes_ = product(to_ + 1, from_);
                n_axes_ = product(from_ + 1, rank);
            }
        }
        // Moving a singleton endpoint is not enough if middle axes also move.
        copy_only_      = from_ < to_ ? (m_ == 1 || (m_axes_ == 1 && n_ == 1)) : (n_ == 1 || (m_ == 1 && m_axes_ == 1));
        input_m_stride_ = detail::Multiply(bytes_, detail::Multiply(n_, detail::Multiply(m_axes_, n_axes_)));
        batch_stride_   = detail::Multiply(input_m_stride_, m_);
        output_batch_stride_  = batch_stride_;
        output_m_stride_      = detail::Multiply(bytes_, n_axes_);
        output_m_axes_stride_ = detail::Multiply(output_m_stride_, detail::Multiply(n_, m_));
        output_n_stride_      = detail::Multiply(output_m_stride_, m_);
        if (from_ > to_) {
            output_m_axes_stride_ = bytes_ * n_axes_;
            output_m_stride_      = detail::Multiply(output_m_axes_stride_, m_axes_);
            output_n_stride_      = detail::Multiply(output_m_stride_, m_);
        }
        if (!copy_only_ && m_axes_ == 1 && n_axes_ == 1) {
            TensorLayout input_matrix, output_matrix;
            // A transpose does not require compact matrix rows. Prove that
            // the collapsed axes preserve both physical mappings, then retain
            // independent row and batch pitches for the existing native ABI.
            matrix_ = input_layout_.TryReshape({ batch_, m_, n_ }, dtype_, input_matrix) &&
                      output_layout_.TryReshape({ batch_, n_, m_ }, dtype_, output_matrix);
            if (matrix_) {
                input_m_stride_      = input_matrix.strides[1];
                batch_stride_        = input_matrix.strides[0];
                output_n_stride_     = output_matrix.strides[1];
                output_batch_stride_ = output_matrix.strides[0];
            }
        }
        const SpineArchInfoDef arch{ arch_ };
        tiled_ = matrix_ && bytes_ != 8 && arch.fields.core_arch_id == SpineCoreArchID::CoreArchA100 &&
                 options.shared_mem_bytes >= static_cast<size_t>(kBlockBuffers * block_bytes_) &&
                 n_ * bytes_ >= kBlockBytes && m_ * bytes_ >= kBlockBytes;
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
        UNUSED_PARAMETER(workspace);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        if (!total_bytes_) {
            return;
        }
        auto * input  = static_cast<uint8_t *>(detail::BufferData(inputs[0]));
        auto * output = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        if (!input || !output) {
            SPINE_THROW_INVALID_ARGUMENT("missing Default permute binding");
        }
        if ((!input_layout_.Compact() || !output_layout_.Compact()) && !matrix_) {
            SPINE_EXPECT(input != output || (copy_only_ && input_layout_.strides == output_layout_.strides),
                         "Default permute alias has incompatible mapping");
            if (input == output) {
                return;
            }
            SPINE_EXPECT(bindings_validated_ || !LayoutsOverlap(input, input_layout_.span, output, output_layout_.span),
                         "Default permute requires nonoverlapping storage");
            auto       begin = detail::PartitionStart(output_layout_.count, worker_id, worker_num);
            const auto end   = detail::PartitionStart(output_layout_.count, worker_id + 1, worker_num);
            while (begin < end) {
                int64_t source = 0, remaining = begin;
                for (size_t d = output_layout_.shape.size(); d-- > 0;) {
                    source += remaining % output_layout_.shape[d] * mapped_strides_[d];
                    remaining /= output_layout_.shape[d];
                }
                const auto length = std::min(end - begin, physical_inner_ - begin % physical_inner_);
                spe_memcpy(output + output_layout_.Offset(begin), input + source, length * bytes_);
                begin += length;
            }
            return;
        }
        if (input == output && copy_only_) {
            return;
        }
        if (!bindings_validated_ && LayoutsOverlap(input, input_layout_.span, output, output_layout_.span)) {
            SPINE_THROW_INVALID_ARGUMENT("Default permute requires non-overlapping storage");
        }
        if (copy_only_) {
            const auto begin = detail::PartitionStart(total_bytes_, worker_id, worker_num);
            const auto end   = detail::PartitionStart(total_bytes_, worker_id + 1, worker_num);
            if (end != begin) {
                spe_memcpy(output + begin, input + begin, end - begin);
            }
            return;
        }
        if (tiled_) {
            RunTiles(input, output, worker_id, worker_num, context);
        } else if (matrix_ && ddr_permute_) {
            RunMatrix(input, output, worker_id, worker_num);
        } else {
            RunGeneral(input, output, worker_id, worker_num);
        }
    }

  private:
    void RunTiles(uint8_t * input, uint8_t * output, int64_t worker, int64_t workers, spert::Context * context) const {
        auto *     tcm      = context ? static_cast<uint8_t *>(context->shared_buffer().data) : nullptr;
        const auto capacity = context ? context->shared_buffer().size : 0;
        if (!tcm || capacity < static_cast<size_t>(kBlockBuffers * block_bytes_) ||
            reinterpret_cast<uintptr_t>(tcm) % kBlockBytes != 0) {
            tcm = nullptr;
        }
        const auto m_blocks = detail::CeilDivide(m_, block_elements_),
                   n_blocks = detail::CeilDivide(n_, block_elements_);
        const auto tiles    = detail::Multiply(batch_, detail::Multiply(m_blocks, n_blocks));
        const auto end      = detail::PartitionStart(tiles, worker + 1, workers);
        for (auto tile = detail::PartitionStart(tiles, worker, workers); tile < end; ++tile) {
            const auto b    = tile / (m_blocks * n_blocks);
            const auto m    = (tile / n_blocks % m_blocks) * block_elements_;
            const auto n    = (tile % n_blocks) * block_elements_;
            const auto rows = std::min(block_elements_, m_ - m), columns = std::min(block_elements_, n_ - n);
            auto *     src = input + b * batch_stride_ + m * input_m_stride_ + n * bytes_;
            auto *     dst = output + b * output_batch_stride_ + n * output_n_stride_ + m * bytes_;
            if (tcm) {
                auto * transformed = tcm + block_bytes_;
                copy_(src, 0, input_m_stride_, tcm, 0, columns * bytes_, rows, columns);
                permute_(tcm, 0, { columns * bytes_, bytes_ }, transformed, 0, { rows * bytes_, bytes_ },
                         { rows, columns }, transformed + block_bytes_);
                copy_(transformed, 0, rows * bytes_, dst, 0, output_n_stride_, columns, rows);
            } else {
                // Keep tile ownership identical when a worker has no current TCM view.
                ddr_permute_(src, 0, { input_m_stride_, bytes_ }, dst, 0, { output_n_stride_, bytes_ },
                             { rows, columns }, nullptr);
            }
        }
    }

    void RunMatrix(uint8_t * input, uint8_t * output, int64_t worker, int64_t workers) const {
        int64_t b_start = 0, b_end = batch_, m_start = 0, m_end = m_, n_start = 0, n_end = n_;
        // Preserve batch-first distribution and the legacy cache-line heuristic.
        if (batch_ > 1) {
            b_start = detail::PartitionStart(batch_, worker, workers);
            b_end   = detail::PartitionStart(batch_, worker + 1, workers);
        } else if (output_n_stride_ / workers >= SPINE_CACHE_LINE) {
            m_start = detail::PartitionStart(m_, worker, workers);
            m_end   = detail::PartitionStart(m_, worker + 1, workers);
        } else {
            n_start = detail::PartitionStart(n_, worker, workers);
            n_end   = detail::PartitionStart(n_, worker + 1, workers);
        }
        if (m_start == m_end || n_start == n_end) {
            return;
        }
        for (auto b = b_start; b < b_end; ++b) {
            auto * src = input + b * batch_stride_ + m_start * input_m_stride_ + n_start * bytes_;
            auto * dst = output + b * output_batch_stride_ + n_start * output_n_stride_ + m_start * bytes_;
            ddr_permute_(src, 0, { input_m_stride_, bytes_ }, dst, 0, { output_n_stride_, bytes_ },
                         { m_end - m_start, n_end - n_start }, nullptr);
        }
    }

    void RunGeneral(uint8_t * input, uint8_t * output, int64_t worker, int64_t workers) const {
        // Flatten batch/m/n work, keeping consecutive n rows together for memcpy2d.
        // Each worker owns distinct output elements, even when workers exceed work.
        const auto work      = detail::Multiply(batch_, detail::Multiply(m_, n_));
        const auto end       = detail::PartitionStart(work, worker + 1, workers);
        const auto row_bytes = n_axes_ * bytes_;
        auto       index     = detail::PartitionStart(work, worker, workers);
        while (index < end) {
            const auto n = index % n_, m = index / n_ % m_, b = index / (m_ * n_);
            const auto rows = std::min(n_ - n, end - index);
            for (int64_t mi = 0; mi < m_axes_; ++mi) {
                auto * src = input + b * batch_stride_ + m * input_m_stride_ + (mi * n_ + n) * row_bytes;
                auto * dst = output + b * output_batch_stride_ + m * output_m_stride_ + n * output_n_stride_ +
                             mi * output_m_axes_stride_;
                copy_(src, 0, row_bytes, dst, 0, output_n_stride_, rows, n_axes_);
            }
            index += rows;
        }
    }

    TensorLayout                  input_layout_, output_layout_;
    core::SpineDims               mapped_strides_;
    int64_t                       physical_inner_{ 1 };
    const int64_t                 from_, to_;
    const core::SpineDType        dtype_;
    const uint64_t                arch_;
    const int64_t                 vector_bits_;
    sk::spe_permute_function_def  permute_{ nullptr }, ddr_permute_{ nullptr };
    sk::spe_memcpy2d_function_def copy_{ nullptr };
    int64_t                       bytes_{ 0 }, total_bytes_{ 0 }, workers_{ 1 };
    int64_t                       block_elements_{ 0 }, block_bytes_{ 0 };
    int64_t                       batch_{ 1 }, m_{ 1 }, n_{ 1 }, m_axes_{ 1 }, n_axes_{ 1 };
    int64_t                       input_m_stride_{ 0 }, batch_stride_{ 0 }, output_batch_stride_{ 0 };
    int64_t                       output_m_stride_{ 0 }, output_m_axes_stride_{ 0 }, output_n_stride_{ 0 };
    bool                          copy_only_{ false }, tiled_{ false }, matrix_{ false };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreatePermuteDispatch(const OperatorItem &            item,
                                                       const std::vector<TensorSpec> & inputs,
                                                       const TensorSpec &              output,
                                                       const NativeKernelOptions &     options) {
    return std::make_unique<SpinePermuteDispatch>(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
