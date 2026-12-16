// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/impl/spine_physical_row_schedule.h"
#include "backend/default/impl/spine_pointwise_view.h"
#include "core/core.h"

namespace spacemit::operator_impl::detail {
class PointwiseTcmStaging {
  public:
    PointwiseTcmStaging(DLDataType dtype, const NativeKernelOptions & options, bool eligible = true) :
        bytes_(core::DTypeBytes(dtype)),
        row_limit_bytes_(eligible ? RowLimit(options) : 0),
        // Bind the optional copy independently of the first frame's TCM budget.
        copy_(row_limit_bytes_ ? mlir::speir::spekernel::get_spe_memcpy2d_function(options.arch, bytes_) : nullptr) {}

    void Schedule(const NativeKernelOptions & options, bool enabled = true) {
        capacity_ = enabled && copy_ ? options.shared_mem_bytes : 0;
    }

    // Staging only compacts rectangles whose broadcasts and widths are
    // unchanged. The same typed ABI adapter serves both execution paths.
    template <class Kernel, class... Args>
    void ComputeUnary(Kernel                                 kernel,
                      const PhysicalRowSchedule::Rectangle & rect,
                      const void *                           input,
                      void *                                 output,
                      spert::Context *                       context,
                      Args... args) const {
        const auto staged = RunUnary(rect, output, context, [&](int64_t offset, void * scratch, int64_t count) {
            const auto pitch = count * bytes_;
            CallUnary2D(kernel, { input, offset, pitch }, { scratch, 0, pitch }, 1, count, args...);
        });
        if (!staged) {
            CallUnary2D(kernel, { input, rect.input_offset, rect.input_pitch },
                        { output, rect.output_offset, rect.output_pitch }, rect.rows, rect.columns, args...);
        }
    }

    template <class Kernel, class... Args>
    void ComputeBinary(Kernel                                     kernel,
                       const BinaryBroadcastSchedule::Rectangle & rect,
                       void *                                     lhs,
                       void *                                     rhs,
                       void *                                     output,
                       spert::Context *                           context,
                       Args... args) const {
        const auto staged =
            RunBinary(rect, lhs, rhs, output, context, [&](void * a, void * b, void * scratch, int64_t count) {
                const auto pitch = count * bytes_;
                CallBinary2D(kernel, { a, 0, pitch }, { b, 0, pitch }, { scratch, 0, pitch }, 1, count, 1, count,
                             args...);
            });
        if (!staged) {
            CallBinary2D(kernel, InputView::FromElements(lhs, rect.lhs_offset, rect.lhs_pitch, bytes_),
                         InputView::FromElements(rhs, rect.rhs_offset, rect.rhs_pitch, bytes_),
                         OutputView::FromElements(output, rect.output_offset, rect.output_pitch, bytes_), rect.lhs_rows,
                         rect.lhs_cols, rect.rhs_rows, rect.rhs_cols, args...);
        }
    }

    template <typename Compute>
    bool RunUnary(const PhysicalRowSchedule::Rectangle & rectangle,
                  void *                                 output,
                  spert::Context *                       context,
                  Compute                                compute) const {
        const auto row_bytes = rectangle.columns * bytes_;
        if (!capacity_ || !context || rectangle.rows < 2 || row_bytes > row_limit_bytes_ ||
            rectangle.input_pitch != row_bytes || rectangle.output_pitch <= row_bytes) {
            return false;
        }
        const auto scratch = context->shared_buffer();
        if (!scratch) {
            return false;
        }
        const auto rows_per_chunk =
            static_cast<int64_t>(std::min(size_t(rectangle.rows), std::min(capacity_, scratch.size) / row_bytes));
        if (rows_per_chunk < 2) {
            return false;
        }
        for (int64_t row = 0; row < rectangle.rows;) {
            const auto rows = std::min(rows_per_chunk, rectangle.rows - row);
            compute(rectangle.input_offset + row * row_bytes, scratch.data, rows * rectangle.columns);
            copy_(scratch.data, 0, row_bytes, output, rectangle.output_offset + row * rectangle.output_pitch,
                  rectangle.output_pitch, rows, rectangle.columns);
            row += rows;
        }
        return true;
    }

    template <typename Compute>
    bool RunBinary(const BinaryBroadcastSchedule::Rectangle & rectangle,
                   void *                                     lhs,
                   void *                                     rhs,
                   void *                                     output,
                   spert::Context *                           context,
                   Compute                                    compute) const {
        const auto row_bytes = rectangle.cols * bytes_;
        if (!capacity_ || !context || rectangle.rows < 2 || row_bytes > row_limit_bytes_ ||
            rectangle.lhs_rows != rectangle.rows || rectangle.rhs_rows != rectangle.rows ||
            rectangle.lhs_cols != rectangle.cols || rectangle.rhs_cols != rectangle.cols) {
            return false;
        }
        const bool    gather_lhs     = rectangle.lhs_pitch > rectangle.cols;
        const bool    gather_rhs     = rectangle.rhs_pitch > rectangle.cols;
        const bool    scatter_output = rectangle.output_pitch > rectangle.cols;
        const int64_t buffers        = gather_lhs + gather_rhs + scatter_output;
        if (!buffers) {
            return false;
        }
        const auto scratch = context->shared_buffer();
        if (!scratch) {
            return false;
        }
        const auto rows_per_chunk = static_cast<int64_t>(
            std::min(size_t(rectangle.rows), std::min(capacity_, scratch.size) / (row_bytes * buffers)));
        if (rows_per_chunk < 2) {
            return false;
        }
        for (int64_t row = 0; row < rectangle.rows;) {
            const auto rows  = std::min(rows_per_chunk, rectangle.rows - row);
            auto *     next  = static_cast<uint8_t *>(scratch.data);
            // Compact operands can participate directly in the flat call.
            const auto input = [&](void * data, int64_t offset, int64_t pitch, bool gather) -> void * {
                const auto byte_offset = (offset + row * pitch) * bytes_;
                if (!gather) {
                    return static_cast<uint8_t *>(data) + byte_offset;
                }
                auto * tile = next;
                next += rows * row_bytes;
                copy_(data, byte_offset, pitch * bytes_, tile, 0, row_bytes, rows, rectangle.cols);
                return tile;
            };
            void *     left          = input(lhs, rectangle.lhs_offset, rectangle.lhs_pitch, gather_lhs);
            void *     right         = input(rhs, rectangle.rhs_offset, rectangle.rhs_pitch, gather_rhs);
            const auto output_offset = (rectangle.output_offset + row * rectangle.output_pitch) * bytes_;
            void *     target        = scatter_output ? next : static_cast<uint8_t *>(output) + output_offset;
            compute(left, right, target, rows * rectangle.cols);
            if (scatter_output) {
                copy_(target, 0, row_bytes, output, output_offset, rectangle.output_pitch * bytes_, rows,
                      rectangle.cols);
            }
            row += rows;
        }
        return true;
    }

  private:
    static int64_t RowLimit(const NativeKernelOptions & options) {
        const SpineArchInfoDef arch{ options.arch };
        const bool k1 = arch.fields.core_arch_id == SpineCoreArchID::CoreArchA60 && options.vector_bits == 256;
        const bool k3 = arch.fields.core_arch_id == SpineCoreArchID::CoreArchA100 && options.vector_bits == 1024;
        // Use the measured pointwise limit of one vector register.
        return (k1 || k3) && HasNativeCore(arch.fields.core_arch_id) ? options.vector_bits / 8 : 0;
    }

    static bool HasNativeCore(SpineCoreArchID target) {
        // The generic runtime can advertise either device's core and VLEN.
        static const auto cores = [] {
            std::vector<SpineCoreInfo> detected;
            SpineCoreInfo::GetSpineCoreInfo(detected);
            return detected;
        }();
        return std::any_of(cores.begin(), cores.end(), [target](const auto & core) {
            const auto id = core.arch_info.fields.core_arch_id;
            return id == target || (target == SpineCoreArchID::CoreArchA60 && id == SpineCoreArchID::CoreArchX60);
        });
    }

    const int64_t                                           bytes_, row_limit_bytes_;
    const mlir::speir::spekernel::spe_memcpy2d_function_def copy_;
    size_t                                                  capacity_{ 0 };
};
}  // namespace spacemit::operator_impl::detail
