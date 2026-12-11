// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/spine_binary_broadcast_schedule.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {

enum class CompareOp : uint8_t {
    kEqual,
    kGreater,
    kGreaterEqual,
    kLess,
    kLessEqual,
};

CompareOp ParseCompareOp(const std::string & kind) {
    if (kind == "pd_op.equal") {
        return CompareOp::kEqual;
    }
    if (kind == "pd_op.greater_than") {
        return CompareOp::kGreater;
    }
    if (kind == "pd_op.greater_equal") {
        return CompareOp::kGreaterEqual;
    }
    if (kind == "pd_op.less_than") {
        return CompareOp::kLess;
    }
    if (kind == "pd_op.less_equal") {
        return CompareOp::kLessEqual;
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported Default compare operation: {}", kind);
}

struct CmpEq {
    template <typename T> bool operator()(T a, T b) const noexcept { return a == b; }
};

struct CmpGt {
    template <typename T> bool operator()(T a, T b) const noexcept { return a > b; }
};

struct CmpGe {
    template <typename T> bool operator()(T a, T b) const noexcept { return a >= b; }
};

struct CmpLt {
    template <typename T> bool operator()(T a, T b) const noexcept { return a < b; }
};

struct CmpLe {
    template <typename T> bool operator()(T a, T b) const noexcept { return a <= b; }
};

struct CmpBoolEq {
    bool operator()(uint8_t a, uint8_t b) const noexcept { return (a != 0) == (b != 0); }
};

template <typename T> inline auto CompareValue(T value) noexcept {
    if constexpr (std::is_same_v<T, _spe_fp16_>) {
        return static_cast<float>(value);
    } else {
        return value;
    }
}

using CompareRectFn = void (*)(const void *,
                               const void *,
                               uint8_t *,
                               const detail::BinaryBroadcastSchedule::Rectangle &);

template <typename T, typename Cmp>
void RunCompareRect(const void *                                       lhs_raw,
                    const void *                                       rhs_raw,
                    uint8_t *                                          out_base,
                    const detail::BinaryBroadcastSchedule::Rectangle & rect) {
    const auto * lhs_base = static_cast<const T *>(lhs_raw);
    const auto * rhs_base = static_cast<const T *>(rhs_raw);
    const Cmp    cmp{};
    const bool   lhs_col_scalar = rect.lhs_cols == 1;
    const bool   rhs_col_scalar = rect.rhs_cols == 1;
    for (int64_t r = 0; r < rect.rows; ++r) {
        const T * a   = lhs_base + rect.lhs_offset + (rect.lhs_rows == 1 ? 0 : r * rect.lhs_pitch);
        const T * b   = rhs_base + rect.rhs_offset + (rect.rhs_rows == 1 ? 0 : r * rect.rhs_pitch);
        uint8_t * out = out_base + rect.output_offset + r * rect.output_pitch;
        if (!lhs_col_scalar && !rhs_col_scalar) {
            for (int64_t c = 0; c < rect.cols; ++c) {
                out[c] = cmp(CompareValue(a[c]), CompareValue(b[c])) ? 1 : 0;
            }
        } else if (!lhs_col_scalar && rhs_col_scalar) {
            const auto bv = CompareValue(b[0]);
            for (int64_t c = 0; c < rect.cols; ++c) {
                out[c] = cmp(CompareValue(a[c]), bv) ? 1 : 0;
            }
        } else if (lhs_col_scalar && !rhs_col_scalar) {
            const auto av = CompareValue(a[0]);
            for (int64_t c = 0; c < rect.cols; ++c) {
                out[c] = cmp(av, CompareValue(b[c])) ? 1 : 0;
            }
        } else {
            const uint8_t value = cmp(CompareValue(a[0]), CompareValue(b[0])) ? 1 : 0;
            std::memset(out, value, static_cast<size_t>(rect.cols));
        }
    }
}

template <typename T> CompareRectFn SelectCompareOp(CompareOp op) {
    switch (op) {
        case CompareOp::kEqual:
            return RunCompareRect<T, CmpEq>;
        case CompareOp::kGreater:
            return RunCompareRect<T, CmpGt>;
        case CompareOp::kGreaterEqual:
            return RunCompareRect<T, CmpGe>;
        case CompareOp::kLess:
            return RunCompareRect<T, CmpLt>;
        case CompareOp::kLessEqual:
            return RunCompareRect<T, CmpLe>;
    }
    SPINE_THROW_INVALID_ARGUMENT("unsupported Default compare operation");
}

CompareRectFn SelectCompareKernel(CompareOp op, DLDataType dtype) {
    switch (core::DTypeKey(dtype)) {
        case core::DTypeKey(core::dtype::kFloat32):
            return SelectCompareOp<float>(op);
        case core::DTypeKey(core::dtype::kFloat16):
            return SelectCompareOp<_spe_fp16_>(op);
        case core::DTypeKey(core::dtype::kFloat64):
            return SelectCompareOp<double>(op);
        case core::DTypeKey(core::dtype::kInt8):
            return SelectCompareOp<int8_t>(op);
        case core::DTypeKey(core::dtype::kUInt8):
            return SelectCompareOp<uint8_t>(op);
        case core::DTypeKey(core::dtype::kInt16):
            return SelectCompareOp<int16_t>(op);
        case core::DTypeKey(core::dtype::kUInt16):
            return SelectCompareOp<uint16_t>(op);
        case core::DTypeKey(core::dtype::kInt32):
            return SelectCompareOp<int32_t>(op);
        case core::DTypeKey(core::dtype::kUInt32):
            return SelectCompareOp<uint32_t>(op);
        case core::DTypeKey(core::dtype::kInt64):
            return SelectCompareOp<int64_t>(op);
        case core::DTypeKey(core::dtype::kUInt64):
            return SelectCompareOp<uint64_t>(op);
        case core::DTypeKey(core::dtype::kBool):
            SPINE_EXPECT(op == CompareOp::kEqual, "Default BOOL compare supports only Equal");
            return RunCompareRect<uint8_t, CmpBoolEq>;
        default:
            SPINE_THROW_INVALID_ARGUMENT("unsupported Default compare input dtype");
    }
}

DLDataType ByteStorageType(DLDataType dtype) {
    return dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype;
}

class SpineCompareDispatch final : public ComputeDispatch {
  public:
    SpineCompareDispatch(const std::string &         kind,
                         const SpineTensorInfo &     lhs,
                         const SpineTensorInfo &     rhs,
                         const SpineTensorInfo &     output,
                         const NativeKernelOptions & options) :
        kind_(kind),
        op_(ParseCompareOp(kind)),
        input_dtype_(lhs.dtype),
        output_dtype_(output.dtype),
        arch_(options.arch),
        kernel_(SelectCompareKernel(op_, input_dtype_)) {
        Schedule(lhs, rhs, output, options);
    }

    std::string_view Name() const override { return "compare"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateDataSlots(item, 2);
        SPINE_EXPECT(inputs.size() == 2 && item.OpType() == kind_ && options.arch == arch_,
                     "compare redispatch cannot change operation or kernel architecture");
        Schedule(inputs[0], inputs[1], output, options);
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *                          workspace,
             int64_t                         worker_id,
             int64_t                         worker_num,
             spert::Context *                context) const override {
        UNUSED_PARAMETER(workspace);
        UNUSED_PARAMETER(context);
        detail::ValidateWorker(worker_id, worker_num, workers_);
        int64_t       begin = detail::PartitionStart(schedule_.Count(), worker_id, worker_num);
        const int64_t end   = detail::PartitionStart(schedule_.Count(), worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        const void * lhs = detail::BufferData(inputs[0]);
        const void * rhs = detail::BufferData(inputs[1]);
        auto *       out = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(lhs && rhs && out, "missing Default compare binding");
        if (!bindings_validated_) {
            detail::ValidateElementwiseAlias(lhs, lhs_layout_, out, output_layout_, output_dtype_);
            detail::ValidateElementwiseAlias(rhs, rhs_layout_, out, output_layout_, output_dtype_);
        }
        while (begin < end) {
            const auto rect = schedule_.Slice(begin, end);
            kernel_(lhs, rhs, out, rect);
            begin += rect.rows * rect.cols;
        }
    }

  private:
    void Schedule(const SpineTensorInfo &     lhs,
                  const SpineTensorInfo &     rhs,
                  const SpineTensorInfo &     output,
                  const NativeKernelOptions & options) {
        detail::ValidateOptions(options);
        SPINE_EXPECT(lhs.dtype == input_dtype_ && rhs.dtype == input_dtype_ &&
                         ByteStorageType(output.dtype) == core::dtype::kUInt8 &&
                         ByteStorageType(output_dtype_) == core::dtype::kUInt8,
                     "Default compare dispatch dtype mismatch");
        TensorBytes(lhs);
        TensorBytes(rhs);
        TensorBytes(output);
        lhs_layout_    = detail::Layout(lhs);
        rhs_layout_    = detail::Layout(rhs);
        output_layout_ = detail::Layout(output);
        schedule_.ScheduleTensors(lhs, rhs, output);
        workers_ = options.workers;
    }

    std::string                     kind_;
    CompareOp                       op_;
    DLDataType                      input_dtype_, output_dtype_;
    uint64_t                        arch_;
    CompareRectFn                   kernel_{ nullptr };
    TensorLayout                    lhs_layout_, rhs_layout_, output_layout_;
    detail::BinaryBroadcastSchedule schedule_;
    int64_t                         workers_{ 1 };
};

}  // namespace

std::unique_ptr<ComputeDispatch> CreateCompareDispatch(const std::string &         kind,
                                                       const SpineTensorInfo &     lhs,
                                                       const SpineTensorInfo &     rhs,
                                                       const SpineTensorInfo &     output,
                                                       const NativeKernelOptions & options) {
    return std::make_unique<SpineCompareDispatch>(kind, lhs, rhs, output, options);
}

}  // namespace spacemit::operator_impl
