// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include <array>

#include "backend/default/impl/native_kernel_utils.h"
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"
#include "paddle/phi_meta/core/dim_utils.h"
#include "spe_kernel_artifacts.h"
#include "spe_kernel_ext.h"

namespace spacemit::operator_impl {
namespace {
namespace ext       = mlir::speir::spekernel_ext;
namespace artifacts = cinn::backends;

using WhereKernel = decltype(&ext::scalar::spe_where_1d<1>);

template <size_t ElementBytes> WhereKernel WhereKernelFor(artifacts::SpeKernelArch arch) {
#if defined(SPINE_OPERATOR_IMPL_HAS_RVV)
    if (arch == artifacts::SpeKernelArch::kRvv) {
        return ext::rvv::spe_where_1d<ElementBytes>;
    }
#endif
    SPINE_EXPECT(arch == artifacts::SpeKernelArch::kScalar, "Where artifact unavailable");
    return ext::scalar::spe_where_1d<ElementBytes>;
}

WhereKernel SelectWhereKernel(uint64_t arch, int64_t element_bytes) {
    const auto ns = artifacts::SelectSpeWhere1dNs(arch, element_bytes);
    switch (element_bytes) {
        case 1:
            return WhereKernelFor<1>(ns.arch);
        case 2:
            return WhereKernelFor<2>(ns.arch);
        case 4:
            return WhereKernelFor<4>(ns.arch);
        case 8:
            return WhereKernelFor<8>(ns.arch);
        default:
            SPINE_THROW_INVALID_ARGUMENT("Where data width must be 1, 2, 4 or 8 bytes");
    }
}

DLDataType ByteStorageType(DLDataType dtype) {
    return dtype == core::dtype::kBool ? core::dtype::kUInt8 : dtype;
}

class WhereDispatch final : public ComputeDispatch {
  public:
    WhereDispatch(const SpineTensorInfo & output, const NativeKernelOptions & options) :
        arch_(options.arch),
        element_bytes_(core::DTypeBytes(output.dtype)),
        kernel_(SelectWhereKernel(arch_, element_bytes_)) {}

    std::string_view Name() const override { return "where"; }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        detail::ValidateOptions(options);
        SPINE_EXPECT(options.arch == arch_ && core::DTypeBytes(output.dtype) == element_bytes_,
                     "Where redispatch cannot change kernel architecture or element width");
        SPINE_EXPECT(inputs.size() == input_layouts_.size() && item.OutputCount() == 1,
                     "Where requires three inputs and one output");
        ValidateDataSlots(item, input_layouts_.size());
        // Source validation checks the logical types. An internal Cast can
        // produce kBool where an ORT boundary uses kUInt8 for the same BOOL.
        const auto data_type = ByteStorageType(output.dtype);
        SPINE_EXPECT(ByteStorageType(inputs[0].dtype) == core::dtype::kUInt8 &&
                         ByteStorageType(inputs[1].dtype) == data_type && ByteStorageType(inputs[2].dtype) == data_type,
                     "Where requires a byte mask and matching data storage types");
        const auto shape = phi::BroadcastDims(phi::BroadcastDims(inputs[0].shape, inputs[1].shape), inputs[2].shape);
        SPINE_EXPECT(output.shape == shape, "Where output shape must match the broadcast of all inputs");

        output_layout_ = detail::Layout(output);
        for (size_t slot = 0; slot < inputs.size(); ++slot) {
            input_layouts_[slot] = detail::Layout(inputs[slot]);
        }
        PrepareSpans();
        workers_ = options.workers;
    }

    void Run(const std::vector<DLTensor *> & inputs,
             std::vector<DLTensor *> &       outputs,
             void *,
             int64_t worker_id,
             int64_t worker_num,
             spert::Context *) const override {
        detail::ValidateWorker(worker_id, worker_num, workers_);
        auto       begin = detail::PartitionStart(output_layout_.count, worker_id, worker_num);
        const auto end   = detail::PartitionStart(output_layout_.count, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }

        const std::array<const uint8_t *, 3> sources{ static_cast<const uint8_t *>(detail::BufferData(inputs[0])),
                                                      static_cast<const uint8_t *>(detail::BufferData(inputs[1])),
                                                      static_cast<const uint8_t *>(detail::BufferData(inputs[2])) };
        auto *                               target = static_cast<uint8_t *>(detail::BufferData(outputs[0]));
        SPINE_EXPECT(sources[0] && sources[1] && sources[2] && target, "missing Where binding");
        if (!bindings_validated_) {
            for (size_t slot = 0; slot < sources.size(); ++slot) {
                detail::ValidateElementwiseAlias(sources[slot], input_layouts_[slot], target, output_layout_,
                                                 outputs[0]->dtype);
            }
        }

        while (begin < end) {
            const auto within = begin % span_elements_;
            auto       outer  = begin / span_elements_;
            Pitches    offsets{};
            for (size_t slot = 0; slot < offsets.size(); ++slot) {
                offsets[slot] = within * span_pitches_[slot];
            }
            for (const auto & axis : outer_axes_) {
                const auto index = outer % axis.extent;
                outer /= axis.extent;
                for (size_t slot = 0; slot < offsets.size(); ++slot) {
                    offsets[slot] += index * axis.pitches[slot];
                }
            }
            const auto length = std::min(end - begin, span_elements_ - within);
            kernel_(sources[0] + offsets[0], sources[1] + offsets[1], sources[2] + offsets[2], target + offsets[3],
                    length, !span_pitches_[0], !span_pitches_[1], !span_pitches_[2]);
            begin += length;
        }
    }

  private:
    using Pitches = std::array<int64_t, 4>;

    struct Axis {
        int64_t extent;
        Pitches pitches;
    };

    void PrepareSpans() {
        outer_axes_.clear();
        span_elements_ = 1;
        span_pitches_  = {};
        if (!output_layout_.count) {
            return;
        }

        const auto &  shape = output_layout_.shape;
        const Pitches compact_pitches{ 1, element_bytes_, element_bytes_, element_bytes_ };
        for (size_t axis = shape.size(); axis-- > 0;) {
            if (shape[axis] == 1) {
                continue;
            }
            Pitches pitches{};
            pitches.back() = output_layout_.strides[axis];
            for (size_t slot = 0; slot < input_layouts_.size(); ++slot) {
                const auto & layout  = input_layouts_[slot];
                const auto   leading = shape.size() - layout.shape.size();
                if (axis >= leading && layout.shape[axis - leading] != 1) {
                    pitches[slot] = layout.strides[axis - leading];
                }
            }

            // Each span input must remain contiguous or repeat a single value.
            // The first nonmatching pitch also fixes all axes further out.
            bool merge = outer_axes_.empty();
            for (size_t slot = 0; merge && slot < pitches.size(); ++slot) {
                const auto dense_pitch =
                    span_elements_ == 1 ? compact_pitches[slot] : span_elements_ * span_pitches_[slot];
                merge = pitches[slot] == dense_pitch || (span_elements_ == 1 && pitches[slot] == 0);
            }
            if (merge) {
                if (span_elements_ == 1) {
                    span_pitches_ = pitches;
                }
                span_elements_ *= shape[axis];
            } else {
                outer_axes_.push_back({ shape[axis], pitches });
            }
        }
    }

    const uint64_t              arch_;
    const int64_t               element_bytes_;
    const WhereKernel           kernel_;
    std::array<TensorLayout, 3> input_layouts_;
    TensorLayout                output_layout_;
    std::vector<Axis>           outer_axes_;
    Pitches                     span_pitches_{};
    int64_t                     span_elements_{ 1 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateWhereDispatch(const SpineTensorInfo &     output,
                                                     const NativeKernelOptions & options) {
    return std::make_unique<WhereDispatch>(output, options);
}
}  // namespace spacemit::operator_impl
