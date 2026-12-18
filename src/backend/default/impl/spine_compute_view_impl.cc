// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
class SpineViewDispatch final : public ComputeDispatch {
  public:
    SpineViewDispatch(const OperatorItem & item, const std::vector<SpineTensorInfo> & inputs, DLDataType dtype) :
        kind_(item.OpType()),
        dtype_(dtype),
        start_axis_(kind_ == "pd_op.flatten" ? item.GetIntAttribute("start_axis", 0) : 0),
        stop_axis_(kind_ == "pd_op.flatten" ? item.GetIntAttribute("stop_axis", -1) : -1),
        allow_zero_(kind_ == "pd_op.reshape" && item.GetBoolAttribute("allowzero", false)),
        parameter_input_(item.HasInput(1)),
        shape_derived_(kind_ == "pd_op.reshape" && parameter_input_ && !item.IsConstantInput(1)),
        argument_(ReadArgument(item, inputs)) {
        const auto bytes = core::DTypeBytes(dtype_);
        SPINE_EXPECT(bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8,
                     "Default view requires 1/2/4/8-byte elements");
    }

    std::string_view Name() const override { return std::string_view(kind_).substr(6); }

    void ReDispatch(const OperatorItem &                 item,
                    const std::vector<SpineTensorInfo> & inputs,
                    const SpineTensorInfo &              output,
                    const NativeKernelOptions &          options) override {
        ValidateDataSlots(item, parameter_input_ ? 2 : 1);
        detail::ValidateOptions(options);
        core::SpineDims expected;
        if (kind_ == "pd_op.flatten") {
            const auto rank = static_cast<int64_t>(inputs[0].shape.size());
            if (rank == 0) {
                if ((start_axis_ != 0 && start_axis_ != -1) || (stop_axis_ != 0 && stop_axis_ != -1)) {
                    SPINE_THROW_INVALID_ARGUMENT("Default scalar Flatten has an invalid axis range");
                }
                expected = { 1 };
            } else {
                const auto first = NormalizeAxis(start_axis_, rank), last = NormalizeAxis(stop_axis_, rank);
                if (first > last) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Flatten axis range is reversed");
                }
                expected.assign(inputs[0].shape.begin(), inputs[0].shape.begin() + first);
                expected.push_back(
                    detail::Product({ inputs[0].shape.begin() + first, inputs[0].shape.begin() + last + 1 }));
                expected.insert(expected.end(), inputs[0].shape.begin() + last + 1, inputs[0].shape.end());
            }
        } else if (kind_ == "pd_op.reshape") {
            if (shape_derived_) {
                SPINE_EXPECT(!item.HasAttribute("shape") && inputs.size() == 2 &&
                                 inputs[1].shape == core::SpineDims{ static_cast<int64_t>(output.shape.size()) },
                             "Default shape-derived Reshape requires its integer shape vector");
                // Bound inference validated this frame's target before layout
                // planning. Reinterpreting final zero extents would copy axes twice.
                expected = output.shape;
            } else {
                expected = ReshapeShape(inputs[0].shape);
            }
        } else if (kind_ == "pd_op.assign") {
            expected = inputs[0].shape;
        } else {
            expected = AxesShape(inputs[0].shape);
        }
        if (output.shape != expected || TensorBytes(inputs[0]) != TensorBytes(output)) {
            SPINE_THROW_INVALID_ARGUMENT("Default view requires matching logical geometry");
        }
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        same_mapping_  = input_layout_.SameMapping(output_layout_, dtype_);
        count_         = detail::Product(output.shape);
        workers_       = options.workers;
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
        const auto begin = detail::PartitionStart(count_, worker_id, worker_num);
        const auto end   = detail::PartitionStart(count_, worker_id + 1, worker_num);
        if (begin == end) {
            return;
        }
        if (!detail::BufferData(inputs[0]) || !detail::BufferData(outputs[0])) {
            SPINE_THROW_INVALID_ARGUMENT("Default view requires non-null bindings");
        }
        if (detail::BufferData(inputs[0]) == detail::BufferData(outputs[0]) && same_mapping_) {
            return;
        }
        SPINE_EXPECT(bindings_validated_ || !LayoutsOverlap(detail::BufferData(inputs[0]), input_layout_.span,
                                                            detail::BufferData(outputs[0]), output_layout_.span),
                     "Default view bindings must be disjoint or exactly aliased");
        detail::CopyPhysicalRange(detail::BufferData(inputs[0]), input_layout_, begin, detail::BufferData(outputs[0]),
                                  output_layout_, begin, end - begin);
    }

  private:
    static int64_t NormalizeAxis(int64_t axis, int64_t rank) {
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            SPINE_THROW_INVALID_ARGUMENT("Default view axis outside tensor rank");
        }
        return axis;
    }

    core::SpineDims ReadArgument(const OperatorItem & item, const std::vector<SpineTensorInfo> & inputs) const {
        if (kind_ == "pd_op.flatten" || kind_ == "pd_op.assign") {
            ValidateDataSlots(item, 1);
            return {};
        }
        if (shape_derived_) {
            return {};
        }
        const char * name = kind_ == "pd_op.reshape" ? "shape" : "axis";
        if (!parameter_input_) {
            if (kind_ != "pd_op.squeeze" && !item.HasAttribute(name)) {
                SPINE_THROW_INVALID_ARGUMENT("Default view is missing its immutable shape/axis parameter");
            }
            return item.GetIntsAttribute(name);
        }
        if (item.HasAttribute(name) || inputs.size() < 2 || !item.IsConstantInput(1) || inputs[1].shape.size() != 1) {
            SPINE_THROW_INVALID_ARGUMENT("Default view requires one immutable integer parameter vector");
        }
        TensorBytes(inputs[1]);
        const auto & view = item.GetInput(1);
        if (view.ndim != 1 || (inputs[1].shape[0] && !view.data)) {
            SPINE_THROW_INVALID_ARGUMENT("Default view parameter vector has no storage");
        }
        // OperatorItem validates immutable storage and metadata on every bind.
        core::SpineDims argument(inputs[1].shape[0]);
        for (size_t i = 0; i < argument.size(); ++i) {
            argument[i] = inputs[1].dtype == core::dtype::kInt64 ? static_cast<const int64_t *>(view.data)[i] :
                                                                   static_cast<const int32_t *>(view.data)[i];
        }
        return argument;
    }

    core::SpineDims AxesShape(const core::SpineDims & input) const {
        auto       axes    = argument_;
        const bool squeeze = kind_ == "pd_op.squeeze";
        const auto rank    = static_cast<int64_t>(input.size() + (squeeze ? 0 : axes.size()));
        for (auto & axis : axes) {
            axis = NormalizeAxis(axis, rank);
        }
        std::sort(axes.begin(), axes.end());
        if (std::adjacent_find(axes.begin(), axes.end()) != axes.end()) {
            SPINE_THROW_INVALID_ARGUMENT("Default view has duplicate axes");
        }
        if (squeeze && axes.empty()) {
            for (size_t i = 0; i < input.size(); ++i) {
                if (input[i] == 1) {
                    axes.push_back(static_cast<int64_t>(i));
                }
            }
        }
        auto expected = input;
        if (squeeze) {
            for (auto it = axes.rbegin(); it != axes.rend(); ++it) {
                if (input[*it] != 1) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Squeeze axis must have extent one");
                }
                expected.erase(expected.begin() + *it);
            }
        } else {
            for (auto axis : axes) {
                expected.insert(expected.begin() + axis, 1);
            }
        }
        return expected;
    }

    core::SpineDims ReshapeShape(const core::SpineDims & input) const {
        auto    expected = argument_;
        int64_t inferred = -1;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (expected[i] == 0 && !allow_zero_) {
                if (i >= input.size()) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Reshape zero axis exceeds input rank");
                }
                expected[i] = input[i];
            }
            if (expected[i] == -1) {
                if (inferred >= 0) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Reshape has multiple inferred axes");
                }
                inferred    = i;
                expected[i] = 1;
            }
        }
        auto numerator = input, denominator = expected;
        if (inferred >= 0 && !allow_zero_) {
            for (size_t i = 0; i < argument_.size(); ++i) {
                if (argument_[i] == 0) {
                    numerator[i] = denominator[i] = 1;
                }
            }
        }
        const auto known = detail::Product(denominator), count = detail::Product(numerator);
        if (inferred >= 0) {
            if (known == 0 || count % known) {
                SPINE_THROW_INVALID_ARGUMENT("Default Reshape cannot infer target extent");
            }
            expected[inferred] = count / known;
        } else if (known != count) {
            SPINE_THROW_INVALID_ARGUMENT("Default Reshape changes element count");
        }
        return expected;
    }

    const std::string     kind_;
    const DLDataType      dtype_;
    const int64_t         start_axis_, stop_axis_;
    const bool            allow_zero_, parameter_input_, shape_derived_;
    const core::SpineDims argument_;

    TensorLayout input_layout_, output_layout_;
    bool         same_mapping_{ false };
    int64_t      count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateViewDispatch(const OperatorItem &                 item,
                                                    const std::vector<SpineTensorInfo> & inputs,
                                                    const SpineTensorInfo &              output,
                                                    const NativeKernelOptions &) {
    if (item.HasInput(1) &&
        (inputs.size() < 2 || (inputs[1].dtype != core::dtype::kInt64 && inputs[1].dtype != core::dtype::kInt32))) {
        SPINE_THROW_INVALID_ARGUMENT("Default view requires an integer shape or axis vector");
    }
    return std::make_unique<SpineViewDispatch>(item, inputs, output.dtype);
}
}  // namespace spacemit::operator_impl
