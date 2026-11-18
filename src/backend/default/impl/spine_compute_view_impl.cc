// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/impl/tensor_copy_utils.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {
enum class ViewKind { Flatten, Reshape, Squeeze, Unsqueeze, Assign };

class SpineViewDispatch final : public ComputeDispatch {
  public:
    explicit SpineViewDispatch(ViewKind kind) : kind_(kind) {}

    std::string_view Name() const override {
        switch (kind_) {
            case ViewKind::Flatten:
                return "flatten";
            case ViewKind::Reshape:
                return "reshape";
            case ViewKind::Squeeze:
                return "squeeze";
            case ViewKind::Unsqueeze:
                return "unsqueeze";
            case ViewKind::Assign:
                return "assign";
        }
        SPINE_THROW_INVALID_ARGUMENT("Default unknown view operation");
    }

    void ReDispatch(const OperatorItem &            item,
                    const std::vector<TensorSpec> & inputs,
                    const TensorSpec &              output,
                    const NativeKernelOptions &     options) override {
        const bool parameter = kind_ == ViewKind::Reshape || kind_ == ViewKind::Squeeze || kind_ == ViewKind::Unsqueeze;
        ValidateDataSlots(item, parameter && item.HasInput(1) ? 2 : 1);
        detail::ValidateOptions(options);
        if (inputs.empty() || inputs[0].dtype != output.dtype) {
            SPINE_THROW_INVALID_ARGUMENT("Default view dtype mismatch");
        }
        TensorBytes(inputs[0]);
        TensorBytes(output);
        core::SpineDims expected;
        if (kind_ == ViewKind::Flatten) {
            const auto start = item.GetIntAttribute("start_axis", 0);
            const auto stop  = item.GetIntAttribute("stop_axis", -1);
            if (initialized_ && (start != start_axis_ || stop != stop_axis_)) {
                SPINE_THROW_INVALID_ARGUMENT("Default Flatten redispatch changes axis range");
            }
            start_axis_     = start;
            stop_axis_      = stop;
            const auto rank = static_cast<int64_t>(inputs[0].shape.size());
            if (rank == 0) {
                if ((start != 0 && start != -1) || (stop != 0 && stop != -1)) {
                    SPINE_THROW_INVALID_ARGUMENT("Default scalar Flatten has an invalid axis range");
                }
                expected = { 1 };
            } else {
                const auto first = NormalizeAxis(start, rank), last = NormalizeAxis(stop, rank);
                if (first > last) {
                    SPINE_THROW_INVALID_ARGUMENT("Default Flatten axis range is reversed");
                }
                expected.assign(inputs[0].shape.begin(), inputs[0].shape.begin() + first);
                expected.push_back(
                    detail::Product({ inputs[0].shape.begin() + first, inputs[0].shape.begin() + last + 1 }));
                expected.insert(expected.end(), inputs[0].shape.begin() + last + 1, inputs[0].shape.end());
            }
        } else if (kind_ == ViewKind::Reshape) {
            const bool allow_zero = item.GetBoolAttribute("allowzero", false);
            if (initialized_ && allow_zero != allow_zero_) {
                SPINE_THROW_INVALID_ARGUMENT("Default Reshape redispatch changes allowzero");
            }
            allow_zero_      = allow_zero;
            const auto shape = item.GetShapeDerivedInput(1);
            if (initialized_ && shape.has_value() != shape_derived_) {
                SPINE_THROW_INVALID_ARGUMENT("Default Reshape redispatch changes its shape source");
            }
            shape_derived_ = shape.has_value();
            if (shape) {
                SPINE_EXPECT(item.HasInput(1) && !item.HasAttribute("shape") && inputs.size() == 2 &&
                                 inputs[1].dtype == core::SpineDType::kInt64 &&
                                 inputs[1].shape == core::SpineDims{ static_cast<int64_t>(shape->size()) },
                             "Default shape-derived Reshape requires its Shape64 integer vector");
                // Shape64 has not executed yet. Its source's current inferred
                // type provides geometry without reading a stale runtime buffer.
                expected = *shape;
                for (size_t i = 0; i < expected.size(); ++i) {
                    if (!allow_zero_ && expected[i] == 0) {
                        SPINE_EXPECT(i < inputs[0].shape.size(), "Default Reshape zero axis exceeds input rank");
                        expected[i] = inputs[0].shape[i];
                    }
                }
            } else {
                ReadArgument(item, inputs, "shape", true);
                expected = ReshapeShape(inputs[0].shape);
            }
        } else if (kind_ == ViewKind::Assign) {
            expected = inputs[0].shape;
        } else {
            ReadArgument(item, inputs, "axis", kind_ == ViewKind::Unsqueeze);
            expected = AxesShape(inputs[0].shape);
        }
        const auto bytes = core::SpineDTypeToBytes(output.dtype);
        if (output.shape != expected || TensorBytes(inputs[0]) != TensorBytes(output) ||
            (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8)) {
            SPINE_THROW_INVALID_ARGUMENT("Default view requires matching logical geometry and 1/2/4/8-byte elements");
        }
        if (initialized_ && dtype_ != output.dtype) {
            SPINE_THROW_INVALID_ARGUMENT("Default view redispatch changes dtype");
        }
        initialized_   = true;
        dtype_         = output.dtype;
        bytes_         = bytes;
        input_layout_  = detail::Layout(inputs[0]);
        output_layout_ = detail::Layout(output);
        same_mapping_  = input_layout_.SameMapping(output_layout_, dtype_);
        count_         = detail::Product(output.shape);
        workers_       = options.workers;
    }

    void Run(const std::vector<core::SpineMemref *> & inputs,
             std::vector<core::SpineMemref *> &       outputs,
             void *                                   workspace,
             int64_t                                  worker_id,
             int64_t                                  worker_num,
             spert::Context *                         context) const override {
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

    void ReadArgument(const OperatorItem &            item,
                      const std::vector<TensorSpec> & inputs,
                      const char *                    name,
                      bool                            required) {
        const bool has_input = item.HasInput(1);
        if (has_input) {
            if (item.HasAttribute(name) || inputs.size() < 2 || !item.IsConstantInput(1) ||
                (inputs[1].dtype != core::SpineDType::kInt64 && inputs[1].dtype != core::SpineDType::kInt32) ||
                inputs[1].shape.size() != 1) {
                SPINE_THROW_INVALID_ARGUMENT("Default view requires one immutable integer parameter vector");
            }
            TensorBytes(inputs[1]);
        } else if (required && !item.HasAttribute(name)) {
            SPINE_THROW_INVALID_ARGUMENT("Default view is missing its immutable shape/axis parameter");
        }
        if (initialized_) {
            if (has_input != parameter_input_ ||
                (has_input && (inputs[1].shape[0] != static_cast<int64_t>(argument_.size()) ||
                               inputs[1].dtype != parameter_dtype_)) ||
                (!has_input && item.GetIntsAttribute(name) != argument_)) {
                SPINE_THROW_INVALID_ARGUMENT("Default view redispatch changes immutable shape/axis parameters");
            }
            return;
        }
        parameter_input_ = has_input;
        if (!has_input) {
            argument_ = item.GetIntsAttribute(name);
            return;
        }
        parameter_dtype_  = inputs[1].dtype;
        const auto & view = item.GetInput(1);
        if (view.rank != 1 || (inputs[1].shape[0] && !view.base)) {
            SPINE_THROW_INVALID_ARGUMENT("Default view parameter vector has no storage");
        }
        // These values are scheduling geometry; tensor storage remains with its external owner.
        argument_.resize(inputs[1].shape[0]);
        for (size_t i = 0; i < argument_.size(); ++i) {
            argument_[i] = parameter_dtype_ == core::SpineDType::kInt64 ? static_cast<const int64_t *>(view.base)[i] :
                                                                          static_cast<const int32_t *>(view.base)[i];
        }
    }

    core::SpineDims AxesShape(const core::SpineDims & input) const {
        auto       axes    = argument_;
        const bool squeeze = kind_ == ViewKind::Squeeze;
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

    core::SpineDims ReshapeShape(const core::SpineDims & input) {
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

    TensorLayout     input_layout_, output_layout_;
    ViewKind         kind_;
    bool             same_mapping_{ false }, shape_derived_{ false };
    bool             parameter_input_{ false }, allow_zero_{ false }, initialized_{ false };
    core::SpineDims  argument_;
    core::SpineDType dtype_{ core::SpineDType::kFloat32 }, parameter_dtype_{ core::SpineDType::kInt64 };
    int64_t          start_axis_{ 0 }, stop_axis_{ -1 }, bytes_{ 0 }, count_{ 0 }, workers_{ 1 };
};
}  // namespace

std::unique_ptr<ComputeDispatch> CreateFlattenDispatch() {
    return std::make_unique<SpineViewDispatch>(ViewKind::Flatten);
}

std::unique_ptr<ComputeDispatch> CreateReshapeDispatch() {
    return std::make_unique<SpineViewDispatch>(ViewKind::Reshape);
}

std::unique_ptr<ComputeDispatch> CreateSqueezeDispatch() {
    return std::make_unique<SpineViewDispatch>(ViewKind::Squeeze);
}

std::unique_ptr<ComputeDispatch> CreateUnsqueezeDispatch() {
    return std::make_unique<SpineViewDispatch>(ViewKind::Unsqueeze);
}

std::unique_ptr<ComputeDispatch> CreateAssignDispatch() {
    return std::make_unique<SpineViewDispatch>(ViewKind::Assign);
}
}  // namespace spacemit::operator_impl
