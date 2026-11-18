// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

namespace {

bool ReadSliceParameter(const SpineNode & slice, size_t slot, const SpineGraph & view, std::vector<int64_t> & values) {
    const auto * tensor = slice.InputPtr(slot);
    if (!tensor || !tensor->IsConstant()) {
        return false;
    }
    const auto dims = tensor->Dim();
    if (dims.size() != 1 || dims[0] <= 0) {
        return false;
    }
    const auto * initializer = view.GetConstantInitializer(tensor->Name());
    if (!initializer || initializer->dims_size() != 1 || initializer->dims(0) != dims[0]) {
        return false;
    }
    const bool i64 = tensor->Type() == ::spacemit::core::SpineDType::kInt64;
    if ((!i64 && tensor->Type() != ::spacemit::core::SpineDType::kInt32) ||
        initializer->data_type() !=
            (i64 ? ONNX_NAMESPACE::TensorProto_DataType_INT64 : ONNX_NAMESPACE::TensorProto_DataType_INT32)) {
        return false;
    }
    const size_t width = i64 ? sizeof(int64_t) : sizeof(int32_t);
    if (static_cast<uint64_t>(dims[0]) > std::numeric_limits<size_t>::max() / width) {
        return false;
    }
    if (initializer->has_raw_data() && initializer->raw_data().size() != static_cast<size_t>(dims[0]) * width) {
        return false;
    }
    return SpineGraphTransformer::GetIntInitializerData(view, tensor->Name(), values) &&
           values.size() == static_cast<size_t>(dims[0]);
}

bool ProvesEmptySlice(const SpineTensor & result, int64_t concat_axis, const SpineGraph & view) {
    const auto * slice = result.GetProducer().GetNode();
    if (!slice || slice->OpType() != "Slice" || (!slice->OpDomain().empty() && slice->OpDomain() != "ai.onnx") ||
        slice->InputCount() < 3 || slice->InputCount() > 5 || slice->OutputCount() != 1 ||
        slice->OutputPtr(0) != &result || !slice->InputPtr(0) || slice->Input(0).Type() != result.Type()) {
        return false;
    }
    auto shape = slice->Input(0).Dim();
    if (shape.empty() || shape.size() != result.Dim().size() ||
        std::any_of(shape.begin(), shape.end(), [](int64_t extent) { return extent <= 0; })) {
        return false;
    }
    std::vector<int64_t> starts, ends, axes, steps;
    if (!ReadSliceParameter(*slice, 1, view, starts) || !ReadSliceParameter(*slice, 2, view, ends) ||
        ends.size() != starts.size()) {
        return false;
    }
    const auto present = [&](size_t slot) {
        return slot < slice->InputCount() && slice->InputPtr(slot) && !slice->Input(slot).Name().empty();
    };
    if (present(3)) {
        if (!ReadSliceParameter(*slice, 3, view, axes) || axes.size() != starts.size()) {
            return false;
        }
    } else {
        for (size_t i = 0; i < starts.size(); ++i) {
            axes.push_back(static_cast<int64_t>(i));
        }
    }
    if (present(4)) {
        if (!ReadSliceParameter(*slice, 4, view, steps) || steps.size() != starts.size()) {
            return false;
        }
    } else {
        steps.assign(starts.size(), 1);
    }
    // FoldShapeOpConstantAttrs may mirror steps. Do not reconcile conflicting
    // metadata or accept the legacy attribute-based Slice schema here.
    for (const auto & [name, attr] : slice->Attributes()) {
        if (name != "steps" || attr.type() != ONNX_NAMESPACE::AttributeProto::INTS ||
            std::vector<int64_t>(attr.ints().begin(), attr.ints().end()) != steps) {
            return false;
        }
    }
    std::vector<bool> visited(shape.size(), false);
    const auto        rank = static_cast<int64_t>(shape.size());
    for (size_t i = 0; i < axes.size(); ++i) {
        auto axis = axes[i];
        if (axis < -rank || axis >= rank || steps[i] == 0) {
            return false;
        }
        if (axis < 0) {
            axis += rank;
        }
        if (visited[axis]) {
            return false;
        }
        visited[axis]     = true;
        const auto extent = shape[axis];
        auto       start = starts[i], end = ends[i];
        const auto step = steps[i];
        // ORT treats positive end sentinels specially with negative steps.
        // Keep this ambiguous boundary untouched instead of changing its meaning.
        if (step < 0 && (end == INT32_MAX || end == INT64_MAX)) {
            return false;
        }
        if (start < 0) {
            start += extent;
        }
        if (end < 0) {
            end += extent;
        }
        // ONNX Slice-13: reverse starts clamp to [0, dim-1], ends to [-1, dim-1].
        start = std::clamp(start, int64_t{ 0 }, step > 0 ? extent : extent - 1);
        end   = std::clamp(end, step > 0 ? int64_t{ 0 } : int64_t{ -1 }, step > 0 ? extent : extent - 1);
        const int64_t  distance = step > 0 ? end - start : start - end;
        const uint64_t stride   = step > 0 ? static_cast<uint64_t>(step) : static_cast<uint64_t>(-(step + 1)) + 1;
        // Subtract before rounding, avoiding distance+stride overflow and the
        // unrepresentable signed absolute value of INT64_MIN.
        shape[axis] = distance <= 0 ? 0 : 1 + static_cast<int64_t>((static_cast<uint64_t>(distance) - 1) / stride);
    }
    return shape == result.Dim() && shape[concat_axis] == 0;
}

}  // namespace

void SpineGraphTransformer::EliminateEmptyConcatInputs(SpineGraph & subgraph) {
    for (auto index : subgraph.GetSpineNodesInTopologicalOrder()) {
        auto * concat = subgraph.GetSpineNode(index);
        if (!concat || concat->OpType() != "Concat" ||
            (!concat->OpDomain().empty() && concat->OpDomain() != "ai.onnx") || concat->InputCount() == 0 ||
            concat->OutputCount() != 1 || !concat->OutputPtr(0)) {
            continue;
        }
        const auto output = concat->Output(0).Dim();
        if (output.empty() || std::any_of(output.begin(), output.end(), [](int64_t d) { return d <= 0; })) {
            continue;
        }
        const auto axis_attr = concat->Attributes().find("axis");
        if (concat->Attributes().size() != 1 || axis_attr == concat->Attributes().end() ||
            axis_attr->second.type() != ONNX_NAMESPACE::AttributeProto::INT) {
            continue;
        }
        const auto rank = static_cast<int64_t>(output.size());
        auto       axis = axis_attr->second.i();
        if (axis < -rank || axis >= rank) {
            continue;
        }
        if (axis < 0) {
            axis += rank;
        }
        int64_t                    total = 0;
        bool                       valid = true;
        std::vector<SpineTensor *> retained;
        std::set<size_t>           candidates;
        for (auto * input : concat->Inputs()) {
            if (!input || input->Type() != concat->Output(0).Type()) {
                valid = false;
                break;
            }
            const auto shape = input->Dim();
            if (shape.size() != output.size()) {
                valid = false;
                break;
            }
            for (size_t dim = 0; dim < shape.size(); ++dim) {
                if (shape[dim] < 0 || (static_cast<int64_t>(dim) != axis && shape[dim] != output[dim])) {
                    valid = false;
                }
            }
            if (!valid || shape[axis] > INT64_MAX - total) {
                valid = false;
                break;
            }
            total += shape[axis];
            if (shape[axis] == 0) {
                if (!ProvesEmptySlice(*input, axis, subgraph)) {
                    valid = false;
                    break;
                }
                candidates.insert(input->GetProducer().GetNode()->Index());
            } else {
                retained.push_back(input);
            }
        }
        if (!valid || total != output[axis] || retained.empty() || candidates.empty()) {
            continue;
        }
        // Remove all old occurrences before assigning new slot indexes; the same
        // tensor may occur more than once in this Concat.
        for (size_t slot = 0; slot < concat->InputCount(); ++slot) {
            concat->Input(slot).RemoveConsumer(SpineNodeArg(concat, slot, false));
        }
        concat->Inputs() = std::move(retained);
        for (size_t slot = 0; slot < concat->InputCount(); ++slot) {
            concat->Input(slot).AddConsumer(SpineNodeArg(concat, slot, false));
        }
        for (const auto candidate : candidates) {
            auto * slice  = subgraph.GetSpineNode(candidate);
            auto & result = slice->Output(0);
            if (result.IsGraphOutput() || !result.GetConsumers().empty()) {
                continue;
            }
            for (size_t slot = 0; slot < slice->InputCount(); ++slot) {
                if (auto * input = slice->InputPtr(slot)) {
                    input->RemoveConsumer(SpineNodeArg(slice, slot, false));
                }
            }
            const auto name = result.Name();
            result.ResetProducer();
            subgraph.RemoveNode(candidate);
            subgraph.RemoveTensor(name);
        }
    }
}
}  // namespace spacemit::optimizer
