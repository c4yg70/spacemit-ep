// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/mlir/spine_mlir_shape_inference.h"

#include "backend/mlir/spine_mlir_attributes.h"

namespace spacemit::backend {
namespace {
using core::SpineDims;
using framework::SpineNode;
using framework::SpineTensorInfo;
using Attr = MlirNodeAttributes;

int64_t Axis(int64_t axis, size_t rank, bool allow_end = false) {
    if (axis < 0) {
        axis += static_cast<int64_t>(rank);
    }
    SPINE_EXPECT(axis >= 0 && static_cast<uint64_t>(axis) < rank + static_cast<size_t>(allow_end),
                 "MLIR shape axis {} is out of range for rank {}", axis, rank);
    return axis;
}

SpineDims Broadcast(const SpineDims & a, const SpineDims & b) {
    SpineDims out(std::max(a.size(), b.size()), 1);
    for (size_t i = 0; i < out.size(); ++i) {
        const auto x = i < a.size() ? a[a.size() - 1 - i] : 1;
        const auto y = i < b.size() ? b[b.size() - 1 - i] : 1;
        SPINE_EXPECT(x == y || x == 1 || y == 1, "MLIR incompatible broadcast dimensions {} and {}", x, y);
        out[out.size() - 1 - i] = x == 1 ? y : x;
    }
    return out;
}

int64_t Product(const SpineDims & shape) {
    return SpineTensorInfo(core::dtype::kUInt8, shape).ElementCount();
}

class ShapeInference {
  public:
    ShapeInference(framework::SpineGraph & graph, const MlirShapeInputs & inputs) : graph_(graph) {
        for (const auto & [name, tensor] : graph.Initializers()) {
            if (!tensor.is_constant) {
                continue;
            }
            const auto info = tensor.GetTensorInfo();
            infos_.emplace(name, info);
            values_.emplace(name, MlirShapeInput{ info, tensor.RawData().data() });
        }
        for (const auto & [name, tensor] : inputs) {
            infos_.insert_or_assign(name, tensor.info);
            values_.insert_or_assign(name, tensor);
        }
    }

    MlirTensorInfos Run() {
        for (const auto & [name, info] : infos_) {
            SetMeta(name, info);
        }
        for (auto index : graph_.GetSpineNodesInTopologicalOrder()) {
            auto * node = graph_.GetSpineNode(index);
            if (node) {
                Infer(node);
            }
        }
        return std::move(infos_);
    }

  private:
    const SpineTensorInfo & Input(SpineNode * node, size_t index) const {
        SPINE_EXPECT(index < node->InputCount(), "MLIR {} is missing input {}", node->Name(), index);
        const auto found = infos_.find(node->Input(index).Name());
        SPINE_EXPECT(found != infos_.end(), "MLIR {} input {} metadata is unavailable", node->Name(), index);
        return found->second;
    }

    const MlirShapeInput * Value(SpineNode * node, size_t index) const {
        if (index >= node->InputCount() || !node->Input(index).Exists()) {
            return nullptr;
        }
        const auto found = values_.find(node->Input(index).Name());
        return found == values_.end() ? nullptr : &found->second;
    }

    SpineDims Ints(SpineNode * node, size_t index) const {
        const auto * value = Value(node, index);
        SPINE_EXPECT(value && (value->data || value->info.ElementCount() == 0),
                     "MLIR {} shape input {} payload is unavailable", node->Name(), index);
        SpineDims result(value->info.ElementCount());
        for (size_t i = 0; i < result.size(); ++i) {
            if (value->info.dtype == core::dtype::kInt64) {
                std::memcpy(&result[i], static_cast<const uint8_t *>(value->data) + i * sizeof(int64_t),
                            sizeof(int64_t));
            } else {
                SPINE_EXPECT(value->info.dtype == core::dtype::kInt32, "MLIR shape input must be int32 or int64");
                int32_t item;
                std::memcpy(&item, static_cast<const uint8_t *>(value->data) + i * sizeof(int32_t), sizeof(int32_t));
                result[i] = item;
            }
        }
        return result;
    }

    void SetMeta(const std::string & name, const SpineTensorInfo & info) {
        if (auto * tensor = graph_.GetSpineTensor(name)) {
            tensor->SetRuntimeMeta(info.shape, info.dtype);
        }
    }

    void Output(SpineNode * node, size_t index, DLDataType dtype, SpineDims shape) {
        if (index >= node->OutputCount() || !node->Output(index).Exists()) {
            return;
        }
        SpineTensorInfo info(dtype, std::move(shape));
        const auto &    name = node->Output(index).Name();
        SetMeta(name, info);
        if ((node->OpType() == "Reshape" || node->OpType() == "Flatten") && Value(node, 0)) {
            values_.insert_or_assign(name, MlirShapeInput{ info, Value(node, 0)->data });
        }
        infos_.insert_or_assign(name, std::move(info));
    }

    void Infer(SpineNode * node) {
        const auto & op    = node->OpType();
        const auto & x     = Input(node, 0);
        const auto & dims  = x.shape;
        const auto   dtype = x.dtype;
        SpineDims    out   = dims;
        if (op == "Add" || op == "Sub" || op == "Mul" || op == "Div") {
            out = Broadcast(dims, Input(node, 1).shape);
        } else if (op == "Conv" || op == "MaxPool") {
            SPINE_EXPECT(dims.size() >= 3, "MLIR {} requires spatial axes", op);
            const size_t spatial   = dims.size() - 2;
            const auto   kernel    = Attr::GetKernelShape(node);
            const auto   strides   = Attr::GetStrides(node, spatial);
            const auto   dilations = Attr::GetDilations(node, spatial);
            auto         pads      = Attr::GetPads(node, spatial);
            SPINE_EXPECT(kernel.size() == spatial && strides.size() == spatial && dilations.size() == spatial &&
                             pads.size() == spatial * 2,
                         "MLIR {} has invalid spatial attributes", op);
            const auto auto_pad = Attr::GetAutoPad(node);
            for (size_t axis = 0; axis < spatial; ++axis) {
                SPINE_EXPECT(strides[axis] > 0 && dilations[axis] > 0 && kernel[axis] > 0,
                             "MLIR {} requires positive kernel, stride and dilation", op);
                utils::ComputePadAndOutputShape(dims[axis + 1], strides[axis], kernel[axis], dilations[axis], auto_pad,
                                                pads[axis], pads[axis + spatial], out[axis + 1]);
                if (op == "MaxPool") {
                    out[axis + 1] = std::max<int64_t>(1, out[axis + 1]);
                }
            }
            if (op == "Conv") {
                out.back() = Input(node, 1).shape.at(0);
            }
        } else if (op == "GlobalAveragePool") {
            SPINE_EXPECT(dims.size() >= 3, "MLIR GlobalAveragePool requires spatial axes");
            std::fill(out.begin() + 1, out.end() - 1, 1);
        } else if (op == "Transpose") {
            auto perm = Attr::GetAttributes(node, "perm", std::optional<SpineDims>(SpineDims{}));
            if (perm.empty()) {
                perm.resize(dims.size());
                std::iota(perm.rbegin(), perm.rend(), int64_t{ 0 });
            }
            SPINE_EXPECT(perm.size() == dims.size(), "MLIR Transpose permutation rank mismatch");
            std::set<int64_t> seen;
            for (size_t i = 0; i < perm.size(); ++i) {
                const auto axis = Axis(perm[i], dims.size());
                SPINE_EXPECT(seen.insert(axis).second, "MLIR Transpose permutation has duplicate axes");
                out[i] = dims[axis];
            }
        } else if (op == "Flatten") {
            const auto axis = Axis(Attr::GetAxis(node, 1), dims.size(), true);
            out             = { Product(SpineDims(dims.begin(), dims.begin() + axis)),
                                Product(SpineDims(dims.begin() + axis, dims.end())) };
        } else if (op == "MatMul" || op == "Gemm" || op == "BatchGemm") {
            auto a = dims;
            auto b = Input(node, 1).shape;
            SPINE_EXPECT(a.size() >= 2 && b.size() >= 2, "MLIR {} requires rank >= 2", op);
            if (Attr::GetAttributes(node, "transA", std::optional<int64_t>(0))) {
                std::iter_swap(a.end() - 1, a.end() - 2);
            }
            if (Attr::GetAttributes(node, "transB", std::optional<int64_t>(0))) {
                std::iter_swap(b.end() - 1, b.end() - 2);
            }
            SPINE_EXPECT(a.back() == b[b.size() - 2], "MLIR {} contraction size mismatch", op);
            out = Broadcast(SpineDims(a.begin(), a.end() - 2), SpineDims(b.begin(), b.end() - 2));
            out.push_back(a[a.size() - 2]);
            out.push_back(b.back());
        } else if (op == "Reshape") {
            out                   = Value(node, 1) ? Ints(node, 1) :
                                                     Attr::GetAttributes(node, "shape", std::optional<SpineDims>(SpineDims{}));
            const bool allow_zero = Attr::GetAttributes(node, "allowzero", std::optional<int64_t>(0)) != 0;
            int64_t    unknown    = -1;
            for (size_t i = 0; i < out.size(); ++i) {
                SPINE_EXPECT(out[i] >= -1, "MLIR Reshape invalid extent {}", out[i]);
                if (out[i] == -1) {
                    SPINE_EXPECT(unknown < 0, "MLIR Reshape has multiple inferred dimensions");
                    unknown = i;
                } else if (out[i] == 0 && !allow_zero) {
                    SPINE_EXPECT(i < dims.size(), "MLIR Reshape zero-copy axis is out of range");
                    out[i] = dims[i];
                }
            }
            auto known = out;
            if (unknown >= 0) {
                known[unknown] = 1;
            }
            const auto size = Product(known);
            if (unknown >= 0) {
                SPINE_EXPECT(size > 0 && x.ElementCount() % size == 0, "MLIR Reshape cannot infer requested shape");
                out[unknown] = x.ElementCount() / size;
            } else {
                SPINE_EXPECT(size == x.ElementCount(), "MLIR Reshape element count mismatch");
            }
        } else if (op == "Concat") {
            const auto axis = Axis(Attr::GetAxis(node, 0), dims.size());
            out[axis]       = 0;
            for (size_t i = 0; i < node->InputCount(); ++i) {
                const auto & shape = Input(node, i).shape;
                SPINE_EXPECT(shape.size() == dims.size(), "MLIR Concat rank mismatch");
                for (size_t d = 0; d < dims.size(); ++d) {
                    SPINE_EXPECT(d == static_cast<size_t>(axis) || dims[d] == shape[d], "MLIR Concat extent mismatch");
                }
                SPINE_EXPECT(out[axis] <= INT64_MAX - shape[axis], "MLIR Concat extent overflows");
                out[axis] += shape[axis];
            }
        } else if (op == "Split") {
            const auto axis  = Axis(Attr::GetAxis(node, 0), dims.size());
            auto       sizes = Value(node, 1) ? Ints(node, 1) :
                                                Attr::GetAttributes(node, "split", std::optional<SpineDims>(SpineDims{}));
            const auto count = node->OutputCount();
            SPINE_EXPECT(count > 0, "MLIR Split requires outputs");
            if (sizes.empty()) {
                sizes.resize(count, dims[axis] / count);
                for (size_t i = 0; i < static_cast<size_t>(dims[axis] % count); ++i) {
                    ++sizes[i];
                }
            }
            SPINE_EXPECT(sizes.size() == count &&
                             std::all_of(sizes.begin(), sizes.end(), [](int64_t v) { return v >= 0; }) &&
                             std::accumulate(sizes.begin(), sizes.end(), int64_t{ 0 }) == dims[axis],
                         "MLIR Split sizes mismatch");
            for (size_t i = 0; i < count; ++i) {
                out[axis] = sizes[i];
                Output(node, i, dtype, out);
            }
            return;
        } else if (op == "Gather") {
            const auto axis = Axis(Attr::GetAxis(node, 0), dims.size());
            out.assign(dims.begin(), dims.begin() + axis);
            const auto & indices = Input(node, 1).shape;
            out.insert(out.end(), indices.begin(), indices.end());
            out.insert(out.end(), dims.begin() + axis + 1, dims.end());
        } else if (op == "Cast") {
            const auto to     = Attr::GetAttributes(node, "to", std::optional<int64_t>(-1));
            const auto target = framework::SpineTensor::ConvertToDType(static_cast<int>(to));
            SPINE_EXPECT(target != core::dtype::kUndefined, "MLIR Cast target dtype is unsupported");
            Output(node, 0, target, std::move(out));
            return;
        } else if (op == "Resize") {
            const auto * scales = Value(node, 2);
            if (scales && scales->info.ElementCount()) {
                SPINE_EXPECT(scales->data && scales->info.dtype == core::dtype::kFloat32 &&
                                 static_cast<size_t>(scales->info.ElementCount()) == dims.size(),
                             "MLIR Resize scales mismatch");
                for (size_t i = 0; i < dims.size(); ++i) {
                    float scale;
                    std::memcpy(&scale, static_cast<const uint8_t *>(scales->data) + i * sizeof(float), sizeof(float));
                    const auto extent = static_cast<double>(dims[i]) * scale;
                    SPINE_EXPECT(std::isfinite(extent) && extent >= 0 && extent < static_cast<double>(INT64_MAX),
                                 "MLIR Resize extent overflows");
                    out[i] = static_cast<int64_t>(std::round(extent));
                }
            } else {
                out = Ints(node, 3);
                SPINE_EXPECT(out.size() == dims.size(), "MLIR Resize sizes rank mismatch");
            }
        } else if (op == "Slice") {
            auto starts = Ints(node, 1), ends = Ints(node, 2);
            auto axes  = Value(node, 3) ? Ints(node, 3) : SpineDims{};
            auto steps = Value(node, 4) ? Ints(node, 4) : SpineDims{};
            SPINE_EXPECT(starts.size() == ends.size() && (axes.empty() || axes.size() == starts.size()) &&
                             (steps.empty() || steps.size() == starts.size()),
                         "MLIR Slice parameter count mismatch");
            std::set<int64_t> seen;
            for (size_t i = 0; i < starts.size(); ++i) {
                const auto axis = Axis(axes.empty() ? static_cast<int64_t>(i) : axes[i], dims.size());
                SPINE_EXPECT(seen.insert(axis).second, "MLIR Slice duplicate axis");
                const auto dim = dims[axis], step = steps.empty() ? 1 : steps[i];
                SPINE_EXPECT(step != 0 && step != INT64_MIN, "MLIR Slice invalid step");
                auto start = starts[i], end = ends[i];
                if (start < 0) {
                    start += dim;
                }
                if (end < 0) {
                    end += dim;
                }
                start               = std::clamp<int64_t>(start, step > 0 ? 0 : -1, step > 0 ? dim : dim - 1);
                end                 = std::clamp<int64_t>(end, step > 0 ? 0 : -1, step > 0 ? dim : dim - 1);
                const auto distance = step > 0 ? end - start : start - end;
                const auto stride   = step > 0 ? step : -step;
                out[axis]           = distance <= 0 ? 0 : 1 + (distance - 1) / stride;
            }
        } else if (op == "LayerNormalization") {
            const auto axis    = Axis(Attr::GetAxis(node, -1), dims.size());
            auto       reduced = dims;
            std::fill(reduced.begin() + axis, reduced.end(), 1);
            if (node->OutputCount() > 1) {
                const auto stash_type = Attr::GetAttributes(node, "stash_type", std::optional<int64_t>(1));
                const auto stash      = stash_type == 11 ?
                                            core::dtype::kFloat64 :
                                            framework::SpineTensor::ConvertToDType(static_cast<int>(stash_type));
                Output(node, 1, stash, reduced);
                Output(node, 2, stash, reduced);
            }
        } else {
            SPINE_EXPECT(op == "Relu" || op == "Sigmoid" || op == "Softmax" || op == "Clip" || op == "HardSigmoid" ||
                             op == "Gelu",
                         "MLIR has no shape rule for {}", op);
        }
        Output(node, 0, dtype, std::move(out));
    }

    framework::SpineGraph & graph_;
    MlirTensorInfos         infos_;
    MlirShapeInputs         values_;
};
}  // namespace

MlirTensorInfos InferMlirGraphShapes(framework::SpineGraph & graph, const MlirShapeInputs & inputs) {
    return ShapeInference(graph, inputs).Run();
}
}  // namespace spacemit::backend
