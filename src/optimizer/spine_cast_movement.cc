// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "utils/utils.h"

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDims;
using ::spacemit::core::SpineDType;

static bool GetCastToOnnxElemType(SpineNode * cast, int & to_elem_type) {
    if (!cast || cast->OpType() != "Cast") {
        return false;
    }
    auto it = cast->Attributes().find("to");
    if (it == cast->Attributes().end() || !it->second.has_i()) {
        return false;
    }
    to_elem_type = static_cast<int>(it->second.i());
    return true;
}

static bool GetOnnxElemTypeFromViewer(const SpineGraph & view, const std::string & name, int & elem_type) {
    const auto * arg = view.GetSpineTensor(name);
    if (!arg) {
        return false;
    }

    const auto * tp = arg->GetDeclaredType();
    if (!tp || !tp->has_tensor_type()) {
        return false;
    }

    const auto & tt = tp->tensor_type();
    if (!tt.has_elem_type()) {
        return false;
    }

    elem_type = static_cast<int>(tt.elem_type());
    return true;
}

static SpineDType GetSpineType2Way(SpineTensor & t, const SpineGraph & view) {
    int elem_type = 0;
    if (GetOnnxElemTypeFromViewer(view, t.Name(), elem_type)) {
        return SpineTensor::ConvertToSpineDType(elem_type);
    }
    return t.Type();
}

static bool IsSupportedFloatType(SpineDType t) {
    using dt = SpineDType;
    return t == dt::kFloat16 || t == dt::kFloat32;
}

static int FloatBitWidth(SpineDType t) {
    using dt = SpineDType;
    switch (t) {
        case dt::kFloat16:
            return 16;
        case dt::kFloat32:
            return 32;
        default:
            return -1;
    }
}

static bool GetTransposePerm(SpineNode * node, std::vector<int64_t> & perm) {
    if (!node || node->OpType() != "Transpose") {
        return false;
    }

    perm.clear();
    auto it = node->Attributes().find("perm");
    if (it == node->Attributes().end() || it->second.ints_size() == 0) {
        return true;
    }

    perm.reserve(static_cast<size_t>(it->second.ints_size()));
    for (int i = 0; i < it->second.ints_size(); ++i) {
        perm.push_back(it->second.ints(i));
    }
    return true;
}

static bool InferTransposeOutDims(const SpineDims &            in_dims,
                                  const std::vector<int64_t> & perm_attr,
                                  SpineDims &                  out_dims) {
    const size_t rank = in_dims.size();
    if (rank == 0) {
        return false;
    }

    std::vector<int64_t> perm = perm_attr;
    if (perm.empty()) {
        perm.resize(rank);
        for (size_t i = 0; i < rank; ++i) {
            perm[i] = static_cast<int64_t>(rank - 1 - i);
        }
    }
    if (perm.size() != rank) {
        return false;
    }

    out_dims.resize(rank);
    for (size_t i = 0; i < rank; ++i) {
        int64_t src = perm[i];
        if (src < 0) {
            src += static_cast<int64_t>(rank);
        }
        if (src < 0 || src >= static_cast<int64_t>(rank)) {
            return false;
        }
        out_dims[i] = in_dims[static_cast<size_t>(src)];
    }
    return true;
}

static bool SwapCastUpAcrossTranspose(SpineNode * cast, SpineNode * trans, const SpineGraph & view) {
    if (!cast || !trans) {
        return false;
    }
    if (cast->OpType() != "Cast" || trans->OpType() != "Transpose") {
        return false;
    }
    if (cast->InputCount() != 1 || cast->OutputCount() != 1) {
        return false;
    }
    if (trans->InputCount() != 1 || trans->OutputCount() != 1) {
        return false;
    }

    SpineTensor & mid = cast->Input(0);
    SpineTensor & out = cast->Output(0);
    SpineTensor & X   = trans->Input(0);

    auto & mid_consumers = mid.GetConsumers();
    if (mid_consumers.size() != 1) {
        return false;
    }
    if (mid_consumers[0].GetNode() != cast || mid_consumers[0].GetIndex() != 0) {
        return false;
    }

    int to_elem_type = 0;
    if (!GetCastToOnnxElemType(cast, to_elem_type)) {
        return false;
    }
    auto cast_out_dt = SpineTensor::ConvertToSpineDType(to_elem_type);
    out.SetType(cast_out_dt);

    std::vector<int64_t> perm_attr;
    if (!GetTransposePerm(trans, perm_attr)) {
        return false;
    }

    const auto X_dims = X.Dim();
    SpineDims  out_dims;
    const bool has_out_dims = (!X_dims.empty() && InferTransposeOutDims(X_dims, perm_attr, out_dims));

    cast->Inputs()[0]  = &X;
    cast->Outputs()[0] = &mid;

    trans->Inputs()[0]  = &mid;
    trans->Outputs()[0] = &out;

    X.RemoveConsumer(SpineNodeArg(trans, 0, false));
    X.AddConsumer(SpineNodeArg(cast, 0, false));

    mid.RemoveConsumer(SpineNodeArg(cast, 0, false));
    mid.AddConsumer(SpineNodeArg(trans, 0, false));

    mid.ResetProducer();
    mid.SetProducer(SpineNodeArg(cast, 0, true));

    out.ResetProducer();
    out.SetProducer(SpineNodeArg(trans, 0, true));

    mid.SetType(cast_out_dt);
    out.SetType(cast_out_dt);

    if (!X_dims.empty()) {
        mid.SetDim(X_dims);
    }
    if (has_out_dims) {
        out.SetDim(out_dims);
    }

    return true;
}

static bool SwapCastDownAcrossTranspose(SpineNode * cast, SpineNode * trans, const SpineGraph & view) {
    if (!cast || !trans) {
        return false;
    }
    if (cast->OpType() != "Cast" || trans->OpType() != "Transpose") {
        return false;
    }
    if (cast->InputCount() != 1 || cast->OutputCount() != 1) {
        return false;
    }
    if (trans->InputCount() != 1 || trans->OutputCount() != 1) {
        return false;
    }

    SpineTensor & X   = cast->Input(0);
    SpineTensor & mid = cast->Output(0);
    SpineTensor & out = trans->Output(0);

    if (mid.IsGraphOutput()) {
        return false;
    }

    auto & mid_consumers = mid.GetConsumers();
    if (mid_consumers.size() != 1) {
        return false;
    }
    if (mid_consumers[0].GetNode() != trans || mid_consumers[0].GetIndex() != 0) {
        return false;
    }

    int to_elem_type = 0;
    if (!GetCastToOnnxElemType(cast, to_elem_type)) {
        return false;
    }
    auto cast_out_dt = SpineTensor::ConvertToSpineDType(to_elem_type);

    auto x_dt = GetSpineType2Way(X, view);

    std::vector<int64_t> perm_attr;
    if (!GetTransposePerm(trans, perm_attr)) {
        return false;
    }

    const auto X_dims = X.Dim();
    SpineDims  trans_dims;
    const bool has_trans_dims = (!X_dims.empty() && InferTransposeOutDims(X_dims, perm_attr, trans_dims));

    trans->Inputs()[0]  = &X;
    trans->Outputs()[0] = &mid;

    cast->Inputs()[0]  = &mid;
    cast->Outputs()[0] = &out;

    X.RemoveConsumer(SpineNodeArg(cast, 0, false));
    X.AddConsumer(SpineNodeArg(trans, 0, false));

    mid.RemoveConsumer(SpineNodeArg(trans, 0, false));
    mid.AddConsumer(SpineNodeArg(cast, 0, false));

    mid.ResetProducer();
    mid.SetProducer(SpineNodeArg(trans, 0, true));

    out.ResetProducer();
    out.SetProducer(SpineNodeArg(cast, 0, true));

    mid.SetType(x_dt);
    out.SetType(cast_out_dt);

    if (has_trans_dims) {
        mid.SetDim(trans_dims);
        out.SetDim(trans_dims);
    }

    return true;
}

void SpineGraphTransformer::CastMovement(SpineGraph & subgraph) {
    auto node_indices = subgraph.GetSpineNodesInTopologicalOrder();
    bool changed      = false;

    for (size_t idx : node_indices) {
        auto * cast = subgraph.GetSpineNode(idx);
        if (!cast || cast->OpType() != "Cast") {
            continue;
        }
        if (cast->InputCount() != 1 || cast->OutputCount() != 1) {
            continue;
        }

        int to_elem_type = 0;
        if (!GetCastToOnnxElemType(cast, to_elem_type)) {
            continue;
        }
        cast->Output(0).SetType(SpineTensor::ConvertToSpineDType(to_elem_type));

        auto in_t  = GetSpineType2Way(cast->Input(0), subgraph);
        auto out_t = GetSpineType2Way(cast->Output(0), subgraph);

        if (!IsSupportedFloatType(in_t) || !IsSupportedFloatType(out_t)) {
            continue;
        }

        int in_bw  = FloatBitWidth(in_t);
        int out_bw = FloatBitWidth(out_t);
        if (in_bw <= 0 || out_bw <= 0 || in_bw == out_bw) {
            continue;
        }

        const bool downcast = (in_bw > out_bw);  // f32->f16
        const bool upcast   = (in_bw < out_bw);  // f16->f32

        if (downcast) {
            while (true) {
                auto * pre = cast->Input(0).GetProducer().GetNode();
                if (!pre || pre->OpType() != "Transpose") {
                    break;
                }
                if (pre->OutputCount() != 1) {
                    break;
                }
                if (pre->Output(0).IsGraphOutput()) {
                    break;
                }
                if (pre->Output(0).GetConsumers().size() != 1) {
                    break;
                }

                if (!SwapCastUpAcrossTranspose(cast, pre, subgraph)) {
                    break;
                }
                changed = true;
            }
        } else if (upcast) {
            while (true) {
                auto & mid = cast->Output(0);
                if (mid.IsGraphOutput()) {
                    break;
                }
                if (mid.GetConsumers().size() != 1) {
                    break;
                }

                auto   arg  = mid.GetConsumers()[0];
                auto * post = arg.GetNode();
                if (!post || post->OpType() != "Transpose") {
                    break;
                }
                if (arg.GetIndex() != 0) {
                    break;
                }

                if (!SwapCastDownAcrossTranspose(cast, post, subgraph)) {
                    break;
                }
                changed = true;
            }
        }
    }

    if (changed) {
        subgraph.TopoSort();
    }
}

}  // namespace spacemit::optimizer
