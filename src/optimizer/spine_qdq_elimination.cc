// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

// Eliminate redundant QuantizeLinear/DequantizeLinear nodes left on a MatMul
// right branch after transpose absorption.
//
// For static-quantized QDQ models the transpose on a MatMul right input is
// folded into the MatMul (transB) by TransposeMatMulOptimization and then
// removed by IdentityTransposeOptimization. That collapses the chain
//
//     ... -> DequantizeLinear(s,zp) -> [Transpose] -> QuantizeLinear(s,zp) -> DequantizeLinear -> MatMul
//
// into an adjacent DequantizeLinear -> QuantizeLinear pair that shares the same
// scale and zero-point. Dequantizing int8 to float and immediately requantizing
// with identical parameters is a lossless identity, so the pair can be dropped,
// wiring the upstream int8 tensor straight to the requantized consumers.
//
// Only the DequantizeLinear -> QuantizeLinear ordering is cancelled. The reverse
// (QuantizeLinear -> DequantizeLinear) carries the quantization rounding that the
// model intends and must not be removed.

#include "optimizer/spine_graph_transformer.h"
#include "utils/utils.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;

using ::spacemit::core::SpineDType;

namespace {

bool IsQuantizeLinear(SpineNode * node) {
    return node && node->OpType() == "QuantizeLinear";
}

bool IsDequantizeLinear(SpineNode * node) {
    return node && node->OpType() == "DequantizeLinear";
}

// Compare the scale (input 1) of two QDQ nodes. Identical initializer names are
// trivially equal; otherwise both must be constant initializers with numerically
// equal scalar values (within FloatEqual tolerance) to tolerate harmless ONNX
// serialization differences.
bool ScalesEqual(SpineNode * lhs, SpineNode * rhs, const SpineGraph & view) {
    if (lhs->InputCount() < 2 || rhs->InputCount() < 2) {
        return false;
    }

    const auto & lhs_name = lhs->Input(1).Name();
    const auto & rhs_name = rhs->Input(1).Name();
    if (lhs_name == rhs_name) {
        return true;
    }

    if (!view.IsConstantInitializer(lhs_name) || !view.IsConstantInitializer(rhs_name)) {
        return false;
    }

    float lhs_scale = SpineGraphTransformer::GetTensorValue<float>(view, lhs_name);
    float rhs_scale = SpineGraphTransformer::GetTensorValue<float>(view, rhs_name);
    return ::spacemit::utils::FloatEqual(lhs_scale, rhs_scale);
}

// Read a zero-point value (default 0 when the optional input is absent).
bool ReadZeroPoint(SpineNode * node, const SpineGraph & view, int32_t & value) {
    value = 0;
    if (node->InputCount() < 3 || !node->Input(2).Exists()) {
        return true;
    }

    const auto & zp_name = node->Input(2).Name();
    if (!view.IsConstantInitializer(zp_name)) {
        return false;
    }

    auto zp_type = node->Input(2).Type();
    if (zp_type == SpineDType::kInt8) {
        value = SpineGraphTransformer::GetTensorValue<int8_t>(view, zp_name);
    } else if (zp_type == SpineDType::kUInt8) {
        value = SpineGraphTransformer::GetTensorValue<uint8_t>(view, zp_name);
    } else if (zp_type == SpineDType::kInt32) {
        value = SpineGraphTransformer::GetTensorValue<int32_t>(view, zp_name);
    } else {
        return false;
    }
    return true;
}

// Compare the zero-point (input 2) of two QDQ nodes by value, defaulting absent
// zero-points to 0. Identical initializer names short-circuit to equal.
bool ZeroPointsEqual(SpineNode * lhs, SpineNode * rhs, const SpineGraph & view) {
    const bool lhs_has_zp = lhs->InputCount() >= 3 && lhs->Input(2).Exists();
    const bool rhs_has_zp = rhs->InputCount() >= 3 && rhs->Input(2).Exists();
    if (lhs_has_zp && rhs_has_zp && lhs->Input(2).Name() == rhs->Input(2).Name()) {
        return true;
    }

    int32_t lhs_zp = 0;
    int32_t rhs_zp = 0;
    if (!ReadZeroPoint(lhs, view, lhs_zp) || !ReadZeroPoint(rhs, view, rhs_zp)) {
        return false;
    }
    return lhs_zp == rhs_zp;
}

// A DequantizeLinear -> QuantizeLinear pair is a removable identity when both use
// matching scale and zero-point and the float tensor between them is consumed
// only by the QuantizeLinear and is not a graph output.
bool IsCancellableDQQPair(SpineNode * dq, SpineNode * q, const SpineGraph & view) {
    if (!IsDequantizeLinear(dq) || !IsQuantizeLinear(q)) {
        return false;
    }
    if (dq->InputCount() < 1 || dq->OutputCount() != 1 || q->InputCount() < 1 || q->OutputCount() != 1) {
        return false;
    }

    auto * dq_in  = dq->Inputs()[0];
    auto * dq_out = dq->Outputs()[0];
    auto * q_in   = q->Inputs()[0];
    auto * q_out  = q->Outputs()[0];
    if (!dq_in || !dq_out || !q_in || !q_out || !dq_in->Exists() || !dq_out->Exists() || !q_out->Exists() ||
        dq_out != q_in) {
        return false;
    }

    if (dq_out->IsGraphOutput() || dq_out->GetConsumers().size() != 1) {
        return false;
    }
    if (q_out->IsGraphOutput()) {
        return false;
    }
    if (dq_out->GetConsumers()[0].GetNode() != q || dq_out->GetConsumers()[0].GetIndex() != 0) {
        return false;
    }

    return ScalesEqual(dq, q, view) && ZeroPointsEqual(dq, q, view);
}

// Remove a cancellable DequantizeLinear -> QuantizeLinear pair, wiring the
// DequantizeLinear int8 input straight to the QuantizeLinear output consumers.
// Returns true if the graph was modified.
bool CancelDQQPair(SpineGraph & subgraph, SpineNode * dq, SpineNode * q) {
    auto * dq_in  = dq->Inputs()[0];
    auto * dq_out = dq->Outputs()[0];
    auto * q_out  = q->Outputs()[0];
    if (!dq_in || !dq_out || !q_out || !q_out->Exists()) {
        return false;
    }
    if (q_out->IsGraphOutput()) {
        return false;
    }

    // Redirect every consumer of the requantized output onto the upstream int8 tensor.
    auto consumers = q_out->GetConsumers();
    for (auto & consumer : consumers) {
        auto * node      = consumer.GetNode();
        size_t input_idx = consumer.GetIndex();
        if (!node || input_idx >= node->InputCount()) {
            continue;
        }
        node->Inputs()[input_idx] = dq_in;
        dq_in->AddConsumer(SpineNodeArg(node, input_idx, false));
        q_out->RemoveConsumer(SpineNodeArg(node, input_idx, false));
    }

    // Detach the pair's own input edges.
    for (size_t i = 0; i < dq->InputCount(); ++i) {
        auto * in = dq->Inputs()[i];
        if (in && in->Exists()) {
            in->RemoveConsumer(SpineNodeArg(dq, i, false));
        }
    }
    for (size_t i = 0; i < q->InputCount(); ++i) {
        auto * in = q->Inputs()[i];
        if (in && in->Exists()) {
            in->RemoveConsumer(SpineNodeArg(q, i, false));
        }
    }

    dq_out->ResetProducer();
    q_out->ResetProducer();

    subgraph.RemoveNode(dq->Index());
    subgraph.RemoveNode(q->Index());

    if (!dq_out->GetProducer().Exists() && dq_out->GetConsumers().empty()) {
        subgraph.RemoveTensor(dq_out->Name());
    }
    if (!q_out->GetProducer().Exists() && q_out->GetConsumers().empty()) {
        subgraph.RemoveTensor(q_out->Name());
    }

    return true;
}

}  // namespace

void SpineGraphTransformer::RedundantQDQElimination(SpineGraph & subgraph) {
    // General graph-wide pass: cancel any DQ→Q identity pair regardless of the
    // consuming operator.  Repeat until no more pairs can be removed (handles chains).
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t idx : subgraph.GetSpineNodesInTopologicalOrder()) {
            auto * q = subgraph.GetSpineNode(idx);
            if (!IsQuantizeLinear(q) || q->InputCount() < 1) {
                continue;
            }
            auto * upstream = q->Inputs()[0];
            if (!upstream || !upstream->Exists()) {
                continue;
            }
            auto * dq = upstream->GetProducer().GetNode();
            if (IsCancellableDQQPair(dq, q, subgraph)) {
                if (CancelDQQPair(subgraph, dq, q)) {
                    changed = true;
                    break;  // restart after graph mutation
                }
            }
        }
    }

    subgraph.TopoSort();
}

}  // namespace spacemit::optimizer
