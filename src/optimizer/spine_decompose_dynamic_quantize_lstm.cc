// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "optimizer/spine_graph_transformer.h"

namespace spacemit::optimizer {

using ::spacemit::framework::SpineGraph;
using ::spacemit::framework::SpineNode;
using ::spacemit::framework::SpineNodeArg;
using ::spacemit::framework::SpineTensor;

using ::spacemit::core::SpineDType;

namespace {

SpineTensor * ExistingInput(SpineNode * node, int index) {
    if (node->InputCount() <= static_cast<size_t>(index)) {
        return nullptr;
    }
    auto * tensor = node->Inputs()[index];
    if (tensor == nullptr || !tensor->Exists()) {
        return nullptr;
    }
    return tensor;
}

void Detach(SpineTensor * tensor, SpineNode * node, int index) {
    if (tensor == nullptr) {
        return;
    }
    tensor->RemoveConsumer(SpineNodeArg(node, index, false));
}

}  // namespace

void SpineGraphTransformer::DecomposeDynamicQuantizeLSTM(SpineGraph & subgraph) {
    size_t              max_index = subgraph.GetMaxNodeIndex();
    std::vector<size_t> remove_nodes;
    for (size_t index = 0; index < max_index; index++) {
        auto * node = subgraph.GetSpineNode(index);
        if (node == nullptr || node->OpType() != "DynamicQuantizeLSTM") {
            continue;
        }

        auto * x       = ExistingInput(node, 0);
        auto * w       = ExistingInput(node, 1);
        auto * r       = ExistingInput(node, 2);
        auto * b       = ExistingInput(node, 3);
        auto * h0      = ExistingInput(node, 5);
        auto * c0      = ExistingInput(node, 6);
        auto * w_scale = ExistingInput(node, 8);
        auto * w_zp    = ExistingInput(node, 9);
        auto * r_scale = ExistingInput(node, 10);
        auto * r_zp    = ExistingInput(node, 11);
        if (x == nullptr || w == nullptr || r == nullptr || w_scale == nullptr || w_zp == nullptr ||
            r_scale == nullptr || r_zp == nullptr) {
            SPINE_THROW_EX("DynamicQuantizeLSTM node {0} is missing required X/W/R or scale/zero_point", node->Name());
        }
        // Rewrite writes nullptr into LSTM slots 4 and 7. sequence_lens / P must
        // not be present: that would drop their semantics and leave a dangling
        // consumer on the tensor after RemoveNode.
        if (ExistingInput(node, 4) != nullptr || ExistingInput(node, 7) != nullptr) {
            SPINE_THROW_EX("DynamicQuantizeLSTM node {0} has sequence_lens or peephole P", node->Name());
        }

        auto dequant_w      = std::make_unique<SpineNode>();
        dequant_w->Name()   = node->Name() + "_dequant_w";
        dequant_w->OpType() = "DequantizeLinear";
        dequant_w->AddAttribute("axis", 2);
        dequant_w->SetFoldConstantCandidate(true);

        Detach(w, node, 1);
        dequant_w->Inputs().push_back(w);
        w->AddConsumer(SpineNodeArg(dequant_w.get(), 0, false));
        Detach(w_scale, node, 8);
        dequant_w->Inputs().push_back(w_scale);
        w_scale->AddConsumer(SpineNodeArg(dequant_w.get(), 1, false));
        Detach(w_zp, node, 9);
        dequant_w->Inputs().push_back(w_zp);
        w_zp->AddConsumer(SpineNodeArg(dequant_w.get(), 2, false));

        auto w_f32 = std::make_unique<SpineTensor>(dequant_w->Name() + "_output");
        w_f32->SetType(SpineDType::kFloat32);
        dequant_w->Outputs().push_back(w_f32.get());
        w_f32->SetProducer(SpineNodeArg(dequant_w.get(), 0, true));

        auto transpose_w      = std::make_unique<SpineNode>();
        transpose_w->Name()   = node->Name() + "_transpose_w";
        transpose_w->OpType() = "Transpose";
        transpose_w->AddAttribute("perm", std::vector<int>{ 0, 2, 1 });
        transpose_w->SetFoldConstantCandidate(true);
        transpose_w->Inputs().push_back(w_f32.get());
        w_f32->AddConsumer(SpineNodeArg(transpose_w.get(), 0, false));

        auto w_onnx = std::make_unique<SpineTensor>(transpose_w->Name() + "_output");
        w_onnx->SetType(SpineDType::kFloat32);
        transpose_w->Outputs().push_back(w_onnx.get());
        w_onnx->SetProducer(SpineNodeArg(transpose_w.get(), 0, true));

        auto dequant_r      = std::make_unique<SpineNode>();
        dequant_r->Name()   = node->Name() + "_dequant_r";
        dequant_r->OpType() = "DequantizeLinear";
        dequant_r->AddAttribute("axis", 2);
        dequant_r->SetFoldConstantCandidate(true);

        Detach(r, node, 2);
        dequant_r->Inputs().push_back(r);
        r->AddConsumer(SpineNodeArg(dequant_r.get(), 0, false));
        Detach(r_scale, node, 10);
        dequant_r->Inputs().push_back(r_scale);
        r_scale->AddConsumer(SpineNodeArg(dequant_r.get(), 1, false));
        Detach(r_zp, node, 11);
        dequant_r->Inputs().push_back(r_zp);
        r_zp->AddConsumer(SpineNodeArg(dequant_r.get(), 2, false));

        auto r_f32 = std::make_unique<SpineTensor>(dequant_r->Name() + "_output");
        r_f32->SetType(SpineDType::kFloat32);
        dequant_r->Outputs().push_back(r_f32.get());
        r_f32->SetProducer(SpineNodeArg(dequant_r.get(), 0, true));

        auto transpose_r      = std::make_unique<SpineNode>();
        transpose_r->Name()   = node->Name() + "_transpose_r";
        transpose_r->OpType() = "Transpose";
        transpose_r->AddAttribute("perm", std::vector<int>{ 0, 2, 1 });
        transpose_r->SetFoldConstantCandidate(true);
        transpose_r->Inputs().push_back(r_f32.get());
        r_f32->AddConsumer(SpineNodeArg(transpose_r.get(), 0, false));

        auto r_onnx = std::make_unique<SpineTensor>(transpose_r->Name() + "_output");
        r_onnx->SetType(SpineDType::kFloat32);
        transpose_r->Outputs().push_back(r_onnx.get());
        r_onnx->SetProducer(SpineNodeArg(transpose_r.get(), 0, true));

        auto lstm          = std::make_unique<SpineNode>();
        lstm->Name()       = node->Name();
        lstm->OpType()     = "LSTM";
        lstm->Attributes() = node->Attributes();

        Detach(x, node, 0);
        lstm->Inputs().push_back(x);
        x->AddConsumer(SpineNodeArg(lstm.get(), 0, false));
        lstm->Inputs().push_back(w_onnx.get());
        w_onnx->AddConsumer(SpineNodeArg(lstm.get(), 1, false));
        lstm->Inputs().push_back(r_onnx.get());
        r_onnx->AddConsumer(SpineNodeArg(lstm.get(), 2, false));

        Detach(b, node, 3);
        lstm->Inputs().push_back(b);
        if (b != nullptr) {
            b->AddConsumer(SpineNodeArg(lstm.get(), 3, false));
        }
        lstm->Inputs().push_back(nullptr);
        Detach(h0, node, 5);
        lstm->Inputs().push_back(h0);
        if (h0 != nullptr) {
            h0->AddConsumer(SpineNodeArg(lstm.get(), 5, false));
        }
        Detach(c0, node, 6);
        lstm->Inputs().push_back(c0);
        if (c0 != nullptr) {
            c0->AddConsumer(SpineNodeArg(lstm.get(), 6, false));
        }
        lstm->Inputs().push_back(nullptr);

        for (size_t out_idx = 0; out_idx < node->Outputs().size(); ++out_idx) {
            auto * output = node->Outputs()[out_idx];
            lstm->Outputs().push_back(output);
            if (output != nullptr && output->Exists()) {
                output->SetProducer(SpineNodeArg(lstm.get(), static_cast<int64_t>(out_idx), true));
            }
        }

        subgraph.AddTensor(std::move(w_f32));
        subgraph.AddTensor(std::move(w_onnx));
        subgraph.AddTensor(std::move(r_f32));
        subgraph.AddTensor(std::move(r_onnx));
        subgraph.AddNode(std::move(dequant_w));
        subgraph.AddNode(std::move(transpose_w));
        subgraph.AddNode(std::move(dequant_r));
        subgraph.AddNode(std::move(transpose_r));
        subgraph.AddNode(std::move(lstm));
        remove_nodes.push_back(index);
    }

    for (auto index : remove_nodes) {
        subgraph.RemoveNode(index);
    }
}

}  // namespace spacemit::optimizer
