// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "spine_graph_test_builder.h"

namespace spacemit::test {
// Shared source graph for frontend-contract and independent numeric SE tests.
// Every internal activation is quantized so a floating-only match cannot pass.
struct QuantizedSEGraph {
    static constexpr int64_t               batch = 2, channels = 35, hidden = 9, spatial = 15;
    static constexpr float                 input_scale = .0625f, gate_scale = 1.f / 256, output_scale = .03125f;
    static constexpr int8_t                input_zero = 7, gate_zero = -128, output_zero = -3;
    std::unique_ptr<framework::SpineGraph> graph;
    std::unordered_map<std::string, std::vector<uint8_t>> data;
    std::vector<int8_t>                                   w0, w1;
    std::vector<int32_t>                                  b0, b1;
    std::vector<float>                                    ws0, ws1, bs0, bs1;
    int8_t                                                w0_zero = 0;

    explicit QuantizedSEGraph(bool mean              = true,
                              bool swish             = false,
                              bool observed          = false,
                              bool asymmetric_weight = false,
                              bool encoded_relu      = false) {
        w0_zero = asymmetric_weight ? 3 : 0;
        onnxruntime::spacemit::SpineGraphTestBuilder builder("quantized_se");
        const core::SpineDims                        feature{ batch, 3, 5, channels }, pooled{ batch, 1, 1, channels },
            reduced{ batch, 1, 1, hidden };
        auto constant = [&](const std::string & name, DLDataType type, const core::SpineDims & shape,
                            const auto & values) {
            builder.AddInitializer(name, shape, type);
            auto & bytes = data[name];
            bytes.resize(values.size() * sizeof(values[0]));
            std::memcpy(bytes.data(), values.data(), bytes.size());
        };
        auto encoding = [&](const std::string & name, float scale, int8_t zero) {
            constant(name + "s", core::dtype::kFloat32, { 1 }, std::vector<float>{ scale });
            constant(name + "z", core::dtype::kInt8, { 1 }, std::vector<int8_t>{ zero });
        };
        encoding("x", input_scale, input_zero);
        encoding("a", .125f, -5);
        encoding("relu", .125f, -128);
        encoding("gate", gate_scale, gate_zero);
        encoding("y", output_scale, output_zero);
        builder.AddInput("x", feature, core::dtype::kInt8);
        builder.AddOutput("y", feature, core::dtype::kInt8);
        auto dq = [&](const std::string & in, const std::string & out, const core::SpineDims & shape,
                      const std::string & enc) {
            builder.AddTensor(out, shape, core::dtype::kFloat32);
            builder.AddNode(out, "DequantizeLinear", { in, enc + "s", enc + "z" }, { out });
        };
        auto qdq = [&](const std::string & in, const core::SpineDims & shape, const std::string & enc) {
            builder.AddTensor(in + "q", shape, core::dtype::kInt8);
            builder.AddNode(in + "q", "QuantizeLinear", { in, enc + "s", enc + "z" }, { in + "q" });
            dq(in + "q", in + "dq", shape, enc);
            return in + "dq";
        };
        dq("x", "xdq", feature, "x");
        dq("x", "residual", feature, "x");
        builder.AddTensor("pool", pooled, core::dtype::kFloat32);
        auto & pool = builder.AddNode("pool", mean ? "ReduceMean" : "GlobalAveragePool", { "xdq" }, { "pool" });
        if (mean) {
            pool.AddAttribute("axes", core::SpineDims{ 1, 2 });
            pool.AddAttribute("keepdims", 1);
        } else {
            pool.OpDomain() = framework::kMSInternalNHWCDomain;
        }
        auto fc = [&](int stage, const std::string & in) {
            const int64_t m = stage ? channels : hidden, k = stage ? hidden : channels;
            auto &        w  = stage ? w1 : w0;
            auto &        b  = stage ? b1 : b0;
            auto &        ws = stage ? ws1 : ws0;
            auto &        bs = stage ? bs1 : bs0;
            w.resize(m * k);
            b.resize(m);
            ws.resize(m);
            bs.resize(m);
            for (int64_t i = 0; i < m * k; ++i) {
                w[i] = (i * 5 + stage * 3) % 17 - 8;
            }
            for (int64_t i = 0; i < m; ++i) {
                ws[i] = float(i % 3 + 1) / 256;
                bs[i] = ws[i] / 8;
                b[i]  = (i * 7 + 1) % 31 - 15;
            }
            const auto suffix = std::to_string(stage), wn = "w" + suffix, bn = "b" + suffix;
            constant(wn, core::dtype::kInt8, { m, k, 1, 1 }, w);
            constant(wn + "s", core::dtype::kFloat32, { m }, ws);
            constant(wn + "z", core::dtype::kInt8, { m }, std::vector<int8_t>(m, stage ? 0 : w0_zero));
            constant(bn, core::dtype::kInt32, { m }, b);
            constant(bn + "s", core::dtype::kFloat32, { m }, bs);
            constant(bn + "z", core::dtype::kInt32, { m }, std::vector<int32_t>(m, 0));
            for (const auto & name : { wn, bn }) {
                const auto dims = name == wn ? core::SpineDims{ m, k, 1, 1 } : core::SpineDims{ m };
                builder.AddTensor(name + "dq", dims, core::dtype::kFloat32);
                builder.AddNode(name + "dq", "DequantizeLinear", { name, name + "s", name + "z" }, { name + "dq" })
                    .AddAttribute("axis", 0);
            }
            std::string bias = bn + "dq";
            if (stage == 0) {
                bias = bn + "real";
                std::vector<float> values(m);
                for (int64_t i = 0; i < m; ++i) {
                    values[i] = b[i] * bs[i];
                }
                constant(bias, core::dtype::kFloat32, { m }, values);
            }
            const auto out = "fc" + suffix;
            builder.AddTensor(out, { batch, 1, 1, m }, core::dtype::kFloat32);
            auto & conv     = builder.AddNode(out, "Conv", { in, wn + "dq", bias }, { out });
            conv.OpDomain() = framework::kMSInternalNHWCDomain;
            conv.AddAttribute("kernel_shape", core::SpineDims{ 1, 1 });
            return qdq(out, { batch, 1, 1, m }, encoded_relu && stage == 0 ? "relu" : "a");
        };
        const auto  first        = fc(0, qdq("pool", pooled, "a"));
        std::string hidden_input = first;
        if (!encoded_relu) {
            builder.AddTensor("act0", reduced, core::dtype::kFloat32);
            if (swish) {
                builder.AddTensor("sigmoid0", reduced, core::dtype::kFloat32);
                builder.AddNode("sigmoid0", "Sigmoid", { first }, { "sigmoid0" });
                builder.AddNode("act0", "Mul", { first, "sigmoid0" }, { "act0" });
            } else {
                builder.AddNode("act0", "Relu", { first }, { "act0" });
            }
            hidden_input = qdq("act0", reduced, "a");
        }
        const auto second = fc(1, hidden_input);
        builder.AddTensor("gate", pooled, core::dtype::kFloat32);
        builder.AddNode("gate", "Sigmoid", { second }, { "gate" });
        builder.AddTensor("scaled", feature, core::dtype::kFloat32);
        builder.AddNode("scaled", "Mul", { qdq("gate", pooled, "gate"), "residual" }, { "scaled" });
        builder.AddNode("y", "QuantizeLinear", { "scaled", "ys", "yz" }, { "y" });
        if (observed) {
            builder.MarkOutput("act0");
        }
        graph = builder.Build();
    }
};
}  // namespace spacemit::test
