// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include "paddle/frontend/utils.h"

#include <cmath>
#include <limits>

namespace onnxruntime::spacemit {

inline bool IsLstmSource(const ::spacemit::framework::SpineNode & node) {
    using namespace ::spacemit::framework;
    const auto & domain = node.OpDomain();
    return (node.OpType() == "LSTM" && (domain == kOnnxDomain || domain == kOnnxDomainAlias)) ||
           (node.OpType() == "DynamicQuantizeLSTM" && domain == kMSDomain);
}

inline bool ResolveDefaultLstm(const ::spacemit::framework::SpineNode & node,
                               const ::spacemit::framework::SpineGraph & graph) {
    namespace dtype = ::spacemit::core::dtype;
    using ::spacemit::core::SpineDims;
    using Attr = ONNX_NAMESPACE::AttributeProto;
    const bool quantized = node.OpType() == "DynamicQuantizeLSTM";
    if (!IsLstmSource(node) || node.OutputCount() == 0 || node.OutputCount() > 3 ||
        (quantized ? node.InputCount() != 12 || node.SinceVersion() > 1
                   : node.InputCount() < 3 || node.InputCount() > 8 ||
                         (node.SinceVersion() > 0 && node.SinceVersion() < 7))) {
        return false;
    }

    int64_t hidden = 0;
    for (const auto & [name, value] : node.Attributes()) {
        if (name == "hidden_size") {
            if (value.type() != Attr::INT) return false;
            hidden = value.i();
        } else if (name == "direction") {
            if (value.type() != Attr::STRING || value.s() != "forward") return false;
        } else if (name == "input_forget" || name == "layout") {
            if (value.type() != Attr::INT || value.i() != 0) return false;
        } else if (name == "activations") {
            if (value.type() != Attr::STRINGS || value.strings_size() != 3 || value.strings(0) != "Sigmoid" ||
                value.strings(1) != "Tanh" || value.strings(2) != "Tanh") return false;
        } else {
            return false;
        }
    }
    if (hidden <= 0 || hidden > std::numeric_limits<int64_t>::max() / 8) return false;
    const int64_t gates = hidden * 4;
    const auto present = [&](size_t slot) {
        const auto * input = slot < node.InputCount() ? node.InputPtr(slot) : nullptr;
        return input && input->Exists();
    };
    if (!present(0) || !present(1) || !present(2) || present(4) || present(7)) return false;
    const auto & x = node.Input(0);
    const auto & w = node.Input(1);
    const auto & r = node.Input(2);
    const auto io = x.Type();
    const auto xd = x.Dim(), wd = w.Dim(), rd = r.Dim();
    if ((io != dtype::kFloat32 && (quantized || io != dtype::kFloat16)) ||
        xd.size() != 3 || xd[0] == 0 || xd[1] == 0 || wd.size() != 3 ||
        !graph.IsConstantInitializer(w.Name()) || !graph.IsConstantInitializer(r.Name())) {
        return false;
    }
    const auto width = wd[quantized ? 1 : 2];
    if (width <= 0 || (xd[2] >= 0 && xd[2] != width) ||
        wd != (quantized ? SpineDims{1, width, gates} : SpineDims{1, gates, width}) ||
        rd != (quantized ? SpineDims{1, hidden, gates} : SpineDims{1, gates, hidden})) {
        return false;
    }
    if (quantized) {
        const auto type = w.Type();
        if ((type != dtype::kInt8 && type != dtype::kUInt8) || r.Type() != type) return false;
        for (size_t slot : {8, 10}) {
            if (!present(slot) || !present(slot + 1)) return false;
            const auto & scale = node.Input(slot);
            const auto & zero = node.Input(slot + 1);
            const auto dims = OnnxLogicalShape(scale);
            const auto * scales = graph.GetConstantInitializer(scale.Name());
            const auto * zeros = graph.GetConstantInitializer(zero.Name());
            if (!scales || !zeros || scale.Type() != dtype::kFloat32 || zero.Type() != type ||
                (dims != SpineDims{1} && dims != (SpineDims{1, gates})) || OnnxLogicalShape(zero) != dims) {
                return false;
            }
            const auto count = static_cast<size_t>(dims.back());
            const auto & scale_bytes = scales->raw_data();
            const auto & zero_bytes = zeros->raw_data();
            if (count > SIZE_MAX / sizeof(float) || scale_bytes.size() != count * sizeof(float) ||
                zero_bytes.size() != count) return false;
            for (size_t i = 0; i < count; ++i) {
                float value;
                std::memcpy(&value, scale_bytes.data() + i * sizeof(float), sizeof(float));
                // The float projection materializes (weight - zero) * scale.
                // Every 8-bit code difference must fit in that representation.
                constexpr double max_scale = std::numeric_limits<float>::max() / 255.0;
                if (!std::isfinite(value) || value <= 0.0f || value > max_scale) return false;
                if (dims.size() == 2 && zero_bytes[i] != (type == dtype::kInt8 ? 0 : zero_bytes.front()))
                    return false;
            }
        }
    } else if (w.Type() != io || r.Type() != io) {
        return false;
    }

    if (present(3) && (node.Input(3).Type() != io || node.Input(3).Dim() != (SpineDims{1, hidden * 8})))
        return false;
    auto batch = xd[1];
    for (size_t slot : {5, 6}) {
        if (!present(slot)) continue;
        const auto & state = node.Input(slot);
        const auto dims = state.Dim();
        if (state.Type() != io || dims.size() != 3 || dims[0] != 1 || dims[1] == 0 || dims[2] != hidden ||
            (batch >= 0 && dims[1] >= 0 && dims[1] != batch)) return false;
        if (batch < 0) batch = dims[1];
    }
    bool has_output = false;
    for (size_t slot = 0; slot < node.OutputCount(); ++slot) {
        const auto * output = node.OutputPtr(slot);
        if (!output || !output->Exists()) continue;
        const auto expected = slot == 0 ? SpineDims{xd[0], 1, batch, hidden} : SpineDims{1, batch, hidden};
        if (output->Type() != io || !MatchesLogicalShape(*output, expected)) return false;
        has_output = true;
    }
    return has_output;
}

// Returns true when every possible 8-bit decoded value of DynamicQuantizeLSTM's
// recurrent weight R fits in full-precision normal FP16 without overflow or
// subnormal underflow. Callers must already have validated the node via
// ResolveDefaultLstm.
inline bool CanDecodeLstmRecurrentWeightAsFp16(const ::spacemit::framework::SpineNode & node,
                                               const ::spacemit::framework::SpineGraph & graph) {
    if (node.OpType() != "DynamicQuantizeLSTM" || node.InputCount() <= 10) return false;
    const auto * scale = node.InputPtr(10);
    if (!scale || !scale->Exists() || scale->Type() != ::spacemit::core::dtype::kFloat32) return false;
    const auto * scales = graph.GetConstantInitializer(scale->Name());
    if (!scales) return false;
    const auto dims = OnnxLogicalShape(*scale);
    if (dims.empty()) return false;
    const auto count = static_cast<size_t>(dims.back());
    const auto & bytes = scales->raw_data();
    if (count == 0 || count > SIZE_MAX / sizeof(float) || bytes.size() != count * sizeof(float)) return false;
    constexpr double kFp16NormalMin = 6.103515625e-5;  // 2^-14
    constexpr double kFp16MaxScale  = 65504.0 / 255.0;
    for (size_t i = 0; i < count; ++i) {
        float value;
        std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(value) || value < kFp16NormalMin || value > kFp16MaxScale) return false;
    }
    return true;
}

}  // namespace onnxruntime::spacemit
