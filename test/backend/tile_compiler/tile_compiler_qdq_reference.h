// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace onnxruntime::spacemit::test_helpers {

enum class PublicMulRounding { kScalarRne, kRvvRnu };
// HP parameters are half in both paths; native half kernels also round the
// scaled accumulator and bias addition to half before integer conversion.
enum class DenseHpArithmetic { kFloatCompute, kHalfCompute };

inline int8_t ReferenceQuantizeNormalized(float value, int32_t zp) {
    if (std::isnan(value)) {
        return static_cast<int8_t>(zp);
    }
    if (value <= -128.0f - zp) {
        return int8_t(-128);
    }
    if (value >= 127.0f - zp) {
        return int8_t(127);
    }
    const float lower    = std::floor(value);
    const float fraction = value - lower;
    const float rounded =
        lower + (fraction > 0.5f || (fraction == 0.5f && static_cast<int32_t>(lower) % 2 != 0) ? 1.0f : 0.0f);
    return static_cast<int8_t>(std::clamp(static_cast<int32_t>(rounded) + zp, -128, 127));
}

// Ordinary quantized GAP stores this code before either FC observes it.
inline int8_t ReferenceAverageCode(int64_t centered_sum,
                                   int64_t count,
                                   float   input_scale,
                                   float   output_scale,
                                   int32_t output_zp) {
    const float scale = (input_scale / static_cast<float>(count)) / output_scale;
    return ReferenceQuantizeNormalized(static_cast<float>(centered_sum) * scale, output_zp);
}

// Independent UNFUSED baseline oracle for BuildEfficientNetBlock(kQdqInt8).
// It retains GAP/FC/Swish output encodings and does not model promoted FP16 SE.
// Legacy e2e users of this helper are excluded from CMake; their SE numeric gate
// must be migrated before reenabling them. Active promoted-SE arithmetic is
// independently tested in test/backend/default/operator/attention/se_module_test.cc.
// Fused Swish alone retains its separately authorized internal sigmoid policy.
// Dense HP arithmetic is selected separately from binary rounding.
// Q follows encoded RNE. Public Mul explicitly models either scalar RNE after
// zp or the RVV fixed-point path under RNU. The latter is validated for this
// fixture's dyadic encodings; it does not assert an arbitrary worker CSR mode.
// Equal-scale Add is integral and has the same result in both paths.
// It deliberately does not call a compiler pass or a production math kernel.
inline std::vector<float> ReferenceEfficientNetQdq(
    const std::vector<float> &                                    input,
    const std::unordered_map<std::string, std::vector<uint8_t>> & payloads,
    PublicMulRounding                                             mul_rounding,
    DenseHpArithmetic                                             dense_hp) {
    if (mul_rounding != PublicMulRounding::kScalarRne && mul_rounding != PublicMulRounding::kRvvRnu) {
        throw std::invalid_argument("Unmodeled public Mul rounding mode");
    }
    if (dense_hp != DenseHpArithmetic::kFloatCompute && dense_hp != DenseHpArithmetic::kHalfCompute) {
        throw std::invalid_argument("Unmodeled dense HP arithmetic");
    }
    constexpr int kH = 14, kW = 14, kInputC = 16, kExpandedC = 96, kHiddenC = 24;
    constexpr int kPixels = kH * kW;
    if (input.size() != kPixels * kInputC) {
        throw std::invalid_argument("EfficientNet QDQ reference expects NHWC [1,14,14,16]");
    }
    const auto floats = [&](const std::string & name, size_t count) {
        const auto & bytes = payloads.at(name);
        if (bytes.size() != count * sizeof(float)) {
            throw std::invalid_argument("Unexpected f32 fixture payload: " + name);
        }
        std::vector<float> result(count);
        std::memcpy(result.data(), bytes.data(), bytes.size());
        return result;
    };
    const auto integers = [&](const std::string & name, size_t count) {
        const auto & bytes = payloads.at(name);
        if (bytes.size() != count) {
            throw std::invalid_argument("Unexpected i8 fixture payload: " + name);
        }
        std::vector<int8_t> result(count);
        std::memcpy(result.data(), bytes.data(), bytes.size());
        return result;
    };

    struct Encoding {
        float   scale;
        int32_t zp;
    };

    const auto encoding = [&](const std::string & name) {
        const float scale = floats(name + "_scale", 1)[0];
        if (!std::isfinite(scale) || scale <= 0) {
            throw std::invalid_argument("Invalid activation scale: " + name);
        }
        return Encoding{ scale, integers(name + "_zp", 1)[0] };
    };
    // DW rounds before adding zp. The Swish calculation below is equivalent
    // for this fixture's dyadic encodings; it is not a general public unary
    // rounding contract. Implement ties-to-even independently of the process mode.
    const auto quantize_normalized = ReferenceQuantizeNormalized;
    const auto quantize            = [&](float value, Encoding enc) {
        return quantize_normalized(value / enc.scale, enc.zp);
    };
    // Public Q uses an f32 reciprocal and rounds AFTER adding zp. Keep this
    // separate from the Conv/Swish contract above. Fixture values are finite.
    const auto public_quantize = [&](float value, Encoding enc) {
        const float reciprocal = 1.0 / static_cast<double>(enc.scale);
        return quantize_normalized(value * reciprocal + static_cast<float>(enc.zp), 0);
    };
    // Public scalar binary dequantizes and computes in double, then converts
    // the normalized-plus-zp expression to float before nearbyintf (RNE).
    const auto public_binary = [&](int8_t lhs, Encoding lhs_enc, int8_t rhs, Encoding rhs_enc, Encoding out_enc,
                                   bool multiply) {
        if (multiply && mul_rounding == PublicMulRounding::kRvvRnu) {
            if (lhs_enc.scale != 0.125f || rhs_enc.scale != 0.125f || out_enc.scale != 0.125f || lhs_enc.zp != 3 ||
                rhs_enc.zp != 3 || out_enc.zp != 3) {
                throw std::invalid_argument("RVV Mul reference requires the fixture's .125 scale and zp 3");
            }
            // Public RVV ratio=.125 gives shift=17, multiplier=16384.
            // For every i8 pair the product fits i32, so vnclip under RNU
            // is exactly floor(product/8 + .5), BEFORE adding output zp.
            const int32_t product = (static_cast<int32_t>(lhs) - lhs_enc.zp) * (static_cast<int32_t>(rhs) - rhs_enc.zp);
            const int32_t rounded = static_cast<int32_t>(std::floor(static_cast<float>(product) * 0.125f + 0.5f));
            return static_cast<int8_t>(std::clamp(rounded + out_enc.zp, -128, 127));
        }
        const double lhs_real = (static_cast<double>(lhs) - lhs_enc.zp) * lhs_enc.scale;
        const double rhs_real = (static_cast<double>(rhs) - rhs_enc.zp) * rhs_enc.scale;
        const double value    = multiply ? lhs_real * rhs_real : lhs_real + rhs_real;
        return quantize_normalized(static_cast<float>(value / out_enc.scale + out_enc.zp), 0);
    };
    const auto real = [](int8_t value, Encoding enc) {
        return static_cast<float>(value - enc.zp) * enc.scale;
    };
    const auto half = [](float value) {
        return Ort::Float16_t(value).ToFloat();
    };

    const Encoding      x_encoding = encoding("x");
    std::vector<int8_t> x(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        x[i] = public_quantize(input[i], x_encoding);
    }
    // This fixture has two pointwise convolutions and a same-padded depthwise
    // convolution. Weights are logical ONNX [OC,IC/group,KH,KW], never packed.
    const auto conv = [&](const std::vector<int8_t> & values, const std::string & input_name,
                          const std::string & weight_name, const std::string & bias_name,
                          const std::string & output_name, int in_channels, int out_channels, bool depthwise,
                          int height, int width) {
        const int           kernel          = depthwise ? 3 : 1;
        const int           weight_channels = depthwise ? 1 : in_channels;
        const auto          weights = integers(weight_name + "_q", out_channels * weight_channels * kernel * kernel);
        const auto          weight_scale = floats(weight_name + "_scale", out_channels);
        const auto          weight_zp    = integers(weight_name + "_zp", out_channels);
        const auto          bias         = floats(bias_name, out_channels);
        const auto          in_enc = encoding(input_name), out_enc = encoding(output_name);
        // Independently apply the documented dense precision admission rule;
        // ordinary and HP epilogues have different zero-point/rounding order.
        const int           logical_k = weight_channels * kernel * kernel;
        const bool          use_hp = !depthwise && std::all_of(weight_scale.begin(), weight_scale.end(), [&](float ws) {
            const float scale = ws * in_enc.scale / out_enc.scale;
            return std::isfinite(scale) && scale >= 0x1p-8f && scale <= 65504.f / (127.f * 127.f * logical_k);
        });
        std::vector<int8_t> result(height * width * out_channels);
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                for (int oc = 0; oc < out_channels; ++oc) {
                    int32_t sum = 0, weight_sum = 0;
                    for (int ic = 0; ic < weight_channels; ++ic) {
                        for (int kh = 0; kh < kernel; ++kh) {
                            for (int kw = 0; kw < kernel; ++kw) {
                                const int ih = h + kh - kernel / 2, iw = w + kw - kernel / 2;
                                if (ih < 0 || ih >= height || iw < 0 || iw >= width) {
                                    continue;  // Encoded feature padding is the input zero point.
                                }
                                const int input_index  = (ih * width + iw) * in_channels + (depthwise ? oc : ic);
                                const int weight_index = ((oc * weight_channels + ic) * kernel + kh) * kernel + kw;
                                sum += (values[input_index] - in_enc.zp) * (weights[weight_index] - weight_zp[oc]);
                                weight_sum += weights[weight_index] - weight_zp[oc];
                            }
                        }
                    }
                    const float scale = in_enc.scale * weight_scale[oc] / out_enc.scale;
                    float       normalized;
                    int         output_zp;
                    if (!use_hp) {
                        normalized = static_cast<float>(sum) * scale + bias[oc] / out_enc.scale;
                        output_zp  = out_enc.zp;
                    } else {
                        if (weight_zp[oc] != 0) {
                            throw std::invalid_argument("Dense HP fixture requires symmetric weights");
                        }
                        // HP consumes a raw integer dot product and two prepared
                        // half parameters. Output zp is already inside its bias.
                        const int32_t        raw_sum        = sum + in_enc.zp * weight_sum;
                        const volatile float correction     = static_cast<float>(-in_enc.zp * weight_sum) * scale;
                        const float          corrected_bias = (correction + bias[oc] / out_enc.scale) + out_enc.zp;
                        const float          scaled         = static_cast<float>(raw_sum) * half(scale);
                        normalized                          = dense_hp == DenseHpArithmetic::kHalfCompute ?
                                                                  half(half(scaled) + half(corrected_bias)) :
                                                                  scaled + half(corrected_bias);
                        output_zp                           = 0;
                    }
                    result[(h * width + w) * out_channels + oc] = quantize_normalized(normalized, output_zp);
                }
            }
        }
        return result;
    };
    const auto swish = [&](const std::vector<int8_t> & values, const std::string & in_name,
                           const std::string & out_name) {
        const auto          in_enc = encoding(in_name), out_enc = encoding(out_name);
        std::vector<int8_t> result(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            const float value = real(values[i], in_enc);
            result[i]         = quantize(value / (1.0f + std::exp(-value)), out_enc);
        }
        return result;
    };
    const auto expand    = conv(x, "x", "w_expand", "b_expand", "e", kInputC, kExpandedC, false, kH, kW);
    const auto activate1 = swish(expand, "e", "a1");
    const auto depthwise = conv(activate1, "a1", "w_dw", "b_dw", "d", kExpandedC, kExpandedC, true, kH, kW);
    const auto feature   = swish(depthwise, "d", "a2");

    const auto          feature_enc = encoding("a2"), gate_enc = encoding("s4"), scaled_enc = encoding("scaled");
    const auto          pool_enc = encoding("g");
    std::vector<int8_t> pooled(kExpandedC);
    for (int c = 0; c < kExpandedC; ++c) {
        int32_t sum = 0;
        for (int p = 0; p < kPixels; ++p) {
            sum += feature[p * kExpandedC + c] - feature_enc.zp;
        }
        pooled[c] = ReferenceAverageCode(sum, kPixels, feature_enc.scale, pool_enc.scale, pool_enc.zp);
    }
    const auto          fc1     = conv(pooled, "g", "w_fc1", "b_fc1", "f1", kExpandedC, kHiddenC, false, 1, 1);
    const auto          hidden  = swish(fc1, "f1", "a3");
    const auto          fc2     = conv(hidden, "a3", "w_fc2", "b_fc2", "f2", kHiddenC, kExpandedC, false, 1, 1);
    const auto          fc2_enc = encoding("f2");
    std::vector<int8_t> gate(kExpandedC);
    for (int c = 0; c < kExpandedC; ++c) {
        const float sigmoid = 1.0f / (1.0f + std::exp(-real(fc2[c], fc2_enc)));
        gate[c]             = quantize_normalized(sigmoid / gate_enc.scale + gate_enc.zp, 0);
    }
    std::vector<int8_t> scaled(feature.size());
    for (size_t i = 0; i < scaled.size(); ++i) {
        scaled[i] = public_binary(feature[i], feature_enc, gate[i % kExpandedC], gate_enc, scaled_enc, true);
    }
    const auto project     = conv(scaled, "scaled", "w_project", "b_project", "p", kExpandedC, kInputC, false, kH, kW);
    const auto project_enc = encoding("p"), output_enc = encoding("a");
    std::vector<float> output(input.size());
    for (size_t i = 0; i < output.size(); ++i) {
        output[i] = real(public_binary(project[i], project_enc, x[i], x_encoding, output_enc, false), output_enc);
    }
    return output;
}

}  // namespace onnxruntime::spacemit::test_helpers
