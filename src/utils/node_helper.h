// SPDX-FileCopyrightText: Copyright (c) 2025 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

//
// Created by daquexian on 8/3/18.
//

#pragma once

#include "utils/utils.h"

#include <onnx/onnx_pb.h>

#include "spe_kernel_data_types.h"

namespace spacemit::utils {

/**
 * Wrapping onnx::NodeProto for retrieving attribute values
 */
class NodeAttrHelper {
  public:
    explicit NodeAttrHelper(ONNX_NAMESPACE::NodeProto proto);

    float              get(const std::string & key, const float def_val) const;
    int                get(const std::string & key, const int def_val) const;
    std::vector<float> get(const std::string & key, const std::vector<float> & def_val) const;
    std::vector<int>   get(const std::string & key, const std::vector<int> & def_val) const;
    std::string        get(const std::string & key, const std::string & def_val) const;

    bool has_attr(const std::string & key) const;

    static ONNX_NAMESPACE::AttributeProto make_attribute(const std::string & key, const std::string & def_val);
    static ONNX_NAMESPACE::AttributeProto make_attribute(const std::string & key, const std::vector<float> & def_val);
    static ONNX_NAMESPACE::AttributeProto make_attribute(const std::string & key, const std::vector<int> & def_val);
    static ONNX_NAMESPACE::AttributeProto make_attribute(const std::string & key, const int def_val);
    static ONNX_NAMESPACE::AttributeProto make_attribute(const std::string & key, const float def_val);

  private:
    ONNX_NAMESPACE::NodeProto node_;
};

enum class AutoPadType {
    NOTSET = 0,
    VALID,
    SAME_UPPER,
    SAME_LOWER,
};

inline AutoPadType StringToAutoPadType(const std::string & str) {
    if (str.empty() || str == "NOTSET") {
        return AutoPadType::NOTSET;
    }
    if (str == "VALID") {
        return AutoPadType::VALID;
    }
    if (str == "SAME_UPPER") {
        return AutoPadType::SAME_UPPER;
    }
    if (str == "SAME_LOWER") {
        return AutoPadType::SAME_LOWER;
    }
    SPINE_THROW_EX("Unknown AutoPadType String");
}

inline int64_t ComputeOutputShape(int64_t in_dim,
                                  int64_t stride,
                                  int64_t kernel,
                                  int64_t dilation,
                                  int64_t pad_head,
                                  int64_t pad_tail) {
    const int64_t dkernel = dilation * (kernel - 1) + 1;
    const int64_t value   = in_dim + pad_head + pad_tail - dkernel;
    return static_cast<int64_t>(static_cast<double>(value) / stride + 1);
}

inline void ComputePad(int64_t     in_dim,
                       int64_t     stride,
                       int64_t     kernel,
                       int64_t     dilation,
                       AutoPadType pad_type,
                       int64_t &   pad_head,
                       int64_t &   pad_tail,
                       bool        force_symmetric_auto_padding = false) {
    switch (pad_type) {
        case AutoPadType::NOTSET:
            break;
        case AutoPadType::VALID:
            pad_head = 0;
            pad_tail = 0;
            break;
        case AutoPadType::SAME_UPPER:
        case AutoPadType::SAME_LOWER:
            {
                SPINE_EXPECT(dilation == 1, "Dilation not supported for SAME_UPPER or SAME_LOWER");

                // The ONNX spec pads until ceil(in_dim / stride) is reached.
                int64_t       legacy_target_size = (in_dim + stride - 1) / stride;
                int64_t       pad_needed         = (legacy_target_size - 1) * stride + kernel - in_dim;
                const int64_t actual_out_size =
                    ComputeOutputShape(in_dim, stride, kernel, /*dilation*/ 1, pad_needed, pad_needed);
                if (actual_out_size < legacy_target_size) {
                    pad_needed += 1;
                }
                if (force_symmetric_auto_padding) {
                    pad_needed = (pad_needed + 1) & ~1;
                }

                pad_head = (pad_type == AutoPadType::SAME_LOWER) ? (pad_needed + 1) / 2 : pad_needed / 2;
                pad_tail = pad_needed - pad_head;
            }
            break;
        default:
            SPINE_THROW_EX("ComputePad: pad type not supported");
    }
}

inline void ComputePadAndOutputShape(int64_t     in_dim,
                                     int64_t     stride,
                                     int64_t     kernel,
                                     int64_t     dilation,
                                     AutoPadType pad_type,
                                     int64_t &   pad_head,
                                     int64_t &   pad_tail,
                                     int64_t &   out_dim,
                                     bool        force_symmetric_auto_padding = false) {
    ComputePad(in_dim, stride, kernel, dilation, pad_type, pad_head, pad_tail, force_symmetric_auto_padding);
    out_dim = ComputeOutputShape(in_dim, stride, kernel, dilation, pad_head, pad_tail);
}

inline int64_t ComputeTotalPad(int64_t in_size,
                               int64_t stride,
                               int64_t adj,
                               int64_t kernel,
                               int64_t dilation,
                               int64_t out_size) {
    return std::max<int64_t>(0, (in_size - 1) * stride + adj + (kernel - 1) * dilation + 1 - out_size);
}

inline void DistributePadding(AutoPadType pad_type, const int64_t & total_pad, int64_t & pad_head, int64_t & pad_tail) {
    if (pad_type == AutoPadType::SAME_UPPER) {
        pad_head = total_pad / 2;
        pad_tail = total_pad - total_pad / 2;
    } else {
        pad_head = total_pad - total_pad / 2;
        pad_tail = total_pad / 2;
    }
}

// Shared Default/TileCompiler numerical admission policy, not the binary16
// minimum-normal bound. K is the original per-group reduction extent, before
// packing or convolution expansion. Every output-channel scale must pass.
inline bool IsInt8HpRequantScaleSafe(float requant_scale, int64_t logical_k) {
    if (logical_k <= 0 || !std::isfinite(requant_scale)) {
        return false;
    }
    constexpr float kMinRequantScale = 0x1p-8f;
    const float     max_scale        = mlir::speir::numeric_limits_max<_spe_fp16_>() / (127.f * 127.f * logical_k);
    return requant_scale >= kMinRequantScale && requant_scale <= max_scale;
}

}  // namespace spacemit::utils
