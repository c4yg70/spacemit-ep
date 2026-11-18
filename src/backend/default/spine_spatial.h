// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#pragma once
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
// Spatial kernels require a contiguous final channel axis. Internal spatial and
// batch axes may have independent positive byte pitches. OperatorItem does not
// stage or reinterpret memrefs; channels-first requires explicit PIR transforms.
class SpatialOperatorItem : public OperatorItem {
  public:
    using OperatorItem::OperatorItem;

  protected:
    bool ChannelsFirstActivation() const override {
        const auto format = GetStringAttribute("data_format", "NHWC");
        if (format == "NCW" || format == "NCHW" || format == "NCDHW") {
            return true;
        }
        if (format == "NWC" || format == "NHWC" || format == "NDHWC") {
            return false;
        }
        SPINE_THROW_INVALID_ARGUMENT("unsupported native spatial data_format: {}", format);
    }
};
}  // namespace spacemit::operator_impl
