// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_item.h"

namespace spacemit::operator_impl {
namespace {

bool SupportsRowTable(const OperatorItem & item, DLDataType dtype) {
    const bool average = item.OpType() == "pd_op.pool2d_avg";
    const auto k = item.GetIntsAttribute("kernel_size"), s = item.GetIntsAttribute("strides", { 1, 1 }),
               d  = item.GetIntsAttribute("dilations", { 1, 1 });
    const auto nb = item.GetIntAttribute("nb");
    if (item.GetBoolAttribute("ceil_mode") || k.size() != 2 || s.size() != 2 || d.size() != 2 || k[0] != k[1] ||
        s[0] != s[1] || d[0] != d[1]) {
        return false;
    }
    if (dtype == core::dtype::kInt8) {
        return (nb == 32 || nb == 128) &&
               ((d[0] == 1 && ((k[0] == 2 && s[0] == 2) || ((k[0] == 3 || k[0] == 5) && (s[0] == 1 || s[0] == 2)) ||
                               (k[0] == 7 && s[0] == 2))) ||
                (k[0] == 3 && s[0] == 1 && d[0] == 2));
    }
    if (!average) {
        return (dtype == core::dtype::kFloat32 || dtype == core::dtype::kFloat16) && nb == 32 &&
               ((d[0] == 1 && ((k[0] == 3 && (s[0] == 1 || s[0] == 2)) || (k[0] == 5 && s[0] == 1))) ||
                (k[0] == 3 && s[0] == 1 && d[0] == 2));
    }
    return (nb == 32 && k[0] == 3 && s[0] == 1 && (d[0] == 1 || d[0] == 2)) ||
           (d[0] == 1 && s[0] == 2 &&
            ((dtype == core::dtype::kFloat32 && nb == 32 && (k[0] == 2 || k[0] == 3 || k[0] == 7)) ||
             (dtype == core::dtype::kFloat16 && nb == 64 && (k[0] == 3 || k[0] == 7))));
}

}  // namespace

std::unique_ptr<ComputeDispatch> CreateAlgorithmPoolDispatch(const OperatorItem &                 item,
                                                             const std::vector<SpineTensorInfo> & inputs,
                                                             const SpineTensorInfo &              output,
                                                             const NativeKernelOptions &          options) {
    if (item.OpType() != "pd_op.pool2d_avg" && item.OpType() != "pd_op.pool2d_max") {
        SPINE_THROW_INVALID_ARGUMENT("expected specialized pool2d operation");
    }
    if (SupportsRowTable(item, output.dtype)) {
        if (auto dispatch = CreatePool2DRowTableDispatch(item, inputs, output, options)) {
            return dispatch;
        }
    }
    // Shared ND fallback covers geometries absent from the row-table artifacts,
    // including ceil and non-square windows; both paths preserve -infinity max.
    return CreatePoolNdWindowDispatch(item, inputs, output, options);
}
}  // namespace spacemit::operator_impl
