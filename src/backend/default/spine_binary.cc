// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "backend/default/impl/operator_dispatch.h"
#include "backend/default/operator_def.h"
#include "paddle/pir/include/core/builtin_attribute.h"
#include "paddle/pir/include/core/operation.h"

namespace spacemit::operator_impl {
void ValidateBinaryGeometry(const OperatorItem &                 item,
                            const std::vector<SpineTensorInfo> & inputs,
                            const SpineTensorInfo &              output) {
    // Canonical PRelu broadcasts slope into X, never X into slope. Validate
    // the concrete geometry again when previously symbolic dimensions bind.
    if (item.OpType() == "pd_op.prelu" &&
        (inputs.size() < 2 || inputs[1].shape.size() > inputs[0].shape.size() || output.shape != inputs[0].shape)) {
        SPINE_THROW_INVALID_ARGUMENT("pd_op.prelu slope must broadcast into the data shape");
    }
    if (item.OpType() == "pd_op.geglu" || item.OpType() == "pd_op.swiglu") {
        if (inputs.size() < 2 || inputs[0].shape != inputs[1].shape || output.shape != inputs[0].shape) {
            SPINE_THROW_INVALID_ARGUMENT("{} requires identical input and output shapes", item.OpType());
        }
        if ((output.dtype != core::dtype::kFloat32 && output.dtype != core::dtype::kFloat16) ||
            inputs[0].dtype != output.dtype || inputs[1].dtype != output.dtype) {
            SPINE_THROW_INVALID_ARGUMENT("{} supports matching FP32 or FP16 tensors only", item.OpType());
        }
    }
}

std::unique_ptr<ComputeDispatch> SelectBinaryDispatch(const DispatchInputs & args) {
    const auto & output = args.SingleOutput();
    if (args.item.OpType() == "pd_op.geglu" || args.item.OpType() == "pd_op.swiglu") {
        if (args.item.GetStringAttribute("precision") == "int8" || args.item.HasInput(2)) {
            SPINE_THROW_INVALID_ARGUMENT("{} does not support quantized execution", args.item.OpType());
        }
        ValidateDataSlots(args.item, 2);
        ValidateBinaryGeometry(args.item, args.inputs, output);
        std::string kind = args.item.OpType();
        if (kind == "pd_op.geglu") {
            if (args.item.HasAttribute("approximate") &&
                !args.item.Operation().attribute("approximate").isa<pir::StrAttribute>()) {
                SPINE_THROW_INVALID_ARGUMENT("Default GeGLU approximate attribute must be string");
            }
            const auto approximate = args.item.GetStringAttribute("approximate", "none");
            if (approximate != "none" && approximate != "tanh") {
                SPINE_THROW_INVALID_ARGUMENT("Default GeGLU approximate must be none or tanh");
            }
            if (approximate == "tanh") {
                kind = "pd_op.geglu_tanh";
            }
        }
        return CreateBinaryDispatch(kind, args.inputs[0], args.inputs[1], output, args.options);
    }
    if (args.item.GetStringAttribute("precision") == "int8" || args.item.HasInput(2)) {
        return CreateInt8BinaryDispatch(args.item, args.inputs, output, args.options);
    }
    ValidateDataSlots(args.item, 2);
    std::string kind = args.item.OpType();
    if (kind == "pd_op.mod") {
        const auto fmod = args.item.GetIntAttribute("fmod", 0);
        SPINE_EXPECT(fmod == 0 || fmod == 1, "Default Mod fmod must be 0 or 1");
        if (fmod == 1) {
            kind = "pd_op.mod_trunc";
        }
    }
    return CreateBinaryDispatch(kind, args.inputs[0], args.inputs[1], output, args.options);
}
}  // namespace spacemit::operator_impl
