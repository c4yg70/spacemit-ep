// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "backend/mlir/spine_mlir_implementation_selection.h"

namespace spacemit::backend {

SpineMlirConvImplementation SelectSpineMlirConvImplementation(const SpineMlirConvSelection & selection) {
    if (selection.group > 1) {
        if (selection.group == selection.input_channels && selection.group == selection.output_channels) {
            return SpineMlirConvImplementation::Depthwise;
        }
        return SpineMlirConvImplementation::Group;
    }
    return SpineMlirConvImplementation::Direct;
}

const char * SpineMlirConvImplementationName(SpineMlirConvImplementation implementation) {
    switch (implementation) {
        case SpineMlirConvImplementation::Direct:
            return "direct";
        case SpineMlirConvImplementation::Im2Col:
            return "im2col";
        case SpineMlirConvImplementation::Depthwise:
            return "depthwise";
        case SpineMlirConvImplementation::Group:
            return "group";
    }
    return "unknown";
}

SpineMlirMatMulImplementation SelectSpineMlirMatMulImplementation(const SpineMlirMatMulSelection & selection) {
    if (selection.m == 1) {
        return SpineMlirMatMulImplementation::Mv;
    }
    return selection.b_is_constant ? SpineMlirMatMulImplementation::Constant : SpineMlirMatMulImplementation::Online;
}

const char * SpineMlirMatMulImplementationName(SpineMlirMatMulImplementation implementation) {
    switch (implementation) {
        case SpineMlirMatMulImplementation::Constant:
            return "constant";
        case SpineMlirMatMulImplementation::Online:
            return "online";
        case SpineMlirMatMulImplementation::Mv:
            return "mv";
    }
    return "unknown";
}

}  // namespace spacemit::backend
