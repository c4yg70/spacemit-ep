// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/fluid_meta/pir/transforms/general/graph_pass_context.h"
#include "paddle/fluid_meta/pir/transforms/general/pool_global_canonicalize_pass.h"

#include <algorithm>
#include <limits>

#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/pir/include/core/builtin_op.h"

namespace pir {
namespace {

bool ReadInteger(Attribute attr, int64_t * value) {
    if (attr.isa<Int64Attribute>()) {
        *value = attr.dyn_cast<Int64Attribute>().data();
    } else if (attr.isa<Int32Attribute>()) {
        *value = attr.dyn_cast<Int32Attribute>().data();
    } else {
        return false;
    }
    return true;
}

bool ReadArray(Operation * op, const char * key, std::vector<int64_t> * values) {
    const auto attr = op->attribute(key);
    if (!attr) return true;  // The caller supplies the ONNX default.
    const auto array = attr.dyn_cast<ArrayAttribute>();
    if (!array || array.size() != values->size()) return false;
    for (size_t i = 0; i < values->size(); ++i) {
        if (!ReadInteger(array.at(i), &(*values)[i])) return false;
    }
    return true;
}

bool ReadScalar(Operation * op, const char * key, int64_t * value) {
    const auto attr = op->attribute(key);
    return !attr || ReadInteger(attr, value);
}

bool CoversDomain(Operation * op) {
    if ((op->name() != "pd_op.pool2d_avg" && op->name() != "pd_op.pool2d_max") || op->num_operands() != 6 ||
        op->num_results() != 1 || !op->operand_source(0)) return false;
    // Local imports reserve pad and four encoding slots. Canonicalize before
    // binding encodings or preparing immutable padding.
    for (uint32_t i = 1; i < op->num_operands(); ++i) {
        if (op->operand_source(i)) return false;
    }
    const auto layout = op->attribute("data_format").dyn_cast<StrAttribute>();
    if (!layout || (layout.AsString() != "NHWC" && layout.AsString() != "NCHW")) return false;
    const auto input = ValueDims(op->operand_source(0)), output = ValueDims(op->result(0));
    if (input.size() != 4 || output.size() != 4) return false;
    const size_t spatial = layout.AsString() == "NHWC" ? 1 : 2;
    const size_t channel = layout.AsString() == "NHWC" ? 3 : 1;
    if ((input[0] >= 0 && output[0] >= 0 && input[0] != output[0]) ||
        (input[channel] >= 0 && output[channel] >= 0 && input[channel] != output[channel]) ||
        input[spatial] <= 0 || input[spatial + 1] <= 0 ||
        output[spatial] != 1 || output[spatial + 1] != 1) return false;

    std::vector<int64_t> kernel(2), stride(2, 1), pads(4, 0), dilation(2, 1);
    int64_t ceil_mode = 0, include_pad = 0;
    if (!op->attribute("kernel_size") || !ReadArray(op, "kernel_size", &kernel) ||
        !ReadArray(op, "strides", &stride) || !ReadArray(op, "paddings", &pads) ||
        !ReadArray(op, "dilations", &dilation) || !ReadScalar(op, "ceil_mode", &ceil_mode) || ceil_mode != 0 ||
        !ReadScalar(op, "count_include_pad", &include_pad) || (include_pad != 0 && include_pad != 1) ||
        !std::all_of(pads.begin(), pads.end(), [](int64_t p) { return p >= 0; })) return false;
    const auto auto_pad = op->attribute("padding_algorithm");
    if (auto_pad) {
        const auto mode = auto_pad.dyn_cast<StrAttribute>();
        if (!mode || (mode.AsString() != "NOTSET" && mode.AsString() != "EXPLICIT" && mode.AsString() != "VALID") ||
            (mode.AsString() == "VALID" && std::any_of(pads.begin(), pads.end(), [](int64_t p) { return p != 0; })))
            return false;
    }
    for (size_t axis = 0; axis < 2; ++axis) {
        const int64_t extent = input[spatial + axis], begin = pads[axis], end = pads[axis + 2];
        if (kernel[axis] <= 0 || stride[axis] <= 0 || dilation[axis] != 1) return false;
        // Prove the floor output count independently of InferShape, whose
        // signed integer division truncates negative numerators toward zero.
        const auto limit = std::numeric_limits<int64_t>::max();
        if (extent > limit - begin || extent + begin > limit - end) return false;
        const int64_t padded = extent + begin + end;
        if (padded < kernel[axis] || padded - kernel[axis] >= stride[axis] ||
            kernel[axis] - begin < extent) return false;
        // Excluded pads do not contribute to the average divisor. Included
        // pads are equivalent only when the sole window contains no pad taps.
        if (op->name() == "pd_op.pool2d_avg" && include_pad && (begin != 0 || kernel[axis] != extent)) return false;
    }
    return true;
}

class PoolGlobalCanonicalizePass : public Pass {
  public:
    PoolGlobalCanonicalizePass() : Pass("pool_global_canonicalize_pass", 2) {}
    void Run(Operation * module) override {
        auto * outputs = ::pir::GraphOutputs(*this);
        auto & block = module->dyn_cast<ModuleOp>().block();
        for (auto it = block.begin(); it != block.end();) {
            auto * op = &*it++;
            if (!CoversDomain(op) || op->HasAttribute("mb") || op->HasAttribute("nb")) continue;
            auto attrs = op->attributes();
            for (const char * name : {"kernel_size", "strides", "paddings", "dilations", "ceil_mode",
                                      "count_include_pad", "padding_algorithm", "storage_order"}) attrs.erase(name);
            auto * global = CreateOpBefore(op, block,
                op->name() == "pd_op.pool2d_avg" ? "pd_op.poolnd_global_avg" : "pd_op.poolnd_global_max",
                {op->operand_source(0), {}, {}, {}, {}}, attrs, op->result(0).type());
            ReplaceValueAndOutputs(op->result(0), global->result(0), outputs);
            op->Erase();
        }
    }
};
}  // namespace

std::unique_ptr<Pass> CreatePoolGlobalCanonicalizePass() { return std::make_unique<PoolGlobalCanonicalizePass>(); }
}  // namespace pir
