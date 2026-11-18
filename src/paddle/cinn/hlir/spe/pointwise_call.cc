// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT
#include "paddle/cinn/hlir/spe/pointwise_call.h"
#include "paddle/cinn/backends/kernel_abi.h"
#include "paddle/cinn/hlir/spe/tile_op_strategy.h"
#include "paddle/cinn/ir/utils/ir_compare.h"

namespace cinn::hlir::spe {
ir::Expr Binary2DCall::Encode() const {
    const auto * abi = backends::GetKernelAbi("spekernel_ext", kernel);
    PADDLE_ENFORCE_EQ(abi != nullptr && (kernel == "spe_binary_2d" || kernel == "spe_binary_2d_quantize"), true,
                      ::common::errors::InvalidArgument("Binary2DCall requires a registered binary 2D kernel"));
    std::vector<ir::Expr> reads;
    for (const auto & a : addresses) {
        reads.insert(reads.end(), { a.tensor, a.offset_bytes, a.pitch_bytes });
    }
    for (const auto & r : inputs) {
        reads.insert(reads.end(), { r.rows, r.cols });
    }
    reads.insert(reads.end(), parameters.begin(), parameters.end());
    PADDLE_ENFORCE_EQ(reads.size(), abi->min_reads,
                      ::common::errors::InvalidArgument("Binary2DCall parameter count disagrees with kernel ABI"));
    return MakeSpeCall(kernel, reads, { addresses[2].tensor, addresses[2].offset_bytes }, attrs);
}

std::optional<Binary2DCall> Binary2DCall::Decode(const ir::Call & call) {
    if (backends::SpeStringAttr(&call, "spe.name_space", "") != "spekernel_ext" ||
        (call.name != "spe_binary_2d" && call.name != "spe_binary_2d_quantize")) {
        return std::nullopt;
    }
    const auto * abi = backends::GetKernelAbi("spekernel_ext", call.name);
    if (!abi || call.read_args.size() != abi->min_reads || call.write_args.size() != 2) {
        return std::nullopt;
    }
    Binary2DCall result;
    result.kernel = call.name;
    result.attrs  = call.attrs;
    size_t slot   = 0;
    for (auto & a : result.addresses) {
        a = { call.read_args[slot], call.read_args[slot + 1], call.read_args[slot + 2] };
        slot += 3;
    }
    for (auto & r : result.inputs) {
        r = { call.read_args[slot], call.read_args[slot + 1] };
        slot += 2;
    }
    if (!ir::ir_utils::IRCompare(call.write_args[0], result.addresses[2].tensor) ||
        !ir::ir_utils::IRCompare(call.write_args[1], result.addresses[2].offset_bytes)) {
        return std::nullopt;
    }
    result.parameters.assign(call.read_args.begin() + slot, call.read_args.end());
    return result;
}
}  // namespace cinn::hlir::spe
