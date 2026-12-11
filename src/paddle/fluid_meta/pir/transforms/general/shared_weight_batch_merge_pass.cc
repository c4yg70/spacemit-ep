// SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
// SPDX-License-Identifier: MIT

#include "paddle/fluid_meta/pir/transforms/general/shared_weight_batch_merge_pass.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <glog/logging.h>

#include "paddle/common/enforce.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/normalization_utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/quantization_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/buffer_alias_analysis.h"
#include "paddle/fluid_meta/pir/transforms/general/fusion_pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/pass_utils.h"
#include "paddle/fluid_meta/pir/transforms/general/quantization_context.h"
#include "paddle/fluid_meta/pir/transforms/general/static_tensor_utils.h"
#include "paddle/pir/include/core/block.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/core/ir_context.h"
#include "paddle/pir/include/core/op_trait.h"
#include "paddle/pir/include/core/operation.h"
#include "paddle/pir/include/pass/pass_registry.h"

namespace pir {
namespace {

using Dims = std::vector<int64_t>;

enum class OperandRole : uint8_t {
    kSharedParam,
    kPairedActivation,
};

struct OpPairSpec {
    int64_t                  batch_a = 0;
    int64_t                  batch_b = 0;
    std::vector<OperandRole> roles;
    bool                     is_seed = false;
    Value                    weight_a;
    int64_t                  weight_bytes = 0;
};

int64_t ElementBytes(Type dtype) {
    if (dtype.isa<Int8Type>() || dtype.isa<UInt8Type>() || dtype.isa<BoolType>()) return 1;
    if (dtype.isa<Float16Type>() || dtype.isa<BFloat16Type>() || dtype.isa<Int16Type>() || dtype.isa<UInt16Type>())
        return 2;
    if (dtype.isa<Float32Type>() || dtype.isa<Int32Type>() || dtype.isa<UInt32Type>()) return 4;
    if (dtype.isa<Float64Type>() || dtype.isa<Int64Type>() || dtype.isa<UInt64Type>()) return 8;
    return 0;
}

bool StaticPositiveTensor(Value value, Dims * dims, int64_t * num_bytes = nullptr) {
    if (!value || !value.type().isa<DenseTensorType>()) return false;
    const auto dt         = value.type().cast<DenseTensorType>();
    const auto elem_bytes = ElementBytes(dt.dtype());
    if (elem_bytes <= 0) return false;
    *dims = ::common::vectorize(dt.dims());
    int64_t count = 1;
    if (dims->empty() || !static_tensor::Product(*dims, &count)) return false;
    if (num_bytes != nullptr) {
        if (count > std::numeric_limits<int64_t>::max() / elem_bytes) return false;
        *num_bytes = count * elem_bytes;
    }
    return true;
}

bool SameMetadata(Value a, Value b) {
    const auto x = a.type().dyn_cast<DenseTensorType>();
    const auto y = b.type().dyn_cast<DenseTensorType>();
    if (!x || !y) return false;
    return x.dtype() == y.dtype() && x.data_layout() == y.data_layout() &&
           x.lod() == y.lod() && x.offset() == y.offset();
}

DenseTensorType ReplaceBatchDim(DenseTensorType type, int64_t new_batch) {
    auto dims = ::common::vectorize(type.dims());
    if (dims.empty()) return type;
    dims[0]   = new_batch;
    return DenseTensorType::get(type.ir_context(), type.dtype(), ::common::make_ddim(dims),
                                type.data_layout(), type.lod(), type.offset());
}

bool NormalizeAxis(int64_t * axis, size_t rank) {
    const auto r = static_cast<int64_t>(rank);
    if (*axis < -r || *axis >= r) return false;
    if (*axis < 0) *axis += r;
    return true;
}

bool IsDiagnosticAttr(const std::string & name) {
    return name == "sym_shape_str" || name.rfind("spine.", 0) == 0;
}

bool SemanticAttributesEqual(const Operation * a, const Operation * b) {
    size_t count_a = 0;
    for (const auto & [name, attr] : a->attributes()) {
        if (IsDiagnosticAttr(name)) continue;
        ++count_a;
        const auto other = b->attribute(name);
        if (!other || other != attr) return false;
    }
    size_t count_b = 0;
    for (const auto & [name, _] : b->attributes()) {
        if (!IsDiagnosticAttr(name)) ++count_b;
    }
    return count_a == count_b;
}

AttributeMap CloneSemanticAttributes(const Operation * op) {
    AttributeMap out;
    for (const auto & [name, attr] : op->attributes()) {
        if (!IsDiagnosticAttr(name)) {
            out[name] = attr;
        }
    }
    return out;
}

bool IsConvSeedOp(std::string_view name) {
    return name == "pd_op.conv1d" || name == "pd_op.conv2d" || name == "pd_op.conv3d";
}

bool IsConvTransposeSeedOp(std::string_view name) {
    return name == "pd_op.conv1d_transpose" || name == "pd_op.conv2d_transpose" ||
           name == "pd_op.conv3d_transpose";
}

bool IsNormOp(std::string_view name) {
    return name == "pd_op.batch_norm" || name == "pd_op.instance_norm" || name == "pd_op.group_norm" ||
           name == "pd_op.layer_norm" || name == "pd_op.rms_norm" || name == "pd_op.simplified_layer_norm";
}

bool IsUnaryElementwiseOp(std::string_view name) {
    return name == "pd_op.relu" || name == "pd_op.leaky_relu" || name == "pd_op.gelu" ||
           name == "pd_op.sigmoid" || name == "pd_op.tanh" || name == "pd_op.clip" ||
           name == "pd_op.swish" || name == "pd_op.hard_sigmoid" || name == "pd_op.hard_swish" ||
           name == "pd_op.elu" || name == "pd_op.silu" || name == "pd_op.abs" ||
           name == "pd_op.exp" || name == "pd_op.sqrt" || name == "pd_op.rsqrt" ||
           name == "pd_op.neg" || name == "pd_op.cast";
}

bool IsBinaryElementwiseOp(std::string_view name) {
    return name == "pd_op.add" || name == "pd_op.sub" || name == "pd_op.mul" ||
           name == "pd_op.div" || name == "pd_op.maximum" || name == "pd_op.minimum";
}

bool IsSpatialPoolOp(std::string_view name) {
    return name == "pd_op.pool1d_max" || name == "pd_op.pool2d_max" || name == "pd_op.pool3d_max" ||
           name == "pd_op.pool1d_avg" || name == "pd_op.pool2d_avg" || name == "pd_op.pool3d_avg" ||
           name == "pd_op.poolnd_global_max" || name == "pd_op.poolnd_global_avg";
}

bool IsQuantOp(std::string_view name) {
    return name == "pd_op.quantize_linear" || name == "pd_op.dequantize_linear" ||
           name == "pd_op.requantize_linear";
}

bool IsSupportedOpName(std::string_view name) {
    return IsConvSeedOp(name) || IsConvTransposeSeedOp(name) || name == "pd_op.matmul" ||
           IsNormOp(name) || IsUnaryElementwiseOp(name) || IsBinaryElementwiseOp(name) ||
           IsSpatialPoolOp(name) || IsQuantOp(name) || name == "pd_op.pad" || name == "pd_op.split" ||
           name == "pd_op.concat" || name == "pd_op.slice" || name == "pd_op.transpose" ||
           name == "pd_op.softmax" || name == "pd_op.log_softmax" || name == "pd_op.depth_to_space";
}

bool IsConstantDefiningOp(Operation * op) {
    if (op == nullptr) return false;
    const auto name = op->name();
    return name == "pd_op.assign_value" || name == "builtin.parameter" ||
           name == "pd_op.full" || name == "pd_op.constant";
}

Value UnwrapWeightSource(Value v) {
    if (!v) return {};
    if (auto * dq = v.defining_op(); IsNamed(dq, "pd_op.dequantize_linear") && dq->num_operands() >= 1) {
        return dq->operand_source(0);
    }
    return v;
}

bool IsConstantValue(Value                            v,
                     const QuantizationContext *      constants,
                     const std::unordered_set<Value> & init_set) {
    if (!v) return false;
    if (constants != nullptr && constants->IsInitializer(v)) return true;
    if (init_set.count(v) != 0) return true;
    return IsConstantDefiningOp(v.defining_op());
}

bool SameSharedParam(Value a, Value b, const QuantizationContext * constants) {
    if (!a && !b) return true;
    if (!a || !b) return false;
    return SameParameter(a, b, constants) || SameDequantizedValue(a, b, constants);
}

bool SameNonBatchShape(const Dims & a, const Dims & b) {
    if (a.size() != b.size() || a.size() < 2) return false;
    for (size_t d = 1; d < a.size(); ++d) {
        if (a[d] != b[d]) return false;
    }
    return true;
}

bool CanBroadcastAlongBatch(Value param, size_t result_rank) {
    Dims dims;
    if (!StaticPositiveTensor(param, &dims)) {
        // Logical scalar (rank 0) broadcasts cleanly along batch.
        const auto dt = param.type().dyn_cast<DenseTensorType>();
        return dt && ElementBytes(dt.dtype()) > 0 && dt.dims().size() == 0;
    }
    return dims.size() < result_rank || dims[0] == 1;
}

int64_t TensorByteSize(Value v) {
    Dims    dims;
    int64_t bytes = 0;
    return StaticPositiveTensor(v, &dims, &bytes) ? bytes : 0;
}

int64_t ResultIndex(Operation * op, Value v) {
    for (uint32_t i = 0; i < op->num_results(); ++i) {
        if (op->result(i) == v) return static_cast<int64_t>(i);
    }
    return -1;
}

// Compute a deterministic lightweight bucket key for seed ops sharing the same
// constant weight value or identical constant payload bytes.
struct SeedBucketKey {
    std::string op_name;
    Type        weight_type;
    size_t      content_tag = 0;
    bool        by_content  = false;
    Value       weight_val;

    bool operator==(const SeedBucketKey & o) const {
        if (op_name != o.op_name || weight_type != o.weight_type || by_content != o.by_content) return false;
        return by_content ? content_tag == o.content_tag : weight_val == o.weight_val;
    }
};

struct SeedBucketKeyHash {
    size_t operator()(const SeedBucketKey & k) const {
        size_t h = std::hash<std::string>{}(k.op_name);
        h ^= std::hash<Type>{}(k.weight_type) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        const size_t tag = k.by_content ? k.content_tag : std::hash<Value>{}(k.weight_val);
        h ^= tag + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

size_t SampleBytesHash(const std::vector<uint8_t> & bytes) {
    size_t       h    = bytes.size() * 0x9e3779b97f4a7c15ULL;
    const size_t n    = bytes.size();
    const size_t step = std::max<size_t>(1, n / 64);
    for (size_t i = 0; i < n; i += step) {
        h ^= static_cast<size_t>(bytes[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    if (n > 0) {
        h ^= static_cast<size_t>(bytes.back()) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

struct ValuePairHash {
    size_t operator()(const std::pair<Value, Value> & p) const {
        size_t h = std::hash<Value>{}(p.first);
        h ^= std::hash<Value>{}(p.second) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct OpOperandKey {
    Operation * op  = nullptr;
    uint32_t    idx = 0;

    bool operator==(const OpOperandKey & o) const { return op == o.op && idx == o.idx; }
};

struct OpOperandKeyHash {
    size_t operator()(const OpOperandKey & k) const {
        size_t h = std::hash<Operation *>{}(k.op);
        h ^= std::hash<uint32_t>{}(k.idx) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

class BatchMergeContext {
  public:
    BatchMergeContext(Block &                            block,
                      std::vector<Value> *               outputs,
                      const QuantizationContext *        constants,
                      const std::unordered_set<Value> &  init_set,
                      const std::unordered_set<Value> &  unique_storage,
                      const SharedWeightBatchMergeOptions & options)
        : block_(block),
          outputs_(outputs),
          constants_(constants),
          init_set_(init_set),
          unique_storage_(unique_storage),
          options_(options) {
        if (outputs_ != nullptr) {
            output_set_.insert(outputs_->begin(), outputs_->end());
        }
        RefreshBlockIndex();
    }

    void RefreshBlockIndex() {
        block_ops_.clear();
        op_pos_.clear();
        for (Operation & op : block_) {
            op_pos_[&op] = block_ops_.size();
            block_ops_.push_back(&op);
        }
    }

    bool IsEligibleOp(Operation * op) const {
        if (op == nullptr || op->GetParent() != &block_) return false;
        if (op->num_regions() != 0 || op->num_results() == 0 || op->HasTrait<SideEffectTrait>()) return false;
        if (!IsSupportedOpName(op->name())) return false;
        for (uint32_t r = 0; r < op->num_results(); ++r) {
            if (unique_storage_.count(op->result(r)) != 0) return false;
        }
        return true;
    }

    // Invariant: paired operations must match operands and results strictly by
    // slot index (positional correspondence, including multi-input ops such as
    // pd_op.concat). Downstream growth and rewrite rely on operand i of `a`
    // pairing exclusively with operand i of `b`.
    bool CanPairOps(Operation * a, Operation * b, OpPairSpec * spec) const {
        if (a == nullptr || b == nullptr || a == b) return false;
        if (!IsEligibleOp(a) || !IsEligibleOp(b)) return false;
        const std::string name = a->name();
        if (name != b->name()) return false;
        if (a->num_operands() != b->num_operands() || a->num_results() != b->num_results()) return false;
        if (!SemanticAttributesEqual(a, b)) return false;

        // Validate all results share metadata, non-batch dimensions, and uniform (batch_a, batch_b).
        int64_t batch_a = 0;
        int64_t batch_b = 0;
        size_t  res0_rank = 0;
        for (uint32_t r = 0; r < a->num_results(); ++r) {
            Dims da, db;
            if (!StaticPositiveTensor(a->result(r), &da) || !StaticPositiveTensor(b->result(r), &db)) return false;
            if (!SameMetadata(a->result(r), b->result(r)) || !SameNonBatchShape(da, db)) return false;
            if (r == 0) {
                batch_a   = da[0];
                batch_b   = db[0];
                res0_rank = da.size();
                if (batch_a <= 0 || batch_b <= 0 || batch_a > std::numeric_limits<int64_t>::max() - batch_b) {
                    return false;
                }
            } else if (da[0] != batch_a || db[0] != batch_b) {
                return false;
            }
        }

        auto check_activation = [&](uint32_t idx, Dims * out_da = nullptr) -> bool {
            if (idx >= a->num_operands()) return false;
            const auto va = a->operand_source(idx);
            const auto vb = b->operand_source(idx);
            Dims       da, db;
            if (!StaticPositiveTensor(va, &da) || !StaticPositiveTensor(vb, &db)) return false;
            if (!SameMetadata(va, vb) || !SameNonBatchShape(da, db)) return false;
            if (da[0] != batch_a || db[0] != batch_b) return false;
            if (out_da != nullptr) *out_da = std::move(da);
            return true;
        };

        auto check_tail_shared = [&](uint32_t start_idx) -> bool {
            for (uint32_t i = start_idx; i < a->num_operands(); ++i) {
                if (!SameSharedParam(a->operand_source(i), b->operand_source(i), constants_)) return false;
            }
            return true;
        };

        OpPairSpec out;
        out.batch_a = batch_a;
        out.batch_b = batch_b;
        out.roles.assign(a->num_operands(), OperandRole::kSharedParam);

        if (IsConvSeedOp(name) || IsConvTransposeSeedOp(name)) {
            if (a->num_operands() < 2) return false;
            Dims in_dims;
            if (!check_activation(0, &in_dims) || in_dims.size() < 3 || in_dims.size() > 5) return false;
            const auto wa = a->operand_source(1);
            const auto wb = b->operand_source(1);
            if (!SameSharedParam(wa, wb, constants_)) return false;
            const auto raw_w = UnwrapWeightSource(wa);
            if (!IsConstantValue(raw_w, constants_, init_set_)) return false;
            if (!check_tail_shared(2)) return false;
            if (IsConvTransposeSeedOp(name)) {
                if (const auto out_size = a->attribute("output_size")) {
                    const auto vals = ReadIntegerArrayAttr(out_size);
                    if (!vals || vals->size() != in_dims.size() - 2) return false;
                }
            }
            out.roles[0]     = OperandRole::kPairedActivation;
            out.is_seed      = true;
            out.weight_a     = raw_w;
            out.weight_bytes = TensorByteSize(raw_w);
            if (out.weight_bytes <= 0) return false;
        } else if (name == "pd_op.matmul") {
            if (a->num_operands() < 2) return false;
            Dims in_dims, w_dims;
            if (!check_activation(0, &in_dims)) return false;
            const auto wa = a->operand_source(1);
            const auto wb = b->operand_source(1);
            if (!SameSharedParam(wa, wb, constants_)) return false;
            const auto raw_w = UnwrapWeightSource(wa);
            if (!IsConstantValue(raw_w, constants_, init_set_) || !StaticPositiveTensor(wa, &w_dims) ||
                w_dims.size() != 2) {
                return false;
            }
            if (in_dims.size() == 2) {
                if (const auto attr = a->attribute("transA").dyn_cast<BoolAttribute>(); attr && attr.data()) {
                    return false;
                }
                if (const auto attr = a->attribute("transpose_x").dyn_cast<BoolAttribute>(); attr && attr.data()) {
                    return false;
                }
            }
            if (!check_tail_shared(2)) return false;
            out.roles[0]     = OperandRole::kPairedActivation;
            out.is_seed      = true;
            out.weight_a     = raw_w;
            out.weight_bytes = TensorByteSize(raw_w);
            if (out.weight_bytes <= 0) return false;
        } else if (IsNormOp(name)) {
            if (a->num_operands() < 2) return false;
            Dims in_dims;
            if (!check_activation(0, &in_dims)) return false;
            if (name == "pd_op.layer_norm" || name == "pd_op.rms_norm" || name == "pd_op.simplified_layer_norm") {
                int64_t axis = IntAttr(a, "axis", -1);
                if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
            } else if (name == "pd_op.batch_norm" || name == "pd_op.instance_norm" || name == "pd_op.group_norm") {
                int64_t ch = IntAttr(a, "channel_axis", static_cast<int64_t>(in_dims.size()) - 1);
                if (!NormalizeAxis(&ch, in_dims.size()) || ch == 0) return false;
            }
            if (!check_tail_shared(1)) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (IsUnaryElementwiseOp(name) || IsSpatialPoolOp(name) || name == "pd_op.depth_to_space") {
            if (a->num_operands() < 1 || !check_activation(0) || !check_tail_shared(1)) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (IsBinaryElementwiseOp(name)) {
            if (a->num_operands() < 2 || !check_tail_shared(2)) return false;
            int paired_count = 0;
            for (uint32_t i = 0; i < 2; ++i) {
                const auto va = a->operand_source(i);
                const auto vb = b->operand_source(i);
                if (SameSharedParam(va, vb, constants_) && CanBroadcastAlongBatch(va, res0_rank)) {
                    out.roles[i] = OperandRole::kSharedParam;
                } else if (check_activation(i)) {
                    out.roles[i] = OperandRole::kPairedActivation;
                    ++paired_count;
                } else {
                    return false;
                }
            }
            if (paired_count == 0) return false;
        } else if (name == "pd_op.pad") {
            Dims in_dims;
            if (a->num_operands() != 1 || !check_activation(0, &in_dims)) return false;
            const auto paddings = ReadIntegerArrayAttr(a->attribute("paddings"));
            if (!paddings || paddings->size() != 2 * in_dims.size()) return false;
            if ((*paddings)[0] != 0 || (*paddings)[1] != 0) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.split") {
            Dims in_dims;
            if (a->num_operands() != 1 || !check_activation(0, &in_dims)) return false;
            int64_t axis = IntAttr(a, "axis", 0);
            if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.concat") {
            if (a->num_operands() < 1) return false;
            Dims in_dims;
            if (!check_activation(0, &in_dims)) return false;
            int64_t axis = IntAttr(a, "axis", 0);
            if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
            for (uint32_t i = 0; i < a->num_operands(); ++i) {
                if (!check_activation(i)) return false;
                out.roles[i] = OperandRole::kPairedActivation;
            }
        } else if (name == "pd_op.slice") {
            Dims in_dims;
            if (a->num_operands() != 1 || !check_activation(0, &in_dims)) return false;
            const auto axes = ReadIntegerArrayAttr(a->attribute("axes"));
            if (!axes || axes->empty()) return false;
            for (int64_t axis : *axes) {
                if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
            }
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.transpose") {
            Dims in_dims;
            if (a->num_operands() != 1 || !check_activation(0, &in_dims)) return false;
            const auto perm = ReadIntegerArrayAttr(a->attribute("perm"));
            if (!perm || perm->size() != in_dims.size() || (*perm)[0] != 0) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.quantize_linear" || name == "pd_op.dequantize_linear") {
            Dims in_dims;
            if (a->num_operands() != 3 || !check_activation(0, &in_dims) || !check_tail_shared(1)) return false;
            const auto scale_dims    = ValueDims(a->operand_source(1));
            const auto zp_dims       = ValueDims(a->operand_source(2));
            const bool scalar_scale  = scale_dims.empty() || (scale_dims.size() == 1 && scale_dims[0] == 1);
            const bool scalar_zp     = zp_dims.empty() || (zp_dims.size() == 1 && zp_dims[0] == 1);
            std::string qtype;
            try {
                qtype = paddle::dialect::QuantizationType(a->attributes(), scalar_scale);
            } catch (const std::invalid_argument &) {
                return false;
            }
            if (qtype == "pertensor") {
                if (!scalar_scale || !scalar_zp) return false;
            } else if (qtype == "perchannel") {
                const auto axis_attr = paddle::dialect::QuantizationAxisAttribute(a->attributes());
                const auto axis_opt  = axis_attr ? ReadIntegerAttr(axis_attr) : std::optional<int64_t>{};
                if (!axis_opt) return false;
                int64_t axis = *axis_opt;
                if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
                if (scale_dims.size() != 1 || scale_dims[0] <= 0 ||
                    in_dims[static_cast<size_t>(axis)] != scale_dims[0] || zp_dims != scale_dims) {
                    return false;
                }
            } else {
                return false;
            }
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.requantize_linear") {
            if (a->num_operands() != 5 || !check_activation(0) || !check_tail_shared(1)) return false;
            auto is_scalar_param = [](Value v) {
                const auto dims = ValueDims(v);
                return dims.empty() || (dims.size() == 1 && dims[0] == 1);
            };
            if (!is_scalar_param(a->operand_source(1)) || !is_scalar_param(a->operand_source(2)) ||
                !is_scalar_param(a->operand_source(3)) || !is_scalar_param(a->operand_source(4))) {
                return false;
            }
            if (paddle::dialect::QuantizationAxisAttribute(a->attributes())) return false;
            std::string qtype;
            try {
                qtype = paddle::dialect::QuantizationType(a->attributes(), /*scalar_parameters=*/true);
            } catch (const std::invalid_argument &) {
                return false;
            }
            if (qtype != "pertensor") return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else if (name == "pd_op.softmax" || name == "pd_op.log_softmax") {
            Dims in_dims;
            if (a->num_operands() < 1 || !check_activation(0, &in_dims) || !check_tail_shared(1)) return false;
            int64_t axis = IntAttr(a, "axis", -1);
            if (!NormalizeAxis(&axis, in_dims.size()) || axis == 0) return false;
            out.roles[0] = OperandRole::kPairedActivation;
        } else {
            return false;
        }

        if (spec != nullptr) *spec = std::move(out);
        return true;
    }

    // Try to discover and rewrite one profitable isomorphic dual-branch region.
    // Returns true if a rewrite occurred.
    bool TryMergeOneRegion(std::unordered_set<Operation *> * skipped_seeds) {
        // Step 1: Bucket seed ops by shared constant weight identity/fingerprint.
        std::unordered_map<SeedBucketKey, std::vector<Operation *>, SeedBucketKeyHash> buckets;
        std::vector<SeedBucketKey>                                                     bucket_order;
        for (Operation * op : block_ops_) {
            if (!IsEligibleOp(op) || skipped_seeds->count(op) != 0) continue;
            const std::string name = op->name();
            if (!IsConvSeedOp(name) && !IsConvTransposeSeedOp(name) && name != "pd_op.matmul") continue;
            if (op->num_operands() < 2) continue;
            const auto raw_w = UnwrapWeightSource(op->operand_source(1));
            if (!IsConstantValue(raw_w, constants_, init_set_)) continue;

            SeedBucketKey key;
            key.op_name     = name;
            key.weight_type = raw_w.type();
            if (constants_ != nullptr) {
                if (const auto * bytes = constants_->Find(raw_w); bytes != nullptr && !bytes->empty()) {
                    key.by_content  = true;
                    key.content_tag = SampleBytesHash(*bytes);
                } else {
                    key.weight_val = raw_w;
                }
            } else {
                key.weight_val = raw_w;
            }
            auto [it, inserted] = buckets.emplace(key, std::vector<Operation *>{});
            if (inserted) bucket_order.push_back(key);
            it->second.push_back(op);
        }

        for (const auto & key : bucket_order) {
            const auto & ops = buckets[key];
            if (ops.size() < 2) continue;
            for (size_t i = 0; i < ops.size(); ++i) {
                Operation * seed_a = ops[i];
                if (skipped_seeds->count(seed_a) != 0) continue;
                for (size_t j = i + 1; j < ops.size(); ++j) {
                    Operation * seed_b = ops[j];
                    if (skipped_seeds->count(seed_b) != 0) continue;
                    OpPairSpec seed_spec;
                    if (!CanPairOps(seed_a, seed_b, &seed_spec) || !seed_spec.is_seed) continue;

                    Region region;
                    GrowRegion(seed_a, seed_b, seed_spec, &region);
                    TrimDtypeWideningFringe(&region);

                    std::vector<size_t> topo_nodes;
                    std::vector<int>    op_to_node;
                    std::vector<size_t> node_to_pair;
                    std::vector<Operation *> node_to_single_op;
                    if (!CheckAcyclicAndProfitable(region, &topo_nodes, &op_to_node,
                                                   &node_to_pair, &node_to_single_op)) {
                        // Mark all seeds in this rejected region so we don't re-grow it identically.
                        for (const auto & entry : region.pairs) {
                            if (entry.spec.is_seed) {
                                skipped_seeds->insert(entry.a);
                                skipped_seeds->insert(entry.b);
                            }
                        }
                        continue;
                    }

                    ApplyRewrite(region, topo_nodes, node_to_pair, node_to_single_op);
                    RefreshBlockIndex();
                    return true;
                }
            }
        }
        return false;
    }

  private:
    struct PairEntry {
        Operation * a = nullptr;
        Operation * b = nullptr;
        OpPairSpec  spec;
    };

    struct Region {
        int64_t                                   batch_a = 0;
        int64_t                                   batch_b = 0;
        std::vector<PairEntry>                    pairs;
        std::unordered_map<Operation *, size_t>   a_to_pair;
        std::unordered_map<Operation *, size_t>   b_to_pair;

        bool Contains(Operation * op) const {
            return a_to_pair.count(op) != 0 || b_to_pair.count(op) != 0;
        }
    };

    void GrowRegion(Operation * seed_a, Operation * seed_b, const OpPairSpec & seed_spec, Region * region) const {
        region->batch_a = seed_spec.batch_a;
        region->batch_b = seed_spec.batch_b;

        std::queue<size_t> worklist;
        auto               add_pair = [&](Operation * a, Operation * b, OpPairSpec spec) {
            if (a == b || region->Contains(a) || region->Contains(b)) return false;
            if (spec.batch_a != region->batch_a || spec.batch_b != region->batch_b) return false;
            const size_t idx   = region->pairs.size();
            region->a_to_pair[a] = idx;
            region->b_to_pair[b] = idx;
            region->pairs.push_back(PairEntry{ a, b, std::move(spec) });
            worklist.push(idx);
            return true;
        };

        add_pair(seed_a, seed_b, seed_spec);

        while (!worklist.empty()) {
            const size_t cur_idx = worklist.front();
            worklist.pop();
            Operation * const cur_a = region->pairs[cur_idx].a;
            Operation * const cur_b = region->pairs[cur_idx].b;
            // Copy by value: add_pair below may reallocate region->pairs and
            // invalidate any reference into region->pairs[cur_idx].
            const auto roles = region->pairs[cur_idx].spec.roles;

            // 1. Grow backward through paired activation operands.
            for (uint32_t i = 0; i < roles.size(); ++i) {
                if (roles[i] != OperandRole::kPairedActivation) continue;
                const Value va = cur_a->operand_source(i);
                const Value vb = cur_b->operand_source(i);
                if (!va || !vb || va == vb) continue;
                Operation * pa = va.defining_op();
                Operation * pb = vb.defining_op();
                if (pa == nullptr || pb == nullptr || pa == pb) continue;
                if (ResultIndex(pa, va) != ResultIndex(pb, vb)) continue;
                if (region->Contains(pa) || region->Contains(pb)) continue;
                OpPairSpec prev_spec;
                if (CanPairOps(pa, pb, &prev_spec)) {
                    add_pair(pa, pb, std::move(prev_spec));
                }
            }

            // 2. Grow forward through paired consumers on each result slot.
            for (uint32_t r = 0; r < cur_a->num_results(); ++r) {
                const Value ra = cur_a->result(r);
                const Value rb = cur_b->result(r);

                struct ConsumerRef {
                    Operation * op  = nullptr;
                    uint32_t    idx = 0;
                    size_t      pos = 0;
                };
                auto collect_users = [&](Value v) {
                    std::vector<ConsumerRef> users;
                    for (auto it = v.use_begin(); it != v.use_end(); ++it) {
                        Operation * owner = it->owner();
                        auto        pit   = op_pos_.find(owner);
                        if (pit == op_pos_.end() || region->Contains(owner)) continue;
                        users.push_back(ConsumerRef{ owner, it->index(), pit->second });
                    }
                    std::sort(users.begin(), users.end(), [](const ConsumerRef & x, const ConsumerRef & y) {
                        return x.pos != y.pos ? x.pos < y.pos : x.idx < y.idx;
                    });
                    return users;
                };

                const auto users_a = collect_users(ra);
                const auto users_b = collect_users(rb);
                for (const auto & ua : users_a) {
                    if (region->Contains(ua.op)) continue;
                    // Find best deterministic match in users_b (prefer seed ops sharing weights).
                    Operation * best_b = nullptr;
                    OpPairSpec  best_spec;
                    for (const auto & ub : users_b) {
                        if (ub.idx != ua.idx || ub.op == ua.op || region->Contains(ub.op)) continue;
                        OpPairSpec cand_spec;
                        if (!CanPairOps(ua.op, ub.op, &cand_spec)) continue;
                        if (cand_spec.batch_a != region->batch_a || cand_spec.batch_b != region->batch_b) continue;
                        if (cand_spec.roles[ua.idx] != OperandRole::kPairedActivation) continue;
                        if (best_b == nullptr || (cand_spec.is_seed && !best_spec.is_seed)) {
                            best_b    = ub.op;
                            best_spec = std::move(cand_spec);
                            if (best_spec.is_seed) break;
                        }
                    }
                    if (best_b != nullptr) {
                        add_pair(ua.op, best_b, std::move(best_spec));
                    }
                }
            }
        }
    }

    // Trim pure entry/exit fringe pairs that would widen the boundary element
    // size (e.g., entry QuantizeLinear f32->i8 or exit DequantizeLinear
    // i8->f32). Interior Q/DQ/Cast pairs stay inside the merged region, while
    // keeping fringe conversions outside keeps boundary Concats/Splits on the
    // narrower dtype (up to 4x less boundary traffic). Each iteration drops at
    // least one non-seed pair, so convergence is bounded by O(|pairs|) rounds
    // (typically 1-2 rounds in practice).
    static void TrimDtypeWideningFringe(Region * region) {
        auto rebuild_maps = [&]() {
            region->a_to_pair.clear();
            region->b_to_pair.clear();
            for (size_t i = 0; i < region->pairs.size(); ++i) {
                region->a_to_pair[region->pairs[i].a] = i;
                region->b_to_pair[region->pairs[i].b] = i;
            }
        };

        bool changed = true;
        while (changed && region->pairs.size() > 1) {
            changed = false;
            std::vector<bool> drop(region->pairs.size(), false);
            for (size_t p = 0; p < region->pairs.size(); ++p) {
                const auto & entry = region->pairs[p];
                if (entry.spec.is_seed || entry.a->num_results() != 1) continue;
                int paired_idx   = -1;
                int paired_count = 0;
                for (uint32_t i = 0; i < entry.spec.roles.size(); ++i) {
                    if (entry.spec.roles[i] == OperandRole::kPairedActivation) {
                        paired_idx = static_cast<int>(i);
                        ++paired_count;
                    }
                }
                if (paired_count != 1) continue;
                const Value   va     = entry.a->operand_source(static_cast<uint32_t>(paired_idx));
                const Value   vb     = entry.b->operand_source(static_cast<uint32_t>(paired_idx));
                const Value   ra     = entry.a->result(0);
                const Value   rb     = entry.b->result(0);
                const int64_t in_eb  = ElementBytes(ValueDtype(va));
                const int64_t out_eb = ElementBytes(ValueDtype(ra));
                if (in_eb <= 0 || out_eb <= 0 || in_eb == out_eb) continue;
                const bool in_internal =
                    region->Contains(va.defining_op()) || region->Contains(vb.defining_op());
                bool out_internal = false;
                for (Value r : { ra, rb }) {
                    for (auto it = r.use_begin(); it != r.use_end(); ++it) {
                        if (region->Contains(it->owner())) {
                            out_internal = true;
                            break;
                        }
                    }
                    if (out_internal) break;
                }
                if ((in_eb > out_eb && !in_internal) || (out_eb > in_eb && !out_internal)) {
                    drop[p] = true;
                    changed = true;
                }
            }
            if (changed) {
                std::vector<PairEntry> kept;
                kept.reserve(region->pairs.size());
                for (size_t p = 0; p < region->pairs.size(); ++p) {
                    if (!drop[p]) kept.push_back(std::move(region->pairs[p]));
                }
                region->pairs = std::move(kept);
                rebuild_maps();
            }
        }
    }

    // Determine which old operand uses are directly absorbed by merged ops
    // inside the region, and which old results must escape via Split/Slice.
    void AnalyzeBoundary(const Region &                         region,
                         std::unordered_set<OpOperandKey, OpOperandKeyHash> * absorbed_uses,
                         std::vector<std::vector<bool>> *       need_a,
                         std::vector<std::vector<bool>> *       need_b,
                         int64_t *                              entry_copy_bytes,
                         int64_t *                              exit_copy_bytes,
                         int64_t *                              unique_weight_bytes,
                         int64_t *                              peak_merged_bytes,
                         bool *                                 has_distinct_entry) const {
        absorbed_uses->clear();
        need_a->assign(region.pairs.size(), {});
        need_b->assign(region.pairs.size(), {});
        *entry_copy_bytes    = 0;
        *exit_copy_bytes     = 0;
        *unique_weight_bytes = 0;
        *peak_merged_bytes   = 0;
        *has_distinct_entry  = false;

        const int64_t merged_batch = region.batch_a + region.batch_b;
        std::unordered_set<Value> counted_weights;
        std::unordered_set<std::pair<Value, Value>, ValuePairHash> counted_entries;

        auto update_peak = [&](Value sample_a) {
            const int64_t bytes_a = TensorByteSize(sample_a);
            if (bytes_a <= 0) return;
            const int64_t per_b = bytes_a / region.batch_a;
            if (per_b > 0 && merged_batch <= std::numeric_limits<int64_t>::max() / per_b) {
                *peak_merged_bytes = std::max(*peak_merged_bytes, per_b * merged_batch);
            }
        };

        for (size_t p = 0; p < region.pairs.size(); ++p) {
            const auto & entry = region.pairs[p];
            if (entry.spec.is_seed && counted_weights.insert(entry.spec.weight_a).second) {
                *unique_weight_bytes += entry.spec.weight_bytes;
            }
            for (uint32_t r = 0; r < entry.a->num_results(); ++r) {
                update_peak(entry.a->result(r));
            }
            for (uint32_t i = 0; i < entry.spec.roles.size(); ++i) {
                if (entry.spec.roles[i] != OperandRole::kPairedActivation) continue;
                const Value va = entry.a->operand_source(i);
                const Value vb = entry.b->operand_source(i);
                Operation * pa = va.defining_op();
                Operation * pb = vb.defining_op();
                auto        ia = region.a_to_pair.find(pa);
                auto        ib = region.b_to_pair.find(pb);
                if (ia != region.a_to_pair.end() && ib != region.b_to_pair.end() &&
                    ia->second == ib->second && ResultIndex(pa, va) == ResultIndex(pb, vb)) {
                    absorbed_uses->insert(OpOperandKey{ entry.a, i });
                    absorbed_uses->insert(OpOperandKey{ entry.b, i });
                } else {
                    if (va != vb) *has_distinct_entry = true;
                    if (counted_entries.insert({ va, vb }).second) {
                        const int64_t bytes = TensorByteSize(va) + TensorByteSize(vb);
                        *entry_copy_bytes += bytes;
                        update_peak(va);
                    }
                }
            }
        }

        for (size_t p = 0; p < region.pairs.size(); ++p) {
            const auto &   entry = region.pairs[p];
            const uint32_t nr    = entry.a->num_results();
            (*need_a)[p].assign(nr, false);
            (*need_b)[p].assign(nr, false);
            for (uint32_t r = 0; r < nr; ++r) {
                const Value ra = entry.a->result(r);
                const Value rb = entry.b->result(r);
                bool        ea = output_set_.count(ra) != 0;
                bool        eb = output_set_.count(rb) != 0;
                for (auto it = ra.use_begin(); !ea && it != ra.use_end(); ++it) {
                    if (absorbed_uses->count(OpOperandKey{ it->owner(), it->index() }) == 0) ea = true;
                }
                for (auto it = rb.use_begin(); !eb && it != rb.use_end(); ++it) {
                    if (absorbed_uses->count(OpOperandKey{ it->owner(), it->index() }) == 0) eb = true;
                }
                (*need_a)[p][r] = ea;
                (*need_b)[p][r] = eb;
                if (ea) *exit_copy_bytes += TensorByteSize(ra);
                if (eb) *exit_copy_bytes += TensorByteSize(rb);
            }
        }
    }

    bool CheckAcyclicAndProfitable(const Region &            region,
                                   std::vector<size_t> *     topo_nodes,
                                   std::vector<int> *        op_to_node,
                                   std::vector<size_t> *     node_to_pair,
                                   std::vector<Operation *> * node_to_single_op) const {
        if (region.pairs.empty()) return false;

        std::unordered_set<OpOperandKey, OpOperandKeyHash> absorbed_uses;
        std::vector<std::vector<bool>>                     need_a, need_b;
        int64_t entry_bytes = 0, exit_bytes = 0, weight_bytes = 0, peak_bytes = 0;
        bool    has_distinct_entry = false;
        AnalyzeBoundary(region, &absorbed_uses, &need_a, &need_b,
                        &entry_bytes, &exit_bytes, &weight_bytes, &peak_bytes, &has_distinct_entry);

        // Two branches fed by the exact same input values are CSE candidates,
        // not independent dual-branch inputs to concatenate along batch.
        if (!has_distinct_entry) return false;
        if (weight_bytes < options_.min_shared_weight_bytes) return false;
        if (peak_bytes > options_.max_merged_tensor_bytes) return false;
        const int64_t boundary_bytes = entry_bytes + exit_bytes;
        if (boundary_bytes > 0 &&
            static_cast<double>(weight_bytes) < options_.min_weight_to_boundary_ratio * static_cast<double>(boundary_bytes)) {
            return false;
        }

        // Build quotient DAG: each merged pair becomes one node; every outside
        // op keeps its own node. Verify acyclicity with Kahn's algorithm while
        // preserving original block order as tie-breaker.
        const size_t num_ops = block_ops_.size();
        op_to_node->assign(num_ops, -1);
        node_to_pair->clear();
        node_to_single_op->clear();
        std::vector<size_t> node_priority;

        constexpr size_t kNoPair = std::numeric_limits<size_t>::max();
        for (size_t p = 0; p < region.pairs.size(); ++p) {
            const size_t pos_a = op_pos_.at(region.pairs[p].a);
            const size_t pos_b = op_pos_.at(region.pairs[p].b);
            const int    nid   = static_cast<int>(node_priority.size());
            (*op_to_node)[pos_a] = nid;
            (*op_to_node)[pos_b] = nid;
            node_to_pair->push_back(p);
            node_to_single_op->push_back(nullptr);
            node_priority.push_back(std::min(pos_a, pos_b));
        }
        for (size_t i = 0; i < num_ops; ++i) {
            if ((*op_to_node)[i] >= 0) continue;
            const int nid = static_cast<int>(node_priority.size());
            (*op_to_node)[i] = nid;
            node_to_pair->push_back(kNoPair);
            node_to_single_op->push_back(block_ops_[i]);
            node_priority.push_back(i);
        }

        const size_t                     num_nodes = node_priority.size();
        std::vector<std::vector<size_t>> adj(num_nodes);
        std::vector<int>                 indegree(num_nodes, 0);
        for (size_t i = 0; i < num_ops; ++i) {
            Operation *  op = block_ops_[i];
            const size_t v  = static_cast<size_t>((*op_to_node)[i]);
            for (uint32_t k = 0; k < op->num_operands(); ++k) {
                const Value src = op->operand_source(k);
                if (!src) continue;
                Operation * prod = src.defining_op();
                auto        pit  = op_pos_.find(prod);
                if (pit == op_pos_.end()) continue;
                const size_t u = static_cast<size_t>((*op_to_node)[pit->second]);
                if (u == v) {
                    // Dependency between the two halves of the same pair is a cycle.
                    return false;
                }
                adj[u].push_back(v);
                ++indegree[v];
            }
        }

        using HeapItem = std::pair<size_t, size_t>;  // (priority, node_id)
        std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> ready;
        for (size_t u = 0; u < num_nodes; ++u) {
            if (indegree[u] == 0) ready.push({ node_priority[u], u });
        }

        topo_nodes->clear();
        topo_nodes->reserve(num_nodes);
        while (!ready.empty()) {
            const size_t u = ready.top().second;
            ready.pop();
            topo_nodes->push_back(u);
            for (size_t v : adj[u]) {
                if (--indegree[v] == 0) {
                    ready.push({ node_priority[v], v });
                }
            }
        }
        return topo_nodes->size() == num_nodes;
    }

    Operation * EmitConcatAxis0(Value va, Value vb, int64_t merged_batch) {
        auto *       ctx    = block_.GetParentOp()->ir_context();
        const auto   info   = ctx->GetRegisteredOpInfo("pd_op.concat");
        const auto   out_ty = ReplaceBatchDim(va.type().cast<DenseTensorType>(), merged_batch);
        AttributeMap attrs{ { "axis", Int64Attribute::get(ctx, 0) } };
        auto *       op = Operation::Create({ va, vb }, attrs, { out_ty }, info);
        block_.push_back(op);
        return op;
    }

    Operation * EmitSplitAxis0(Value merged, Type type_a, Type type_b, int64_t batch_a, int64_t batch_b) {
        auto *                       ctx  = block_.GetParentOp()->ir_context();
        const auto                   info = ctx->GetRegisteredOpInfo("pd_op.split");
        std::vector<Attribute>       split_vals{ Int64Attribute::get(ctx, batch_a), Int64Attribute::get(ctx, batch_b) };
        AttributeMap                 attrs{ { "axis", Int64Attribute::get(ctx, 0) },
                                            { "split", ArrayAttribute::get(ctx, split_vals) } };
        auto * op = Operation::Create({ merged }, attrs, { type_a, type_b }, info);
        block_.push_back(op);
        return op;
    }

    Operation * EmitSliceAxis0(Value merged, Type out_ty, int64_t start, int64_t end) {
        auto * ctx  = block_.GetParentOp()->ir_context();
        const auto info = ctx->GetRegisteredOpInfo("pd_op.slice");
        auto arr = [&](int64_t val) {
            return ArrayAttribute::get(ctx, std::vector<Attribute>{ Int64Attribute::get(ctx, val) });
        };
        AttributeMap attrs{
            { "axes", arr(0) },
            { "starts", arr(start) },
            { "ends", arr(end) },
            { "strides", arr(1) },
        };
        auto * op = Operation::Create({ merged }, attrs, { out_ty }, info);
        block_.push_back(op);
        return op;
    }

    void ApplyRewrite(const Region &                   region,
                      const std::vector<size_t> &      topo_nodes,
                      const std::vector<size_t> &      node_to_pair,
                      const std::vector<Operation *> & node_to_single_op) {
        std::unordered_set<OpOperandKey, OpOperandKeyHash> absorbed_uses;
        std::vector<std::vector<bool>>                     need_a, need_b;
        int64_t dummy1 = 0, dummy2 = 0, dummy3 = 0, dummy4 = 0;
        bool    dummy5 = false;
        AnalyzeBoundary(region, &absorbed_uses, &need_a, &need_b,
                        &dummy1, &dummy2, &dummy3, &dummy4, &dummy5);

        const int64_t merged_batch = region.batch_a + region.batch_b;
        auto *        ctx          = block_.GetParentOp()->ir_context();

        std::vector<Operation *>                                   merged_ops(region.pairs.size(), nullptr);
        std::unordered_map<std::pair<Value, Value>, Value, ValuePairHash> entry_cache;
        std::vector<std::pair<Value, Value>>                       replacements;

        constexpr size_t kNoPair = std::numeric_limits<size_t>::max();
        for (size_t u : topo_nodes) {
            if (node_to_pair[u] == kNoPair) {
                node_to_single_op[u]->MoveTo(&block_, block_.end());
                continue;
            }
            const size_t p     = node_to_pair[u];
            const auto & entry = region.pairs[p];

            std::vector<Value> merged_operands;
            merged_operands.reserve(entry.a->num_operands());
            for (uint32_t i = 0; i < entry.a->num_operands(); ++i) {
                if (entry.spec.roles[i] == OperandRole::kSharedParam) {
                    merged_operands.push_back(entry.a->operand_source(i));
                    continue;
                }
                const Value va = entry.a->operand_source(i);
                const Value vb = entry.b->operand_source(i);
                Operation * pa = va.defining_op();
                Operation * pb = vb.defining_op();
                auto        ia = region.a_to_pair.find(pa);
                auto        ib = region.b_to_pair.find(pb);
                if (ia != region.a_to_pair.end() && ib != region.b_to_pair.end() &&
                    ia->second == ib->second && ResultIndex(pa, va) == ResultIndex(pb, vb)) {
                    const auto r_idx = static_cast<uint32_t>(ResultIndex(pa, va));
                    merged_operands.push_back(merged_ops[ia->second]->result(r_idx));
                } else {
                    auto [it, inserted] = entry_cache.emplace(std::make_pair(va, vb), Value{});
                    if (inserted) {
                        it->second = EmitConcatAxis0(va, vb, merged_batch)->result(0);
                    }
                    merged_operands.push_back(it->second);
                }
            }

            std::vector<Type> result_types;
            result_types.reserve(entry.a->num_results());
            for (uint32_t r = 0; r < entry.a->num_results(); ++r) {
                result_types.push_back(ReplaceBatchDim(entry.a->result(r).type().cast<DenseTensorType>(), merged_batch));
            }

            auto * merged = Operation::Create(merged_operands, CloneSemanticAttributes(entry.a),
                                              result_types, ctx->GetRegisteredOpInfo(entry.a->name()));
            block_.push_back(merged);
            merged_ops[p] = merged;

            for (uint32_t r = 0; r < entry.a->num_results(); ++r) {
                const bool ea = need_a[p][r];
                const bool eb = need_b[p][r];
                if (!ea && !eb) continue;
                const Value mv = merged->result(r);
                const Value oa = entry.a->result(r);
                const Value ob = entry.b->result(r);
                if (ea && eb) {
                    auto * split = EmitSplitAxis0(mv, oa.type(), ob.type(), region.batch_a, region.batch_b);
                    replacements.push_back({ oa, split->result(0) });
                    replacements.push_back({ ob, split->result(1) });
                } else if (ea) {
                    auto * slice = EmitSliceAxis0(mv, oa.type(), 0, region.batch_a);
                    replacements.push_back({ oa, slice->result(0) });
                } else {
                    auto * slice = EmitSliceAxis0(mv, ob.type(), region.batch_a, merged_batch);
                    replacements.push_back({ ob, slice->result(0) });
                }
            }
        }

        // Rewire all escaping uses and graph outputs before erasing old pairs.
        for (const auto & [old_val, new_val] : replacements) {
            ReplaceValueAndOutputs(old_val, new_val, outputs_);
        }
        output_set_.clear();
        if (outputs_ != nullptr) {
            output_set_.insert(outputs_->begin(), outputs_->end());
        }

        // Erase original ops in reverse topological order so internal uses clear first.
        std::vector<Operation *> to_erase;
        to_erase.reserve(region.pairs.size() * 2);
        for (const auto & entry : region.pairs) {
            to_erase.push_back(entry.a);
            to_erase.push_back(entry.b);
        }
        std::sort(to_erase.begin(), to_erase.end(), [&](Operation * x, Operation * y) {
            return op_pos_.at(x) > op_pos_.at(y);
        });
        for (Operation * old_op : to_erase) {
            old_op->Erase();
        }

        VLOG(2) << "shared_weight_batch_merge: merged " << region.pairs.size()
                << " op pairs (batch " << region.batch_a << "+" << region.batch_b << " -> " << merged_batch << ")";
    }

    Block &                                block_;
    std::vector<Value> *                   outputs_;
    const QuantizationContext *            constants_;
    const std::unordered_set<Value> &      init_set_;
    const std::unordered_set<Value> &      unique_storage_;
    const SharedWeightBatchMergeOptions &  options_;
    std::unordered_set<Value>              output_set_;
    std::vector<Operation *>               block_ops_;
    std::unordered_map<Operation *, size_t> op_pos_;
};

class SharedWeightBatchMergePass : public Pass {
  public:
    explicit SharedWeightBatchMergePass(SharedWeightBatchMergeOptions options            = {},
                                        int64_t *                     merged_regions_out = nullptr)
        : Pass("shared_weight_batch_merge_pass", /*opt_level=*/2),
          options_(options),
          merged_regions_out_(merged_regions_out) {
        PADDLE_ENFORCE_GE(options_.min_shared_weight_bytes, 0,
                          ::common::errors::InvalidArgument("min_shared_weight_bytes must be >= 0"));
        PADDLE_ENFORCE_EQ(std::isfinite(options_.min_weight_to_boundary_ratio) &&
                              options_.min_weight_to_boundary_ratio >= 0.0,
                          true,
                          ::common::errors::InvalidArgument("min_weight_to_boundary_ratio must be finite and >= 0.0"));
        PADDLE_ENFORCE_GT(options_.max_merged_tensor_bytes, 0,
                          ::common::errors::InvalidArgument("max_merged_tensor_bytes must be > 0"));
    }

    bool CanApplyOn(Operation * op) const override { return op->isa<ModuleOp>(); }

    void Run(Operation * module) override {
        auto * ctx = module->ir_context();
        if (!ctx->GetRegisteredOpInfo("pd_op.concat") || !ctx->GetRegisteredOpInfo("pd_op.split") ||
            !ctx->GetRegisteredOpInfo("pd_op.slice")) {
            VLOG(1) << "shared_weight_batch_merge: skip, concat/split/slice op not registered";
            if (merged_regions_out_ != nullptr) *merged_regions_out_ = 0;
            return;
        }
        auto & block   = module->dyn_cast<ModuleOp>().block();
        auto * outputs = Has(kGraphOutputsAttr) ? &Get<std::vector<Value>>(kGraphOutputsAttr) : nullptr;
        const auto * constants =
            Has(kQuantizationContextAttr) ? &Get<QuantizationContext>(kQuantizationContextAttr) : nullptr;

        std::unordered_set<Value> init_set;
        if (Has(kQuantizationInitializersAttr)) {
            const auto & inits = Get<std::vector<Value>>(kQuantizationInitializersAttr);
            init_set.insert(inits.begin(), inits.end());
        }
        const auto unique_storage = InplaceStorageRoots(block);

        BatchMergeContext               merge_ctx(block, outputs, constants, init_set, unique_storage, options_);
        std::unordered_set<Operation *> skipped_seeds;
        int64_t                         merged_regions = 0;
        while (merge_ctx.TryMergeOneRegion(&skipped_seeds)) {
            ++merged_regions;
        }
        if (merged_regions_out_ != nullptr) *merged_regions_out_ = merged_regions;
        AddStatistics(merged_regions);
    }

  private:
    SharedWeightBatchMergeOptions options_;
    int64_t *                     merged_regions_out_ = nullptr;
};

}  // namespace

std::unique_ptr<Pass> CreateSharedWeightBatchMergePass(SharedWeightBatchMergeOptions options,
                                                       int64_t *                     merged_regions_out) {
    return std::make_unique<SharedWeightBatchMergePass>(options, merged_regions_out);
}

}  // namespace pir

REGISTER_IR_PASS(shared_weight_batch_merge_pass, pir::SharedWeightBatchMergePass);
