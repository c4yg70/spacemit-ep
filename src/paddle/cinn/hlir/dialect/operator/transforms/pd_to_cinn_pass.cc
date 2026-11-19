// Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "paddle/cinn/hlir/dialect/operator/transforms/pd_to_cinn_pass.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <optional>

#include "paddle/cinn/hlir/dialect/operator/ir/cinn_op.h"
#include "paddle/cinn/hlir/dialect/operator/ir/manual_op.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/group_merge/op_with_group_merge_util.h"
#include "paddle/cinn/hlir/dialect/operator/transforms/refresh_combine_pattern.h"
#include "paddle/cinn/hlir/framework/pir/utils.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/assign_value.h"
#include "paddle/fluid_meta/pir/dialect/operator/ir/pd_op.h"
#include "paddle/fluid_meta/pir/dialect/operator/utils/utils.h"
#include "paddle/fluid_meta/pir/drr/include/drr_pattern_base.h"
#include "paddle/fluid_meta/pir/utils/general_functions.h"
#include "paddle/pir/include/core/builtin_dialect.h"
#include "paddle/pir/include/core/builtin_op.h"
#include "paddle/pir/include/pass/pass.h"
#include "paddle/pir/include/pass/pass_manager.h"
#include "paddle/pir/include/pattern_rewrite/pattern_rewrite_driver.h"
#include <regex>

PD_DECLARE_string(deny_cinn_ops);

namespace cinn {
namespace dialect {
namespace ir {
using CompatibleInfo = cinn::hlir::framework::pir::CompatibleInfo;
using paddle::dialect::FullOp;
using ::pir::CastDefinedTo;
using ::pir::IsDefinedBy;

namespace {

std::optional<std::vector<int64_t>> ReadIntegerOperand(const ::pir::Operation * op, uint32_t slot) {
    if (slot >= op->num_operands()) {
        return std::nullopt;
    }
    return paddle::dialect::ReadAssignValueIntegers(op->operand_source(slot));
}

bool FitsCinnInt32(const std::vector<int64_t> & values) {
    return std::all_of(values.begin(), values.end(), [](int64_t value) {
        return value >= std::numeric_limits<int32_t>::min() && value <= std::numeric_limits<int32_t>::max();
    });
}

template <typename OpT>
void ReplaceWithCinnReshapeOp(OpT                      op,
                              pir::PatternRewriter &   rewriter,  // NOLINT
                              const std::vector<int> & out_shape) {
    PADDLE_ENFORCE_EQ(op->num_results(), 1U,
                      ::common::errors::PreconditionNotMet("The size of source op outputs must be 1, but received %d.",
                                                           op->num_results()));
    auto cinn_reshape = rewriter.Build<cinn::dialect::ReshapeOp>(op->operand_source(0), out_shape);
    rewriter.ReplaceAllUsesWith(op.result(0), cinn_reshape.result(0));
}

}  // namespace

class SumOpPattern : public pir::OpRewritePattern<paddle::dialect::SumOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::SumOp>::OpRewritePattern;

    bool Match(paddle::dialect::SumOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && ReadIntegerOperand(op, 1).has_value();
    }

    void Rewrite(paddle::dialect::SumOp op, pir::PatternRewriter & rewriter) const override {
        const auto   axis    = ReadIntegerOperand(op, 1).value();
        const bool   keepdim = op.attribute("keepdim").dyn_cast<::pir::BoolAttribute>().data();
        const auto & dtype   = op.attribute("dtype").dyn_cast<paddle::dialect::DataTypeAttribute>().data();

        auto in           = op->operand_source(0);
        auto in_data_type = in.type().dyn_cast<pir::DenseTensorType>().dtype();

        if (dtype != phi::DataType::UNDEFINED && dtype != paddle::dialect::TransToPhiDataType(in_data_type)) {
            in = rewriter.Build<paddle::dialect::CastOp>(in, dtype).result(0);
        } else if (dtype == phi::DataType::UNDEFINED &&
                   (in_data_type.isa<pir::Int32Type>() || in_data_type.isa<pir::BoolType>())) {
            in = rewriter.Build<paddle::dialect::CastOp>(in, phi::DataType::INT64).result(0);
        }

        auto cinn_reduce = rewriter.Build<cinn::dialect::ReduceSumOp>(in, axis, keepdim, dtype);

        rewriter.ReplaceAllUsesWith(op.result(0), cinn_reduce.result(0));
        rewriter.EraseOp(op);
    }
};

template <typename SOURCE_OP, typename TARGET_OP>
class ReduceMinMaxOpPattern : public pir::OpRewritePattern<SOURCE_OP> {
  public:
    using pir::OpRewritePattern<SOURCE_OP>::OpRewritePattern;

    bool Match(SOURCE_OP op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && ReadIntegerOperand(op, 1).has_value();
    }

    void Rewrite(SOURCE_OP op, pir::PatternRewriter & rewriter) const override {
        const auto axis = ReadIntegerOperand(op, 1).value();
        const bool keepdim = op.attribute("keepdim").template dyn_cast<::pir::BoolAttribute>().data();

        auto cinn_reduce = rewriter.Build<TARGET_OP>(op->operand_source(0), axis, keepdim);
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_reduce.result(0));
        rewriter.EraseOp(op);
    }
};

template <typename SOURCE_OP, typename TARGET_OP> class ArgMinMaxOpPattern : public pir::OpRewritePattern<SOURCE_OP> {
  public:
    using pir::OpRewritePattern<SOURCE_OP>::OpRewritePattern;

    bool Match(SOURCE_OP op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        const auto last = op.attribute("select_last_index").template dyn_cast<::pir::BoolAttribute>();
        return !is_denied && (!last || !last.data()) &&
               (op.attribute("axis").template isa<::pir::Int64Attribute>() ||
                (op->num_operands() > 1 && IsDefinedBy<FullOp>(op, 1)));
    }

    void Rewrite(SOURCE_OP op, pir::PatternRewriter & rewriter) const override {
        const auto attribute = op.attribute("axis").template dyn_cast<::pir::Int64Attribute>();
        const FullOp full_op = attribute ? FullOp{} : CastDefinedTo<FullOp>(op, 1);
        const int64_t axis_value = attribute ? attribute.data() :
            full_op.attribute("value").template dyn_cast<paddle::dialect::ScalarAttribute>().data().template to<int64_t>();
        const bool   flatten = op.attribute("flatten").template dyn_cast<::pir::BoolAttribute>().data();
        const bool   keepdim = op.attribute("keepdims").template dyn_cast<::pir::BoolAttribute>().data();
        const auto & dtype   = op.attribute("dtype").template dyn_cast<paddle::dialect::DataTypeAttribute>().data();

        // The argmin/argmax has exactly one axis and is only effective when the
        // `flatten` attr is false.
        std::vector<int64_t> axis;
        if (!flatten) {
            axis = { axis_value };
        }

        auto cinn_op = rewriter.Build<TARGET_OP>(op->operand_source(0), axis, keepdim, dtype);

        rewriter.ReplaceAllUsesWith(op.result(0), cinn_op.result(0));
        rewriter.EraseOp(op);
        if (full_op && full_op->use_empty()) {
            rewriter.EraseOp(full_op);
        }
    }
};

class ProdOpPattern : public pir::OpRewritePattern<paddle::dialect::ProdOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ProdOp>::OpRewritePattern;

    bool Match(paddle::dialect::ProdOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && ReadIntegerOperand(op, 1).has_value();
    }

    void Rewrite(paddle::dialect::ProdOp op, pir::PatternRewriter & rewriter) const override {
        const auto axis       = ReadIntegerOperand(op, 1).value();
        const bool keepdim    = op.attribute("keepdim").dyn_cast<::pir::BoolAttribute>().data();
        const bool reduce_all = op.attribute("reduce_all").dyn_cast<::pir::BoolAttribute>().data();

        auto cinn_reduce =
            rewriter.Build<cinn::dialect::ReduceProdOp>(op->operand_source(0), axis, keepdim, reduce_all);
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_reduce.result(0));
        rewriter.EraseOp(op);
    }
};

class ScaleOpPattern : public pir::OpRewritePattern<paddle::dialect::ScaleOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ScaleOp>::OpRewritePattern;

    bool Match(paddle::dialect::ScaleOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied;
    }

    void Rewrite(paddle::dialect::ScaleOp op, pir::PatternRewriter & rewriter) const override {
        if (IsDefinedBy<FullOp>(op, 1)) {
            FullOp full_op = CastDefinedTo<FullOp>(op, 1);
            // scale is generator by full op
            // get attribute value from full op
            auto   scale_value =
                full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>();

            auto cinn_scale = rewriter.Build<cinn::dialect::ScaleOp>(
                op->operand_source(0), scale_value, op->attributes().at("bias").dyn_cast<pir::FloatAttribute>().data(),
                op->attributes().at("bias_after_scale").dyn_cast<pir::BoolAttribute>().data());
            rewriter.ReplaceAllUsesWith(op.result(0), cinn_scale.result(0));
            rewriter.EraseOp(op);
        } else {
            // using mul op
            auto bias = op->attributes().at("bias").dyn_cast<pir::FloatAttribute>().data();

            auto mul_in = op.operand_source(0);
            if (bias != 0.0f) {
                auto full_op =
                    rewriter.Build<paddle::dialect::FullOp>(std::vector<int64_t>({ 1 }), bias, phi::DataType::FLOAT32);
                auto add_op = rewriter.Build<paddle::dialect::AddOp>(op.operand_source(0), full_op.result(0));
                mul_in      = add_op.result(0);
            }

            pir::Value rhs_value = [&] {
                const auto & lhs_dtype = mul_in.type().dyn_cast<paddle::dialect::DenseTensorType>().dtype();
                const auto & rhs_dtype =
                    op->operand_source(1).type().dyn_cast<paddle::dialect::DenseTensorType>().dtype();
                if (lhs_dtype != rhs_dtype) {
                    return rewriter
                        .Build<paddle::dialect::CastOp>(op->operand_source(1),
                                                        paddle::dialect::TransToPhiDataType(lhs_dtype))
                        .out();
                }
                return op->operand_source(1);
            }();

            auto mul_op = rewriter.Build<paddle::dialect::MultiplyOp>(mul_in, rhs_value);

            rewriter.ReplaceAllUsesWith(op.result(0), mul_op.result(0));
            rewriter.EraseOp(op);
        }
    }
};

class ReshapeOpPattern : public pir::OpRewritePattern<paddle::dialect::ReshapeOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ReshapeOp>::OpRewritePattern;

    bool MatchAndRewrite(paddle::dialect::ReshapeOp op, pir::PatternRewriter & rewriter) const override {
        if (CompatibleInfo::IsDeniedForCinn(*op.operation())) {
            return false;
        }
        auto output_shape = ReadIntegerOperand(op, 1);
        if (!output_shape) {
            return false;
        }
        const auto input_shape = op.operand_source(0).type().cast<paddle::dialect::DenseTensorType>().dims();
        for (size_t i = 0; i < output_shape->size(); ++i) {
            auto & extent = (*output_shape)[i];
            if (extent == 0) {
                if (i >= static_cast<size_t>(input_shape.size())) {
                    return false;
                }
                extent = input_shape[i];
            }
        }
        if (!FitsCinnInt32(*output_shape) || std::count_if(output_shape->begin(), output_shape->end(),
                                                        [](int64_t extent) { return extent < 0; }) > 1) {
            return false;
        }
        ReplaceWithCinnReshapeOp(op, rewriter, std::vector<int>(output_shape->begin(), output_shape->end()));
        rewriter.EraseOp(op);
        return true;
    }
};

class FlipOpPattern : public pir::OpRewritePattern<paddle::dialect::FlipOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::FlipOp>::OpRewritePattern;

    bool Match(paddle::dialect::FlipOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied;
    }

    void Rewrite(paddle::dialect::FlipOp op, pir::PatternRewriter & rewriter) const override {
        std::vector<int> axis_value;
        auto             axis_attr = op.attribute("axis").dyn_cast<pir::ArrayAttribute>().AsVector();
        if (axis_attr.size() > 0) {
            for (size_t i = 0; i < axis_attr.size(); ++i) {
                PADDLE_ENFORCE(axis_attr[i].dyn_cast<::pir::Int32Attribute>(),
                               ::common::errors::PreconditionNotMet("Required attr element must be Int32Attribute."));
                axis_value.push_back(axis_attr[i].dyn_cast<::pir::Int32Attribute>().data());
            }
        }
        auto cinn_reverse = rewriter.Build<cinn::dialect::ReverseOp>(op->operand_source(0), axis_value);
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_reverse.result(0));
        rewriter.EraseOp(op);
    }
};

class IsCloseOpPattern : public pir::OpRewritePattern<paddle::dialect::IscloseOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::IscloseOp>::OpRewritePattern;

    bool Match(paddle::dialect::IscloseOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && IsDefinedBy<FullOp>(op, 2) && IsDefinedBy<FullOp>(op, 3);
    }

    void Rewrite(paddle::dialect::IscloseOp op, pir::PatternRewriter & rewriter) const override {
        const FullOp rtol_full_op = CastDefinedTo<FullOp>(op, 2);
        const FullOp atol_full_op = CastDefinedTo<FullOp>(op, 3);

        auto rtol_val =
            rtol_full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>();
        auto atol_val =
            atol_full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>();
        auto equal_nan = op->attribute("equal_nan").dyn_cast<::pir::BoolAttribute>().data();

        auto cinn_isclose = rewriter.Build<cinn::dialect::IscloseOp>(op->operand_source(0), op->operand_source(1),
                                                                     rtol_val, atol_val, equal_nan);
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_isclose.result(0));
        rewriter.EraseOp(op);
    }
};

class SliceOpPattern : public pir::OpRewritePattern<paddle::dialect::SliceOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::SliceOp>::OpRewritePattern;

    bool Match(paddle::dialect::SliceOp op) const override {
        if (CompatibleInfo::IsDeniedForCinn(*op.operation())) {
            return false;
        }
        const auto starts = ReadIntegerOperand(op, 1);
        const auto ends   = ReadIntegerOperand(op, 2);
        return starts && ends && FitsCinnInt32(*starts) && FitsCinnInt32(*ends);
    }

    void Rewrite(paddle::dialect::SliceOp op, pir::PatternRewriter & rewriter) const override {
        auto start_vec     = ReadIntegerOperand(op, 1).value();
        auto end_vec       = ReadIntegerOperand(op, 2).value();
        auto axes          = cinn::dialect::ir::GetVectorAttr(op, "axes");
        auto decrease_axis = cinn::dialect::ir::GetVectorAttr(op, "decrease_axis");
        auto infer_flags   = cinn::dialect::ir::GetVectorAttr(op, "infer_flags");

        auto cinn_slice = rewriter.Build<cinn::dialect::SliceOp>(op->operand_source(0), axes, start_vec, end_vec,
                                                                 infer_flags, decrease_axis);
        // NOTE(Aurelius84): In SliceRawInferMeta, it not always share_lod, so
        // we need to update it manually.
        cinn_slice.result(0).set_type(op.result(0).type());
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_slice.result(0));
        rewriter.EraseOp(op);
    }
};

/**
 * CINN ArangeOp supports two kinds of input:
 * input from pd_op.full (static) and input from cinn_op.generate_shape
 * An example for the latter:
 * ```c++
 * x = paddle.zeros([3, 10])
 * batch_size = paddle.shape(x)[1]
 * stop = batch_size * 2
 * paddle.arange(
 *    0,          // static start (from pd_op.full)
 *    stop,       // symbolic stop (from cinn_op.generate_shape)
 *    2           // static end (from pd_op.full)
 * )
 * ``` Note that step is not allowed to be symbolic, and when
 * the inputs are symbolic, the start and end must be of integer type
 */
class ArangeOpPattern : public pir::OpRewritePattern<paddle::dialect::ArangeOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ArangeOp>::OpRewritePattern;

    bool Match(paddle::dialect::ArangeOp op) const override {
        bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        if (is_denied) {
            return false;
        }
        // step is not allowed to be symbolic
        if (IsDefinedBy<FullOp>(op, 2)) {
            const FullOp full_op       = CastDefinedTo<FullOp>(op, 2);
            phi::Scalar  step          = full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data();
            bool         positive_step = true;
#define MATCH_TYPE_TEST(TypeEnum, Dtype)      \
    case phi::DataType::TypeEnum:             \
        positive_step = step.to<Dtype>() > 0; \
        break;

            switch (step.dtype()) {
                MATCH_TYPE_TEST(FLOAT32, float)
                MATCH_TYPE_TEST(FLOAT64, double)
                MATCH_TYPE_TEST(INT32, int)
                MATCH_TYPE_TEST(INT64, int64_t)
                MATCH_TYPE_TEST(FLOAT16, float)
                MATCH_TYPE_TEST(BFLOAT16, float)
#undef MATCH_TYPE_TEST
                default:
                    positive_step = false;
            }
            if (positive_step) {
                const auto & dtype = op.attributes().at("dtype").dyn_cast<paddle::dialect::DataTypeAttribute>().data();
                return (IsDefinedBy<FullOp>(op, 0) || IsDefinedBy<GenerateShapeOp>(op, 0)) &&
                       (IsDefinedBy<FullOp>(op, 1) || IsDefinedBy<GenerateShapeOp>(op, 1)) &&
                       (dtype == phi::DataType::INT32 || dtype == phi::DataType::INT64);
            } else {
                return IsDefinedBy<FullOp>(op, 0) && IsDefinedBy<FullOp>(op, 1);
            }
        }
        return false;
    }

    void Rewrite(paddle::dialect::ArangeOp op, pir::PatternRewriter & rewriter) const override {
        const auto & dtype = op.attributes().at("dtype").dyn_cast<paddle::dialect::DataTypeAttribute>().data();

        std::array<phi::Scalar, 3> input_list;
        for (int i = 0; i < 3; i++) {
            phi::Scalar input;
            if (IsDefinedBy<GenerateShapeOp>(op, i)) {
                // arange does not support bool, so if the input is boolean, this would
                // mean that there is dynamic shape
                input = phi::Scalar(false);
                input.SetFromTensor(true);
            } else {
                const FullOp full_op = CastDefinedTo<FullOp>(op, i);
                input                = full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data();
                if (input.dtype() != dtype) {
                    // FullOp creates a tensor (scalar) with fp64 type by default
                    // therefore, we might need to perform type casting
                    switch (dtype) {
                        case phi::DataType::FLOAT32:
                            input = phi::Scalar(input.to<float>());
                            break;
                        case phi::DataType::FLOAT64:
                            input = phi::Scalar(input.to<double>());
                            break;
                        case phi::DataType::INT32:
                            input = phi::Scalar(input.to<int>());
                            break;
                        case phi::DataType::FLOAT16:
                            input = phi::Scalar(input.to<float>());
                            break;
                        case phi::DataType::BFLOAT16:
                            input = phi::Scalar(input.to<float>());
                            break;
                        default:
                            input = phi::Scalar(input.to<int64_t>());
                    }
                }
            }
            input_list[i] = input;
        }
        auto cinn_arange =
            rewriter.Build<cinn::dialect::ArangeOp>(op->operand_source(0), op->operand_source(1), op->operand_source(2),
                                                    input_list[0], input_list[1], input_list[2], dtype);
        cinn_arange.result(0).set_type(op.result(0).type());
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_arange.result(0));
        rewriter.EraseOp(op);
    }
};

class ConcatOpPattern : public pir::OpRewritePattern<paddle::dialect::ConcatOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ConcatOp>::OpRewritePattern;

    bool Match(paddle::dialect::ConcatOp op) const override {
        std::regex pattern(R"((^|;)(concat)($|;))");
        const bool is_denied = std::regex_search(FLAGS_deny_cinn_ops, pattern);
        return !is_denied && PatternConstraint(op);
    }

    void Rewrite(paddle::dialect::ConcatOp op, pir::PatternRewriter & rewriter) const override {
        const FullOp axis_full_op = CastDefinedTo<FullOp>(op, 1);
        int          axis         = static_cast<int>(
            axis_full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>());
        auto input_ops = op->operand_source(0).defining_op()->dyn_cast<pir::CombineOp>().inputs();

        auto cinn_concat = rewriter.Build<cinn::dialect::ConcatOp>(input_ops, axis);
        rewriter.ReplaceAllUsesWith(op.result(0), cinn_concat.result(0));
        rewriter.EraseOp(op);
    }

  private:
    bool PatternConstraint(paddle::dialect::ConcatOp op) const {
        return IsDefinedBy<FullOp>(op, 1) && IsDefinedBy<pir::CombineOp>(op, 0);
    }
};

class PowOpPattern : public pir::OpRewritePattern<paddle::dialect::PowOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::PowOp>::OpRewritePattern;

    bool Match(paddle::dialect::PowOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        if (is_denied) return false;
        if (const auto attr = op->attribute("precision")) {
            const auto precision = attr.dyn_cast<pir::StrAttribute>();
            if (!precision || precision.AsString() != "float") return false;
        }
        const auto dtype = pir::GetValueDtype(op->operand_source(0));
        if (dtype != phi::DataType::FLOAT32 && dtype != phi::DataType::FLOAT16) return false;
        for (uint32_t i = 2; i < op->num_operands(); ++i) if (op->operand_source(i)) return false;
        if (op->num_operands() > 1 && op->operand_source(1)) return true;
        const auto factor = op->attribute("y");
        return factor && (factor.isa<pir::FloatAttribute>() || factor.isa<pir::DoubleAttribute>() ||
                          factor.isa<paddle::dialect::ScalarAttribute>());
    }

    void Rewrite(paddle::dialect::PowOp op, pir::PatternRewriter & rewriter) const override {
        pir::Value rhs;
        if (op->num_operands() > 1 && op->operand_source(1)) {
            rhs = op->operand_source(1);
        } else {
            const auto factor = op->attribute("y");
            double value;
            if (auto scalar = factor.dyn_cast<pir::FloatAttribute>()) value = scalar.data();
            else if (auto scalar = factor.dyn_cast<pir::DoubleAttribute>()) value = scalar.data();
            else value = factor.dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>();
            rhs = rewriter.Build<paddle::dialect::FullOp>(
                std::vector<int64_t>{ 1 }, value, pir::GetValueDtype(op->operand_source(0)), phi::CPUPlace())->result(0);
        }
        auto elementwise_pow = rewriter.Build<paddle::dialect::ElementwisePowOp>(op->operand_source(0), rhs);
        rewriter.ReplaceAllUsesWith(op.result(0), elementwise_pow.result(0));
        rewriter.EraseOp(op);
    }
};

class ElementwisePowOpPattern : public pir::OpRewritePattern<paddle::dialect::ElementwisePowOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ElementwisePowOp>::OpRewritePattern;

    bool Match(paddle::dialect::ElementwisePowOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && IsDefinedBy<FullOp>(op, 1);
    }

    void Rewrite(paddle::dialect::ElementwisePowOp op, pir::PatternRewriter & rewriter) const override {
        auto y_op   = op->operand_source(1).defining_op()->dyn_cast<paddle::dialect::FullOp>();
        auto factor = y_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>();
        if (factor == 2.0) {
            auto multiply = rewriter.Build<paddle::dialect::MultiplyOp>(op->operand_source(0), op->operand_source(0));
            rewriter.ReplaceAllUsesWith(op.result(0), multiply.result(0));
            rewriter.EraseOp(op);
        } else if (factor == -0.5) {
            auto rsqrt = rewriter.Build<paddle::dialect::RsqrtOp>(op->operand_source(0));
            rewriter.ReplaceAllUsesWith(op.result(0), rsqrt.result(0));
            rewriter.EraseOp(op);
        } else if (factor == 0.5) {
            auto sqrt = rewriter.Build<paddle::dialect::SqrtOp>(op->operand_source(0));
            rewriter.ReplaceAllUsesWith(op.result(0), sqrt.result(0));
            rewriter.EraseOp(op);
        }
    }
};

class SplitOpPattern : public pir::OpRewritePattern<paddle::dialect::SplitOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::SplitOp>::OpRewritePattern;

    bool Match(paddle::dialect::SplitOp op) const override { return PatternConstraint(op); }

    void Rewrite(paddle::dialect::SplitOp op, pir::PatternRewriter & rewriter) const override {
        for (auto it = op.out().use_begin(); it != op.out().use_end();) {
            auto downstream_op = (it++)->owner();
            if (downstream_op->isa<::pir::SliceOp>()) {
                ReplaceSplitSliceBySlice(op, downstream_op->dyn_cast<::pir::SliceOp>(), rewriter);
            } else if (downstream_op->isa<::pir::SplitOp>()) {
                ReplaceSplitSplitBySlice(op, downstream_op->dyn_cast<::pir::SplitOp>(), rewriter);
            } else {
                PADDLE_ENFORCE(
                    false, ::common::errors::InvalidArgument("Currently only support pir::slice/split as downstream "
                                                             "op, but got: %s",
                                                             downstream_op->name()));
            }
        }
    }

  private:
    bool PatternConstraint(paddle::dialect::SplitOp op) const {
        const auto & OnlyUsedBySplitOrSlice = [&]() -> bool {
            for (auto it = op.out().use_begin(); it != op.out().use_end();) {
                const pir::Operation * downstream_op = (it++)->owner();
                if (!downstream_op->isa<::pir::SliceOp>() && !downstream_op->isa<::pir::SplitOp>()) {
                    return false;
                }
            }
            return true;
        };

        const auto & CanInferNegative = [&]() -> bool {
            const auto & section       = GetSections(op);
            bool         have_negative = std::find(section.begin(), section.end(), -1) != section.end();
            if (have_negative && GetSplitDim(op) < 0) {
                return false;
            }
            return true;
        };

        return ReadIntegerOperand(op, 1).has_value() && op->num_operands() > 2 && IsDefinedBy<FullOp>(op, 2) &&
               OnlyUsedBySplitOrSlice() &&
               CanInferNegative();
    }

    int64_t GetSplitDim(paddle::dialect::SplitOp op) const {
        return op.x().type().dyn_cast<paddle::dialect::DenseTensorType>().dims()[GetAxis(op)];
    }

    int GetAxis(paddle::dialect::SplitOp op) const {
        auto axis_gen_op = op->operand_source(2).defining_op();
        auto full_op     = axis_gen_op->dyn_cast<paddle::dialect::FullOp>();
        int  axis        = static_cast<int>(
            full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>());
        if (axis < 0) {
            axis += op.x().type().dyn_cast<paddle::dialect::DenseTensorType>().dims().size();
        }
        return axis;
    }

    std::vector<int64_t> UpdateSectionBySplitDim(const std::vector<int64_t> & section,
                                                 paddle::dialect::SplitOp     op,
                                                 int                          axis) const {
        // process negative
        int                  negative_index = -1;
        std::vector<int64_t> result(section);
        int64_t              numel = 0;
        for (int i = 0; i < result.size(); ++i) {
            if (result[i] < 0) {
                negative_index = i;
            } else {
                numel += result[i];
            }
        }

        if (negative_index != -1) {
            auto split_dim = op.x().type().dyn_cast<paddle::dialect::DenseTensorType>().dims()[axis];

            if (split_dim > 0) {
                result[negative_index] = split_dim - numel;
            }
        }

        return result;
    }

    std::vector<int64_t> GetSections(paddle::dialect::SplitOp op) const {
        return ReadIntegerOperand(op, 1).value();
    }

    void ReplaceSplitSliceBySlice(paddle::dialect::SplitOp split,
                                  ::pir::SliceOp           slice,
                                  pir::PatternRewriter &   rewriter) const {  // NOLINT
        const int                    axis         = GetAxis(split);
        const std::vector<int64_t> & sections     = UpdateSectionBySplitDim(GetSections(split), split, axis);
        const int                    index        = slice->attribute<::pir::Int32Attribute>("index").data();
        int64_t                      start        = std::accumulate(sections.begin(), sections.begin() + index, int64_t{ 0 });
        int64_t                      end          = start + sections[index];
        auto                         paddle_slice = rewriter.Build<paddle::dialect::SliceOp>(
            split.x(), std::vector<int64_t>({ axis }), std::vector<int64_t>({ start }), std::vector<int64_t>({ end }),
            std::vector<int64_t>({}), std::vector<int64_t>({}));

        rewriter.ReplaceAllUsesWith(slice->result(0), paddle_slice.result(0));
        rewriter.EraseOp(slice);
        if (split->use_empty()) {
            rewriter.EraseOp(split);
        }
    }

    void ReplaceSplitSplitBySlice(paddle::dialect::SplitOp split,
                                  ::pir::SplitOp           pir_split,
                                  pir::PatternRewriter &   rewriter) const {  // NOLINT
        const int                    axis     = GetAxis(split);
        const std::vector<int64_t> & sections = UpdateSectionBySplitDim(GetSections(split), split, axis);

        int64_t start = 0, end = 0;
        for (size_t i = 0; i < pir_split->num_results(); ++i) {
            start = end;
            end += sections.at(i);
            auto paddle_slice = rewriter.Build<paddle::dialect::SliceOp>(
                split.x(), std::vector<int64_t>({ axis }), std::vector<int64_t>({ start }),
                std::vector<int64_t>({ end }), std::vector<int64_t>({}), std::vector<int64_t>({}));
            rewriter.ReplaceAllUsesWith(pir_split->result(i), paddle_slice->result(0));
        }
        rewriter.EraseOp(pir_split);
        if (split->use_empty()) {
            rewriter.EraseOp(split);
        }
    }
};

class SplitWithNumOpPattern : public pir::OpRewritePattern<paddle::dialect::SplitWithNumOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::SplitWithNumOp>::OpRewritePattern;

    bool Match(paddle::dialect::SplitWithNumOp op) const override {
        return IsDefinedBy<FullOp>(op, 1) && GetSpitDim(op) > 0;
    }

    void Rewrite(paddle::dialect::SplitWithNumOp op, pir::PatternRewriter & rewriter) const override {
        const int                    axis     = GetAxis(op);
        const std::vector<int64_t> & sections = GetSections(op, axis);
        auto                         split_op = rewriter.Build<paddle::dialect::SplitOp>(op.x(), sections, axis);
        rewriter.ReplaceAllUsesWith(op.out(), split_op.out());
        rewriter.EraseOp(op);
    }

  protected:
    int GetAxis(paddle::dialect::SplitWithNumOp op) const {
        auto axis_gen_op = op->operand_source(1).defining_op();
        auto full_op     = axis_gen_op->dyn_cast<paddle::dialect::FullOp>();
        int  axis        = static_cast<int>(
            full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>());
        if (axis < 0) {
            axis += op.x().type().dyn_cast<paddle::dialect::DenseTensorType>().dims().size();
        }
        return axis;
    }

    std::vector<int64_t> GetSections(paddle::dialect::SplitWithNumOp op, int axis) const {
        std::vector<int64_t> result;
        const int64_t        split_dim       = GetSpitDim(op);
        auto                 split_num       = op->attribute<::pir::Int32Attribute>("num").data();
        auto                 part_ele        = (split_dim + split_num - 1) / split_num;
        int                  total_split_num = 0;
        for (int i = 0; i < split_num - 1; ++i) {
            result.push_back(part_ele);
            total_split_num += part_ele;
        }

        result.push_back(split_dim - total_split_num);
        return result;
    }

    int64_t GetSpitDim(paddle::dialect::SplitWithNumOp op) const {
        const int axis = GetAxis(op);
        return op.x().type().dyn_cast<paddle::dialect::DenseTensorType>().dims()[axis];
    }
};

class AddNOpPattern : public pir::OpRewritePattern<paddle::dialect::AddNOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::AddNOp>::OpRewritePattern;

    bool MatchAndRewrite(paddle::dialect::AddNOp op, pir::PatternRewriter & rewriter) const override {
        pir::CombineOp combine_op = CastDefinedTo<pir::CombineOp>(op, 0);
        auto           input_ops  = combine_op.inputs();
        auto           tmp        = input_ops[0];

        for (size_t i = 1; i < input_ops.size(); ++i) {
            tmp = rewriter.Build<paddle::dialect::AddOp>(tmp, input_ops[i]).result(0);
        }

        rewriter.ReplaceAllUsesWith(op.result(0), tmp);

        rewriter.EraseOp(op);
        if (combine_op->use_empty()) {
            rewriter.EraseOp(combine_op);
        }

        return true;
    }
};

class ExpandOpPattern : public pir::OpRewritePattern<paddle::dialect::ExpandOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::ExpandOp>::OpRewritePattern;

    bool Match(paddle::dialect::ExpandOp op) const override {
        if (CompatibleInfo::IsDeniedForCinn(*op.operation())) {
            return false;
        }
        const auto output_shape = ReadIntegerOperand(op, 1);
        return output_shape && FitsCinnInt32(*output_shape);
    }

    void Rewrite(paddle::dialect::ExpandOp op, pir::PatternRewriter & rewriter) const override {
        const auto output_shape = ReadIntegerOperand(op, 1).value();

        auto in_dim = op.operand_source(0).type().dyn_cast<paddle::dialect::DenseTensorType>().dims();

        auto broadcast_axis = cinn::hlir::framework::pir::GetBroadcastAxis(in_dim, output_shape);

        auto out =
            rewriter.Build<cinn::dialect::BroadcastOp>(op.operand_source(0), broadcast_axis, output_shape).result(0);

        rewriter.ReplaceAllUsesWith(op.result(0), out);

        rewriter.EraseOp(op);
    }
};

class UniformOpPattern : public paddle::drr::DrrPatternBase {
  public:
    std::string name() const override { return "UniformOpPattern"; }

    void operator()(paddle::drr::DrrPatternContext * ctx) const override {
        // Source Pattern
        paddle::drr::SourcePattern pattern = ctx->SourcePattern();
        const auto & min_full =
            pattern.Op(paddle::dialect::FullOp::name(), {
                                                            { "shape", pattern.Attr("shape1")    },
                                                            { "value", pattern.Attr("min_value") },
                                                            { "dtype", pattern.Attr("dtype_min") },
                                                            { "place", pattern.Attr("place_min") }
        });

        const auto & max_full =
            pattern.Op(paddle::dialect::FullOp::name(), {
                                                            { "shape", pattern.Attr("shape2")    },
                                                            { "value", pattern.Attr("max_value") },
                                                            { "dtype", pattern.Attr("dtype_max") },
                                                            { "place", pattern.Attr("place_max") }
        });

        const auto & pd_uniform =
            pattern.Op(paddle::dialect::UniformOp::name(), {
                                                               { "dtype", pattern.Attr("uniform_dtype") },
                                                               { "place", pattern.Attr("uniform_place") },
                                                               { "seed",  pattern.Attr("seed")          }
        });
        pattern.Tensor("ret") = pd_uniform(pattern.Tensor("shape"), min_full(), max_full());
        pattern.AddConstraint([](const paddle::drr::MatchContext & match) {
            const auto shape = paddle::dialect::ReadAssignValueIntegers(match.Tensor("shape"));
            return shape && FitsCinnInt32(*shape);
        });
        // int64_t[] shape,  float min, float max, int seed, DataType dtype, int
        // diag_num, int diag_step, float diag_val)
        //  Result patterns
        paddle::drr::ResultPattern res = pattern.ResultPattern();
        const auto shape = res.ComputeAttr([](const paddle::drr::MatchContext & match) {
            return paddle::dialect::ReadAssignValueIntegers(match.Tensor("shape")).value();
        });
        const auto &               cinn_uniform =
            res.Op(cinn::dialect::UniformRandomOp::name(), {
                                                               { "shape",     shape                        },
                                                               { "min",       pattern.Attr("min_value")     },
                                                               { "max",       pattern.Attr("max_value")     },
                                                               { "seed",      pattern.Attr("seed")          },
                                                               { "dtype",     pattern.Attr("uniform_dtype") },
                                                               { "diag_num",  pattern.Attr("seed")          },
                                                               { "diag_step", pattern.Attr("seed")          },
                                                               { "diag_val",  pattern.Attr("min_value")     },
                                                               { "place",     pattern.Attr("uniform_place") }
        });
        res.Tensor("ret") = cinn_uniform();
    }
};

class FullWithTensorOpPattern : public pir::OpRewritePattern<paddle::dialect::FullWithTensorOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::FullWithTensorOp>::OpRewritePattern;

    bool MatchAndRewrite(paddle::dialect::FullWithTensorOp op, pir::PatternRewriter & rewriter) const override {
        auto value = op->operand_source(0);
        auto shape = op->operand_source(1);

        if (paddle::dialect::TransToPhiDataType(value.type().dyn_cast<paddle::dialect::DenseTensorType>().dtype()) !=
            op.attribute("dtype").dyn_cast<paddle::dialect::DataTypeAttribute>().data()) {
            value = rewriter
                        .Build<paddle::dialect::CastOp>(
                            value, op.attribute("dtype").dyn_cast<paddle::dialect::DataTypeAttribute>().data())
                        .result(0);
        }

        const auto & out = [&]() -> pir::Value {
            const auto & out_type = op->result(0).type().dyn_cast<paddle::dialect::DenseTensorType>();
            if (out_type.dims().size() == 0) {
                const auto & dtype = op->attribute<paddle::dialect::DataTypeAttribute>("dtype").data();
                return rewriter.Build<paddle::dialect::FullOp>(std::vector<int64_t>{}, 0.0, dtype).result(0);
            }
            return rewriter.Build<paddle::dialect::ExpandOp>(value, shape).result(0);
        }();

        rewriter.ReplaceAllUsesWith(op.result(0), out);

        rewriter.EraseOp(op);

        return true;
    }
};

template <typename OpT> class StaticAxesViewOpPattern : public pir::OpRewritePattern<OpT> {
  public:
    using pir::OpRewritePattern<OpT>::OpRewritePattern;

    bool MatchAndRewrite(OpT op, pir::PatternRewriter & rewriter) const override {
        const auto input = op->operand_source(0).type().template dyn_cast<pir::ShapedTypeInterface>();
        if (!input || input.IsDynamicShape() || !ReadIntegerOperand(op, 1)) {
            return false;
        }
        const auto types = paddle::dialect::InferMetaForOp(op->name(), op->operands_source(), op->attributes());
        if (types.size() != 1) {
            return false;
        }
        const auto output_shape = phi::vectorize(types.front().template cast<paddle::dialect::DenseTensorType>().dims());
        if (!FitsCinnInt32(output_shape)) {
            return false;
        }
        ReplaceWithCinnReshapeOp(op, rewriter, std::vector<int>(output_shape.begin(), output_shape.end()));
        rewriter.EraseOp(op);
        return true;
    }
};

class FlattenOpPattern : public pir::OpRewritePattern<paddle::dialect::FlattenOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::FlattenOp>::OpRewritePattern;

    bool Match(paddle::dialect::FlattenOp op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());

        bool is_dyshape = op->operand_source(0).type().dyn_cast<pir::ShapedTypeInterface>().IsDynamicShape();
        return !is_denied && is_dyshape;
    }

    void Rewrite(paddle::dialect::FlattenOp op, pir::PatternRewriter & rewriter) const override {
        int start_axis = op.attribute("start_axis").dyn_cast<::pir::Int32Attribute>().data();
        int end_axis   = op.attribute("stop_axis").dyn_cast<::pir::Int32Attribute>().data();

        // build output shape
        std::vector<pir::Value> out_shape;
        auto x_rank  = op->operand_source(0).type().dyn_cast<paddle::dialect::DenseTensorType>().dims().size();
        auto x_shape = rewriter.Build<paddle::dialect::Shape64Op>(op->operand_source(0)).result(0);
        for (size_t i = 0; i < x_rank;) {
            if (i == static_cast<size_t>(start_axis)) {
                auto new_single_dim =
                    rewriter
                        .Build<cinn::dialect::SliceOp>(x_shape, std::vector<int64_t>({ 0 }),
                                                       std::vector<int64_t>({ i }), std::vector<int64_t>({ i + 1 }),
                                                       std::vector<int64_t>({}), std::vector<int64_t>({}))
                        .result(0);

                for (auto t = start_axis + 1; t <= end_axis; ++t) {
                    auto dim_t =
                        rewriter
                            .Build<cinn::dialect::SliceOp>(x_shape, std::vector<int64_t>({ 0 }),
                                                           std::vector<int64_t>({ t }), std::vector<int64_t>({ t + 1 }),
                                                           std::vector<int64_t>({}), std::vector<int64_t>({}))
                            .result(0);
                    new_single_dim = rewriter.Build<paddle::dialect::MultiplyOp>(new_single_dim, dim_t).result(0);
                }
                out_shape.push_back(new_single_dim);
                i = end_axis + 1;
            } else {
                auto t = rewriter
                             .Build<cinn::dialect::SliceOp>(
                                 x_shape, std::vector<int64_t>({ 0 }), std::vector<int64_t>({ i }),
                                 std::vector<int64_t>({ i + 1 }), std::vector<int64_t>({}), std::vector<int64_t>({}))
                             .result(0);
                out_shape.push_back(t);
                i++;
            }
        }

        auto new_shape = rewriter.Build<cinn::dialect::ConcatOp>(out_shape, -1).result(0);

        auto reshape_op = rewriter.Build<paddle::dialect::ReshapeOp>(op->operand_source(0), new_shape);
        reshape_op.result(0).set_type(op.result(0).type());
        rewriter.ReplaceAllUsesWith(op.result(0), reshape_op.result(0));

        rewriter.EraseOp(op);
    }
};

class SigmoidOpPattern : public pir::OpRewritePattern<paddle::dialect::SigmoidOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::SigmoidOp>::OpRewritePattern;

    bool Match(paddle::dialect::SigmoidOp op) const override {
        return !CompatibleInfo::IsDeniedForCinn(*op.operation());
    }

    void Rewrite(paddle::dialect::SigmoidOp op, pir::PatternRewriter & rewriter) const override {
        auto input_dtype = paddle::dialect::TransToPhiDataType(
            op->operand_source(0).type().dyn_cast<paddle::dialect::DenseTensorType>().dtype());

        auto one_type  = input_dtype;
        auto in        = op->operand_source(0);
        bool need_cast = (input_dtype == phi::DataType::FLOAT16 || input_dtype == phi::DataType::BFLOAT16 ||
                          input_dtype == phi::DataType::UINT16);
        if (need_cast) {
            in       = rewriter.Build<paddle::dialect::CastOp>(in, phi::DataType::FLOAT32).result(0);
            one_type = phi::DataType::FLOAT32;
        }

        // 1 / ( 1 + exp(-x))
        auto one     = rewriter.Build<paddle::dialect::FullOp>(std::vector<int64_t>({ 1 }), 1.0, one_type).result(0);
        auto minus_x = rewriter.Build<paddle::dialect::ScaleOp>(in, -1.0, 0.0).result(0);
        auto exp     = rewriter.Build<paddle::dialect::ExpOp>(minus_x).result(0);
        auto add_exp = rewriter.Build<paddle::dialect::AddOp>(one, exp).result(0);
        auto div     = rewriter.Build<paddle::dialect::DivideOp>(one, add_exp).result(0);

        if (need_cast) {
            div = rewriter.Build<paddle::dialect::CastOp>(div, input_dtype).result(0);
        }

        rewriter.ReplaceAllUsesWith(op.result(0), div);
        rewriter.EraseOp(op);
    }
};

class GatherOpPattern : public pir::OpRewritePattern<paddle::dialect::GatherOp> {
  public:
    using pir::OpRewritePattern<paddle::dialect::GatherOp>::OpRewritePattern;

    bool Match(paddle::dialect::GatherOp op) const override {
        // Legacy conversion requires a materialized axis operand. Native Gather
        // has two tensor operands and is intentionally outside this path.
        if (op->num_operands() != 3) return false;
        auto x_shape = phi::vectorize(op->operand_source(0).type().dyn_cast<paddle::dialect::DenseTensorType>().dims());

        auto y_shape = phi::vectorize(op->operand_source(1).type().dyn_cast<paddle::dialect::DenseTensorType>().dims());

        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied && IsDefinedBy<FullOp>(op, 2);
    }

    void Rewrite(paddle::dialect::GatherOp op, pir::PatternRewriter & rewriter) const override {
        auto      gather_op = op->dyn_cast<paddle::dialect::GatherOp>();
        auto      x         = op.operand_source(0);
        auto      index     = op->operand_source(1);
        const int axis      = [&]() -> int {
            auto axis_gen_op = op.operand_source(2).defining_op();
            PADDLE_ENFORCE_EQ(axis_gen_op->isa<paddle::dialect::FullOp>(), true,
                                   ::common::errors::InvalidArgument("Not Supported: The gather operator for CINN "
                                                                          "only supports constant value"));
            auto full_op = axis_gen_op->dyn_cast<paddle::dialect::FullOp>();
            return static_cast<int>(
                full_op.attribute("value").dyn_cast<paddle::dialect::ScalarAttribute>().data().to<double>());
        }();
        auto out = rewriter.Build<cinn::dialect::GatherOp>(x, index, axis)->result(0);
        rewriter.ReplaceAllUsesWith(op->result(0), out);
        rewriter.EraseOp(op);
    }
};

class Atan2OpPattern : public pir::OpRewritePattern<paddle::dialect::Atan2Op> {
  public:
    using pir::OpRewritePattern<paddle::dialect::Atan2Op>::OpRewritePattern;

    bool Match(paddle::dialect::Atan2Op op) const override {
        const bool is_denied = CompatibleInfo::IsDeniedForCinn(*op.operation());
        return !is_denied;
    }

    void Rewrite(paddle::dialect::Atan2Op op, pir::PatternRewriter & rewriter) const override {
        auto x_dtype = op.operand_source(0).type().dyn_cast<paddle::dialect::DenseTensorType>().dtype();
        if (x_dtype.isa<pir::Int32Type>() || x_dtype.isa<pir::Int64Type>()) {
            auto cast_op = rewriter.Build<paddle::dialect::CastOp>(op.operand_source(0), phi::DataType::FLOAT64);
            op->operand(0).set_source(cast_op.result(0));
        }

        auto y_dtype = op.operand_source(1).type().dyn_cast<paddle::dialect::DenseTensorType>().dtype();
        if (y_dtype.isa<pir::Int32Type>() || y_dtype.isa<pir::Int64Type>()) {
            auto cast_op = rewriter.Build<paddle::dialect::CastOp>(op.operand_source(1), phi::DataType::FLOAT64);
            op->operand(1).set_source(cast_op.result(0));
        }
    }
};

PdOpToCinnOpPass::PdOpToCinnOpPass() : pir::PatternRewritePass("pd_to_cinn_pass", 1) {}

pir::RewritePatternSet PdOpToCinnOpPass::InitializePatterns(pir::IrContext * context) {
    pir::RewritePatternSet ps(context);
    ps.Add<ScaleOpPattern>(context);  // NOTE, scale op pattern should before AddBroadcastTo
#ifndef CINN_WITH_SYCL
    ps.Add<SumOpPattern>(context);
    ps.Add<ReduceMinMaxOpPattern<paddle::dialect::MinOp, cinn::dialect::ReduceMinOp>>(context);
    ps.Add<ReduceMinMaxOpPattern<paddle::dialect::MaxOp, cinn::dialect::ReduceMaxOp>>(context);
    ps.Add<ArgMinMaxOpPattern<paddle::dialect::ArgminOp, cinn::dialect::ArgminOp>>(context);
    ps.Add<ArgMinMaxOpPattern<paddle::dialect::ArgmaxOp, cinn::dialect::ArgmaxOp>>(context);
    // Arange in this pass only handles static inputs
#endif
    ps.Add<ArangeOpPattern>(context);
    ps.Add<ProdOpPattern>(context);
    ps.Add<ReshapeOpPattern>(context);
    ps.Add<PowOpPattern>(context);
    ps.Add<ConcatOpPattern>(context);
    ps.Add<SliceOpPattern>(context);
    ps.Add<AddNOpPattern>(context);
    ps.Add<SplitWithNumOpPattern>(context);
    ps.Add<SplitOpPattern>(context);
    ps.Add<ExpandOpPattern>(context);
    ps.Add<FlipOpPattern>(context);
    ps.Add<IsCloseOpPattern>(context);
    ps.Add<ElementwisePowOpPattern>(context);
    ps.Add<FullWithTensorOpPattern>(context);
    ps.Add<RefreshCombineOpPattern>(context);
    ps.Add<StaticAxesViewOpPattern<paddle::dialect::SqueezeOp>>(context);
    ps.Add<StaticAxesViewOpPattern<paddle::dialect::UnsqueezeOp>>(context);
    ps.Add<SigmoidOpPattern>(context);
    ps.Add<GatherOpPattern>(context);
    ps.Add<FlattenOpPattern>(context);
    ps.Add<Atan2OpPattern>(context);

    return ps;
}

bool PdOpToCinnOpPass::CanApplyOn(pir::Operation * op) const {
    return op->num_regions() > 0;
}

std::unique_ptr<pir::Pass> CreatePdOpToCinnOpPass() {
    return std::make_unique<PdOpToCinnOpPass>();
}

PdOpToDynamicShapeCinnOpPass::PdOpToDynamicShapeCinnOpPass() :
    pir::PatternRewritePass("pd_to_dyn_shape_cinn_pass", 1) {}

pir::RewritePatternSet PdOpToDynamicShapeCinnOpPass::InitializePatterns(pir::IrContext * context) {
    pir::RewritePatternSet ps(context);
    ps.Add<ArangeOpPattern>(context);
    return ps;
}

bool PdOpToDynamicShapeCinnOpPass::CanApplyOn(pir::Operation * op) const {
    return op->num_regions() > 0;
}

std::unique_ptr<pir::Pass> CreatePdOpToDynamicShapeCinnOpPass() {
    return std::make_unique<PdOpToDynamicShapeCinnOpPass>();
}

}  // namespace ir
}  // namespace dialect
}  // namespace cinn
